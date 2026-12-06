"""Select and score the single MMD DTRS training run."""
import argparse
from collections import defaultdict
import gc
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from eval.eval_utils import sketch_to_garment_mask
from models.e20_vae_fabric import safe_interior
from tools import bf_t3_frozen_core as core
from tools.e20_vae_edge_score import load_lpips
from tools.e20_vae_fabric_score import load_inception, metrics
from tools.e20_vae_fabric_v21_score import extraction
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write
from tools.e2_texture_bottleneck import image
from tools.m1_evaluation import prepare_inference
from tools.mmd_dtrs_data import SIZE, audit_splits, frozen_write
from tools.mmd_dtrs_train import ARM, configure


FIELDS = ("lpips", "ssim", "psnr", "contour_f1_photo", "iou_photo", "leak", "band_mae")
SELECTION_FIELDS = {"fid": 1, "lpips": 1, "band_mae": 1, "ssim": -1, "contour_f1_photo": -1}


def sample_seed(key):
    return int.from_bytes(sha256(f"MMD-S0:42:{key}".encode()).digest()[:4], "big")


def order_rows(rows):
    return sorted(rows, key=lambda row: sha256(f"MMD-select:42:{row['id']}".encode()).digest())


def screen_rows(rows):
    independent = {}
    for row in order_rows(rows):
        independent.setdefault(row["group"], row)
    return list(independent.values())[:128]


def verify_file(args, row, role):
    source = args.data / row["paths"][role]
    if sha(source) != row["file_sha256"][role]:
        raise ValueError(f"Wrong {role} for {row['id']}")
    return source


def output_image(folder, key):
    return folder / "images" / f"{key}.png"


@torch.inference_mode()
def render(args, rows, folder, checkpoint):
    folder.joinpath("images").mkdir(parents=True, exist_ok=True)
    folder.joinpath("receipts").mkdir(exist_ok=True)
    frozen_write(folder / "render.json", dict(checkpoint_sha256=sha(checkpoint), seed=42,
                 width=SIZE[0], height=SIZE[1], ddim_steps=50, cfg=7.0, sketch_scale=0.6,
                 b_enabled=False, decoder="standard"))
    pending = []
    for row in rows:
        key = row["id"]
        receipt = folder / "receipts" / f"{key}.json"
        path = output_image(folder, key)
        if not (path.exists() and receipt.exists()):
            pending.append(row)
        elif read(receipt)["image_sha256"] != sha(path):
            raise ValueError(f"Generated image hash changed: {path}")
    if not pending:
        return

    pipe, network = core.load_network(args.device, fresh_fusion=True)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected = core.checkpoint_state(network, include_fusion_buffers=True)
    if expected.keys() != payload["network"].keys():
        raise ValueError("Incomplete MMD DTRS checkpoint.")
    network.load_trainable(payload["network"])
    del expected, payload
    prepare_inference(args, pipe, network)
    for index, row in enumerate(pending, 1):
        key = row["id"]
        sketch = verify_file(args, row, "sketch")
        texture = verify_file(args, row, "texture")
        verify_file(args, row, "text")
        network.adapter.condition(core.tensor(sketch).to(args.device).half(),
                                  core.tensor(texture).to(args.device).half())
        reference = dict(case_id=key, sketch=row["paths"]["sketch"],
                         caption=row["caption"], seed=sample_seed(key))
        generated, noise_hash = image(args, core, pipe, network, reference, network.adapter.features)
        if generated.mode != "RGB" or generated.size != SIZE:
            raise ValueError(f"Invalid image output: {key}")
        path = output_image(folder, key)
        temporary = path.with_suffix(".tmp")
        generated.save(temporary, format="PNG")
        temporary.replace(path)
        write(folder / "receipts" / f"{key}.json",
              dict(image_sha256=sha(path), noise_sha256=noise_hash, seed=reference["seed"]))
        if index % 20 == 0 or index == len(pending):
            print("MMD_DTRS_RENDER", folder.name, index, len(pending), flush=True)
    network.adapter.unbind()


def open_rgb(path):
    with Image.open(path) as source:
        return source.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)


@torch.inference_mode()
def score(args, rows, folder, name):
    report = folder / f"{name}.json"
    expected = [row["id"] for row in rows]
    if report.is_file():
        result = read(report)
        if result["ids"] != expected:
            raise ValueError(f"Scoring cohort changed: {report}")
        return result["summary"]
    assets = Path.home() / ".cache/torch/hub/checkpoints"
    lpips = load_lpips(assets / "alexnet-owt-4df8aa71.pth", args.device)
    inception = load_inception(assets / "pt_inception-2015-12-05-6726825d.pth", args.device)
    buffers, features = defaultdict(list), defaultdict(list)
    observations = []
    for index, row in enumerate(rows, 1):
        truth = open_rgb(verify_file(args, row, "cloth"))
        sketch = open_rgb(verify_file(args, row, "sketch"))
        reference = core.tensor(verify_file(args, row, "texture")) * 0.5 + 0.5
        predicted = np.asarray(open_rgb(output_image(folder, row["id"])))
        mask = sketch_to_garment_mask(sketch, SIZE)
        if mask is None:
            mask = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
        safe = safe_interior(mask)
        values = metrics({"standard": predicted}, truth, mask, safe,
                         reference, lpips, args.device)["standard"]
        observations.append(dict(id=row["id"], group=row["group"],
                                 **{key: values[key] for key in FIELDS}))
        buffers["truth"].append(np.asarray(truth))
        buffers["prediction"].append(predicted)
        if index % 8 == 0 or index == len(rows):
            for role, batch in buffers.items():
                features[role].append(extraction(inception, batch, args.device))
            buffers.clear()
    arrays = {role: np.concatenate(parts) for role, parts in features.items()}
    np.savez_compressed(folder / f"{name}_inception.npz", **arrays)
    fid = _fids(arrays["truth"], {"mmd_dtrs": arrays["prediction"]})["mmd_dtrs"]["fid"]
    summary = dict(n=len(rows), groups=len({row["group"] for row in rows}), fid=fid, metric_counts={})
    for key in FIELDS:
        valid = [row[key] for row in observations if row[key] is not None]
        summary[key] = float(np.mean(valid)) if valid else None
        summary["metric_counts"][key] = len(valid)
    write(report, dict(ids=expected, summary=summary, per_pair=observations))
    print("MMD_DTRS_SCORED", folder.name, name, summary, flush=True)
    return summary


def evaluate(args, rows, checkpoint, split, name):
    folder = args.out / "dtrs/evaluation" / checkpoint.stem / split
    render(args, rows, folder, checkpoint)
    gc.collect()
    torch.cuda.empty_cache()
    return score(args, rows, folder, name)


def rank(results):
    ranks = {step: 0 for step in results}
    for field, sign in SELECTION_FIELDS.items():
        order = sorted(results, key=lambda step: (sign * results[step][field], step))
        for position, step in enumerate(order):
            ranks[step] += position
    return sorted(results, key=lambda step: (ranks[step], results[step]["fid"], step))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "out", "data", "audit"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.device = "cuda:0"
    config = configure(args.project, args.out, args.data)
    folder = core.ROOT / "training" / ARM
    if read(folder / "complete.json")["updates"] != config["updates"]:
        raise ValueError("MMD DTRS training has not reached its planned endpoint.")
    splits = audit_splits(args.audit)
    selection = splits["select"]
    checkpoints = {epoch: folder / f"step{epoch * config['updates_per_epoch']:05d}.pt"
                   for epoch in (5, 10, 20)}
    screen = screen_rows(selection)
    screens = {epoch: evaluate(args, screen, checkpoint, "select", "screen128")
               for epoch, checkpoint in checkpoints.items()}
    finalists = rank(screens)[:2]
    choices = {epoch: evaluate(args, selection, checkpoints[epoch], "select", "select567")
               for epoch in finalists}
    winner = rank(choices)[0]
    checkpoint = checkpoints[winner]
    frozen_write(core.ROOT / "selected.json", dict(epoch=winner, checkpoint=str(checkpoint),
                 checkpoint_sha256=sha(checkpoint), screen={str(k): v for k, v in screens.items()},
                 full_selection={str(k): v for k, v in choices.items()},
                 rule="rank sum over FID, LPIPS, band MAE, SSIM and photo contour F1; break ties by FID"))
    heldout = evaluate(args, splits["heldout"], checkpoint, "heldout", "test1059")
    write(core.ROOT / "final.json", dict(selected_epoch=winner, checkpoint=str(checkpoint),
                                        checkpoint_sha256=sha(checkpoint), test=heldout))
    print("MMD_DTRS_FINISHED", winner, flush=True)


if __name__ == "__main__":
    main()
