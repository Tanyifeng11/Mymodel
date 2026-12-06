"""Generate a fixed 64-image MMDGarment preview with the final BF-trained E20/VAE."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from PIL import Image

from eval.eval_utils import sketch_to_garment_mask
from models.e20_vae_fabric import safe_interior
from models.e20_vae_refine import RefinementBlock, ResidualRefiner
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_capture import load_generator
from tools.e20_vae_fabric_run import FEATURE_SHAPES
from tools.e2_fft_experiment import read, sha, write
from tools.e2_texture_bottleneck import image as s0_image


SIZE = 64
SEED = 42
REFINER_SHA = "13fe8e0a4607711cbeb1d15fbe89815b54ecd44d7be2daf0789cb50bdc9a0b28"


def freeze_selection(args):
    rows = read(args.heldout)
    if len(rows) != 1059 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected the audited 1,059-product local MMDGarment test manifest.")
    order = sorted(rows, key=lambda row: sha256(f"{SEED}:{row['id']}".encode()).hexdigest())
    selection, gates, groups, skipped = [], {}, set(), []
    for row in order:
        key = row["id"]
        if row["source_split"] != "test" or not key.isdecimal():
            raise ValueError(f"Invalid MMDGarment test entry: {key}")
        if row["group"] in groups:
            continue
        paths = {role: args.data / row["paths"][role] for role in ("sketch", "texture", "text")}
        for role, path in paths.items():
            data.check_rgb_source(path, row["file_sha256"][role])
        with Image.open(paths["sketch"]) as sketch:
            mask = sketch_to_garment_mask(sketch.convert("RGB"), data.SIZE)
        gate = None if mask is None else safe_interior(mask)
        if gate is None or not gate.any():
            skipped.append(key)
            continue
        seed = int.from_bytes(sha256(f"MMD-S0:{SEED}:{key}".encode()).digest()[:4], "big")
        gates[key] = gate
        selection.append(dict(case_id=key, group=row["group"], sketch=row["paths"]["sketch"],
                              reference=row["paths"]["texture"], caption=row["caption"], seed=seed,
                              sketch_sha256=row["file_sha256"]["sketch"],
                              reference_sha256=row["file_sha256"]["texture"],
                              text_sha256=row["file_sha256"]["text"],
                              safe_fraction=float((gate > 0).mean())))
        groups.add(row["group"])
        if len(selection) == SIZE:
            break
    if len(selection) != SIZE:
        raise ValueError("Fewer than 64 distinct held-out groups have usable safe masks.")
    return selection, gates, skipped


@torch.inference_mode()
def generate(args, core, pipe, network, refiner, row, gate):
    sketch = core.tensor(args.data / row["sketch"]).to(device=args.device, dtype=torch.float16)
    texture = core.tensor(args.data / row["reference"]).to(sketch)
    safe = torch.from_numpy(gate)[None, None].to(args.device)
    shapes = []
    decodes = 0
    decode = pipe.vae.decode

    def decode_once(*values, **options):
        nonlocal decodes
        decodes += 1
        with refiner.feature_hooks(pipe.vae, safe, shapes=shapes):
            return decode(*values, **options)

    try:
        network.adapter.condition(sketch, texture)
        features = network.adapter.features
        with patch.object(pipe.vae, "decode", side_effect=decode_once):
            picture, noise_hash = s0_image(args, core, pipe, network, row, features)
    finally:
        network.adapter.clear()
    if decodes != 1 or len(pipe.scheduler.timesteps) != 50 or shapes != FEATURE_SHAPES:
        raise RuntimeError(f"Unexpected decoding protocol for {row['case_id']}: {decodes}, {shapes}")
    if picture.mode != "RGB" or picture.size != data.SIZE:
        raise RuntimeError(f"Unexpected output format for {row['case_id']}: {picture.mode}, {picture.size}")
    return picture, noise_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("project", "out", "data", "heldout", "refiner"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.run = args.out
    args.device = "cuda:0"
    args.runtime_source = None

    data.check_rgb_source(args.refiner, REFINER_SHA)
    selection, gates, skipped = freeze_selection(args)
    protocol = dict(pairs=SIZE, sampling_seed=SEED, test_manifest_sha256=sha(args.heldout),
                    generator_sha256=data.E20_SHA, refiner_sha256=REFINER_SHA, checkpoint_step=4000,
                    vae_sha256=data.VAE_WEIGHTS, generator_passes_per_case=1, vae_decodes_per_case=1,
                    ddim_steps=50, cfg=7., sketch_scale=.6, resolution=list(data.SIZE), b_enabled=False,
                    output="raw", reference="MMDGarment local test/texture; may be a crop of the target photo",
                    mask_skipped=skipped, source_sha256=sha(__file__))
    for name, content in (("protocol.json", protocol), ("selection.json", selection)):
        path = args.out / name
        if path.exists():
            if read(path) != content:
                raise ValueError(f"Existing file belongs to another generation run: {path}")
        else:
            write(path, content)
    print("MMD_PREVIEW_READY", len(selection), "mask_skipped", len(skipped), flush=True)
    if args.prepare_only:
        return

    RefinementBlock.forward = torch.backends.cudnn.flags(enabled=False)(RefinementBlock.forward)
    state = torch.load(args.refiner, map_location="cpu", weights_only=True)
    if state["step"] != 4000:
        raise ValueError("Expected the BF-trained step-4000 VAE refiner.")
    refiner = ResidualRefiner()
    refiner.load_state_dict(state["weights"], strict=True)
    refiner = refiner.to(args.device).eval().requires_grad_(False)
    core, pipe, network = load_generator(args)

    args.out.joinpath("images").mkdir(exist_ok=True)
    records = []
    started = monotonic()
    for count, row in enumerate(selection, 1):
        key = row["case_id"]
        path = args.out / "images" / f"{key}.png"
        receipt = args.out / "receipts" / f"{key}.json"
        if path.is_file() and receipt.is_file():
            record = read(receipt)
            if record["png_sha256"] != sha(path) or record["seed"] != row["seed"]:
                raise ValueError(f"Invalid resume record for {key}.")
        else:
            picture, noise_hash = generate(args, core, pipe, network, refiner, row, gates[key])
            pending = path.with_suffix(".tmp")
            picture.save(pending, format="PNG")
            pending.replace(path)
            record = dict(row, image=f"images/{key}.png", png_sha256=sha(path),
                          initial_latent_sha256=noise_hash)
            write(receipt, record)
        records.append(record)
        print("MMD_PREVIEW_IMAGE", count, SIZE, key, round(monotonic()-started, 1), flush=True)
    if set(args.out.joinpath("images").glob("*.png")) != {args.out / r["image"] for r in records}:
        raise ValueError("Completed preview does not match the frozen selection.")
    write(args.out / "images.json", records)
    print("MMD_PREVIEW_DONE", len(records), flush=True)


if __name__ == "__main__":
    main()
