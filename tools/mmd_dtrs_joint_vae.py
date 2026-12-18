"""Fit a new MMD refiner to the frozen joint DTRS generator from job 146936."""

import argparse
import csv
import io
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from tools import mmd_dtrs_evaluate as evaluator
from tools import mmd_dtrs_joint as joint
from tools import mmd_vae_single as vae
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write
from tools.mmd_dtrs_data import SPLITS, audit_splits, frozen_write
from tools.mmd_dtrs_joint_score import score, write_csv


VARIANT = "refit"
PARENT_CHECKPOINT = "f636ae536f29579fedfad7302948eba86dce9feabf85893d4cf759511defc388"
BASELINE_REFINER = "98ae857ed06e407bcb468b92be9119e1dd5d9ea72e69c93885bca491b17cdfa1"
REFIT_PROTOCOL = "7977cda65cd8fb9d0f478c757b74e8c3d576bf3b4e194e3971849397f5806008"
REFIT_SUMMARY = "7af8ea767e0f00a34e916414b04104e2b094e4564c3a921dd9f7903c35319b32"
METRICS = ("fid", "kid_unscaled", "tcf_lab", "contour_f1", "silhouette_iou",
           "lpips", "leak", "cs_mmd_caption_x100", "deep_interior_lstar_band_mae")


def configure(args):
    args.run = args.previous  # Read the existing, audited train and validation masks.
    args.parent = SimpleNamespace(project=args.project, previous=args.previous,
                                  data=args.data, audit=args.audit, fabric=args.fabric,
                                  out=args.generator)
    joint.configure(args.parent)
    args.vae_path = args.parent.vae_path
    args.scorer_dir = args.parent.scorer_dir
    args.protocol_path = args.out / "protocol.json"
    args.render_protocol_path = args.out / "render_protocol.json"
    args.standard_root = args.out / "validation_baseline"
    args.baseline_scores = args.generator / "scores/refiner"
    args.lock_training_rgb = args.reuse_refit is not None
    if args.lock_training_rgb:
        args.cache_root = args.reuse_refit / "cache"
        args.cache_contract = REFIT_PROTOCOL
        args.standard_root = args.reuse_refit / "validation_baseline"
        args.refit_scores = args.reuse_refit / "scores/refit"
    args.generator_config = read(args.parent.protocol_path)
    args.checkpoint = args.parent.training / f"step{args.generator_config['updates']:05d}.pt"


def prepare(args, splits):
    output = args.out.resolve()
    if {args.generator.resolve(), args.previous.resolve()}.intersection((output, *output.parents)):
        raise ValueError("Use a new output directory outside the existing runs.")
    render = read(args.parent.render_protocol_path)
    recorded = joint.verify_receipt(args.parent, args.parent.training / "complete.json", 63800, 2)
    if ((render["epoch"], render["seed"], render["ddim_steps"], render["cfg"],
         render["sketch_scale"], render["b_enabled"]) != (100, 42, 50, 7.0, 0.6, False)
        or {sha(args.checkpoint), render["checkpoint_sha256"], recorded["checkpoint_sha256"]} != {PARENT_CHECKPOINT}
        or {sha(args.parent.refiner), render["refiner_sha256"]} != {BASELINE_REFINER}
        or sha(joint.core.E1) != args.generator_config["e1_sha256"]
        or sha(args.vae_path / "diffusion_pytorch_model.safetensors") != vae.VAE_WEIGHTS):
        raise ValueError("The fixed job 146936 generator, inputs or old refiner changed.")
    if (sha(args.audit / SPLITS["heldout"][0]) != args.generator_config["heldout_audit_sha256"]
        or read(args.generator / "training_manifest.json") != read(args.previous / "data/train.json")
        or [r["id"] for r in read(args.generator / "training_manifest.json")] != [r["id"] for r in splits["train"]]):
        raise ValueError("The audited training or test cohort changed.")
    for key in ("train", "select"):
        masks = read(args.previous / "data" / f"{key}_masks.json")
        if {m["id"] for m in masks} != {r["id"] for r in splits[key]} or any(
                sha(args.previous / "data/masks" / key / f"{m['id']}.png") != m["sha256"] for m in masks):
            raise ValueError(f"The audited {key} masks changed.")
        for r in splits[key][:2]:
            for role in ("cloth", "sketch", "texture", "text"):
                evaluator.verify_file(args, r, role)
    official = read(args.generator / "splits.json")
    repeated = set(official["test_targets_also_in_train"])
    ids = {r["id"] for r in splits["heldout"]}
    if len(repeated) != 239 or len(ids - repeated) != 820 or not repeated <= ids:
        raise ValueError("The official test subset differs from job 146936.")
    for name, expected in joint.SCORER_HASHES.items():
        if sha(args.scorer_dir / name) != expected:
            raise ValueError(f"The comparison evaluator changed: {name}")
    baseline = read(args.baseline_scores / "summary.json")
    for name in ("summary.csv", "per_image.csv"):
        if sha(args.baseline_scores / name) != baseline["files_sha256"][name]:
            raise ValueError(f"Baseline result integrity check failed: {name}")
    if baseline["render_protocol_sha256"] != sha(args.parent.render_protocol_path):
        raise ValueError("The baseline metrics belong to a different render.")
    reuse = prepare_reused_refit(args, splits) if args.lock_training_rgb else {}
    frozen_write(args.out / "splits.json", official)
    frozen_write(args.protocol_path, dict(
        dataset="MMDGarment", generator_job=146936, generator_epoch=100,
        generator_sha256=PARENT_CHECKPOINT, old_refiner_sha256=BASELINE_REFINER,
        generator_protocol_sha256=sha(args.parent.protocol_path),
        generator_render_protocol_sha256=sha(args.parent.render_protocol_path),
        heldout_audit_sha256=args.generator_config["heldout_audit_sha256"],
        split_hashes={k: sha(args.audit / v[0]) for k, v in SPLITS.items()},
        split_sizes={k: len(v) for k, v in splits.items()},
        use_test_for_selection=False, decoder="single_pass", vae_sha256=vae.VAE_WEIGHTS,
        initial_refiner="zero residual, trained from scratch",
        batch=dict(real=2, generated_by_joint_dtrs=2),
        candidate_steps=list(range(vae.CHECKPOINT_EVERY, vae.STEPS + 1, vae.CHECKPOINT_EVERY)),
        validation_directions=vae.FOCUS,
        losses={k: v for k, v in vae.WEIGHTS.items() if k != "color"},
        refiner_trainer_sha256=sha(Path(vae.__file__)), driver_sha256=sha(Path(__file__)),
        scorer_revision=joint.SCORER_REVISION,
        reference_summary_sha256=sha(args.baseline_scores / "summary.json"),
        **reuse,
    ))
    print("MMD_JOINT_VAE_READY", {k: len(v) for k, v in splits.items()}, flush=True)


def prepare_reused_refit(args, splits):
    source = args.reuse_refit.resolve()
    output = args.out.resolve()
    if output == source or source in output.parents:
        raise ValueError("Use a separate output directory for the RGB-lock experiment.")
    protocol = source / "protocol.json"
    reference = args.refit_scores / "summary.json"
    if ((source / "status").read_text().split()[-2:] != ["147845", "complete"]
        or sha(protocol) != REFIT_PROTOCOL or sha(reference) != REFIT_SUMMARY
        or read(source / "selected.json")["step"] != 3500
        or read(protocol)["split_hashes"] != {k: sha(args.audit / v[0]) for k, v in SPLITS.items()}):
        raise ValueError("The source must be the completed, audited 3500-step run from job 147845.")
    reference_metrics = read(reference)
    if (reference_metrics["render_protocol_sha256"] != sha(source / "render_protocol.json")
        or any(sha(args.refit_scores / name) != digest
               for name, digest in reference_metrics["files_sha256"].items())):
        raise ValueError("The 3500-step reference scores changed.")
    for split, rows in splits.items():
        paths = {p.stem: p for p in (args.cache_root / split).glob("*.pt")}
        if paths.keys() != {row["id"] for row in rows} or any(p.stat().st_size == 0 for p in paths.values()):
            raise ValueError(f"Missing or incomplete job 147845 latent cache: {split}.")
    validation = args.standard_root / "select/standard"
    report = read(validation / "scores.json")
    if (report["ids"] != [row["id"] for row in splits["select"]] or report["protocol"] != REFIT_PROTOCOL
        or not (validation / "inception.npz").is_file()):
        raise ValueError("Job 147845 validation data do not match this run.")
    return dict(training_rgb_lock="blend with original decoder RGB using BF safe mask",
                reused_latent_job=147845, reused_latent_protocol_sha256=REFIT_PROTOCOL,
                refit_3500_summary_sha256=REFIT_SUMMARY)


def local_device(args):
    if int(os.environ.get("WORLD_SIZE", 0)) != vae.WORLD:
        raise ValueError("Run cache, training and rendering with two GPUs.")
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.device = args.parent.device = f"cuda:{args.local_rank}"
    torch.cuda.set_device(args.local_rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    vae.RefinementBlock.forward = torch.backends.cudnn.flags(enabled=False)(vae.RefinementBlock.forward)


def capture(args, splits, names):
    pipe, network = joint.load_frozen_generator(args.parent, args.checkpoint, args.generator_config)
    if any(p.requires_grad for p in network.parameters()):
        raise RuntimeError("Generator did not freeze for latent extraction.")
    try:
        for name in names:
            vae.cache_rows(args, name, splits[name][args.local_rank::vae.WORLD],
                           pipe, network, check_archived=False)
    finally:
        network.adapter.unbind()


@torch.inference_mode()
def validation_standard(args, rows, base_vae, assets):
    directory = args.standard_root / "select/standard"
    score_path = directory / "scores.json"
    expected = [r["id"] for r in rows]
    if score_path.is_file():
        if (read(score_path)["ids"] != expected
            or read(score_path)["protocol"] != getattr(args, "cache_contract", args.contract)
            or not (directory / "inception.npz").is_file()):
            raise ValueError("Validation baseline belongs to another experiment.")
        return
    if args.lock_training_rgb:
        raise ValueError("Cannot replace the read-only job 147845 validation baseline.")
    (directory / "images").mkdir(parents=True, exist_ok=True)
    part = rows[args.local_rank::vae.WORLD]
    for row in part:
        path = evaluator.output_image(directory, row["id"])
        latent = vae.get_cached(args, "select", row)["gen"].to(args.device)
        save_png(path, vae.standard_decode(base_vae, latent))
    result = evaluator.measure_shard(args, part, directory, lpips=assets[0], inception=assets[1])
    pieces = [None] * vae.WORLD if args.local_rank == 0 else None
    dist.gather_object(result, pieces, dst=0)
    if args.local_rank == 0:
        paired, features = evaluator.join_measurements(pieces, expected)
        summary = {"n": len(paired)}
        summary["fid"] = _fids(features["truth"], {"standard": features["prediction"]})["standard"]["fid"]
        for key in evaluator.FIELDS:
            values = [row[key] for row in paired if row[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
        np.savez_compressed(directory / "inception.npz", **features)
        write(score_path, dict(ids=expected, summary=summary, protocol=args.contract))
    dist.barrier()


def png_bytes(rgb):
    stream = io.BytesIO()
    Image.fromarray(vae.pixels(rgb)).save(stream, format="PNG")
    return stream.getvalue()


def save_png(path, rgb):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(png_bytes(rgb))
    temporary.replace(path)


def selected_checkpoint(args):
    selected = read(args.out / "selected.json")
    checkpoint = Path(selected["checkpoint"])
    if (selected["protocol"] != args.contract
        or checkpoint != args.out / "training" / f"step{selected['step']:04d}.pt"
        or sha(checkpoint) != selected["checkpoint_sha256"]):
        raise ValueError("The validation-selected refiner checkpoint changed.")
    return selected, checkpoint


def prepare_test(args):
    selected, checkpoint = selected_checkpoint(args)
    render = read(args.parent.render_protocol_path)
    render.update(model="DTRS 100 epochs + refit single-pass VAE", generator_job=146936,
                  refiner_step=selected["step"], refiner_sha256=sha(checkpoint),
                  refiner_selection="567 validation items, group-disjoint from train and test",
                  protocol_sha256=args.contract)
    if args.lock_training_rgb:
        render["model"] = "DTRS 100 epochs + VAE trained with BF RGB lock, single-pass output"
    frozen_write(args.render_protocol_path, render)


def verify_refit(args, row, contract):
    uid = row["id"]
    rec = read(args.out / "generated/receipts" / f"{uid}.json")
    if (rec["id"] != uid or rec["protocol_sha256"] != contract or rec["ground_truth_used"]
        or sha(args.out / "generated" / VARIANT / f"{uid}.png") != rec["images"][VARIANT]):
        raise ValueError(f"Invalid refit image receipt: {uid}")
    return rec["images"]


@torch.inference_mode()
def render_test(args, rows, base_vae):
    selected, checkpoint = selected_checkpoint(args)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = vae.SinglePassRefiner().to(args.device).eval().requires_grad_(False)
    model.load_state_dict(state["weights"], strict=True)
    folder = args.out / "generated"
    (folder / VARIANT).mkdir(parents=True, exist_ok=True)
    (folder / "receipts").mkdir(exist_ok=True)
    contract = sha(args.render_protocol_path)
    parent_contract = sha(args.parent.render_protocol_path)
    for index, row in enumerate(rows[args.local_rank::vae.WORLD], 1):
        uid = row["id"]
        receipt = folder / "receipts" / f"{uid}.json"
        if receipt.is_file():
            verify_refit(args, row, contract)
            continue
        archived = joint.verify_render(args.parent, row, parent_contract)
        reference = read(args.generator / "generated/receipts" / f"{uid}.json")
        cached = vae.get_cached(args, "heldout", row)
        if cached["noise_sha256"] != reference["noise_sha256"] or cached["seed"] != reference["seed"]:
            raise ValueError(f"Held-out noise differs from job 146936: {uid}")
        latent = cached["gen"].to(args.device)
        # Compare pixels so PNG encoding details cannot cause a false mismatch.
        with Image.open(args.generator / "generated/standard" / f"{uid}.png") as image:
            if not np.array_equal(vae.pixels(vae.standard_decode(base_vae, latent)), np.asarray(image.convert("RGB"))):
                raise ValueError(f"Standard decoder does not replay job 146936: {uid}")
        with Image.open(evaluator.verify_file(args, row, "sketch")) as sketch:
            mask = evaluator.sketch_to_garment_mask(sketch.convert("RGB"), evaluator.SIZE)
        if mask is None:
            mask = np.zeros(tuple(reversed(evaluator.SIZE)), dtype=bool)
        safe = torch.from_numpy(vae.safe_interior(mask))[None, None].to(args.device)
        path = folder / VARIANT / f"{uid}.png"
        save_png(path, model(base_vae, latent, safe))
        write(receipt, dict(id=uid, seed=cached["seed"], noise_sha256=cached["noise_sha256"],
                            original_standard_sha256=archived["standard"], step=selected["step"],
                            images={VARIANT: sha(path)}, protocol_sha256=contract, ground_truth_used=False))
        if index % 50 == 0 or index == len(rows[args.local_rank::vae.WORLD]):
            print("MMD_JOINT_VAE_RENDER", args.local_rank, index, flush=True)


def compare(args):
    old = read(args.baseline_scores / "summary.json")
    new_folder = args.out / "scores" / VARIANT
    new = read(new_folder / "summary.json")
    refit = read(args.refit_scores / "summary.json") if args.lock_training_rgb else None
    for key in ("eval_weights", "shared_scorer_sha256", "band_scorer_sha256",
                "masks_sha256", "scorer_revision", "cs_reference"):
        if new[key] != old[key] or (refit is not None and new[key] != refit[key]):
            raise ValueError(f"Comparison protocol differs: {key}")
    if sha(args.baseline_scores / "summary.json") != read(args.protocol_path)["reference_summary_sha256"]:
        raise ValueError("The old baseline scores changed.")
    compare_rows = []
    for cohort, n in (("all_official", 1059), ("no_identical_train_target", 820)):
        lhs, rhs = old["cohorts"][cohort], new["cohorts"][cohort]
        if lhs["n"] != rhs["n"] or rhs["n"] != n or lhs["valid_counts"] != rhs["valid_counts"]:
            raise ValueError("Refit and old refiner were not scored on matching coverage.")
        ref = refit["cohorts"][cohort] if refit is not None else None
        if ref is not None and (ref["n"] != n or ref["valid_counts"] != rhs["valid_counts"]):
            raise ValueError("The 3500-step reference has different coverage.")
        for key in METRICS:
            a, b = lhs["metrics"][key], rhs["metrics"][key]
            row = dict(cohort=cohort, n=n, metric=key, old_4000=a, refit=b, delta=b-a)
            if ref is not None:
                value = ref["metrics"][key]
                row.update(refit_3500=value, delta_vs_refit_3500=b-value)
            compare_rows.append(row)
    def per_image(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    old_rows = per_image(args.baseline_scores / "per_image.csv")
    new_rows = per_image(new_folder / "per_image.csv")
    keys = ("id", "caption", "target_also_in_training_split", "deep_interior_pixels")
    if len(new_rows) != 1059 or [tuple(x[k] for k in keys) for x in old_rows] != [tuple(x[k] for k in keys) for x in new_rows]:
        raise ValueError("Paired assessment inputs do not match the published 4000-step baseline.")
    if refit is not None:
        refit_rows = per_image(args.refit_scores / "per_image.csv")
        if ([tuple(x[k] for k in keys) for x in refit_rows] != [tuple(x[k] for k in keys) for x in new_rows]
            or sha(args.refit_scores / "summary.json") != REFIT_SUMMARY):
            raise ValueError("Paired assessment inputs do not match the 3500-step reference.")
        frozen_write(args.out / "baseline_3500_summary.json", refit)
    subset = [row for row in new_rows if row["target_also_in_training_split"] == "False"]
    if len(subset) != 820:
        raise ValueError("Incomplete test subset.")
    write_csv(new_folder / "per_image_820.csv", subset)
    write_csv(args.out / "comparison.csv", compare_rows)
    frozen_write(args.out / "baseline_4000_summary.json", old)
    print("MMD_JOINT_VAE_COMPLETE", read(args.out / "selected.json")["step"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "cache-fit", "train", "prepare-test",
                                          "cache-test", "render-test", "score"))
    for name in ("project", "generator", "previous", "data", "audit", "fabric", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--reuse-refit", type=Path,
                        help="Train with BF RGB locking using job 147845's existing latent cache.")
    args = parser.parse_args()
    configure(args)
    splits = audit_splits(args.audit)
    if args.stage == "prepare":
        prepare(args, splits)
        return
    args.contract = sha(args.protocol_path)
    if args.stage == "prepare-test":
        prepare_test(args)
        return
    if args.stage == "score":
        selected, _ = selected_checkpoint(args)
        training = "RGB-lock-trained VAE" if args.lock_training_rgb else "refit VAE"
        score(args, variants=(VARIANT,), receipt_checker=verify_refit,
              model_name=f"DTRS joint 100 epochs, {training} step {selected['step']}")
        compare(args)
        return
    local_device(args)
    if args.lock_training_rgb and args.stage in ("cache-fit", "cache-test"):
        raise ValueError("Job 147845 latent cache is read-only.")
    if args.stage == "cache-fit":
        capture(args, splits, ("train", "select"))
    elif args.stage == "cache-test":
        selected_checkpoint(args)
        capture(args, splits, ("heldout",))
    else:
        base_vae = vae.load_vae(args.vae_path, args.device, torch.float16)
        if args.stage == "render-test":
            render_test(args, splits["heldout"], base_vae)
        else:
            dist.init_process_group("nccl")
            try:
                assets = vae.get_score_assets(args)
                validation_standard(args, splits["select"], base_vae, assets)
                vae.train(args, splits, base_vae, assets)
            finally:
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
