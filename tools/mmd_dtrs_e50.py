"""Continue the audited MMD DTRS run and compare both decoders at the target epoch."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist

from tools import bf_t3_frozen_core as core
from tools import mmd_dtrs_evaluate as evaluator
from tools import mmd_vae_single as refiner
from tools.e20_vae_edge_data import VAE_WEIGHTS, atomic_torch, load_vae
from tools.e20_vae_fabric_run import standard_decode
from tools.e20_vae_fabric_score import pixels
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write
from tools.e2_texture_bottleneck import image
from tools.mmd_dtrs_data import SIZE, audit_splits, frozen_write
from tools.mmd_dtrs_train import ARM


START_EPOCH, START, REFINER_STEP = 20, 12760, 4000
METRICS = tuple(refiner.FOCUS)


def base_report(args, split):
    return (args.run / "dtrs/evaluation/step12760" / split
            / f"{refiner.BASE_SCORES[split]}.json")


def refined_report(args, split):
    return args.run / "vae_single/evaluation/step4000" / split / "scores.json"


def prepare(args, splits):
    old = args.run / "dtrs"
    old_config = read(old / "protocol.json")
    original_complete = read(old / "training" / ARM / "complete.json")
    source_folder = args.resume_from.parent
    source_step = source_folder / f"step{args.start_step}.pt"
    complete = read(source_folder / "complete.json")
    source_config = read(source_folder.parent.parent / "protocol.json")
    old_qualification = read(old / "audit/preflight.json")
    saved_training = args.run / "data/train.json"
    if (old_config["updates"] != START or old_config["updates_per_epoch"] * START_EPOCH != START
            or source_config["updates"] != args.start_step or source_config["epochs"] != args.resume_epoch
            or any(source_config[key] != old_config[key] for key in
                   ("seed", "updates_per_epoch", "e1_sha256", "training_sha256", "effective_batch",
                    "interior_weight", "rest_weight"))
            or complete["updates"] != args.start_step or complete["world"] != refiner.WORLD
            or not old_qualification["passed"]
            or complete["initial_sha256"] != old_qualification["initialization_sha256"]
            or sha(core.E1) != old_config["e1_sha256"]
            or sha(saved_training) != old_config["training_sha256"]
            or complete["checkpoint_sha256"] != sha(source_step)):
        raise ValueError("Continuation artifacts do not match the original training run.")
    state = torch.load(args.resume_from, map_location="cpu", weights_only=True)
    model = torch.load(source_step, map_location="cpu", weights_only=True)
    if (state["step"] != args.start_step or state["world"] != refiner.WORLD
            or state["initial_sha256"] != complete["initial_sha256"]
            or state["stream_hashes"] != complete["stream_hashes"]
            or len(state["rngs"]) != refiner.WORLD or not state["optimizer"]["state"]
            or state["network"].keys() != model["network"].keys()
            or not all(torch.equal(state["network"][key], value)
                       for key, value in model["network"].items())):
        raise ValueError("The full checkpoint and the source epoch export differ.")
    del model, state
    if sha(args.vae_dir / "diffusion_pytorch_model.safetensors") != VAE_WEIGHTS:
        raise ValueError("The standard VAE differs from the archived VAE.")
    selection = read(args.run / "vae_single/selected.json")
    old_vae_protocol = args.run / "vae_single/protocol.json"
    if (selection["step"] != REFINER_STEP or selection["checkpoint"] != str(args.refiner_file)
            or selection["checkpoint_sha256"] != sha(args.refiner_file)
            or selection["protocol"] != sha(old_vae_protocol)):
        raise ValueError("The archived MMD VAE refiner receipt does not match.")
    old_decode = read(old_vae_protocol)
    if (old_decode["generator_sha256"] != original_complete["checkpoint_sha256"]
            or old_decode["vae_sha256"] != VAE_WEIGHTS
            or (old_decode["seed"], old_decode["ddim_steps"], old_decode["cfg"],
                old_decode["sketch_scale"], old_decode["decoder"]) != (42, 50, 7.0, 0.6, "single_raw")):
        raise ValueError("The archived sampling or decoder protocol changed.")
    references = {}
    for split in refiner.BASE_SCORES:
        standard, refined = base_report(args, split), refined_report(args, split)
        a, b = read(standard), read(refined)
        if (a["ids"] != [row["id"] for row in splits[split]] or a["ids"] != b["ids"]
                or a["summary"] != b["standard"] or b["protocol"] != selection["protocol"]):
            raise ValueError(f"Epoch 20 scores use different {split} samples or settings.")
        features = standard.with_name(standard.stem + "_inception.npz")
        if (sha(standard) != old_decode["baseline"][split]["scores"]
                or sha(features) != old_decode["baseline"][split]["features"]):
            raise ValueError(f"Epoch 20 {split} standard score or features changed.")
        references[split] = dict(standard=sha(standard), refined=sha(refined), truth=sha(features))
    schedule = dict(start_step=args.start_step, warmup=500, peak_lr=1e-5, minimum_lr=1e-6)
    if args.resume_epoch != START_EPOCH:
        schedule.update(start_lr=1e-6, peak_lr=5e-6)
    config = dict(old_config, epochs=args.epoch, updates=args.end_step, continuation=schedule,
                  resume_sha256=sha(args.resume_from),
                  e20_sha256=original_complete["checkpoint_sha256"],
                  refiner_sha256=selection["checkpoint_sha256"],
                  refiner_protocol=selection["protocol"], baseline=references)
    if args.resume_epoch != START_EPOCH:
        config["resume_epoch"] = args.resume_epoch
        config["resume_generator_sha256"] = complete["checkpoint_sha256"]
    frozen_write(core.ROOT / "training_manifest.json", read(saved_training))
    frozen_write(core.ROOT / "audit/preflight.json", old_qualification)
    frozen_write(core.ROOT / "protocol.json", config)
    print(f"MMD_DTRS{args.epoch}_READY", args.start_step, args.end_step,
          "train", len(splits["train"]), flush=True)


def setup_evaluation(args):
    config = read(core.ROOT / "protocol.json")
    complete = read(args.checkpoint.parent / "complete.json")
    if (complete["updates"] != args.end_step or complete["world"] != refiner.WORLD
            or sha(args.checkpoint) != complete["checkpoint_sha256"]
            or sha(args.refiner_file) != config["refiner_sha256"]):
        raise ValueError("The target generator or frozen refiner does not match its receipt.")
    protocol = args.out / "evaluation_protocol.json"
    frozen_write(protocol, dict(epoch=args.epoch, checkpoint_sha256=complete["checkpoint_sha256"],
                               refiner_step=REFINER_STEP, refiner_sha256=config["refiner_sha256"],
                               continuation_sha256=sha(core.ROOT / "protocol.json"),
                               seed=42, ddim_steps=50, cfg=7.0, sketch_scale=0.6, b_enabled=False))
    args.contract = sha(protocol)


def archived_cache(args):
    old = args.run / "vae_single"
    return SimpleNamespace(out=old, contract=sha(old / "protocol.json"))


@torch.inference_mode()
def capture(args, splits, names):
    pipe, network = evaluator.load_evaluation_network(args, args.checkpoint)
    archive = archived_cache(args)
    try:
        for split in names:
            rows = splits[split][args.local_rank::refiner.WORLD]
            for index, row in enumerate(rows, 1):
                key = row["id"]
                path = refiner.cache_path(args, split, key)
                seed = evaluator.sample_seed(key)
                if split == "train":
                    old = refiner.get_cached(archive, split, row)
                else:
                    old = read(base_report(args, split).parent / "receipts" / f"{key}.json")
                if old["seed"] != seed:
                    raise ValueError(f"Archived seed changed for {key}.")
                if path.is_file():
                    record = refiner.get_cached(args, split, row)
                else:
                    sketch = evaluator.verify_file(args, row, "sketch")
                    texture = evaluator.verify_file(args, row, "texture")
                    evaluator.verify_file(args, row, "text")
                    network.adapter.condition(core.tensor(sketch).to(args.device).half(),
                                              core.tensor(texture).to(args.device).half())
                    pair = dict(case_id=key, sketch=row["paths"]["sketch"],
                                caption=row["caption"], seed=seed)
                    latent, noise = image(args, core, pipe, network, pair, network.adapter.features,
                                          output_type="native_vae_latent")
                    latent = latent[None]
                    if (latent.shape != refiner.LATENT_SHAPE or latent.dtype != torch.float16
                            or not torch.isfinite(latent).all() or len(pipe.scheduler.timesteps) != 50):
                        raise ValueError(f"Invalid epoch {args.epoch} S0 output for {key}.")
                    record = dict(id=key, split=split, seed=seed, protocol=args.contract,
                                  noise_sha256=noise, gen=latent.cpu())
                    if split == "train":
                        record["gen_std"] = standard_decode(pipe.vae, latent).half().cpu()
                if record["noise_sha256"] != old["noise_sha256"]:
                    raise ValueError(f"Initial noise differs from epoch 20 for {key}.")
                if not path.is_file():
                    atomic_torch(path, record)
                if index % 50 == 0 or index == len(rows):
                    print(f"MMD_DTRS{args.epoch}_CACHE", split, args.local_rank, index, len(rows), flush=True)
    finally:
        network.adapter.unbind()


@torch.inference_mode()
def qualify_decoders(args, splits, vae, model):
    config = read(core.ROOT / "protocol.json")
    old_args = SimpleNamespace(out=args.run / "vae_single", run=args.run, device=args.device,
                               contract=config["refiner_protocol"])
    rows = splits["select"][args.local_rank:8:refiner.WORLD]
    for row in rows:
        key = row["id"]
        cached = refiner.get_cached(old_args, "select", row)
        latent = cached["gen"].to(args.device)
        safe = refiner.gate(old_args, "select", key)
        for name, directory, output in (
            ("standard", base_report(args, "select").parent, standard_decode(vae, latent)),
            ("refined", refined_report(args, "select").parent, model(vae, latent, safe)),
        ):
            expected = np.asarray(evaluator.open_rgb(evaluator.output_image(directory, key)))
            if not np.array_equal(pixels(output), expected):
                raise ValueError(f"Archived epoch 20 {name} decoder does not replay for {key}.")
    print(f"MMD_DTRS{args.epoch}_DECODE_QUALIFIED", args.local_rank, len(rows), flush=True)


@torch.inference_mode()
def render_standard(args, split, rows, vae, folder):
    for row in rows:
        key = row["id"]
        path = evaluator.output_image(folder, key)
        receipt = folder / "receipts" / f"{key}.json"
        if path.is_file() and receipt.is_file():
            if read(receipt) != dict(hash=sha(path), protocol=args.contract):
                raise ValueError(f"Cached standard image changed for {key}.")
            continue
        latent = refiner.get_cached(args, split, row)["gen"].to(args.device)
        temporary = path.with_suffix(".tmp")
        Image.fromarray(pixels(standard_decode(vae, latent))).save(temporary, format="PNG")
        temporary.replace(path)
        write(receipt, dict(hash=sha(path), protocol=args.contract))


def measure(args, rows, folder, truth, assets):
    part = rows[args.local_rank::refiner.WORLD]
    measured = evaluator.measure_shard(args, part, folder, truth_features=truth,
                                      lpips=assets[0], inception=assets[1])
    pieces = [None] * refiner.WORLD if args.local_rank == 0 else None
    dist.gather_object(measured, pieces, dst=0)
    if args.local_rank == 0:
        visits, features = evaluator.join_measurements(pieces, [row["id"] for row in rows])
        fid = _fids(features["truth"], {"prediction": features["prediction"]})["prediction"]["fid"]
        summary = dict(n=len(visits), fid=fid, metric_counts={})
        for key in evaluator.FIELDS:
            values = [row[key] for row in visits if row[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
            summary["metric_counts"][key] = len(values)
        temporary = folder / "inception.tmp.npz"
        np.savez_compressed(temporary, **features)
        temporary.replace(folder / "inception.npz")
        write(folder / "scores.json", dict(ids=[row["id"] for row in visits], summary=summary,
                                           per_pair=visits, protocol=args.contract))


def evaluate(args, splits):
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.device = f"cuda:{args.local_rank}"
    torch.cuda.set_device(args.local_rank)
    capture_splits = {"capture": tuple(refiner.BASE_SCORES), "capture-fit": ("train", "select"),
                      "capture-test": ("heldout",)}
    if args.stage in capture_splits:
        if args.stage == "capture-test":
            selected_refiner(args)
        capture(args, splits, capture_splits[args.stage])
        return
    refiner.RefinementBlock.forward = torch.backends.cudnn.flags(enabled=False)(refiner.RefinementBlock.forward)
    vae = load_vae(args.vae_dir, args.device, torch.float16)
    if args.stage in ("train-refiner", "test-refiner"):
        refine(args, splits, vae)
        return
    model = refiner.SinglePassRefiner().to(args.device).eval().requires_grad_(False)
    checkpoint = torch.load(args.refiner_file, map_location="cpu", weights_only=True)
    if checkpoint["step"] != REFINER_STEP:
        raise ValueError("Unexpected refiner checkpoint step.")
    model.load_state_dict(checkpoint["weights"], strict=True)
    if args.stage == "qualify-decode":
        qualify_decoders(args, splits, vae, model)
        return
    assets = refiner.get_score_assets(args)
    dist.init_process_group("nccl")
    comparisons = {}
    try:
        names = {"score-select": ("select",), "score-heldout": ("heldout",)}.get(
            args.stage, tuple(refiner.BASE_SCORES))
        for split in names:
            rows = splits[split]
            part = rows[args.local_rank::refiner.WORLD]
            standard_path = base_report(args, split)
            with np.load(standard_path.with_name(standard_path.stem + "_inception.npz"),
                         allow_pickle=False) as arrays:
                truth = arrays["truth"][args.local_rank::refiner.WORLD]
            scores = dict(e20_standard=read(standard_path)["summary"],
                          e20_refined=read(refined_report(args, split))["refiner"])
            for arm in ("standard", "refined"):
                folder = args.out / "evaluation" / split / arm
                folder.joinpath("images").mkdir(parents=True, exist_ok=True)
                folder.joinpath("receipts").mkdir(exist_ok=True)
                score_path = folder / "scores.json"
                if not score_path.is_file():
                    if arm == "standard":
                        render_standard(args, split, part, vae, folder)
                    else:
                        refiner.render_refiner(args, split, part, vae, model, folder, REFINER_STEP)
                    measure(args, rows, folder, truth, assets)
                dist.barrier()
                result = read(score_path)
                if (result["ids"] != [row["id"] for row in rows]
                        or result["protocol"] != args.contract):
                    raise ValueError(f"Epoch {args.epoch} {split}/{arm} does not match its protocol.")
                scores[f"e{args.epoch}_{arm}"] = result["summary"]
                if args.local_rank == 0:
                    print(f"MMD_DTRS{args.epoch}_SCORED", split, arm, len(rows),
                          {k: result["summary"][k] for k in METRICS}, flush=True)
            comparisons[split] = dict(n=len(rows), scores={
                name: {key: entry[key] for key in METRICS} for name, entry in scores.items()})
        if args.local_rank == 0 and args.stage == "score":
            write(args.out / "comparison.json", dict(epoch=args.epoch, refiner_step=REFINER_STEP,
                                                      protocol=args.contract, splits=comparisons))
            print(f"MMD_DTRS{args.epoch}_COMPLETE", flush=True)
    finally:
        dist.destroy_process_group()


def selected_refiner(args):
    folder = args.out / "vae_single"
    selected = read(folder / "selected.json")
    if (selected["protocol"] != sha(folder / "protocol.json")
            or selected["checkpoint_sha256"] != sha(selected["checkpoint"])):
        raise ValueError("New refiner checkpoint does not match its receipt.")
    return selected


def refine(args, splits, vae):
    ctx = SimpleNamespace(**vars(args))
    ctx.out = args.out / "vae_single"
    ctx.standard_root = args.out / "evaluation"
    ctx.cache_root, ctx.cache_contract = args.out / "cache", args.contract
    ctx.real_cache = archived_cache(args)
    protocol = ctx.out / "protocol.json"
    if args.stage == "train-refiner":
        select_standard = ctx.standard_root / "select" / "standard" / "scores.json"
        configuration = dict(generator=args.contract, real_cache=ctx.real_cache.contract,
                             refiner_source=sha(Path(refiner.__file__)),
                             steps=refiner.STEPS, interval=refiner.CHECKPOINT_EVERY,
                             standard_select=sha(select_standard), effective_batch=4,
                             source_ratio="2 real, 2 generated", decoder="single_raw",
                             losses={key: value for key, value in refiner.WEIGHTS.items() if key != "color"})
        if args.local_rank == 0:
            frozen_write(protocol, configuration)
    assets = refiner.get_score_assets(args)
    dist.init_process_group("nccl")
    try:
        ctx.contract = sha(protocol)
        if args.stage == "train-refiner":
            if (ctx.out / "selected.json").is_file():
                selected_refiner(args)
            else:
                refiner.train(ctx, splits, vae, assets)
        else:
            refiner.test(ctx, splits, vae, assets)
    finally:
        dist.destroy_process_group()


def summarize_refiner(args, splits):
    selected = selected_refiner(args)
    previous = read(args.resume_from.parents[3] / "comparison.json")
    if previous["epoch"] != args.resume_epoch or previous["refiner_step"] != REFINER_STEP:
        raise ValueError("The source epoch evaluation report does not match the continuation.")
    report = {}
    for split, name in refiner.BASE_SCORES.items():
        rows = splits[split]
        root = args.out / "evaluation" / split
        standard, old = (read(root / arm / "scores.json") for arm in ("standard", "refined"))
        new = read(args.out / "vae_single/evaluation" / f"step{selected['step']:04d}" /
                   split / "scores.json")
        source_scores = previous["splits"][split]["scores"]
        if (not all(score["ids"] == [row["id"] for row in rows] for score in (standard, old, new))
                or standard["protocol"] != args.contract or old["protocol"] != args.contract
                or new["protocol"] != selected["protocol"] or new["standard"] != standard["summary"]
                or previous["splits"][split]["n"] != len(rows)):
            raise ValueError(f"Evaluation record mismatch for {name}.")
        report[split] = dict(n=len(rows), scores={
            f"e{args.resume_epoch}_standard": source_scores[f"e{args.resume_epoch}_standard"],
            f"e{args.resume_epoch}_refined": source_scores[f"e{args.resume_epoch}_refined"],
            f"e{args.epoch}_standard": {key: standard["summary"][key] for key in METRICS},
            f"e{args.epoch}_old_refined": {key: old["summary"][key] for key in METRICS},
            f"e{args.epoch}_new_refined": {key: new["refiner"][key] for key in METRICS},
        })
    write(args.out / "comparison.json", dict(epoch=args.epoch, previous_epoch=args.resume_epoch,
                                             new_refiner_step=selected["step"], old_refiner_step=REFINER_STEP,
                                             protocol=args.contract, splits=report))
    print(f"MMD_DTRS{args.epoch}_COMPLETE", "new refiner", selected["step"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "qualify-decode", "train", "setup-evaluation",
                                          "capture", "score", "capture-fit", "score-select",
                                          "train-refiner", "capture-test", "score-heldout",
                                          "test-refiner", "summarize-refiner"))
    for key in ("project", "run", "data", "audit"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=50)
    parser.add_argument("--resume-epoch", type=int, default=START_EPOCH)
    args = parser.parse_args()
    if not START_EPOCH <= args.resume_epoch < args.epoch:
        parser.error("--epoch must be greater than --resume-epoch, which must be at least 20")
    args.end_step = (START // START_EPOCH) * args.epoch
    args.start_step = (START // START_EPOCH) * args.resume_epoch
    args.out = args.run / f"epoch{args.epoch}"
    source = args.run if args.resume_epoch == START_EPOCH else args.run / f"epoch{args.resume_epoch}"
    args.resume_from = source / "dtrs/training" / ARM / "latest.pt"
    args.refiner_file = args.run / "vae_single/training/step4000.pt"
    args.vae_dir = args.project / "models/stable-diffusion-v1-5/vae"
    core.ROOT, core.PROJECT = args.out / "dtrs", args.project
    core.E1 = args.run / "e1/checkpoint-final/joint_model.pt"
    args.checkpoint = core.ROOT / "training" / ARM / f"step{args.end_step}.pt"
    if args.stage == "train":
        if int(os.environ.get("WORLD_SIZE", "0")) != refiner.WORLD:
            raise ValueError("Run DTRS continuation on the original two ranks.")
        if args.checkpoint.with_name("complete.json").is_file():
            return
        core.train(ARM, mmd_data=args.data, resume_from=args.resume_from)
        return
    if args.stage == "setup-evaluation":
        setup_evaluation(args)
        return
    splits = audit_splits(args.audit)
    if args.stage == "prepare":
        prepare(args, splits)
        return
    if args.stage == "summarize-refiner":
        args.contract = sha(args.out / "evaluation_protocol.json")
        summarize_refiner(args, splits)
        return
    if int(os.environ.get("WORLD_SIZE", "0")) != refiner.WORLD:
        raise ValueError("Evaluate the target epoch on two GPUs.")
    if args.stage != "qualify-decode":
        args.contract = sha(args.out / "evaluation_protocol.json")
    evaluate(args, splits)


if __name__ == "__main__":
    main()
