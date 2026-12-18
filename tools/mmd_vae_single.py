"""Train and test the single-pass VAE refiner on the frozen MMD-DTRS run."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import os

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from models.e20_vae_refine import RefinementBlock, ResidualRefiner
from models.e20_vae_fabric import lock_rgb, safe_interior
from tools import bf_t3_frozen_core as core
from tools import mmd_dtrs_evaluate as evaluator
from tools.e20_vae_edge_data import VAE_WEIGHTS, atomic_torch, load_vae, rgb_tensor
from tools.e20_vae_edge_score import load_lpips
from tools.e20_vae_fabric_run import Example, FEATURE_SHAPES, standard_decode
from tools.e20_vae_fabric_score import load_inception, pixels
from tools.e20_vae_fabric_v21 import CHECKPOINT_EVERY, STEPS, V21Loss, WEIGHTS, batches, learning_rate
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write
from tools.e2_texture_bottleneck import image as s0_image
from tools.mmd_dtrs_data import SIZE, SPLITS, audit_splits, frozen_write


BASE_SCORES = {"select": "select567", "heldout": "test1059"}
FOCUS = {"fid": 1, "lpips": 1, "ssim": -1, "contour_f1_photo": -1}
LATENT_SHAPE = (1, 4, 64, 48)
WORLD = 2


class SinglePassRefiner(ResidualRefiner):
    def forward(self, vae, latent, gate, *, shapes=None):
        return self.candidate(vae, latent, gate, shapes=shapes)


def base_directory(args, split):
    return args.run / "dtrs/evaluation" / args.checkpoint.stem / split


def prepare(args, splits, selection):
    final = read(args.run / "dtrs/final.json")
    checkpoint_hash = sha(args.checkpoint)
    if (final["selected_epoch"] != 20 or final["checkpoint_sha256"] != checkpoint_hash
            or selection["checkpoint_sha256"] != checkpoint_hash):
        raise ValueError("The final MMD-DTRS report does not belong to the selected checkpoint.")
    references = {}
    for split, name in BASE_SCORES.items():
        directory = base_directory(args, split)
        report = directory / f"{name}.json"
        features = directory / f"{name}_inception.npz"
        if read(report)["ids"] != [row["id"] for row in splits[split]]:
            raise ValueError(f"Archived {split} IDs do not match the audited cohort.")
        render = read(directory / "render.json")
        expected = dict(checkpoint_sha256=selection["checkpoint_sha256"], seed=42,
                        width=SIZE[0], height=SIZE[1], ddim_steps=50, cfg=7.0, sketch_scale=0.6,
                        b_enabled=False, decoder="standard")
        if render != expected:
            raise ValueError(f"Unexpected archived {split} rendering protocol.")
        references[split] = dict(scores=sha(report), features=sha(features))
    if read(base_directory(args, "heldout") / "test1059.json")["summary"] != final["test"]:
        raise ValueError("Archived held-out scores do not match the final report.")
    e1 = sha(core.E1)
    if e1 != read(args.run / "dtrs/protocol.json")["e1_sha256"]:
        raise ValueError("The MMD E1 checkpoint no longer matches DTRS training.")
    vae_weights = args.project / "models/stable-diffusion-v1-5/vae/diffusion_pytorch_model.safetensors"
    if sha(vae_weights) != VAE_WEIGHTS:
        raise ValueError("The standard VAE checkpoint differs from the verified weight.")
    configuration = dict(generator_sha256=checkpoint_hash, generator_epoch=20,
                         e1_sha256=e1, vae_sha256=VAE_WEIGHTS, seed=42,
                         ddim_steps=50, cfg=7.0, sketch_scale=0.6, decoder="single_raw",
                         training_steps=STEPS, validation_interval=CHECKPOINT_EVERY,
                         devices=WORLD, effective_batch=4, source_ratio="2 real, 2 generated",
                         losses={key: value for key, value in WEIGHTS.items() if key != "color"},
                         manifests={split: sha(args.audit / spec[0]) for split, spec in SPLITS.items()},
                         baseline=references, trainer_sha256=sha(Path(__file__)))
    frozen_write(args.out / "protocol.json", configuration)
    print("MMD_VAE_PROTOCOL_READY", len(splits["train"]), len(splits["select"]), len(splits["heldout"]),
          flush=True)


def cache_path(args, split, key):
    root = getattr(args, "cache_root", args.out / "cache")
    return root / split / f"{key}.pt"


def get_cached(args, split, row):
    key = row["id"]
    record = torch.load(cache_path(args, split, key), map_location="cpu", weights_only=True)
    if (record["id"], record["protocol"], record["split"], record["seed"]) != (
        key, getattr(args, "cache_contract", args.contract), split, evaluator.sample_seed(key)
    ) or record["gen"].shape != LATENT_SHAPE or record["gen"].dtype != torch.float16:
        raise ValueError(f"Invalid {split} latent cache for {key}.")
    return record


def archived_receipt(args, split, key, seed):
    directory = base_directory(args, split)
    receipt = read(directory / "receipts" / f"{key}.json")
    if receipt["seed"] != seed or receipt["image_sha256"] != sha(evaluator.output_image(directory, key)):
        raise ValueError(f"Archived standard VAE image or seed differs for {split}/{key}.")
    return receipt


@torch.inference_mode()
def cache_rows(args, split, rows, pipe, network, *, check_archived=True):
    for index, row in enumerate(rows, 1):
        key = row["id"]
        path = cache_path(args, split, key)
        seed = evaluator.sample_seed(key)
        baseline = archived_receipt(args, split, key, seed) if check_archived and split in BASE_SCORES else None
        if path.is_file():
            record = get_cached(args, split, row)
        else:
            sketch = evaluator.verify_file(args, row, "sketch")
            texture = evaluator.verify_file(args, row, "texture")
            evaluator.verify_file(args, row, "text")
            features = (core.tensor(sketch).to(args.device).half(),
                        core.tensor(texture).to(args.device).half())
            network.adapter.condition(*features)
            pair = dict(case_id=key, sketch=row["paths"]["sketch"], caption=row["caption"], seed=seed)
            latent, noise = s0_image(args, core, pipe, network, pair, network.adapter.features,
                                     output_type="native_vae_latent")
            latent = latent[None]
            if (latent.shape != LATENT_SHAPE or latent.dtype != torch.float16
                    or not torch.isfinite(latent).all() or len(pipe.scheduler.timesteps) != 50):
                raise ValueError(f"Unexpected S0 final latent for {split}/{key}.")
            record = dict(id=key, split=split, protocol=args.contract, seed=seed,
                          noise_sha256=noise, gen=latent.cpu())
            if baseline is not None and baseline["noise_sha256"] != noise:
                raise ValueError(f"Initial noise differs for {split}/{key}.")
            if split == "train":
                truth = evaluator.open_rgb(evaluator.verify_file(args, row, "cloth"))
                target = rgb_tensor(truth)[None].to(args.device)
                real = pipe.vae.encode((target * 2 - 1).half()).latent_dist.mean
                if real.shape != LATENT_SHAPE or not torch.isfinite(real).all():
                    raise ValueError(f"Unexpected real-image VAE latent for {key}.")
                record.update(real=real.cpu(), target=torch.from_numpy(np.asarray(truth).copy()),
                              real_std=standard_decode(pipe.vae, real).half().cpu(),
                              gen_std=standard_decode(pipe.vae, latent).half().cpu())
            atomic_torch(path, record)
        if baseline is not None and baseline["noise_sha256"] != record["noise_sha256"]:
            raise ValueError(f"Cached initial noise differs for {split}/{key}.")
        if index % 100 == 0 or index == len(rows):
            print("MMD_VAE_CACHE", split, args.local_rank, index, len(rows), flush=True)


def gate(args, split, key):
    folder = args.run / "data/masks" / split
    with Image.open(folder / f"{key}.png") as mask:
        safe = safe_interior(np.asarray(mask.convert("L")) > 0)
    return torch.from_numpy(safe)[None, None].to(args.device)


@torch.inference_mode()
def qualify_capture(args, rows, vae):
    model = SinglePassRefiner().to(args.device).eval()
    for row in rows:
        key = row["id"]
        payload = get_cached(args, "select", row)
        path = evaluator.output_image(base_directory(args, "select"), key)
        expected = np.asarray(evaluator.open_rgb(path))
        raw = pixels(model(vae, payload["gen"].to(args.device), gate(args, "select", key)))
        if not np.array_equal(raw, expected):
            max_error = int(np.abs(raw.astype(np.int16) - expected).max())
            raise ValueError(f"Zero refinement does not replay archived RGB for {key}: {max_error}.")
    print("MMD_VAE_CAPTURE_QUALIFIED", args.local_rank, len(rows), flush=True)


def capture(args, splits, stage):
    pipe, network = evaluator.load_evaluation_network(args, args.checkpoint)
    if stage == "fit":
        probes = splits["select"][args.local_rank:8:WORLD]
        cache_rows(args, "select", probes, pipe, network)
        qualify_capture(args, probes, pipe.vae)
        for split in ("train", "select"):
            cache_rows(args, split, splits[split][args.local_rank::WORLD], pipe, network)
    else:
        cache_rows(args, "heldout", splits["heldout"][args.local_rank::WORLD], pipe, network)
    network.adapter.unbind()


def training_example(args, row, source):
    archived = getattr(args, "real_cache", None)
    original = get_cached(archived or args, "train", row)
    record = get_cached(args, "train", row) if archived and source == "gen" else original
    target = original["target"].permute(2, 0, 1)[None].to(args.device).float() / 255
    return Example(record[source].to(args.device), record[f"{source}_std"].to(args.device).float(),
                   None, gate(args, "train", row["id"]), target)


def objective(criterion, raw, example, source, lock_training_rgb=False):
    result = lock_rgb(raw, example.standard, example.safe) if lock_training_rgb else raw
    loss, _ = criterion(result, raw, example, example.target, example.swatch, source == "gen", "blind")
    return loss


def qualify_training(args, vae, model, criterion, rows, lock_training_rgb):
    row = next(row for row in rows[args.local_rank::WORLD] if gate(args, "train", row["id"]).any().item())
    gradients = {}
    for source in ("real", "gen"):
        ex = training_example(args, row, source)
        shapes = []
        raw = model(vae, ex.latent, ex.safe, shapes=shapes)
        if shapes != FEATURE_SHAPES or not torch.equal(raw, ex.standard):
            raise ValueError(f"Initial refiner output differs from cached standard decode: {source}.")
        loss = objective(criterion, raw, ex, source, lock_training_rgb)
        grads = torch.autograd.grad(loss * 256, tuple(block.output.weight for block in model.blocks.values()))
        gradients[source] = [float(gradient.float().norm() / 256) for gradient in grads]
        if not all(np.isfinite(value) and value > 0 for value in gradients[source]):
            raise ValueError(f"Refiner gradient qualification failed: {gradients}")
    write(args.out / f"qualification.rank{args.local_rank}.json", dict(id=row["id"], gradients=gradients))
    print("MMD_VAE_TRAIN_QUALIFIED", args.local_rank, gradients, flush=True)


def get_score_assets(args):
    folder = Path.home() / ".cache/torch/hub/checkpoints"
    return (load_lpips(folder / "alexnet-owt-4df8aa71.pth", args.device),
            load_inception(folder / "pt_inception-2015-12-05-6726825d.pth", args.device))


@torch.inference_mode()
def render_refiner(args, split, rows, vae, model, directory, step):
    for index, row in enumerate(rows, 1):
        key = row["id"]
        path = evaluator.output_image(directory, key)
        receipt = directory / "receipts" / f"{key}.json"
        if path.is_file() and receipt.is_file():
            observed = read(receipt)
            if observed != dict(step=step, hash=sha(path), protocol=args.contract):
                raise ValueError(f"Existing refined image does not match the run: {path}.")
        else:
            payload = get_cached(args, split, row)
            if split == "select":
                safe = gate(args, split, key)
            else:
                sketch_path = evaluator.verify_file(args, row, "sketch")
                with Image.open(sketch_path) as sketch:
                    mask = evaluator.sketch_to_garment_mask(sketch.convert("RGB"), SIZE)
                if mask is None:
                    mask = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
                safe = torch.from_numpy(safe_interior(mask))[None, None].to(args.device)
            values = model(vae, payload["gen"].to(args.device), safe)
            temporary = path.with_suffix(".tmp")
            Image.fromarray(pixels(values)).save(temporary, format="PNG")
            temporary.replace(path)
            write(receipt, dict(step=step, hash=sha(path), protocol=args.contract))
        if index % 100 == 0 or index == len(rows):
            print("MMD_VAE_RENDER", split, step, args.local_rank, index, len(rows), flush=True)


def score_checkpoint(args, split, rows, vae, model, step, assets):
    name = BASE_SCORES[split]
    standard_root = getattr(args, "standard_root", None)
    if standard_root is None:
        baseline_dir = base_directory(args, split)
        report, archived_features = baseline_dir / f"{name}.json", baseline_dir / f"{name}_inception.npz"
    else:
        baseline_dir = standard_root / split / "standard"
        report, archived_features = baseline_dir / "scores.json", baseline_dir / "inception.npz"
    directory = args.out / "evaluation" / f"step{step:04d}" / split
    directory.joinpath("images").mkdir(parents=True, exist_ok=True)
    directory.joinpath("receipts").mkdir(exist_ok=True)
    baseline = read(report)
    expected = [row["id"] for row in rows]
    if baseline["ids"] != expected:
        raise ValueError(f"Baseline IDs do not align for {split}.")
    part = rows[args.local_rank::WORLD]
    render_refiner(args, split, part, vae, model.eval(), directory, step)
    with np.load(archived_features, allow_pickle=False) as baseline_features:
        truth = baseline_features["truth"][args.local_rank::WORLD]
    measured = evaluator.measure_shard(args, part, directory, truth_features=truth,
                                      lpips=assets[0], inception=assets[1])
    pieces = [None] * WORLD if args.local_rank == 0 else None
    dist.gather_object(measured, pieces, dst=0)
    if args.local_rank == 0:
        paired, features = evaluator.join_measurements(pieces, expected)
        fid = _fids(features["truth"], {"refiner": features["prediction"]})["refiner"]["fid"]
        summary = dict(n=len(paired), fid=fid, metric_counts={})
        for key in evaluator.FIELDS:
            valid = [row[key] for row in paired if row[key] is not None]
            summary[key] = float(np.mean(valid)) if valid else None
            summary["metric_counts"][key] = len(valid)
        baseline_summary = baseline["summary"]
        delta = {key: summary[key] - baseline_summary[key] for key in (*FOCUS, *evaluator.FIELDS)
                 if summary[key] is not None and baseline_summary[key] is not None}
        result = dict(step=step, ids=expected, standard=baseline_summary, refiner=summary,
                      delta=delta, per_pair=paired, protocol=args.contract)
        np.savez_compressed(directory / "inception.npz", **features)
        write(directory / "scores.json", result)
        print("MMD_VAE_SCORED", split, step, summary, delta, flush=True)
    dist.barrier()
    return read(directory / "scores.json") if args.local_rank == 0 else None


def select_checkpoint(history):
    totals = {row["step"]: 0 for row in history}
    for key, direction in FOCUS.items():
        order = sorted(history, key=lambda row: (direction * row["refiner"][key], row["step"]))
        for position, row in enumerate(order):
            totals[row["step"]] += position
    return min(history, key=lambda row: (totals[row["step"]], row["refiner"]["fid"], row["step"]))


def train(args, splits, vae, assets):
    folder = args.out / "training"
    resume = folder / "resume.pt"
    lock_training_rgb = getattr(args, "lock_training_rgb", False)
    model = SinglePassRefiner().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, growth_interval=100000)
    criterion = V21Loss(assets[0]).to(args.device).eval()
    start, history = 0, []
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["protocol"] != args.contract:
            raise ValueError("Refiner resume file belongs to a different experiment.")
        model.load_state_dict(state["weights"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, history = state["step"], state["history"]
    elif not (args.out / "selected.json").is_file():
        qualify_training(args, vae, model, criterion, splits["train"], lock_training_rgb)

    distributed = DistributedDataParallel(model, device_ids=[args.local_rank])
    for step, order in enumerate(batches(len(splits["train"]))[start:], start + 1):
        distributed.train()
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = learning_rate(step)
        local_loss = 0.0
        for offset, source in ((0, "real"), (2, "gen")):
            example = training_example(args, splits["train"][order[offset + args.local_rank]], source)
            with distributed.no_sync() if source == "real" else nullcontext():
                raw = distributed(vae, example.latent, example.safe)
                loss = objective(criterion, raw, example, source, lock_training_rgb)
                scaler.scale(loss * 0.5).backward()
            local_loss += float(loss.detach()) * 0.5
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            raise RuntimeError(f"Nonfinite refiner gradient at step {step}.")
        if args.local_rank == 0 and (step == 1 or step % 100 == 0):
            print("MMD_VAE_TRAIN", step, "rank_zero_loss", local_loss, flush=True)
        if step % CHECKPOINT_EVERY == 0:
            scored = score_checkpoint(args, "select", splits["select"], vae, model, step, assets)
            if args.local_rank == 0:
                history.append(dict(step=step, refiner=scored["refiner"], delta=scored["delta"]))
                weights = dict(step=step, protocol=args.contract, weights=model.state_dict())
                atomic_torch(folder / f"step{step:04d}.pt", weights)
                atomic_torch(resume, dict(weights, history=history, optimizer=optimizer.state_dict(),
                                         scaler=scaler.state_dict()))
                write(folder / "validation.json", history)
            dist.barrier()

    if any(parameter.grad is not None for parameter in vae.parameters()):
        raise RuntimeError("A frozen VAE parameter received a training gradient.")
    if args.local_rank == 0:
        best = select_checkpoint(history)
        checkpoint = folder / f"step{best['step']:04d}.pt"
        frozen_write(args.out / "selected.json",
                     dict(step=best["step"], checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                          protocol=args.contract, validation=history, rule="rank sum of FID, LPIPS, SSIM, photo F1"))
        print("MMD_VAE_SELECTED", best["step"], flush=True)


def test(args, splits, vae, assets):
    selected = read(args.out / "selected.json")
    checkpoint = Path(selected["checkpoint"])
    if selected["protocol"] != args.contract or sha(checkpoint) != selected["checkpoint_sha256"]:
        raise ValueError("Selected refiner checkpoint differs from its receipt.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = SinglePassRefiner().to(args.device).eval().requires_grad_(False)
    model.load_state_dict(state["weights"], strict=True)
    result = score_checkpoint(args, "heldout", splits["heldout"], vae, model, selected["step"], assets)
    if args.local_rank == 0:
        write(args.out / "comparison.json", {key: result[key] for key in ("step", "standard", "refiner", "delta", "protocol")})
        print("MMD_VAE_COMPLETE", selected["step"], result["delta"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "cache-fit", "train", "cache-test", "test"))
    for key in ("project", "run", "data", "audit", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    splits = audit_splits(args.audit)
    selection = read(args.run / "dtrs/selected.json")
    args.checkpoint = Path(selection["checkpoint"])
    if selection["epoch"] != 20 or args.checkpoint.stem != "step12760":
        raise ValueError("This run requires the selected MMD DTRS epoch-20 model.")
    core.PROJECT = args.project
    core.E1 = args.run / "e1/checkpoint-final/joint_model.pt"
    if args.stage == "prepare":
        prepare(args, splits, selection)
        return
    if int(os.environ.get("WORLD_SIZE", "0")) != WORLD:
        raise ValueError("Use torchrun on two GPUs in a single job.")
    args.contract = sha(args.out / "protocol.json")
    args.local_rank = int(os.environ["LOCAL_RANK"])
    args.device = f"cuda:{args.local_rank}"
    torch.cuda.set_device(args.local_rank)
    RefinementBlock.forward = torch.backends.cudnn.flags(enabled=False)(RefinementBlock.forward)
    if args.stage in ("cache-fit", "cache-test"):
        if args.stage == "cache-test" and not (args.out / "selected.json").is_file():
            raise ValueError("A refiner must be selected before touching the independent test split.")
        capture(args, splits, "fit" if args.stage == "cache-fit" else "test")
        return
    dist.init_process_group("nccl")
    try:
        vae = load_vae(args.project / "models/stable-diffusion-v1-5/vae", args.device, torch.float16)
        assets = get_score_assets(args)
        if args.stage == "train":
            train(args, splits, vae, assets)
        else:
            test(args, splits, vae, assets)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
