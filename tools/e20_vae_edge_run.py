"""Run Stage 1 of the single-pass E20 VAE edge residual experiment."""

import argparse
import math
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch

from models.e20_vae_edge import (EdgeResidual, decode_with_edge, edge_geometry, edge_losses,
                                 frozen_decode_features, masked_mean, project_residual, to_rgb)
from tools import e20_vae_edge_data as data
from tools.e2_fft_experiment import read, sha, write


ARMS = ("data", "guided", "naive")
TRAINABLE = 27040


def batch_item(args, pair, device):
    conditions = {key: value.to(device) for key, value in data.case_inputs(args.run, args.data, pair).items()}
    target = data.rgb_tensor(data.rgb(args.data / pair["gt"]))[None].to(device)
    return conditions, target


def predict(vae, branch, latent, conditions, guided):
    anchor = vae.decoder.conv_out.weight
    standard, features = frozen_decode_features(vae, latent.to(anchor))
    raw = project_residual(vae.decoder.conv_out, standard, features, branch, conditions["sketch"],
                           conditions["signed_distance"], conditions["gate"], guided)
    return to_rgb(raw), to_rgb(standard)


def qualify(args, vae, pair=None, manifest_hash=None, latent_source="real"):
    # An artificial colour offset must be removed from the supervision target
    # on the generated inside band, including the thin-mask fallback.
    g = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    m = torch.ones_like(g, dtype=torch.float32)
    photo, standard = torch.full((1, 3, 8, 8), 0.45), torch.full((1, 3, 8, 8), 0.60)
    color_loss, _ = edge_losses(standard, standard, photo, g, m, generated=True)
    real_loss, _ = edge_losses(standard, standard, photo, g, m, generated=False)
    if color_loss.item() > 1e-7 or real_loss.item() < 0.14:
        raise RuntimeError("The generated inside target did not follow the E20 colour anchor.")

    anchor = vae.decoder.conv_out.weight
    rng = torch.Generator().manual_seed(42)
    tiny_latent = torch.randn((1, 4, 8, 8), generator=rng).to(anchor)
    tiny_mask = np.indices((64, 64)).sum(axis=0) < 65
    d, gate, _ = edge_geometry(tiny_mask)
    tiny_sketch = torch.tensor(tiny_mask, dtype=torch.float32, device=anchor.device)[None, None]
    tiny_distance = torch.tensor(np.clip(d / 8, -1, 1), device=anchor.device)[None, None]
    tiny_gate = torch.tensor(gate, device=anchor.device)[None, None]
    branch = EdgeResidual().to(anchor.device)
    if sum(p.numel() for p in branch.parameters()) != TRAINABLE:
        raise RuntimeError("The edge branch parameter count changed.")
    with torch.no_grad():
        plain_replay = vae.decode(tiny_latent, return_dict=False)[0]
        original = []

        def observe_standard(_layer, _inputs, rgb):
            original.append(rgb)

        # The standard decoder itself can vary across CPU forwards. Observe the
        # original RGB before the branch's hook in the very same decode call.
        handle = vae.decoder.conv_out.register_forward_hook(observe_standard)
        try:
            hooked = decode_with_edge(vae, tiny_latent, branch, tiny_sketch, tiny_distance, tiny_gate)
        finally:
            handle.remove()
        if len(original) != 1 or not torch.equal(original[0], hooked):
            raise RuntimeError("Zero initialization changed the original RGB in the same VAE decode.")
        baseline = original[0]
        inference_peak = float((baseline - hooked).abs().max())
        plain_peak = float((baseline - plain_replay).abs().max())
        replay_rgb8 = (to_rgb(baseline) * 255).round() != (to_rgb(plain_replay) * 255).round()
        plain_changed = int(replay_rgb8.any(dim=1).sum())

    if pair is None:
        latent = tiny_latent
        conditions = dict(sketch=tiny_sketch, signed_distance=tiny_distance, gate=tiny_gate,
                          garment=tiny_sketch.bool(),
                          support=torch.tensor(np.abs(d) <= 6, device=anchor.device)[None, None])
        target = (to_rgb(baseline) - 0.12 * tiny_gate).clamp(0, 1)
    else:
        latent = data.cached_latent(args.run, pair, latent_source, manifest_hash).to(anchor)
        conditions, target = batch_item(args, pair, anchor.device)

    raw, frozen = frozen_decode_features(vae, latent)
    std = to_rgb(raw)
    norms = {}
    for name, guided in (("data", False), ("guided", True)):
        pred = project_residual(vae.decoder.conv_out, raw, frozen, branch, conditions["sketch"],
                                conditions["signed_distance"], conditions["gate"], guided)
        if not torch.equal(raw, pred):
            raise RuntimeError(f"Zero-init output differs for {name}.")
        for generated in (False, True):
            loss, _ = edge_losses(to_rgb(pred), std, target, conditions["garment"], conditions["gate"],
                                  generated=generated)
            probe, = torch.autograd.grad(loss.mean(), branch.output.weight, retain_graph=not generated)
            norm = float(probe.norm())
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError(f"Output projection has no valid gradient for {name}, generated={generated}.")
            norms[f"{name}_{'generated_math' if generated else 'real'}"] = norm

    with torch.no_grad():
        branch.output.bias.fill_(0.10)
        corrected = project_residual(vae.decoder.conv_out, raw, frozen, branch, conditions["sketch"],
                                     conditions["signed_distance"], conditions["gate"])
        changed = (raw != corrected).any(dim=1, keepdim=True)
        if not changed.any() or (changed & ~conditions["support"]).any():
            raise RuntimeError("The nonzero probe did not obey the RGB change support.")
    result = dict(passed=True, parameter_count=TRAINABLE, device=str(anchor.device),
                  case=pair["case_id"] if pair else "synthetic", shape=list(raw.shape),
                  optimizer_updates=0, unet_forwards=0, zero_init_rgb_exact=True,
                  outside_support_exact=True, convolutional_rf=[7, 9],
                  inference_raw_max_delta=inference_peak, plain_replay_raw_max_delta=plain_peak,
                  plain_replay_rgb8_changed_pixels=plain_changed, zero_reference="same decode convolution",
                  latent_source=latent_source if pair else "synthetic", manifest_sha256=manifest_hash,
                  nonzero_changed_pixels=int(changed.sum()), gradient_norms=norms)
    name = "qualification_gpu.json" if anchor.device.type == "cuda" else "qualification.json"
    write(args.run / name, result)
    print("VAE_EDGE_QUALIFIED", result, flush=True)


def train_loss(vae, branch, latent, conditions, target, arm, source):
    pred, standard = predict(vae, branch, latent, conditions, guided=arm != "data")
    if arm == "naive" and source == "gen":
        return masked_mean((pred - target).abs(), conditions["gate"]).mean()
    loss, _ = edge_losses(pred, standard, target, conditions["garment"], conditions["gate"],
                          generated=source == "gen")
    return loss.mean()


def learning_rate(step, steps):
    warm = min(50, steps - 1)
    if step <= warm:
        return 1e-4 * step / warm
    angle = math.pi * (step - warm) / (steps - warm)
    return 1e-5 + 0.5 * (1e-4 - 1e-5) * (1 + math.cos(angle))


@torch.inference_mode()
def validate(args, vae, branch, pairs, manifest_hash):
    """Rank checkpoints on the common generated-latent validation objective."""
    samples = []
    for pair in pairs:
        z = data.cached_latent(args.run, pair, "gen", manifest_hash)
        conditions, target = batch_item(args, pair, args.device)
        pred, standard = predict(vae, branch, z, conditions, guided=args.arm != "data")
        loss, terms = edge_losses(pred, standard, target, conditions["garment"], conditions["gate"],
                                  generated=True)
        samples.append(dict(loss=float(loss), **{name: float(value) for name, value in terms.items()}))
    return {k: float(np.mean([s[k] for s in samples])) for k in samples[0]}


def train(args, vae, manifest, manifest_hash):
    train_pairs = [p for p in manifest["pairs"] if p["split"] == "train"]
    select = [p for p in manifest["pairs"] if p["split"] == "select"]
    if (len(train_pairs), len(select)) != (128, 32):
        raise ValueError("Expected the fixed 128/32 Stage 1 split.")
    for split, source in ((train_pairs, "real"), (train_pairs + select, "gen")):
        for pair in split:
            data.cached_latent(args.run, pair, source, manifest_hash)
    folder = args.run / "training" / args.arm
    contract = dict(manifest_sha256=manifest_hash, arm=args.arm, steps=args.steps, eval_every=args.eval_every,
                    effective_batch=4, real_per_step=2, gen_per_step=2, seed=42,
                    vae_weights_sha256=data.VAE_WEIGHTS, lr_schedule="warmup50_cosine_1e-4_1e-5",
                    code_sha256=sha(Path(__file__)), branch_code_sha256=sha(
                        Path(__file__).resolve().parents[1] / "models/e20_vae_edge.py"))
    torch.manual_seed(42)
    branch = EdgeResidual().to(args.device)
    optimizer = torch.optim.AdamW(branch.parameters(), lr=1e-4, weight_decay=1e-4)
    state = folder / "resume.pt"
    start, history = 0, []
    if state.is_file():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        if saved["contract"] != contract:
            raise ValueError("This arm's checkpoint has a different training contract.")
        branch.load_state_dict(saved["branch"])
        optimizer.load_state_dict(saved["optimizer"])
        start, history = saved["step"], saved["history"]
    else:
        history.append(dict(step=0, metrics=validate(args, vae, branch, select, manifest_hash)))
        data.atomic_torch(folder / "step0000.pt", dict(contract=contract, step=0, branch=branch.state_dict()))

    started = time.perf_counter()
    for step in range(start + 1, args.steps + 1):
        branch.train()
        optimizer.zero_grad(set_to_none=True)
        choice = random.Random(420000 + step).sample(train_pairs, 4)
        losses = []
        optimizer.param_groups[0]["lr"] = learning_rate(step, args.steps)
        # Four items, accumulated sequentially. GroupNorm has no batch statistics.
        for pair, source in zip(choice, ("real", "real", "gen", "gen")):
            z = data.cached_latent(args.run, pair, source, manifest_hash)
            conditions, target = batch_item(args, pair, args.device)
            loss = train_loss(vae, branch, z, conditions, target, args.arm, source)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at {args.arm} step {step}.")
            (loss / 4).backward()
            losses.append(float(loss.detach()))
        optimizer.step()
        if step % 50 == 0:
            print("VAE_EDGE_TRAIN", args.arm, step, float(np.mean(losses)), time.perf_counter() - started, flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            branch.eval()
            history.append(dict(step=step, metrics=validate(args, vae, branch, select, manifest_hash)))
            payload = dict(contract=contract, step=step, branch=branch.state_dict())
            data.atomic_torch(folder / f"step{step:04d}.pt", payload)
            data.atomic_torch(state, dict(payload, optimizer=optimizer.state_dict(), history=history))
            write(folder / "validation.json", history)

    selected = min(history, key=lambda row: (row["metrics"]["loss"], row["step"]))
    write(folder / "selection.json", dict(contract=contract, selected=selected, history=history,
                                          criterion="fixed generated validation objective; step zero eligible"))
    print("VAE_EDGE_SELECTED", args.arm, selected, flush=True)


def read_manifest(run):
    path = run / "manifest.json"
    return read(path), sha(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("cpu", "qualify", "train", "score"))
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--data", type=Path)
    cli.add_argument("--vae", type=Path)
    cli.add_argument("--cohort", type=Path)
    cli.add_argument("--step0", type=Path)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--threads", default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)), type=int)
    cli.add_argument("--arm", choices=ARMS, default="guided")
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--eval-every", type=int, default=200)
    cli.add_argument("--alexnet", type=Path)
    cli.add_argument("--include-naive", action="store_true")
    cli.add_argument("--phase", choices=("select", "dev"), default="dev")
    args = cli.parse_args()
    if args.action == "cpu" and args.device != "cpu":
        cli.error("CPU preparation must use --device cpu.")
    required = {"cpu": ("data", "vae", "cohort", "step0"), "qualify": ("vae",),
                "train": ("data", "vae"), "score": ("data", "vae", "alexnet")}[args.action]
    if any(getattr(args, key) is None for key in required):
        cli.error(f"{args.action} requires " + " ".join("--" + key for key in required))
    if args.steps < 1 or args.eval_every < 1 or args.threads < 1:
        cli.error("Steps, evaluation interval and thread count must be positive.")
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    args.run.mkdir(parents=True, exist_ok=True)
    if args.action == "cpu":
        data.prepare(args.run, args.data, args.cohort, args.step0)
    vae = data.load_vae(args.vae, args.device, torch.float32 if args.device == "cpu" else torch.float16)
    if args.device == "cpu":
        vae.to(memory_format=torch.channels_last)
    if args.action == "qualify":
        if args.device.startswith("cuda") and args.data:
            manifest, manifest_hash = read_manifest(args.run)
            pair = next(p for p in manifest["pairs"] if p["split"] == "select")
            qualify(args, vae, pair, manifest_hash, latent_source="gen")
        else:
            qualify(args, vae)
        return
    manifest, manifest_hash = read_manifest(args.run)
    if args.action == "cpu":
        qualification = args.run / "qualification.json"
        if not qualification.is_file():
            qualify(args, vae)
        data.cache_real(args.run, args.data, vae, manifest, manifest_hash)
        pair = next(p for p in manifest["pairs"] if p["split"] == "train")
        if read(qualification)["manifest_sha256"] != manifest_hash:
            qualify(args, vae, pair, manifest_hash)
        from tools.e20_vae_edge_score import profile_archived

        profile = args.run / "archived_edge_scores.json"
        if not profile.is_file() or read(profile)["manifest_sha256"] != manifest_hash:
            profile_archived(args, manifest, manifest_hash)
        return
    if args.action == "train":
        train(args, vae, manifest, manifest_hash)
        return
    from tools.e20_vae_edge_score import evaluate

    evaluate(args, vae, manifest, manifest_hash)


if __name__ == "__main__":
    main()
