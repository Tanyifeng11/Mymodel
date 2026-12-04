"""Train epoch-20 regional-loss controls from the archived E2 initialization."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from tools import e1_bfm_continue20 as epoch20
from tools import e1_bfm_joint as joint
from tools.e1_bfm_continue import trim_log


PROJECT = joint.PROJECT
ROOT = PROJECT / "output_eval/e1_bfm_loss20_20261201"
REFERENCE = epoch20.ROOT
TRAIN_SHA = "bbbdc97a52b6dd2e4b793cd720e5db0c9641efef2a2633b0d527b54c586b7d12"
SEED = 42
WORLD = 2
BATCH_SIZE = 8
EPOCH_STEPS = 5673
TOTAL_STEPS = 20 * EPOCH_STEPS
ARMS = {"base": (0.0, 0.0), "outside": (0.0, 0.03816244801608925), "inside": (0.10, 0.0)}
PAPER_ARMS = {"doubled_foreground": dict(foreground=0.20, body=0.0, rest=0.0),
              "replacement": dict(foreground=0.0, body=0.10, rest=0.03816244801608925)}
PHASES = (
    (5 * EPOCH_STEPS, (1e-5, 5e-5), 500),
    (10 * EPOCH_STEPS, (2e-6, 1e-5), 0),
    (TOTAL_STEPS, (1e-6, 5e-6), 0),
)
read, write, sha = joint.read, joint.write, joint.sha


def revision():
    return subprocess.check_output(["git", "-C", str(joint.SOURCE), "rev-parse", "HEAD"], text=True).strip()


def prepare(root, paper_extra=False):
    reference = read(REFERENCE / "protocol.json")
    manifest = REFERENCE / "training_manifest.json"
    if (reference["total_updates"] != TOTAL_STEPS or reference["world"] != WORLD or
            reference["source_hashes"] != epoch20.source_hashes() or
            sha(manifest) != TRAIN_SHA or len(read(manifest)) != 45384):
        raise ValueError("The archived E2 source or Train-Gen manifest differs")
    facts = dict(
        revision=revision(), archived_protocol_sha256=sha(REFERENCE / "protocol.json"),
        source_sha256=sha(__file__), training_manifest=str(manifest), training_manifest_sha256=TRAIN_SHA,
        initialization_audit=read(joint.ROOT / "audit/initialization_preflight.json"),
        e1_sha256=reference["e1_sha256"], fusion_sha256=reference["fusion_sha256"],
        arms=PAPER_ARMS if paper_extra else {name: dict(body=body, rest=rest) for name, (body, rest) in ARMS.items()},
        trainable=reference["trainable"], frozen=reference["frozen"],
        optimizer=reference["optimizer"], precision=reference["precision"], dropout=reference["dropout"],
        seed=SEED, world=WORLD, effective_batch=BATCH_SIZE,
        epochs=20, updates=TOTAL_STEPS,
        phase_schedule=[dict(end_step=end, initial_lrs=list(lrs), warmup=warmup,
                             floor=0.1 if end == TOTAL_STEPS else 0.0) for end, lrs, warmup in PHASES],
    )
    path = root / "protocol.json"
    if path.exists():
        if read(path) != facts:
            raise ValueError("Existing training protocol differs")
    else:
        write(path, facts)
    print(f"REGISTERED {len(ARMS)} controls, 45384 records, {TOTAL_STEPS} updates", flush=True)


def start_schedule(optimizer, phase, restored):
    from diffusers.optimization import get_scheduler
    from torch.optim.lr_scheduler import LambdaLR

    end, lrs, warmup = PHASES[phase]
    start = PHASES[phase - 1][0] if phase else 0
    # Stage boundaries restart the learning rates while retaining optimizer moments.
    for group, lr in zip(optimizer.param_groups, lrs):
        group["lr"] = group["initial_lr"] = lr
    if phase == 2:
        scheduler = LambdaLR(optimizer, lr_lambda=epoch20.lr_factor)
    else:
        scheduler = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=warmup,
                                  num_training_steps=end - start)
    if restored is not None:
        scheduler.load_state_dict(restored)
        for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr()):
            group["lr"] = lr
    return scheduler


def train(root, arm, smoke_steps):
    import bitsandbytes as bnb
    import torch
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    from torch.utils.data import DataLoader, DistributedSampler
    from train_GAM_texture_joint import JointTextureDataset, VGGGramStyleLoss

    protocol = root / "protocol.json"
    config = read(protocol)
    protocol_sha = sha(protocol)
    if (config["revision"] != revision() or config["source_sha256"] != sha(__file__) or
            sha(config["training_manifest"]) != TRAIN_SHA):
        raise ValueError("The training checkout or Train-Gen manifest differs from the registration")
    world = 1 if smoke_steps else WORLD
    accumulation = BATCH_SIZE // world
    assert int(os.environ["WORLD_SIZE"]) == world
    assert int(os.environ["LOCAL_WORLD_SIZE"]) == world and torch.cuda.device_count() == world
    folder = root / ("smoke" if smoke_steps else "training") / arm
    folder.mkdir(parents=True, exist_ok=True)
    limit = smoke_steps or TOTAL_STEPS
    latest, final = folder / "latest.pt", folder / "final.pt"
    receipt = folder / "complete.json"
    if receipt.exists() and not smoke_steps:
        result = read(receipt)
        assert result["updates"] == limit and result["arm"] == arm and result["protocol_sha256"] == protocol_sha
        assert sha(final) == result["checkpoint_sha256"]
        return
    acc = Accelerator(mixed_precision="bf16", gradient_accumulation_steps=accumulation,
                      kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    torch.cuda.set_device(acc.local_process_index)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe, network = joint.load_network(acc.device, training=True)
    assert pipe.initialization_audit == config["initialization_audit"]
    backbone, condition = [], []
    for name, parameter in network.named_parameters():
        if parameter.requires_grad:
            target = condition if name.startswith("adapter.") or ".processor." in name else backbone
            target.append(parameter)
    ordered = [parameter for parameter in network.parameters() if parameter.requires_grad]
    assert (sum(p.numel() for p in backbone), sum(p.numel() for p in condition)) == (859520964, 101752192)
    assert bnb.__version__ == "0.45.5"
    optimizer = bnb.optim.AdamW8bit([dict(params=backbone), dict(params=condition)],
                                   betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    rng = torch.Generator(device=acc.device).manual_seed(42000 + acc.process_index)
    step, stream, saved_schedule, saved_phase, streams = 0, "0" * 64, None, None, None
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["arm"] == arm and state["protocol_sha256"] == protocol_sha and state["world"] == world
        network.load_state_dict(state["network"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        assert optimizer.state
        rng.set_state(state["rngs"][acc.process_index])
        streams, step = state["streams"], state["step"]
        stream = streams[acc.process_index]
        saved_phase, saved_schedule = state["phase"], state["scheduler"]
        del state
    assert 0 <= step <= limit
    if acc.is_main_process:
        trim_log(folder / "training_log.csv", step)
        write(folder / f"start-{os.environ.get('SLURM_JOB_ID', 'manual')}-{step}.json",
              dict(arm=arm, step=step, world=world, optimizer_entries=len(optimizer.state),
                   initialization=pipe.initialization_audit, gpu=torch.cuda.get_device_name()))
    dataset = JointTextureDataset(
        config["training_manifest"], pipe.tokenizer, str(PROJECT.parent / "datasets/BF/training"),
        width=384, height=512, texture_preprocess_mode="plain_resize", mask_cache=str(joint.core.MASKS))
    sampler = DistributedSampler(dataset, num_replicas=world, rank=acc.process_index, seed=SEED, drop_last=False)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=2, pin_memory=True)
    assert len(loader) == accumulation * EPOCH_STEPS
    style = VGGGramStyleLoss().to(acc.device).eval().requires_grad_(False)
    weights = config["arms"][arm]
    # Accelerate wraps the optimizer, but each historical schedule is applied once per global update.
    unwrapped_optimizer = optimizer
    network, optimizer = acc.prepare(network, optimizer)
    network.train()
    start_time = time.monotonic()

    def save(phase, scheduler):
        rngs, streams = [rng.get_state().cpu()], [stream]
        if world > 1:
            rngs, streams = [None] * world, [None] * world
            torch.distributed.all_gather_object(rngs, rng.get_state().cpu())
            torch.distributed.all_gather_object(streams, stream)
        if acc.is_main_process:
            weights = {name: tensor.detach().cpu() for name, tensor in acc.unwrap_model(network).state_dict().items()}
            temporary = folder / "latest.tmp"
            torch.save(dict(network=weights, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                            rngs=rngs, streams=streams, arm=arm, protocol_sha256=protocol_sha,
                            step=step, phase=phase, world=world), temporary)
            if not smoke_steps and step == PHASES[0][0]:
                archived = read(joint.ROOT / "audit/data_streams.json")
                assert archived["step"] == step and streams == archived["streams"]
            temporary.replace(latest)
        acc.wait_for_everyone()
        return streams

    for phase, (end, _, _) in enumerate(PHASES):
        if step >= end or step >= limit:
            continue
        origin = PHASES[phase - 1][0] if phase else 0
        restored = saved_schedule if saved_phase == phase else None
        scheduler = start_schedule(unwrapped_optimizer, phase, restored)
        assert scheduler.last_epoch == step - origin
        parameters = ordered if phase == 0 else backbone + condition
        while step < min(end, limit):
            epoch, offset = divmod(step, EPOCH_STEPS)
            sampler.set_epoch(epoch)
            for micro, batch in enumerate(loader):
                if micro < offset * accumulation:
                    continue
                batch = {key: value.to(acc.device) for key, value in batch.items()}
                with acc.accumulate(network):
                    with acc.autocast():
                        raw, token = joint.core.losses(pipe, network, batch, rng, style)
                        objective = raw["base"]
                        if "foreground" in weights:
                            objective = raw["mse"] + raw["gram"] + .05 * raw["edge"] + weights["foreground"] * raw["color"]
                        loss = objective + weights["body"] * raw["body"] + weights["rest"] * raw["rest"]
                    assert torch.isfinite(loss).item(), token
                    acc.backward(loss)
                    if acc.sync_gradients:
                        if step == 2:
                            assert acc.unwrap_model(network).adapter.injection_counts == [3, 2, 2, 3]
                        gradient = acc.clip_grad_norm_(parameters, 1.0)
                        assert torch.isfinite(gradient).item()
                    optimizer.step()
                    if acc.sync_gradients:
                        assert not acc.optimizer_step_was_skipped
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                stream = hashlib.sha256(stream.encode() + json.dumps(token, sort_keys=True).encode()).hexdigest()
                acc.unwrap_model(network).adapter.clear()
                if not acc.sync_gradients:
                    continue
                step += 1
                if acc.is_main_process:
                    record = dict(step=step, epoch=epoch + 1, phase=phase + 1, total=float(loss.detach()),
                                  grad=float(gradient), unet_lr=scheduler.get_last_lr()[0],
                                  condition_lr=scheduler.get_last_lr()[1], seconds=time.monotonic() - start_time,
                                  peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                                  **{name: float(value.detach()) for name, value in raw.items()})
                    if step <= 3 or step % 25 == 0 or step % EPOCH_STEPS == 0 or step == limit:
                        write(folder / "progress.json", record)
                        print("TRAIN", json.dumps(record), flush=True)
                    path = folder / "training_log.csv"
                    first = not path.exists()
                    with path.open("a", encoding="utf-8", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=list(record))
                        if first:
                            writer.writeheader()
                        writer.writerow(record)
                if step == 3 or step % 1000 == 0 or step % EPOCH_STEPS == 0 or step == limit:
                    streams = save(phase, scheduler)
                if step == min(end, limit):
                    break
    assert step == limit
    if acc.is_main_process:
        if not final.exists():
            os.link(latest, final)
        elif not os.path.samefile(latest, final):
            # Only the new smoke checkpoint advances from its first limit to its second limit.
            assert smoke_steps
            staged = folder / "final.pending"
            if staged.exists():
                staged.unlink()
            os.link(latest, staged)
            staged.replace(final)
        assert streams is not None
        write(receipt, dict(arm=arm, updates=limit, epochs=20 if not smoke_steps else None,
                            streams=streams, effective_batch=BATCH_SIZE, seed=SEED, world=world,
                            protocol_sha256=protocol_sha, checkpoint_sha256=sha(final),
                            revision=revision(), job_id=os.environ.get("SLURM_JOB_ID"), smoke=bool(smoke_steps)))
        print("TRAIN COMPLETE", arm, limit, flush=True)
    acc.wait_for_everyone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arm", choices=(*ARMS, *PAPER_ARMS))
    parser.add_argument("--paper-extra", action="store_true")
    parser.add_argument("--smoke-steps", type=int, choices=(1, 3))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.paper_extra)
    elif args.arm:
        train(args.root, args.arm, args.smoke_steps)
    else:
        parser.error("--arm is required for training")


if __name__ == "__main__":
    main()
