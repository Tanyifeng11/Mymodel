"""Standalone SD1.5 lineart ControlNet for the BF-Fashion sketch condition."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from contextlib import nullcontext
from pathlib import Path


TRAIN_SIZE = 45_384
TRAIN_SIGNATURE = "71db11d545148ee4fb77137a5dd06acfb46263f123775a1cbb37066eaee0afcf"
LINEART_WEIGHTS = "d9d6d0e5526dd21dfc503f9e42a93ff1f977aa52df3c14e8ac11085b518cb114"
LINEART_CONFIG = "7b3ffef6d26ad273aad2fe8cddb9d225f4d5bc8962dcc9c9987925c46a1b2adc"
TEST_COUNTS = {"top": 5307, "outwear": 2832, "pants": 2531, "dress": 2531}
TEST_IDS = "aef964c447574f7bb3cc040933f78a824a3c71d8d979ebc49b82a55cd4c5fd0f"
SIZE = (384, 512)  # PIL uses width, height.
SKETCH_INPUT = {"source_polarity": "dark_lines_on_light_background",
                "adapter_polarity": "light_lines_on_dark_background",
                "transform": "RGB bilinear resize, then 255 - pixel in each channel"}
TOTAL_UPDATES = 28_365
NEGATIVE = " worst quality, low quality"
DEFAULT_CONTROL = Path.home() / "cn_ipa_repro_20261022/pretrained/controlnet"
DEFAULT_BASE = Path.home() / "Mymodel/models/stable-diffusion-v1-5"
WEIGHT_NAME = "diffusion_pytorch_model.safetensors"


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode()


def pin(path, value):
    """Publish once and compare on restart or simultaneous shard startup."""
    data = encoded(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    try:
        try:
            os.link(stream.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Run configuration changed: {path}")
    finally:
        os.unlink(stream.name)


def load_rows(path, training, smoke):
    with path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError("Empty manifest")
    if any(not isinstance(row["text"], str) for row in rows):
        raise ValueError("Every record needs its registered text")
    if training:
        if not smoke:
            # Absolute locations can change between hosts. Hash the original ordered
            # relative fields and captions, including swatch names solely for audit.
            keys = (("cloth", "target"), ("sketch", "sketch"), ("texture", "swatch"))
            records = [[*(f"{role}/{Path(row[key]).name}" for role, key in keys),
                        row["text"]] for row in rows]
            if any(str(row["id"]) != Path(row["target"]).stem for row in rows):
                raise ValueError("Training product ID differs from target filename")
            digest = hashlib.sha256(json.dumps(records, ensure_ascii=False,
                    separators=(",", ":")).encode()).hexdigest()
            if len(rows) != TRAIN_SIZE or digest != TRAIN_SIGNATURE:
                raise ValueError("Expected the frozen 45,384-record ordered Train-Gen manifest")
    else:
        ids = [str(row["id"]) for row in rows]
        if len(set(ids)) != len(ids) or any(not uid or uid in (".", "..") or
                "/" in uid or "\\" in uid for uid in ids):
            raise ValueError("Invalid or repeated inference ID")
        counts = Counter(row["category"] for row in rows)
        if set(counts) - TEST_COUNTS.keys() or (not smoke and counts != TEST_COUNTS):
            raise ValueError(f"Unexpected four-category test composition: {counts}")
        keys = sorted(row["category"] + "/" + str(row["id"]) for row in rows)
        population = hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest()
        if not smoke and population != TEST_IDS:
            raise ValueError("Formal inference requires the registered 13,201 four-category test IDs")
        registration = json.loads((path.parent / "registration_four.json").read_text(encoding="utf-8"))
        key = "smoke_test_four" if smoke else "test_four"
        if registration["population_sha256"] != TEST_IDS or registration["sha256"][key] != file_hash(path):
            raise ValueError("Test inputs, prompts or seeds differ from the frozen registration")
    return rows


def reference_rgb(path):
    from PIL import Image
    with Image.open(path) as source:
        return source.convert("RGB").resize(SIZE, Image.Resampling.BILINEAR)


def control_sketch(path):
    """Convert the supplied BF sketch into the official SD1.5 lineart control image."""
    from PIL import ImageOps
    return ImageOps.invert(reference_rgb(path))


def image_tensor(path, *, as_control=False):
    import numpy as np
    import torch
    image = control_sketch(path) if as_control else reference_rgb(path)
    pixels = np.asarray(image, dtype=np.uint8).copy()
    return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)


def setup_torch():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("This model run needs CUDA")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def build_pipe(base, control_dir, device, train):
    import torch
    from diffusers import (ControlNetModel, DDIMScheduler, DDPMScheduler,
                           StableDiffusionControlNetPipeline, UNet2DConditionModel)
    dtype = torch.bfloat16 if train else torch.float16
    if train and not torch.cuda.is_bf16_supported():
        raise RuntimeError("The frozen training protocol requires BF16-capable CUDA")
    kwargs = dict(local_files_only=True)
    if str(control_dir) == "from-unet":
        unet = UNet2DConditionModel.from_pretrained(str(base), subfolder="unet", **kwargs)
        control = ControlNetModel.from_unet(unet)
        kwargs["unet"] = unet.to(dtype)
    else:
        control = ControlNetModel.from_pretrained(str(control_dir),
                         torch_dtype=torch.float32 if train else dtype, **kwargs)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        str(base), controlnet=control, safety_checker=None, feature_extractor=None,
        requires_safety_checker=False, torch_dtype=dtype, **kwargs)
    for frozen in (pipe.vae, pipe.text_encoder, pipe.unet):
        frozen.eval().requires_grad_(False).to(device=device, dtype=dtype)
    pipe.controlnet.to(device=device, dtype=torch.float32 if train else dtype)
    pipe.controlnet.requires_grad_(train).train(train)
    if train:
        pipe.controlnet.enable_gradient_checkpointing()
        schedule = DDPMScheduler.from_pretrained(str(base), subfolder="scheduler", local_files_only=True)
        if schedule.config.prediction_type != "epsilon":
            raise ValueError("Expected epsilon-prediction SD1.5")
        return pipe, schedule
    pipe.scheduler = DDIMScheduler(num_train_timesteps=1000, beta_start=.00085, beta_end=.012,
        beta_schedule="scaled_linear", clip_sample=False, set_alpha_to_one=False,
        steps_offset=1, prediction_type="epsilon", timestep_spacing="leading")
    pipe.set_progress_bar_config(disable=True)
    return pipe


def loss_for(pipe, branch, schedule, batch, generator, device):
    import torch
    captions = [row["text"] for row in batch]
    drop = torch.rand(len(batch), generator=generator, device=device) < .1
    captions = ["" if empty else text for text, empty in zip(captions, drop.tolist())]
    ids = pipe.tokenizer(captions, max_length=pipe.tokenizer.model_max_length,
                         padding="max_length", truncation=True, return_tensors="pt").input_ids
    photo = torch.stack([image_tensor(row["target"]) for row in batch]).mul_(2).sub_(1)
    sketch = torch.stack([image_tensor(row["sketch"], as_control=True) for row in batch]).to(device, torch.bfloat16)
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        text = pipe.text_encoder(ids.to(device))[0]
        posterior = pipe.vae.encode(photo.to(device, torch.bfloat16)).latent_dist
        latent = posterior.mean.float() + posterior.std.float() * torch.randn(
            posterior.mean.shape, generator=generator, device=device)
        latent = latent * pipe.vae.config.scaling_factor
        noise = torch.randn(latent.shape, device=device, generator=generator)
        t = torch.randint(schedule.config.num_train_timesteps, (len(batch),),
                          device=device, generator=generator)
        noisy = schedule.add_noise(latent, noise, t).to(torch.bfloat16)
    with torch.autocast("cuda", torch.bfloat16):
        down, mid = branch(noisy, t, encoder_hidden_states=text, controlnet_cond=sketch,
                           conditioning_scale=1., return_dict=False)
        # Gradients traverse the frozen U-Net into the independent sketch branch.
        pred = pipe.unet(noisy, t, encoder_hidden_states=text,
                         down_block_additional_residuals=down, mid_block_additional_residual=mid).sample
    return torch.nn.functional.mse_loss(pred.float(), noise)


def save_checkpoint(root, control, optimizer, step, protocol_id, final):
    import torch
    name = f"checkpoint-{step:08d}"
    destination = root / name
    if not destination.exists():
        staging = Path(tempfile.mkdtemp(dir=root, prefix=".saving-"))
        try:
            control.save_pretrained(staging, safe_serialization=True)
            torch.save(optimizer.state_dict(), staging / "optimizer.pt")
            (staging / "state.json").write_bytes(encoded({"step": step, "protocol": protocol_id,
                                                         "sketch_condition": SKETCH_INPUT}))
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    if final and not (root / "final").exists():
        export = Path(tempfile.mkdtemp(dir=root, prefix=".export-"))
        try:
            for filename in ("config.json", WEIGHT_NAME, "state.json"):
                os.link(destination / filename, export / filename)
            export.rename(root / "final")
        finally:
            if export.exists():
                shutil.rmtree(export)
    # Keep only our transactional checkpoints from this particular run.
    checkpoints = sorted(root.glob("checkpoint-[0-9]" + "[0-9]" * 7))
    for old in checkpoints[:-2]:
        state = old / "state.json"
        if state.is_file() and json.loads(state.read_text())["protocol"] == protocol_id:
            shutil.rmtree(old)


def base_identity(base):
    unet = json.loads((base / "unet/config.json").read_text())
    if unet.get("in_channels") != 4 or unet.get("cross_attention_dim") != 768:
        raise ValueError("Expected a four-channel SD1.5 U-Net with 768-dimensional text")
    # Hash active model files, not unused fp16/non-EMA/checkpoint copies at the root.
    files = []
    for folder, stem in (("unet", "diffusion_pytorch_model"), ("vae", "diffusion_pytorch_model"),
                         ("text_encoder", "model")):
        directory = base / folder
        candidates = [directory / (stem + ".safetensors"),
                      directory / ("pytorch_model.bin" if folder == "text_encoder" else stem + ".bin")]
        active = next((p for p in candidates if p.is_file()), None)
        if active is None:
            raise FileNotFoundError(f"Missing model files in {directory}")
        files.extend((directory / "config.json", active))
    files.extend([base / "scheduler/scheduler_config.json", base / "model_index.json"])
    files.extend(p for p in sorted((base / "tokenizer").iterdir()) if p.is_file())
    return {path.relative_to(base).as_posix(): file_hash(path) for path in files}


def fixed_init(path):
    if str(path) == "from-unet":
        return "SD1.5 U-Net initialization"
    if file_hash(path / "config.json") != LINEART_CONFIG or file_hash(path / WEIGHT_NAME) != LINEART_WEIGHTS:
        raise ValueError("Expected the original lllyasviel/control_v11p_sd15_lineart weights")
    return {"repo": "lllyasviel/control_v11p_sd15_lineart", "revision": "8a158f547e031c5b8fbca19ead09a74767ff4db0",
            "weights_sha256": LINEART_WEIGHTS}


def train(args):
    import torch
    from torch import distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from importlib.metadata import version
    device = setup_torch()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if world > 1 else 0
    if args.batch_size * args.grad_accum * world != 8:
        raise ValueError("Effective batch must be eight across gradient accumulation and all ranks")
    budget = args.updates
    if not 0 < budget <= TOTAL_UPDATES or (not args.smoke and budget != TOTAL_UPDATES):
        raise ValueError("Formal runs require exactly 28,365 updates")
    limit = args.until if args.until is not None else budget
    if not 0 < limit <= budget or args.seed != 42:
        raise ValueError("Expected seed 42 and a valid stopping update")
    rows = load_rows(args.manifest, True, args.smoke)
    if len(rows) < 8 and not args.smoke:
        raise ValueError("Incomplete training manifest")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    lock = None
    if rank == 0 and os.name == "posix":
        import fcntl
        lock = (root / ".train.lock").open("a+")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        if rank == 0:
            spec = {"model": "ControlNet (Sketch)", "smoke": args.smoke, "updates": budget,
                    "manifest_sha256": file_hash(args.manifest), "script_sha256": file_hash(__file__),
                    "initialization": fixed_init(args.control_init), "base": base_identity(args.base),
                    "base_path": str(args.base.resolve()), "size_wh": SIZE, "seed": args.seed,
                    "sketch_condition": SKETCH_INPUT,
                    "world": world, "microbatch": args.batch_size, "accumulation": args.grad_accum,
                    "lr": args.lr, "optimizer": "AdamW", "weight_decay": .01, "clip": 1.,
                    "precision": "BF16 autocast / FP32 control master", "text_dropout": .1,
                    "order": "CPU randperm with seed 42+epoch; rank-strided global batch of 8",
                    "noise_rng": "per-update and rank; reset generator to seed+step*world+rank",
                    "versions": {key: version(key) for key in ("torch", "diffusers", "transformers", "Pillow")}}
            pin(root / "protocol.json", spec)
        if world > 1:
            dist.barrier()
        protocol_id = file_hash(root / "protocol.json")
        checkpoints = sorted(p for p in root.glob("checkpoint-[0-9]" + "[0-9]" * 7)
                             if (p / "state.json").is_file())
        checkpoint = checkpoints[-1] if checkpoints else None
        step = 0
        if checkpoint:
            state = json.loads((checkpoint / "state.json").read_text())
            if state["protocol"] != protocol_id or state.get("sketch_condition") != SKETCH_INPUT:
                raise ValueError("Checkpoint and training protocol differ")
            step = state["step"]
        if step >= limit:
            if step == budget and rank == 0 and not (root / "final").exists():
                save_checkpoint(root, None, None, step, protocol_id, True)
            return
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        pipe, schedule = build_pipe(args.base, checkpoint or args.control_init, device, True)
        control = pipe.controlnet
        branch = DistributedDataParallel(control, device_ids=[device.index]) if world > 1 else control
        optimizer = torch.optim.AdamW(control.parameters(), lr=args.lr, betas=(.9, .999),
                                      eps=1e-8, weight_decay=.01, fused=True)
        if rank == 0:
            count = sum(p.numel() for group in optimizer.param_groups for p in group["params"] if p.requires_grad)
            print(json.dumps(dict(branch="single", trainable_parameters=count)), flush=True)
        if checkpoint:
            optimizer.load_state_dict(torch.load(checkpoint / "optimizer.pt", map_location="cpu",
                                                 weights_only=True))
        active_epoch, order = -1, None
        while step < limit:
            generator = torch.Generator(device=device).manual_seed(args.seed + step * world + rank)
            optimizer.zero_grad(set_to_none=True)
            mean_loss = torch.zeros((), device=device)
            for micro in range(args.grad_accum):
                global_offset = step * 8 + (micro * world + rank) * args.batch_size
                indices = []
                for offset in range(global_offset, global_offset + args.batch_size):
                    epoch, position = divmod(offset, len(rows))
                    if epoch != active_epoch:
                        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
                        active_epoch = epoch
                    indices.append(order[position])
                context = branch.no_sync() if world > 1 and micro + 1 < args.grad_accum else nullcontext()
                with context:
                    loss = loss_for(pipe, branch, schedule, [rows[i] for i in indices], generator, device)
                    (loss / args.grad_accum).backward()
                mean_loss += loss.detach() / args.grad_accum
            norm = torch.nn.utils.clip_grad_norm_(control.parameters(), 1., error_if_nonfinite=True)
            if not torch.isfinite(mean_loss):
                raise FloatingPointError("Nonfinite training loss")
            optimizer.step()
            step += 1
            if step == 1 or step % 25 == 0 or step == limit:
                if world > 1:
                    dist.all_reduce(mean_loss)
                if rank == 0:
                    print(json.dumps({"update": step, "samples_seen": step * 8, "loss": mean_loss.item() / world,
                                      "gradient_norm": norm.item()}), flush=True)
            if step % args.save_every == 0 or step == limit:
                if rank == 0:
                    save_checkpoint(root, control, optimizer, step, protocol_id, step == budget)
                if world > 1:
                    dist.barrier()
    finally:
        if lock:
            lock.close()
        if world > 1:
            dist.destroy_process_group()


def infer(args):
    import torch
    device = setup_torch()
    rows = load_rows(args.manifest, False, args.smoke)
    state = json.loads((args.checkpoint / "state.json").read_text(encoding="utf-8"))
    if state.get("sketch_condition") != SKETCH_INPUT:
        raise ValueError("Checkpoint uses a different or undocumented lineart input polarity")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard index")
    if (args.steps != 50 or args.cfg != 7) and not args.smoke:
        raise ValueError("Formal inference requires 50 DDIM steps and CFG 7")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    spec = {"model": "ControlNet (Sketch)", "manifest_sha256": file_hash(args.manifest),
            "base": base_identity(args.base), "control_sha256": file_hash(args.checkpoint / WEIGHT_NAME),
            "control_config_sha256": file_hash(args.checkpoint / "config.json"),
            "script_sha256": file_hash(__file__), "smoke": args.smoke,
            "size_wh": SIZE, "ddim_steps": args.steps, "cfg": args.cfg, "control_scale": 1.,
            "sketch_condition": SKETCH_INPUT, "training_protocol_sha256": state["protocol"],
            "negative_prompt": NEGATIVE, "swatch_condition": False, "eta": 0}
    pin(root / "inference_protocol.json", spec)
    registration = file_hash(root / "inference_protocol.json")
    pipe = None
    for row in rows[args.shard_index::args.num_shards]:
        directory = root / row["category"]
        directory.mkdir(exist_ok=True)
        output = directory / f"{row['id']}.png"
        receipt = output.with_suffix(".json")
        seed = int(row["seed"])
        if output.exists() and receipt.exists():
            previous = json.loads(receipt.read_text())
            if (previous["protocol"] != registration or previous["seed"] != seed or
                    previous["image_sha256"] != file_hash(output)):
                raise ValueError(f"Existing output differs from its receipt: {output}")
            continue
        if pipe is None:
            pipe = build_pipe(args.base, args.checkpoint, device, False)
        sketch = control_sketch(row["sketch"])
        with torch.inference_mode():
            result = pipe(prompt=row["text"], negative_prompt=NEGATIVE, image=sketch,
                          width=SIZE[0], height=SIZE[1], num_inference_steps=args.steps,
                          guidance_scale=args.cfg, controlnet_conditioning_scale=1., eta=0.,
                          generator=torch.Generator(device=device).manual_seed(seed)).images[0]
        if result.mode != "RGB" or result.size != SIZE:
            raise ValueError("Unexpected decoded image shape")
        with tempfile.NamedTemporaryFile(dir=directory, delete=False, suffix=".png") as stream:
            tmp = Path(stream.name)
        try:
            result.save(tmp)
            metadata = {"protocol": registration, "id": row["id"], "category": row["category"],
                        "seed": seed, "text": row["text"], "sketch_sha256": file_hash(row["sketch"]),
                        "adapter_sketch_rgb_sha256": hashlib.sha256(sketch.tobytes()).hexdigest(),
                        "image_sha256": file_hash(tmp)}
            # An interruption before the receipt is harmless: the next call regenerates that ID.
            os.replace(tmp, output)
            pin(receipt, metadata)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    tr = commands.add_parser("train")
    ev = commands.add_parser("infer")
    for command in (tr, ev):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--base", type=Path, default=DEFAULT_BASE)
        command.add_argument("--smoke", action="store_true", help="Use a separate short test protocol")
    tr.add_argument("--control-init", type=Path, default=DEFAULT_CONTROL,
                    help="Official lineart directory, or explicitly 'from-unet'")
    tr.add_argument("--updates", type=int, default=TOTAL_UPDATES)
    tr.add_argument("--until", type=int, help="Stop after this committed update without changing the budget")
    tr.add_argument("--batch-size", type=int, default=1)
    tr.add_argument("--grad-accum", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-5)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--save-every", type=int, default=500)
    tr.add_argument("--resume", action="store_true", help="Resume the latest complete checkpoint (automatic)")
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument("--steps", type=int, default=50)
    ev.add_argument("--cfg", type=float, default=7.)
    ev.add_argument("--shard-index", type=int, default=0)
    ev.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "train":
        if args.save_every <= 0 or args.lr <= 0:
            parser.error("Save interval and learning rate must be positive")
        train(args)
    else:
        infer(args)


if __name__ == "__main__":
    main()

