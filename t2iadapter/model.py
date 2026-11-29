"""Train the separate official SD T2I adapters and compose them for garment synthesis."""
import argparse
import hashlib
import json
import math
import os
import signal
import tempfile
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel

from official_adapter import Adapter, StyleAdapter


SIZE = (384, 512)  # Pillow and canvas width, height.
WEIGHTS = {
    "sketch": ("t2iadapter_sketch_sd14v1.pth", "e006de134c9db86d1d44e6f13783e0846a78879afa3bd6f73feb3d7f6a5715b1"),
    "style": ("t2iadapter_style_sd14v1.pth", "b41febaddb32c4338272b9ad78b7d2b2584749ca5750d6b1d972766eb2fb731b"),
}
UPSTREAM = "16bba674b472121d5a86e3ed6b935f91d516bc74"
CLIP_VISION_FP16_SHA = "a6e8ef2b951b17987895f3043b8227087bc351add6efa6ee9df70777951d61fb"
STOP = False


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + "-", delete=False) as f:
        temporary = Path(f.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, value):
    atomic(path, lambda p: p.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8"))


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("Empty product manifest")
    return rows


def image_at(path, mode, size=None):
    with Image.open(path) as im:
        im = im.convert(mode)
        return im.resize(size, Image.Resampling.BILINEAR) if size else im


def sketch_batch(rows, device):
    # BF outlines are dark on light paper. The official adapter expects white edges on black.
    arrays = [np.asarray(image_at(row["sketch"], "L", SIZE)) < 128 for row in rows]
    return torch.from_numpy(np.stack(arrays)).unsqueeze(1).to(device, torch.float32)


def photos(rows, device):
    arrays = [np.asarray(image_at(row["target"], "RGB", SIZE)) for row in rows]
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device, torch.float32).div_(127.5).sub_(1)


def adapter_for(branch):
    if branch == "sketch":
        return Adapter(cin=64, channels=[320, 640, 1280, 1280], nums_rb=2, ksize=1, sk=True, use_conv=False)
    return StyleAdapter(width=1024, context_dim=768, num_head=8, n_layes=3, num_token=8)


def weight_file(root, branch):
    root = Path(root)
    name, expected = WEIGHTS[branch]
    candidates = [root] if root.is_file() else [root / name, root / "models" / name]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing official {branch} weights: {name} under {root}")
    if digest(path) != expected:
        raise ValueError(f"Unexpected SHA256 for {path}; expected {expected}")
    return path


def load_initial(module, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in weights:
        weights = weights["state_dict"]
    module.load_state_dict(weights, strict=True)


def verify_vision(vision):
    # Different checkpoints may contain CLIP text and projection weights too.
    # Compare only the vision tensors consumed by the published StyleAdapter.
    sha = hashlib.sha256()
    state = vision.state_dict()
    keys = sorted(k for k in state if k.startswith("vision_model.") and k != "vision_model.embeddings.position_ids")
    for key in keys:
        sha.update(key.encode() + b"\0")
        weight = state[key].to(torch.float16).contiguous().view(torch.uint8)
        sha.update(weight.numpy().data)
    if sha.hexdigest() != CLIP_VISION_FP16_SHA:
        raise ValueError(f"CLIP vision weights differ from official OpenAI ViT-L/14: {sha.hexdigest()}")


@contextmanager
def injected(unet, features):
    # The original LDM adds to input_blocks 2,5,8,11 BEFORE storing each skip.
    # At SD1.5 depths these are the final attention (or final resnet) of each down block.
    with ExitStack() as hooks:
        if features is not None:
            if len(features) != len(unet.down_blocks):
                raise ValueError("Expected four sketch features for the SD1.5 down blocks")
            for block, delta in zip(unet.down_blocks, features):
                layer = block.attentions[-1] if getattr(block, "has_cross_attention", False) else block.resnets[-1]

                def add_residual(_module, _inputs, output, feature=delta):
                    current = output[0] if isinstance(output, tuple) else output
                    if current.shape != feature.shape:
                        raise ValueError(f"Sketch feature {feature.shape} does not match UNet activation {current.shape}")
                    updated = current + feature.to(current.dtype)
                    return (updated, *output[1:]) if isinstance(output, tuple) else updated

                hooks.callback(layer.register_forward_hook(add_residual).remove)
        yield


class Backbone:
    def __init__(self, base, clip, device, need_style):
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModel

        self.device = device
        self.dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
        common = dict(local_files_only=True)
        self.unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet", torch_dtype=self.dtype, **common)
        if self.unet.config.cross_attention_dim != 768 or self.unet.config.in_channels != 4:
            raise ValueError("A local SD1.5 Diffusers-format backbone is required")
        self.vae = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=torch.float32, **common)
        self.tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer", **common)
        self.text = CLIPTextModel.from_pretrained(base, subfolder="text_encoder", torch_dtype=self.dtype, **common)
        self.scheduler = DDPMScheduler.from_pretrained(base, subfolder="scheduler", **common)
        if self.scheduler.config.prediction_type != "epsilon":
            raise ValueError("Expected the SD1.5 epsilon-prediction schedule")
        modules = [self.unet, self.vae, self.text]
        if need_style:
            if not clip:
                raise ValueError("Pass --clip pointing to openai/clip-vit-large-patch14")
            self.processor = CLIPImageProcessor.from_pretrained(clip, **common)
            self.vision = CLIPVisionModel.from_pretrained(clip, torch_dtype=torch.float32, **common)
            if (self.vision.config.hidden_size, self.vision.config.patch_size, self.vision.config.image_size) != (1024, 14, 224):
                raise ValueError("StyleAdapter expects CLIP ViT-L/14 (1024-wide hidden tokens)")
            verify_vision(self.vision)
            self.vision.to(self.dtype)
            modules.append(self.vision)
        for model in modules:
            model.requires_grad_(False).eval().to(device)

    def amp(self):
        if self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(self.device.type, dtype=self.dtype)

    @torch.no_grad()
    def prompts(self, prompts):
        ids = self.tokenizer(prompts, padding="max_length", truncation=True,
                             max_length=self.tokenizer.model_max_length, return_tensors="pt").input_ids
        return self.text(ids.to(self.device)).last_hidden_state

    @torch.no_grad()
    def swatches(self, rows):
        images = [image_at(row["swatch"], "RGB") for row in rows]
        pixels = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device, self.dtype)
        return self.vision(pixels).last_hidden_state.float()

    def predict(self, x, ts, context, spatial):
        with injected(self.unet, spatial), self.amp():
            return self.unet(x.to(self.dtype), ts, encoder_hidden_states=context.to(self.dtype)).sample


def seeded(seed, epoch, *parts):
    data = "/".join(map(str, (seed, epoch, *parts)))
    return int.from_bytes(hashlib.sha256(data.encode()).digest()[:8], "little") % (2**63 - 1)


class Order:
    def __init__(self, rows, seed):
        self.rows, self.seed = rows, seed

    @lru_cache(maxsize=2)
    def indices(self, epoch):
        g = torch.Generator().manual_seed(seeded(self.seed, epoch, "train-order"))
        return torch.randperm(len(self.rows), generator=g).tolist()

    def batch(self, offset, count):
        found = []
        for cursor in range(offset, offset + count):
            epoch, pos = divmod(cursor, len(self.rows))
            found.append(self.rows[self.indices(epoch)[pos]])
        return found


def diffusion_loss(backbone, adapter, branch, rows, generator):
    with torch.no_grad():
        posterior = backbone.vae.encode(photos(rows, backbone.device)).latent_dist
        latent = posterior.sample(generator=generator) * backbone.vae.config.scaling_factor
        noise = torch.randn(latent.shape, generator=generator, device=latent.device, dtype=latent.dtype)
        ts = torch.randint(backbone.scheduler.config.num_train_timesteps, (len(rows),),
                           generator=generator, device=latent.device)
        noisy = backbone.scheduler.add_noise(latent, noise, ts)
        prompt = backbone.prompts([r["text"] for r in rows])
    spatial = None
    with backbone.amp():
        if branch == "sketch":
            spatial = adapter(sketch_batch(rows, backbone.device))
        else:
            tokens = adapter(backbone.swatches(rows))
            prompt = torch.cat((prompt, tokens.to(prompt.dtype)), dim=1)
    return F.mse_loss(backbone.predict(noisy, ts, prompt, spatial).float(), noise.float())


def on_stop(*_args):
    global STOP
    STOP = True


def requested_stop(device, world):
    flag = torch.tensor([int(STOP)], device=device)
    if world > 1:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return bool(flag.item())


def topology(recipe):
    return {key: recipe[key] for key in ("world", "microbatch", "accumulation")}


def resume_state(path, recipe, module, optimizer):
    current = topology(recipe)
    if not path.exists():
        return 0, [dict(from_update=0, **current)], "global_micro"
    state = torch.load(path, map_location="cpu", weights_only=True)
    previous = state["recipe"]
    mutable = {"world", "accumulation"}
    if ({k: v for k, v in previous.items() if k not in mutable} !=
            {k: v for k, v in recipe.items() if k not in mutable} or
            math.prod(topology(previous).values()) != math.prod(current.values())):
        raise ValueError("Training recipe differs from latest.pt beyond worker count and accumulation")
    # Pre-migration one-worker runs drew noise with (local_micro, 0), exactly the global layout.
    layout = state.get("rng_layout", "global_micro" if previous["world"] == 1 else "legacy_rank")
    if layout == "legacy_rank" and previous["world"] != current["world"]:
        raise ValueError("Pre-migration multiworker checkpoint requires its original worker count")
    if layout not in ("legacy_rank", "global_micro"):
        raise ValueError("Unknown checkpoint RNG layout")
    module.load_state_dict(state["adapter"])
    optimizer.load_state_dict(state["optimizer"])
    history = state.get("topology_history", [dict(from_update=0, **topology(previous))])
    step = state["update"]
    if topology(previous) != current and step < recipe["updates"]:
        history = [item for item in history if item["from_update"] < step]
        history.append(dict(from_update=step, **current))
    return step, history, layout


def train(args, device, world, rank):
    if args.batch_size * args.grad_accum * world != 8:
        raise ValueError("batch size × accumulation × distributed world size must equal 8")
    rows = read_rows(args.manifest)
    order = Order(rows, args.seed)
    backbone = Backbone(args.base, args.clip, device, args.branch == "style")
    module = adapter_for(args.branch)
    initial = weight_file(args.weights, args.branch)
    load_initial(module, initial)
    module.train().to(device)
    model = DistributedDataParallel(module, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else module
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    if rank == 0:
        count = sum(p.numel() for group in optimizer.param_groups for p in group["params"] if p.requires_grad)
        print(json.dumps(dict(branch=args.branch, trainable_parameters=count)), flush=True)
    recipe = dict(branch=args.branch, source=UPSTREAM, initial_sha256=WEIGHTS[args.branch][1],
                  backbone=str(Path(args.base).resolve()), clip=str(Path(args.clip).resolve()) if args.branch == "style" else None,
                  manifest_sha256=digest(args.manifest), training_products=len(rows), width=SIZE[0], height=SIZE[1],
                  seed=args.seed, updates=args.updates, world=world, microbatch=args.batch_size,
                  accumulation=args.grad_accum, lr=args.lr, weight_decay=args.weight_decay, precision=str(backbone.dtype),
                  clip_vision_fp16_sha256=CLIP_VISION_FP16_SHA if args.branch == "style" else None)
    args.output.mkdir(parents=True, exist_ok=True)
    latest = args.output / "latest.pt"
    completed, history, layout = resume_state(latest, recipe, module, optimizer)
    if completed == args.updates and (args.output / "adapter-final.pt").is_file():
        return 0
    if rank == 0:
        save_json(args.output / "training.json", dict(recipe, topology_history=history, rng_layout=layout))
    until = min(args.updates, args.stop_after if args.stop_after is not None else args.updates)
    while completed < until:
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(args.grad_accum):
            offset = completed * 8 + (micro * world + rank) * args.batch_size
            batch = order.batch(offset, args.batch_size)
            noise_micro, noise_rank = (micro * world + rank, 0) if layout == "global_micro" else (micro, rank)
            rng = torch.Generator(device=device).manual_seed(seeded(args.seed, args.branch, completed, noise_micro, noise_rank))
            sync = model.no_sync() if world > 1 and micro + 1 < args.grad_accum else nullcontext()
            with sync:
                loss = diffusion_loss(backbone, model, args.branch, batch, rng)
                (loss / args.grad_accum).backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), max_norm=1., error_if_nonfinite=True)
        optimizer.step()
        completed += 1
        stop = requested_stop(device, world)
        if completed % args.log_every == 0 or completed == 1:
            mean = torch.stack(losses).mean().float()
            if world > 1:
                dist.all_reduce(mean)
                mean /= world
            if rank == 0:
                print(json.dumps(dict(update=completed, loss=mean.item(), grad_norm=norm.item())), flush=True)
        if completed % args.save_every == 0 or completed == until or stop:
            if rank == 0:
                payload = dict(update=completed, recipe=recipe, adapter=module.state_dict(), optimizer=optimizer.state_dict(),
                               topology_history=history, rng_layout=layout)
                atomic(latest, lambda p: torch.save(payload, p))
                save_json(args.output / "progress.json", dict(branch=args.branch, update=completed, updates=args.updates))
            if world > 1:
                dist.barrier()
        if stop and completed < args.updates:
            return 75
    if rank == 0 and completed == args.updates:
        payload = dict(branch=args.branch, update=completed, recipe=recipe, adapter=module.state_dict())
        atomic(args.output / "adapter-final.pt", lambda p: torch.save(payload, p))
    return 0


def fitted(path, branch, device, base):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    recipe = payload["recipe"]
    if recipe["branch"] != branch or payload["update"] != recipe["updates"]:
        raise ValueError(f"Expected a finished {branch} checkpoint: {path}")
    if recipe["backbone"] != str(Path(base).resolve()):
        raise ValueError(f"Backbone differs from {branch} training")
    module = adapter_for(branch)
    module.load_state_dict(payload["adapter"], strict=True)
    return module.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def render(backbone, sketch, style, row, args):
    from diffusers import DDIMScheduler

    scheduler = DDIMScheduler.from_config(backbone.scheduler.config, clip_sample=False, set_alpha_to_one=False,
                                         steps_offset=1, timestep_spacing="leading")
    scheduler.set_timesteps(args.steps, device=backbone.device)
    positive, negative_text = backbone.prompts([row["text"], args.negative_prompt]).chunk(2)
    with backbone.amp():
        appearance = style(backbone.swatches([row])) * args.style_scale
        features = [x * args.sketch_scale for x in sketch(sketch_batch([row], backbone.device))]
    # Official DDIM uses the last unconditional text tokens as padding on the negative branch.
    pad = appearance.shape[1]
    context = torch.cat((torch.cat((negative_text, negative_text[:, -pad:]), dim=1),
                         torch.cat((positive, appearance.to(positive.dtype)), dim=1)))
    spatial = [torch.cat((x, x)) for x in features]
    gen = torch.Generator(device=backbone.device).manual_seed(int(row["seed"]))
    x = torch.randn((1, 4, SIZE[1] // 8, SIZE[0] // 8), device=backbone.device, dtype=torch.float32, generator=gen)
    for t in scheduler.timesteps:
        source = scheduler.scale_model_input(torch.cat((x, x)), t)
        negative, conditional = backbone.predict(source, t, context, spatial).float().chunk(2)
        x = scheduler.step(negative + args.cfg * (conditional - negative), t, x, eta=0.).prev_sample
    decoded = backbone.vae.decode(x / backbone.vae.config.scaling_factor).sample
    rgb = decoded[0].permute(1, 2, 0).add(1).mul(127.5).round().clamp_(0, 255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(rgb)


def infer(args, device):
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard selection")
    rows = read_rows(args.manifest)
    backbone = Backbone(args.base, args.clip, device, True)
    sketch = fitted(args.sketch_checkpoint, "sketch", device, args.base)
    style = fitted(args.style_checkpoint, "style", device, args.base)
    protocol = dict(manifest=digest(args.manifest), sketch_checkpoint=digest(args.sketch_checkpoint),
                    style_checkpoint=digest(args.style_checkpoint), base=str(Path(args.base).resolve()),
                    clip=str(Path(args.clip).resolve()), width=SIZE[0], height=SIZE[1], steps=args.steps,
                    cfg=args.cfg, negative_prompt=args.negative_prompt, sketch_scale=args.sketch_scale,
                    style_scale=args.style_scale, sampler="DDIM", eta=0.)
    seen = set()
    for i, row in enumerate(rows):
        category, product = str(row["category"]), str(row["id"])
        if any(v in ("", ".", "..") or "/" in v or "\\" in v for v in (category, product)):
            raise ValueError("Invalid category/product basename in manifest")
        if (category, product) in seen:
            raise ValueError(f"Duplicate output key {(category, product)}")
        seen.add((category, product))
        if i % args.num_shards != args.shard_index:
            continue
        png = args.output / category / (product + ".png")
        info = png.with_suffix(".json")
        signature = dict(**protocol, id=product, category=category, seed=int(row["seed"]), prompt=row["text"])
        if info.is_file():
            old = json.loads(info.read_text(encoding="utf8"))
            if old["inputs"] != signature:
                raise ValueError(f"Existing image settings differ at {info}")
            if png.is_file() and old["sha256"] == digest(png):
                if STOP:
                    return 75
                continue
        im = render(backbone, sketch, style, row, args)
        atomic(png, lambda p: im.save(p, format="PNG"))
        save_json(info, dict(inputs=signature, sha256=digest(png)))
        if STOP:
            return 75
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    training, inference = sub.add_parser("train"), sub.add_parser("infer")
    for cmd in (training, inference):
        cmd.add_argument("--manifest", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--base", default=os.getenv("SD15_BASE"), help="local Diffusers SD1.5 directory")
        cmd.add_argument("--clip", default=os.getenv("T2I_CLIP"), help="local openai/clip-vit-large-patch14 directory")
    training.add_argument("--weights", default=os.getenv("T2I_WEIGHTS"), help="local official adapter weights directory")
    training.add_argument("--branch", choices=tuple(WEIGHTS), required=True)
    training.add_argument("--updates", type=int, required=True)
    training.add_argument("--batch-size", type=int, default=1)
    training.add_argument("--grad-accum", type=int, default=8)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--lr", type=float, default=1e-5)
    training.add_argument("--weight-decay", type=float, default=.01)
    training.add_argument("--save-every", type=int, default=500)
    training.add_argument("--log-every", type=int, default=20)
    training.add_argument("--stop-after", type=int, help="absolute step for interruption/smoke tests")
    inference.add_argument("--sketch-checkpoint", required=True)
    inference.add_argument("--style-checkpoint", required=True)
    inference.add_argument("--steps", type=int, default=50)
    inference.add_argument("--cfg", type=float, default=7.)
    inference.add_argument("--negative-prompt", default=" worst quality, low quality")
    inference.add_argument("--sketch-scale", type=float, default=1.)
    inference.add_argument("--style-scale", type=float, default=1.)
    inference.add_argument("--shard-index", type=int, default=0)
    inference.add_argument("--num-shards", type=int, default=1)
    args = p.parse_args()
    if not args.base or (args.action == "train" and not args.weights):
        p.error("Provide --base and, for training, --weights (or their environment variables)")
    if args.action == "train" and min(args.updates, args.batch_size, args.grad_accum, args.save_every, args.log_every) < 1:
        p.error("Training counts must be positive")
    world, rank = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("RANK", "0"))
    gpu = int(os.getenv("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training and full-model inference")
    torch.cuda.set_device(gpu)
    device = torch.device("cuda", gpu)
    signal.signal(signal.SIGTERM, on_stop)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, on_stop)
    if world > 1 and args.action == "train":
        dist.init_process_group("nccl")
    try:
        return train(args, device, world, rank) if args.action == "train" else infer(args, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
