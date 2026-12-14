"""沿用 BF 版训练方法独立训练 MMDGarment 的 Uni-ControlNet Local 和 Global。"""

import argparse
import hashlib
import json
import os
import random
import sys
import uuid
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image, ImageOps
from torch.nn.parallel import DistributedDataParallel

from ..imaggarment_fabric.mmd import manifest as mmd


MODEL = "Uni-ControlNet (Local + Global)"
EPOCHS_PER_BRANCH = 50
BATCH = 8
TRAINING_WORLDS = (1, 2)
BF_SOURCE_SHA256 = "22cced366e36f04b32464c91a76a8aae58799051214438e57195dfe18b009f71"
REVISION = "4da003c334786c5c4edc1e369b724e0aa84f390a"
RELEASE_SHA = "0379600297ad8840bc84d35c4d911d1e708b519e84ee6a5a0e570365ee64a5a9"
UPSTREAM_FILES = {
    "models/uni_controlnet.py": "c103d17361e75adfd3ff961d9f044fbdfc268f2fd47ad44ba4edbb7d233f0ef9",
    "models/local_adapter.py": "5a3c9fb58c8d7612a951facbfb2018de68586484244a16abfd4b9cabec7de213",
    "models/global_adapter.py": "f5b4d6b15d161764162c3a8186d9abfadc8eea580e8fd2bc5fdd79c42516639a",
    "models/ddim_hacked.py": "adfbe24626f9fe0cdc1cd543b66e7351abe8014584afcbf008cfdec9bd6a6ae7",
    "configs/local_v15.yaml": "76f7e26d428150df04dcfeb2a53df930a802e8611863055dce3d8e19483d0926",
    "configs/global_v15.yaml": "adc5558bc7e3c31d6d4650772ce5cb8d4c9189e5832d5852dd5f403a503444d2",
    "configs/uni_v15.yaml": "415ee2649325154c78ade5077d4dcd67902c8da2438cceef9fabc1ff4e88f0ff",
}
SIZE = (384, 512)  # PIL takes width, height
RESIZE = getattr(Image, "Resampling", Image).BILINEAR
STEPS = {branch: EPOCHS_PER_BRANCH * mmd.EXPECTED["train"] // BATCH for branch in ("local", "global")}
SKETCH_SLOT_POLARITY = "dark-on-light"


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def pin(directory, config):
    """An inference shard can join an existing directory only for the same protocol."""
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / "protocol.json"
    temp = directory / (".protocol." + uuid.uuid4().hex)
    temp.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    try:
        try:
            os.link(temp, dest)
        except FileExistsError:
            pass
        if json.loads(dest.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Different protocol already registered at {dest}")
    finally:
        temp.unlink()


def records(path, branch=None, data=mmd.ROOT):
    split = "train" if branch else "test"
    if file_hash(path) != mmd.REFERENCE[split]["manifest_sha256"]:
        raise ValueError("Expected the official MMDGarment " + split + " manifest")
    rows = []
    for source in json.loads(path.read_text(encoding="utf-8")):
        sid = source["id"]
        row = dict(id=sid, category="MMDGarment", text=source["caption"])
        if branch != "global":
            row["sketch"] = str(data / source["sketch"])
        if branch != "local":
            row["swatch"] = str(data / source["texture"])
        if branch:
            row["target"] = str(data / source["cloth"])
        else:
            row["seed"] = mmd.seed_for(sid)
        rows.append(row)
    return rows


def rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def sketch_tensor(path, source_polarity):
    image = rgb(path).convert("L").resize(SIZE, RESIZE)
    # The fourth detected map in the official demo is black pencil on white paper.
    if source_polarity == "light-on-dark":
        image = ImageOps.invert(image)
    elif source_polarity != SKETCH_SLOT_POLARITY:
        raise ValueError(f"Unknown input sketch polarity: {source_polarity}")
    plane = torch.from_numpy(np.array(image, dtype=np.uint8)).float().div_(255)
    # The seven official RGB slots are canny, mlsd, hed, sketch, pose, depth, seg.
    local = torch.zeros(21, SIZE[1], SIZE[0])
    local[9:12] = plane
    return local


def epoch_batches(length, batch_size, seed, start_microstep, total_microsteps):
    if length % batch_size:
        raise ValueError("Training manifest must form complete microbatches with this batch size")
    per_epoch = length // batch_size
    epoch, offset = divmod(start_microstep, per_epoch)
    remaining = total_microsteps - start_microstep
    while remaining > 0:
        order = list(range(length))
        random.Random(seed + epoch).shuffle(order)
        for j in range(offset, per_epoch):
            yield order[j * batch_size:(j + 1) * batch_size]
            remaining -= 1
            if not remaining:
                return
        epoch += 1
        offset = 0


def verify_upstream(upstream):
    for rel, expected in UPSTREAM_FILES.items():
        data = (upstream / rel).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Expected Uni-ControlNet {REVISION}: {rel}")


def upstream_config(args, mode):
    upstream = args.upstream.resolve()
    verify_upstream(upstream)
    sys.path.insert(0, str(upstream))
    import models

    # The upstream models directory is a namespace package. This checkout's
    # regular models package takes precedence over it during import.
    upstream_models = str(upstream / "models")
    if upstream_models not in models.__path__:
        models.__path__ = [upstream_models, *models.__path__]

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from omegaconf import OmegaConf
    from ldm.modules.diffusionmodules import util
    from torch.utils.checkpoint import checkpoint
    try:
        from pytorch_lightning.utilities.distributed import rank_zero_only
    except ModuleNotFoundError as exc:
        if exc.name != "pytorch_lightning.utilities.distributed":
            raise
        from pytorch_lightning.utilities import rank_zero
        sys.modules["pytorch_lightning.utilities.distributed"] = rank_zero

    # The original custom autograd function differentiates every UNet parameter
    # even when frozen. Non-reentrant rematerialization retains adapter gradients.
    def rematerialize(fn, inputs, params, flag):
        if flag and torch.is_grad_enabled():
            return checkpoint(fn, *inputs, use_reentrant=False)
        return fn(*inputs)

    util.checkpoint = rematerialize
    config = OmegaConf.load(args.upstream / "configs" / f"{mode}_v15.yaml")
    text_root = args.base if args.base is not None else args.clip
    tokenizer = text_root / "tokenizer" if args.base is not None else text_root
    text_config = text_root / "text_encoder" if args.base is not None else text_root
    config.model.params.cond_stage_config.target = "baselines.uni_controlnet.bf_text.FrozenText"
    config.model.params.cond_stage_config.params = {"tokenizer": str(tokenizer.resolve()),
                                                   "config": str(text_config.resolve())}
    return config


def load_torch(path):
    # All callers use the SHA-verified release or checkpoints from this local run.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_generator(args, mode, device="cuda"):
    config = upstream_config(args, mode)
    from ldm.util import instantiate_from_config

    model = instantiate_from_config(config.model).cpu()
    release = load_torch(args.weights)
    state = release.get("state_dict", release)
    keys = model.state_dict()
    # The published combined checkpoint supplies the *same* frozen SD1.5 for
    # both branch models. Discard only the other adapter and position indices
    # which some transformers versions register as nonpersistent buffers.
    selected = {key: value for key, value in state.items() if key in keys}
    missing = model.load_state_dict(selected, strict=False).missing_keys
    if any(not key.endswith(".position_ids") for key in missing):
        raise ValueError(f"Incomplete released weights for {mode}: {missing[:10]}")
    model.requires_grad_(False).eval()
    return model.to(device)


class SwatchEncoder:
    def __init__(self, args, device="cuda"):
        from transformers import CLIPVisionModelWithProjection
        try:
            from transformers import CLIPImageProcessor as Processor
        except ImportError:
            from transformers import CLIPFeatureExtractor as Processor
        processor_dir = args.processor or args.clip
        if args.processor is None and not (processor_dir / "preprocessor_config.json").exists() and args.base:
            processor_dir = args.base / "feature_extractor"
        self.processor = Processor.from_pretrained(str(processor_dir), local_files_only=True)
        self.model, info = CLIPVisionModelWithProjection.from_pretrained(
            str(args.clip), local_files_only=True, output_loading_info=True
        )
        missing = [key for key in info["missing_keys"] if not key.endswith("position_ids")]
        if missing or info.get("mismatched_keys"):
            raise ValueError(f"Incomplete CLIP vision/projection weights: {missing}, {info.get('mismatched_keys')}")
        self.device = device
        self.model.to(device).eval().requires_grad_(False)
        cfg = self.model.config
        if (cfg.hidden_size, cfg.num_hidden_layers, cfg.patch_size, cfg.projection_dim) != (1024, 24, 14, 768):
            raise ValueError("Expected the OpenAI CLIP ViT-L/14 visual encoder, projection 768.")

    @torch.no_grad()
    def __call__(self, files):
        images = [rgb(path) for path in files]
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        # Uni's ContentDetector uses CLIP.get_image_features (pooled projection).
        return self.model(pixel_values=pixels.to(self.device)).image_embeds.float()


def common_config(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Uni-ControlNet requires a CUDA worker.")
    if file_hash(args.weights) != RELEASE_SHA:
        raise ValueError("Unexpected released weights. Expected shihaozhao/uni-controlnet/uni.ckpt.")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Selected GPU does not support bf16; use --precision fp32.")
    return dict(model=MODEL, dataset="MMDGarment", upstream=REVISION, release_sha256=RELEASE_SHA,
                bf_source_sha256=BF_SOURCE_SHA256, model_source_sha256=file_hash(__file__),
                clip_path=str(args.clip.resolve()),
                text_base=str(args.base.resolve()) if args.base is not None else str(args.clip.resolve()),
                processor=str(args.processor.resolve()) if args.processor is not None else "clip-or-sd-feature-extractor",
                manifest_sha256=file_hash(args.manifest), size_wh=list(SIZE),
                sketch_input_polarity=args.sketch_polarity, sketch_adapter_polarity=SKETCH_SLOT_POLARITY,
                precision=args.precision)


def autocast(args):
    return torch.cuda.amp.autocast(enabled=args.precision == "bf16", dtype=torch.bfloat16)


def training_inputs(model, branch, batch, encoder, source_polarity):
    photos = np.stack([np.array(rgb(r["target"]).resize(SIZE, RESIZE)) for r in batch])
    x = torch.from_numpy(photos).float().div_(127.5).sub_(1.0)
    texts = [r["text"] if random.random() >= 0.5 else "" for r in batch]
    local, glob = [], []
    if branch == "local":
        local = torch.stack([sketch_tensor(r["sketch"], source_polarity) for r in batch])
        for i in range(len(batch)):
            if random.random() < 0.5:
                local[i].zero_()
        local = local.permute(0, 2, 3, 1)
    else:
        glob = encoder([r["swatch"] for r in batch])
        for i in range(len(batch)):
            if random.random() < 0.5:
                glob[i].zero_()
    return model.get_input(dict(jpg=x, txt=texts, local_conditions=local,
                                global_conditions=glob), "jpg")


def compatible_training(previous, current):
    # A topology change may repartition a batch, never change examples per update or the model/data recipe.
    topology_keys = {"world", "grad_accum", "topology_history", "rng_layout"}
    return (previous.get("world", 1) * previous["grad_accum"] == current["world"] * current["grad_accum"] and
            {k: v for k, v in previous.items() if k not in topology_keys} ==
            {k: v for k, v in current.items() if k not in topology_keys})


def rank_batches(length, batch_size, seed, start_step, stop_step, rank, world):
    micros = 8 // batch_size
    stream = epoch_batches(length, batch_size, seed, start_step * micros, stop_step * micros)
    return islice(stream, rank, None, world)


def seed_micro(seed, branch, step, micro):
    key = f"{seed}/{branch}/{step}/{micro}".encode()
    value = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63 - 1)
    random.seed(value)
    torch.default_generator.manual_seed(value)
    torch.cuda.manual_seed(value)


def record_completion(output, branch, weight_path, protocol_path):
    detail = dict(branch=branch, updates=STEPS[branch], epochs=EPOCHS_PER_BRANCH,
                  adapter_sha256=file_hash(weight_path), protocol_sha256=file_hash(protocol_path))
    save(output / "complete.json", lambda path: path.write_text(
        json.dumps(detail, indent=2, sort_keys=True) + "\n", encoding="utf-8"))


def train(args):
    import fcntl
    world, rank = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("RANK", "0"))
    if world not in TRAINING_WORLDS or args.batch_size * args.grad_accum * world != BATCH:
        raise ValueError("Each MMD branch requires 1 or 2 GPUs and an effective batch of 8")
    rows = records(args.manifest, args.branch)
    steps = STEPS[args.branch]
    config = common_config(args)
    config.update(mode="train", branch=args.branch, updates=steps, seed=args.seed, epochs=EPOCHS_PER_BRANCH,
                  effective_batch=BATCH,
                  batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
                  text_dropout=0.5, condition_dropout=0.5, n=len(rows), world=world)
    args.output.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        lock = (args.output / "train.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if world > 1:
        dist.barrier()
    protocol_path = args.output / "protocol.json"
    if protocol_path.exists() and not compatible_training(json.loads(protocol_path.read_text(encoding="utf8")), config):
        raise ValueError("Different model, training data or optimizer recipe at this output")
    final = args.output / "adapter.pt"
    if final.exists():
        if rank == 0:
            finished = load_torch(final)
            if not compatible_training(finished["protocol"], config) or finished["step"] != steps:
                raise ValueError(f"Incompatible final weights at {final}")
            record_completion(args.output, args.branch, final, protocol_path)
            print(f"Already complete: {final}", flush=True)
        if world > 1:
            dist.barrier()
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    model = load_generator(args, args.branch)
    adapter = getattr(model, args.branch + "_adapter")
    adapter.train().requires_grad_(True)
    device = next(adapter.parameters()).device
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, foreach=False)
    if rank == 0:
        count = sum(p.numel() for group in opt.param_groups for p in group["params"] if p.requires_grad)
        print(json.dumps(dict(branch=args.branch, trainable_parameters=count)), flush=True)
    encoder = SwatchEncoder(args) if args.branch == "global" else None
    step = 0
    history = []
    layout = "global_micro"
    checkpoint = args.output / "checkpoints" / "latest.pt"
    if checkpoint.exists():
        resume = load_torch(checkpoint)
        if not compatible_training(resume["protocol"], config):
            raise ValueError("Training checkpoint protocol mismatch")
        adapter.load_state_dict(resume["adapter"], strict=True)
        opt.load_state_dict(resume["optimizer"])
        layout = resume.get("rng_layout", "legacy_single")
        if layout == "legacy_single":
            if world != 1:
                raise ValueError("This pre-migration partial Uni checkpoint uses a legacy single-worker random stream")
            random.setstate(resume["python_rng"])
            torch.set_rng_state(resume["cpu_rng"])
            torch.cuda.set_rng_state(resume["gpu_rng"])
        elif layout != "global_micro":
            raise ValueError("Unknown checkpoint RNG layout")
        old = resume["protocol"]
        history = old.get("topology_history", [dict(from_update=0, world=old.get("world", 1), accumulation=old["grad_accum"])])
        step = resume["step"]
        del resume
    if not history or (world, args.grad_accum) != (history[-1]["world"], history[-1]["accumulation"]):
        history = [s for s in history if s["from_update"] < step]
        history.append(dict(from_update=step, world=world, accumulation=args.grad_accum))
    config.update(topology_history=history, rng_layout=layout)
    if rank == 0:
        save(protocol_path, lambda p: p.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf8"))
    branch_model = adapter
    if world > 1:
        branch_model = DistributedDataParallel(adapter, device_ids=[device.index] if device.type == "cuda" else None,
                                              gradient_as_bucket_view=True, find_unused_parameters=True)
        setattr(model, args.branch + "_adapter", branch_model)
    batches = rank_batches(len(rows), args.batch_size, args.seed, step, steps, rank, world)
    if args.stop_after is not None and step >= args.stop_after and step < steps:
        return
    while step < steps:
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            if layout == "global_micro":
                seed_micro(args.seed, args.branch, step, micro * world + rank)
            batch = [rows[j] for j in next(batches)]
            z, cond = training_inputs(model, args.branch, batch, encoder, args.sketch_polarity)
            sync = branch_model.no_sync() if world > 1 and micro + 1 < args.grad_accum else nullcontext()
            with sync:
                with autocast(args):
                    loss, _ = model(z, cond)
                (loss / args.grad_accum).backward()
            total += loss.detach().float()
        if world > 1:
            dist.all_reduce(total)
            total /= world
        norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), float("inf"),
                                             error_if_nonfinite=True)
        if not torch.isfinite(total) or (step == 0 and norm.item() == 0):
            raise RuntimeError("Nonfinite loss or missing adapter gradient")
        opt.step()
        step += 1
        if rank == 0 and (step == 1 or step % 25 == 0 or step == steps):
            print(json.dumps(dict(branch=args.branch, step=step, epoch=step*BATCH/len(rows),
                                  loss=total.item()/args.grad_accum,
                                  gradient_norm=norm.item())), flush=True)
        if step % args.save_every == 0 or step == steps or step == args.stop_after:
            if rank == 0:
                packet = dict(protocol=config, step=step, adapter=adapter.state_dict(),
                              optimizer=opt.state_dict(), rng_layout=layout)
                if layout == "legacy_single":
                    packet.update(python_rng=random.getstate(), cpu_rng=torch.get_rng_state(),
                                  gpu_rng=torch.cuda.get_rng_state())
                save(checkpoint, lambda path: torch.save(packet, path))
            if world > 1:
                dist.barrier()
        if step == args.stop_after and step < steps:
            return
    if rank == 0:
        save(final, lambda path: torch.save(dict(protocol=config, step=steps, adapter=adapter.state_dict()), path))
        record_completion(args.output, args.branch, final, protocol_path)
    if world > 1:
        dist.barrier()


def load_adapter(model, path, branch, cfg):
    obj = load_torch(path)
    training = obj["protocol"]
    if (training["branch"] != branch or obj["step"] != training["updates"] or obj["step"] != STEPS[branch]
            or training["epochs"] != EPOCHS_PER_BRANCH or training["world"] not in TRAINING_WORLDS
            or training["effective_batch"] != BATCH
            or training["manifest_sha256"] != mmd.REFERENCE["train"]["manifest_sha256"]):
        raise ValueError(f"Expected a completed {branch} checkpoint")
    for key in ("model", "dataset", "model_source_sha256", "upstream", "release_sha256", "size_wh",
                "sketch_input_polarity", "sketch_adapter_polarity", "clip_path", "text_base", "processor"):
        if training.get(key) != cfg[key]:
            raise ValueError(f"{branch} {key} disagrees with inference")
    getattr(model, branch + "_adapter").load_state_dict(obj["adapter"], strict=True)
    return training


@torch.no_grad()
def infer(args):
    rows = records(args.manifest)
    shard, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    config = common_config(args)
    config.update(mode="infer", steps=50, cfg=7.0, eta=0.0,
                  local_sha256=file_hash(args.local_checkpoint),
                  global_sha256=file_hash(args.global_checkpoint), seed_source="manifest",
                  local_strength=1.0, global_strength=1.0, negative_prompt=args.negative_prompt,
                  caption="MMD official per-item English caption")
    pin(args.output, config)
    protocol_id = file_hash(args.output / "protocol.json")
    model = load_generator(args, "uni")
    left = load_adapter(model, args.local_checkpoint, "local", config)
    right = load_adapter(model, args.global_checkpoint, "global", config)
    if left["manifest_sha256"] != right["manifest_sha256"]:
        raise ValueError("Adapters were trained against different training manifests")
    encoder = SwatchEncoder(args)
    from models.ddim_hacked import DDIMSampler
    sampler = DDIMSampler(model)
    unconditional_text = model.get_learned_conditioning([args.negative_prompt])
    for index, row in enumerate(rows[shard::world], 1):
        path = args.output / row["category"] / (row["id"] + ".png")
        receipt = path.with_suffix(".json")
        meta = dict(protocol=protocol_id, id=row["id"], seed=int(row["seed"]), text=row["text"],
                    sketch_sha256=file_hash(row["sketch"]), swatch_sha256=file_hash(row["swatch"]))
        if path.exists() and receipt.exists():
            if json.loads(receipt.read_text(encoding="utf-8")) != dict(meta, image_sha256=file_hash(path)):
                raise ValueError(f"Invalid existing render: {path}")
            continue
        local = sketch_tensor(row["sketch"], args.sketch_polarity)[None].cuda()
        glob = encoder([row["swatch"]])
        prompt = model.get_learned_conditioning([row["text"]])
        cond = dict(local_control=[local], global_control=[glob], c_crossattn=[prompt])
        uc = dict(local_control=[local], global_control=[torch.zeros_like(glob)],
                  c_crossattn=[unconditional_text])
        torch.manual_seed(int(row["seed"]))
        torch.cuda.manual_seed(int(row["seed"]))
        with autocast(args):
            z, _ = sampler.sample(50, 1, (4, SIZE[1]//8, SIZE[0]//8),
                                  cond, verbose=False, eta=0.,
                                  unconditional_guidance_scale=7.0,
                                  unconditional_conditioning=uc, global_strength=1.)
            output = model.decode_first_stage(z)
        pixels = output[0].float().permute(1, 2, 0).mul(127.5).add(127.5)
        image = Image.fromarray(pixels.clamp(0, 255).byte().cpu().numpy())
        save(path, lambda tmp: image.save(tmp, format="PNG"))
        meta["image_sha256"] = file_hash(path)
        save(receipt, lambda tmp: tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8"))
        if index % 25 == 0:
            print("RENDER", shard, index, row["id"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train_cli = commands.add_parser("train")
    infer_cli = commands.add_parser("infer")
    for sub in (train_cli, infer_cli):
        sub.add_argument("--manifest", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True)
        for name in ("upstream", "weights", "clip"):
            default = os.environ.get("BF_UNI_" + name.upper())
            sub.add_argument("--" + name, type=Path, default=default, required=not default)
        sub.add_argument("--base", type=Path, default=os.environ.get("BF_UNI_BASE"),
                         help="Optional SD1.5 Diffusers folder with tokenizer/ and text_encoder/. "
                              "The official Uni release supplies the frozen model weights.")
        sub.add_argument("--processor", type=Path, default=os.environ.get("BF_UNI_PROCESSOR"),
                         help="Optional folder holding the OpenAI CLIP image processor configuration")
        sub.add_argument("--sketch-polarity", choices=["dark-on-light","light-on-dark"],
                         default="dark-on-light", help="Input file polarity. Uni's sketch slot always uses dark lines on white.")
        sub.add_argument("--precision", choices=["bf16","fp32"], default="bf16")
    train_cli.add_argument("--branch", choices=list(STEPS), required=True)
    train_cli.add_argument("--batch-size", type=int, default=1)
    train_cli.add_argument("--grad-accum", type=int, default=4)
    train_cli.add_argument("--seed", type=int, default=42)
    train_cli.add_argument("--lr", type=float, default=1e-5)
    train_cli.add_argument("--save-every", type=int, default=mmd.EXPECTED["train"]//BATCH)
    train_cli.add_argument("--stop-after", type=int, help="Pause after this update, retaining resume state")
    infer_cli.add_argument("--local-checkpoint", type=Path, required=True)
    infer_cli.add_argument("--global-checkpoint", type=Path, required=True)
    infer_cli.add_argument("--negative-prompt", default=" worst quality, low quality")
    args = parser.parse_args()
    for name in ("batch_size", "grad_accum", "save_every", "stop_after"):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")
    workers = int(os.getenv("WORLD_SIZE", "1"))
    if workers > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        if args.action == "train":
            dist.init_process_group("nccl")
    try:
        (train if args.action == "train" else infer)(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
