"""Offline CPU/FP32 BF adapter gradient check. No optimizer or checkpoint is created."""

import argparse
import gc
import importlib.util
import json
import math
import os
import platform
import sys
import tempfile
from pathlib import Path


SUITE = Path(__file__).resolve().parent
HOME = Path.home()


def implementation(name):
    folder = SUITE / name
    sys.path.insert(0, str(folder))  # T2I imports its registered official_adapter.py here.
    try:
        spec = importlib.util.spec_from_file_location("bf_preflight_" + name, folder / "model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def selected_product(args, cn):
    digest = cn.file_hash(args.manifest)
    registration = args.manifest.parent / "registration.json"
    if registration.is_file():
        known = json.loads(registration.read_text(encoding="utf-8"))["sha256"]
        if digest not in (known.get("train"), known.get("smoke_train")):
            raise ValueError("Expected the registered BF train or smoke_train JSONL")
        short = digest == known.get("smoke_train")
    else:
        short = False  # The complete ordered 45,384-row signature is verified independently.
    rows = cn.load_rows(args.manifest, training=True, smoke=short)
    if not 0 <= args.index < len(rows):
        raise ValueError("Sample index is outside the registered manifest")
    row = rows[args.index]
    return row, {"manifest_sha256": digest, "manifest_count": len(rows), "sample_index": args.index,
                 "product_id": row["id"], "input_sha256": {
                     role: cn.file_hash(row[role]) for role in ("sketch", "target", "swatch")}}


def backward_check(loss, adapter, frozen):
    import torch
    if loss.numel() != 1 or not torch.isfinite(loss).item():
        raise ValueError("Nonfinite or nonscalar diffusion loss")
    params = list(adapter.parameters())
    if not params or not all(p.requires_grad and p.dtype == torch.float32 and p.device.type == "cpu" for p in params):
        raise ValueError("The active adapter must have trainable FP32 CPU parameters")
    versions = [p._version for p in params]
    loss.backward()
    norm, tensors, elements = 0.0, 0, 0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        # An infinite or NaN entry propagates to its gradient norm.
        norm = math.hypot(norm, torch.linalg.vector_norm(g).item())
        tensors += 1
        elements += g.numel()
    if not (math.isfinite(norm) and norm > 0) or versions != [p._version for p in params]:
        raise ValueError("Missing/nonfinite adapter gradients, or an in-place parameter update")
    for name, module in frozen.items():
        if any(p.requires_grad or p.grad is not None for p in module.parameters()):
            raise ValueError(f"Frozen {name} has trainable parameters or accumulated gradients")
    return {"loss": loss.detach().item(), "gradient_l2": norm, "gradient_tensors": tensors,
            "gradient_elements": elements, "unused_parameter_tensors": len(params)-tensors,
            "frozen_modules_without_gradients": sorted(frozen), "optimizer_updates": 0}


def t2i_branch(args, t2i, branch, row):
    import torch
    device = torch.device("cpu")
    backbone = t2i.Backbone(str(args.base), str(args.clip), device, branch == "style")
    weights = t2i.weight_file(args.weights, branch)
    adapter = t2i.adapter_for(branch).float().train()
    t2i.load_initial(adapter, weights)
    frozen = {"unet": backbone.unet, "vae": backbone.vae, "text_encoder": backbone.text}
    if branch == "style":
        frozen["vision_encoder"] = backbone.vision
    generator = torch.Generator(device=device).manual_seed(args.seed)
    # This is the same loss function and model configuration used by formal T2I training.
    loss = t2i.diffusion_loss(backbone, adapter, branch, [row], generator)
    result = backward_check(loss, adapter, frozen)
    result["adapter_sha256"] = t2i.WEIGHTS[branch][1]
    if branch == "style":
        result["clip_vision_fp16_sha256"] = t2i.CLIP_VISION_FP16_SHA
    return result


def control_branch(args, cn, row):
    import torch
    import torch.nn.functional as F
    from diffusers import ControlNetModel, DDPMScheduler, StableDiffusionControlNetPipeline

    init = cn.fixed_init(args.control_init)
    kwargs = dict(torch_dtype=torch.float32, local_files_only=True)
    branch = ControlNetModel.from_pretrained(str(args.control_init), **kwargs)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(str(args.base), controlnet=branch,
              safety_checker=None, requires_safety_checker=False, feature_extractor=None, **kwargs)
    frozen = {"unet": pipe.unet, "vae": pipe.vae, "text_encoder": pipe.text_encoder}
    for module in frozen.values():
        module.requires_grad_(False).eval()
    branch.requires_grad_(True).train()
    schedule = DDPMScheduler.from_pretrained(str(args.base), subfolder="scheduler", local_files_only=True)
    if schedule.config.prediction_type != "epsilon":
        raise ValueError("Expected the registered epsilon-prediction scheduler")
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    prompt = "" if torch.rand(1, generator=generator).item() < .1 else row["text"]
    ids = pipe.tokenizer([prompt], padding="max_length", truncation=True,
           max_length=pipe.tokenizer.model_max_length, return_tensors="pt").input_ids
    sketch = cn.image_tensor(row["sketch"], as_control=True).unsqueeze(0)
    photo = cn.image_tensor(row["target"]).unsqueeze(0).mul_(2).sub_(1)
    # The production loss hardcodes CUDA/BF16. Keep its preparation, scheduler and
    # residual injection here using CPU FP32; the U-Net must retain its input gradient.
    with torch.no_grad():
        text = pipe.text_encoder(ids)[0]
        posterior = pipe.vae.encode(photo).latent_dist
        latent = posterior.mean + posterior.std * torch.randn(posterior.mean.shape, generator=generator)
        latent = latent * pipe.vae.config.scaling_factor
        noise = torch.randn(latent.shape, generator=generator)
        t = torch.randint(schedule.config.num_train_timesteps, (1,), generator=generator)
        noisy = schedule.add_noise(latent, noise, t)
    down, mid = branch(noisy, t, encoder_hidden_states=text, controlnet_cond=sketch,
                       conditioning_scale=1., return_dict=False)
    pred = pipe.unet(noisy, t, encoder_hidden_states=text, down_block_additional_residuals=down,
                     mid_block_additional_residual=mid).sample
    result = backward_check(F.mse_loss(pred, noise), branch, frozen)
    result.update(initialization=init, timestep=int(t.item()), sketch_residuals=len(down),
                  sketch_condition=cn.SKETCH_INPUT)
    return result


def write_receipt(path, report):
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
        temporary = Path(f.name)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["controlnet", "t2iadapter"])
    p.add_argument("--manifest", type=Path, default=HOME/"BF-ControlNet-Sketch/manifests/train.jsonl")
    p.add_argument("--base", type=Path, default=HOME/"Mymodel/models/stable-diffusion-v1-5")
    p.add_argument("--control-init", type=Path, default=HOME/"cn_ipa_repro_20261022/pretrained/controlnet")
    p.add_argument("--weights", type=Path, default=HOME/"BF-T2I-Adapter/weights")
    p.add_argument("--clip", type=Path, default=Path(os.getenv("BF_CLIP", HOME/"Mymodel/models/clip/models/image_encoder")))
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=int(os.getenv("SLURM_CPUS_PER_TASK", "4")))
    p.add_argument("--output", "--json", type=Path, help="Optional JSON receipt")
    args = p.parse_args()
    if args.threads < 1:
        p.error("--threads must be positive")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    report = {"model": args.model, "type": "cpu_gradient_preflight", "device":"cpu", "dtype":"float32",
              "seed": args.seed, "optimizer_updates": 0, "threads": args.threads,
              "python": platform.python_version(), "branches": {}, "passed": False}
    active = "environment"
    try:
        import torch
        import diffusers
        import transformers
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(args.seed)
        report.update(torch=str(torch.__version__), diffusers=diffusers.__version__,
                      transformers=transformers.__version__)
        cn = implementation("controlnet")
        active = "inputs"
        row, data = selected_product(args, cn)
        report.update(data, size_wh=list(cn.SIZE), script_sha256=cn.file_hash(__file__),
                      base_path=str(args.base), model_code_sha256=cn.file_hash(SUITE/args.model/"model.py"))
        if args.model == "t2iadapter":
            t2i = implementation("t2iadapter")
            report["official_adapter_code_sha256"] = cn.file_hash(SUITE/"t2iadapter/official_adapter.py")
            for active in ("sketch", "style"):
                report["branches"][active] = t2i_branch(args, t2i, active, row)
                print(active, json.dumps(report["branches"][active]), flush=True)
                gc.collect()  # Drop this branch and backbone before loading the next.
        else:
            active = "sketch"
            report["branches"][active] = control_branch(args, cn, row)
        report["passed"] = True
    except Exception as exc:
        report.update(failed_at=active, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_receipt(args.output, report)
        print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
