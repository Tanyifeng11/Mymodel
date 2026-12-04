"""Capture E20 B-off native VAE latents on the GPU, once per condition."""

import argparse
from hashlib import sha256
import importlib.util
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from tools import e20_vae_edge_data as data
from tools.e2_fft_experiment import read, sha, write
from tools.e20_vae_edge_run import read_manifest


E20_CHECKPOINT = "output_eval/e1_bfm_continue20_20261121/epochs/epoch_20/training/E1-BFM-T3-epoch20/final.pt"


def load_generator(args):
    background = getattr(args, 'generator_checkpoint', None)
    checkpoint = background or args.project / E20_CHECKPOINT
    digest = args.generator_sha256 if background else data.E20_SHA
    data.check_rgb_source(checkpoint, digest)
    vae = args.project / "models/stable-diffusion-v1-5/vae"
    data.check_rgb_source(vae / "config.json", data.VAE_CONFIG)
    data.check_rgb_source(vae / "diffusion_pytorch_model.safetensors", data.VAE_WEIGHTS)
    if args.runtime_source is None:
        from tools.e2_fft_experiment import setup
        from tools.m1_evaluation import prepare_inference

        core, _ = setup(SimpleNamespace(project=args.project, out=args.run, action="capture"))
        pipe, net = core.load_network(args.device)
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        if state.get('total_updates', state.get('step')) != 113460:
            raise ValueError("The generator checkpoint has an unexpected training step.")
        net.load_state_dict(state["network"], strict=True)
        del state
        prepare_inference(args, pipe, net)
    else:
        import models
        import tools

        sys.path.insert(0, str(args.runtime_loader.parent))
        for package in (models, tools):
            package.__path__.insert(0, str(args.runtime_source / package.__name__))
        spec = importlib.util.spec_from_file_location("e20_autodl_runtime", args.runtime_loader)
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        runtime, pipe, net = loader.load_frozen(args.project, args.runtime_source)
        core = runtime.core
        if background:
            state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=False)
            assert state.get('total_updates', state.get('step')) == 113460
            net.load_state_dict(state['network'], strict=True)
            del state
        for module in (net, pipe.reference_unet, pipe.text_encoder, pipe.vae):
            module.to(device=args.device, dtype=torch.float16).eval().requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    if type(pipe.scheduler).__name__ != "DDIMScheduler":
        raise ValueError("E20 S0 needs the original DDIM scheduler.")
    return core, pipe, net


@torch.inference_mode()
def capture(args, manifest, manifest_hash):
    from tools.e2_texture_bottleneck import image

    pairs = [p for p in manifest["pairs"] if p["split"] in args.splits]
    background = getattr(args, 'generator_checkpoint', None)
    generator_sha = args.generator_sha256 if background else data.E20_SHA
    core = pipe = net = None
    new = reused = unet_steps = 0
    for i, pair in enumerate(pairs, 1):
        case = pair["case_id"]
        record = args.run / "capture" / f"{case}.json"
        path = data.latent_path(args.run, "gen", pair)
        if record.is_file():
            metadata = read(record)
            data.cached_latent(args.run, pair, "gen", manifest_hash)
            if metadata["manifest_sha256"] != manifest_hash or metadata["latent_sha256"] != sha(path):
                raise ValueError(f"Stale final latent for {case}.")
            if background and metadata.get('generator_sha256') != generator_sha:
                raise ValueError(f'Wrong generator for {case}.')
            reused += 1
            continue
        if core is None:
            core, pipe, net = load_generator(args)
        for key in ("texture", "sketch"):
            data.check_rgb_source(args.data / pair[key], pair["input_sha256"][key])
        ref = args.run / "references" / f"{pair['reference_case']}.png"
        data.check_rgb_source(ref, pair["reference_hashes"]["original"])
        sketch = core.tensor(args.data / pair["sketch"]).to(args.device).half()
        swatch = core.tensor(ref).to(args.device).half()
        net.adapter.condition(sketch, swatch)
        features = net.adapter.features
        net.adapter.clear()

        native = []
        decode = pipe.vae.decode

        def remember(latent, *decode_args, **decode_kwargs):
            native.append(latent.detach().cpu().clone())
            return decode(latent, *decode_args, **decode_kwargs)

        with patch.object(pipe.vae, "decode", side_effect=remember):
            picture, noise_hash = image(args, core, pipe, net, pair, features)
        if len(native) != 1 or len(pipe.scheduler.timesteps) != 50:
            raise RuntimeError("Expected one native VAE latent after the 50-step S0 trajectory.")
        data.save_latent(args.run, pair, "gen", manifest_hash, native[0])
        row = dict(case=case, manifest_sha256=manifest_hash, latent_sha256=sha(path), seed=pair["seed"],
                   noise_sha256=noise_hash, cfg=7.0, sketch_scale=0.6, ddim_steps=50, b_enabled=False,
                   generator_sha256=generator_sha,
                   scheduler_source_sha256=sha(Path(inspect.getsourcefile(type(pipe.scheduler)))),
                   online_rgb_sha256=sha256(np.asarray(picture).tobytes()).hexdigest())
        if pair["split"] == "dev" and not background:
            previous = np.asarray(data.rgb(args.run / "archived_off" / f"{case}.png"))
            delta = np.abs(np.asarray(picture).astype(np.int16) - previous)
            row.update(archived_rgb_exact=not bool(delta.any()), archive_mae_u8=float(delta.mean()),
                       archive_max_error_u8=int(delta.max()))
        write(record, row)
        new += 1
        unet_steps += 50
        if i % 16 == 0:
            print("VAE_EDGE_GEN_LATENTS", i, len(pairs), flush=True)
    print("VAE_EDGE_CAPTURE_COMPLETE", dict(pairs=len(pairs), new=new, reused=reused, ddim_steps=unet_steps),
          flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--project", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--runtime-source", type=Path)
    cli.add_argument("--runtime-loader", type=Path)
    cli.add_argument('--generator-checkpoint', type=Path)
    cli.add_argument("--splits", nargs="+", choices=("train", "select", "dev", "palette", "select_palette", "dev_palette"),
                     default=("train", "select", "dev", "palette"))
    args = cli.parse_args()
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        cli.error("Run final S0 latent capture on an AutoDL GPU.")
    if (args.runtime_source is None) != (args.runtime_loader is None):
        cli.error("Provide --runtime-source and --runtime-loader together when using a deployment bundle.")
    cv2.setNumThreads(1)
    manifest, digest = read_manifest(args.run)
    args.generator_sha256 = manifest.get('generator_sha256')
    if bool(args.generator_checkpoint) != bool(args.generator_sha256):
        cli.error('Use the checkpoint registered in the alternate generator manifest.')
    capture(args, manifest, digest)


if __name__ == "__main__":
    main()
