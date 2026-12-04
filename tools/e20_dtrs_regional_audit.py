"""Measure Val-Dev regional reconstruction and fixed-noise gradient sensitivity."""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from tools import e20_vae_edge_data as data
from tools.e2_fft_experiment import read, sha, write


KERNELS = (5, 9, 13)
TIMESTEPS = (125, 375, 625, 875)


def item(args, row, index, core, pipe, training):
    gt, sketch = (args.run / 'bf_inputs' / row[key] for key in ('gt', 'sketch'))
    reference = args.run / 'references' / f'{row["reference_case"]}.png'
    for path, expected in ((gt, row['input_sha256']['gt']), (sketch, row['input_sha256']['sketch']),
                           (reference, row['reference_hashes']['original'])):
        data.check_rgb_source(path, expected)
    with Image.open(sketch) as rgb:
        mask = training.sketch_to_garment_mask(rgb, *data.SIZE)
    mask = torch.from_numpy(np.asarray(mask).copy() > 127)[None, None].to(args.device)
    ids = pipe.tokenizer(row['caption'], padding='max_length', truncation=True, max_length=77,
                         return_tensors='pt').input_ids.to(args.device)
    return dict(target=core.tensor(gt).to(args.device), sketch=core.tensor(sketch).to(args.device),
                swatch=core.tensor(reference).to(args.device), mask=mask.float(), ids=ids, index=index)


def decode_clean(pipe, network, core, scheduler, batch, seed, timestep):
    rng = torch.Generator(device=batch['target'].device).manual_seed(seed)
    with torch.no_grad():
        post = pipe.vae.encode(batch['target']).latent_dist
        latent = (post.mean + post.std * torch.randn(post.mean.shape, device=rng.device, generator=rng))
        latent = latent * pipe.vae.config.scaling_factor
        sketch = pipe.vae.encode(batch['sketch']).latent_dist.mean * pipe.vae.config.scaling_factor
        text = pipe.text_encoder(batch['ids'])[0]
        noise = torch.randn(latent.shape, device=rng.device, dtype=latent.dtype, generator=rng)
        t = torch.tensor([timestep], device=rng.device)
        condition = core.sketch_states(pipe, sketch.to(pipe.reference_unet.dtype), t)
    noisy = scheduler.add_noise(latent, noise, t)
    epsilon = network(noisy, t, text, batch['sketch'], batch['swatch'], condition)
    alpha = scheduler.alphas_cumprod.to(rng.device)[t].reshape(-1, 1, 1, 1)
    clean = (noisy.float() - (1 - alpha).sqrt() * epsilon.float()) / alpha.sqrt()
    reconstructed = pipe.vae.decode(clean / pipe.vae.config.scaling_factor).sample.float()
    return reconstructed, F.mse_loss(epsilon.float(), noise.float()), core.digest(noise)


def region_terms(training, batch, decoded):
    mask = batch['mask']
    error = (decoded.float() - batch['target'].float()).abs().mean(dim=1, keepdim=True)
    results = {}
    for kernel in KERNELS:
        interior, _, _ = training.build_region_masks(mask, kernel)
        edge, background = mask - interior, 1 - mask
        regions = {}
        for name, support in (('inner_edge', edge), ('outside', background)):
            count = int(support.sum())
            total = float((error * support).sum())
            regions[name] = dict(area=count, mae=total / count if count else None, error_total=total)
        denominator = sum(r['error_total'] for r in regions.values())
        results[str(kernel)] = dict(mask_pixels=int(mask.sum()), interior_pixels=int(interior.sum()),
                                    edge_share=regions['inner_edge']['error_total'] / denominator if denominator else None,
                                    **regions)
    return results


def norm(loss, parameters, retain_graph):
    gradients = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    sizes = [torch.linalg.vector_norm(t.float()) for t in gradients if t is not None]
    value = float(torch.linalg.vector_norm(torch.stack(sizes))) if sizes else 0.
    return value if math.isfinite(value) else None


def samples(args, regime, rows, core, pipe, network, training, scheduler):
    selected = Counter()
    trainable = tuple(p for p in network.parameters() if p.requires_grad)
    style = training.VGGGramStyleLoss().to(args.device).eval().requires_grad_(False) if regime == 'gradient' else None
    observed = []
    for index, row in enumerate(rows):
        if regime == 'gradient' and selected[row['category']] >= 8:
            continue
        selected[row['category']] += 1
        batch = item(args, row, index, core, pipe, training)
        times = TIMESTEPS if regime == 'gradient' else (int(row['seed']) % 1000,)
        noise_tokens = set()
        for timestep in times:
            with torch.set_grad_enabled(regime == 'gradient'), torch.autocast('cuda', dtype=torch.bfloat16):
                reconstructed, mse, noise_digest = decode_clean(pipe, network, core, scheduler, batch,
                                                                row['seed'], timestep)
                if regime == 'gradient':
                    mask = batch['mask']
                    inside, _, _ = training.build_region_masks(mask, 9)
                    losses = dict(noise=mse, gram=style(reconstructed, batch['target'], mask=mask),
                                  edge=.05 * training.masked_edge_l1(reconstructed, batch['sketch'], mask=mask),
                                  foreground=.10 * training.texture_color_stat_loss(reconstructed, batch['swatch'], mask),
                                  interior=.10 * training.texture_color_stat_loss(reconstructed, batch['swatch'], inside),
                                  reconstruction=.03816244801608925 * training.masked_l1_loss(reconstructed, batch['target'], 1 - inside))
                    values = {key: float(value.detach()) for key, value in losses.items()}
                    retained = losses if args.arm == 'dtrs' else {k: v for k, v in losses.items() if k not in ('interior', 'reconstruction')}
                    grads = {key: norm(value, trainable, True) for key, value in losses.items()}
                    grads['total'] = norm(sum(retained.values()), trainable, False)
                    diagnostics = dict(loss={k: v if math.isfinite(v) else None for k, v in values.items()},
                                       gradient=grads, clipped=grads['total'] > 1. if grads['total'] is not None else None,
                                       interior_empty=not bool(inside.any()))
                else:
                    diagnostics = dict(kernels=region_terms(training, batch, reconstructed))
            observed.append(dict(case_id=row['case_id'], category=row['category'], timestep=timestep,
                                 noise_sha256=noise_digest, **diagnostics))
            noise_tokens.add(noise_digest)
            network.adapter.clear()
        assert len(noise_tokens) == 1
    return observed, sum(p.numel() for p in trainable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('regions', 'gradient'))
    for key in ('run', 'source', 'checkpoint', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--arm', choices=('base', 'dtrs'), required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    from diffusers import DDIMScheduler
    import models
    import tools

    sys.path.insert(0, str(args.source))
    for package in (models, tools):
        package.__path__.insert(0, str(args.source / package.__name__))
    from tools import e1_bfm_joint as joint
    import train_GAM_texture_joint as training

    data.check_rgb_source(args.checkpoint, args.checkpoint_sha256)
    manifest = args.run / 'manifest.json'
    rows = [row for row in read(manifest)['pairs'] if row['split'] == 'dev']
    assert len(rows) == 246
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe, network = joint.load_network(args.device, checkpoint=args.checkpoint, training=args.phase == 'gradient')
    network.eval()
    scheduler = DDIMScheduler(beta_start=.00085, beta_end=.012, beta_schedule='scaled_linear', num_train_timesteps=1000)
    records, n_params = samples(args, args.phase, rows, joint.core, pipe, network, training, scheduler)
    write(args.out, dict(arm=args.arm, phase=args.phase, manifest_sha256=sha(manifest),
          checkpoint_sha256=args.checkpoint_sha256, trainable_parameters=n_params,
          scheduler_timesteps=1000, optimizer_updates=0, raw=records))
    print('E20_DTRS_AUDITED', args.arm, args.phase, len(records), flush=True)


if __name__ == '__main__':
    main()
