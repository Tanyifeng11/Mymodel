"""Freeze and ablate the unconditional E20 decoder on the v2.1 split."""

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from models.e20_vae_refine import ResidualRefiner, SCALES
from models.e20_vae_fabric import safe_interior
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import load_lpips
from tools.e20_vae_fabric_run import FEATURE_SHAPES, load_example, standard_decode
from tools.e20_vae_fabric_score import load_inception, pixels
from tools.e20_vae_fabric_v21 import CHECKPOINT_EVERY, STEPS, WARMUP, WEIGHTS, V21Loss, batches, learning_rate
from tools.e20_vae_fabric_v21_score import evaluate, palette_cases, select_key
from tools.e2_fft_experiment import read, sha, write


# Mask, latent sources, active decoder levels. Each comparison shares the row order.
VARIANTS = dict(
    refined=('safe', 'mixed', SCALES),
    full_frame=('full', 'mixed', SCALES),
    sketch_mask=('sketch', 'mixed', SCALES),
    real_only=('safe', 'real', SCALES),
    generated_only=('safe', 'gen', SCALES),
    high_only=('safe', 'mixed', SCALES[1:]),
    last_only=('safe', 'mixed', SCALES[2:]),
)
LOSS_WEIGHTS = {key: value for key, value in WEIGHTS.items() if key != 'color'}


def gate_for(example, mask_mode, sketch=None):
    if mask_mode == 'full':
        return torch.ones_like(example.safe)
    if mask_mode == 'sketch':
        return torch.as_tensor(sketch, device=example.safe.device, dtype=example.safe.dtype)[None, None]
    return example.safe


def decode_frame(vae, model, example, arm, sketch):
    if model is None:
        return pixels(example.standard)
    gate = gate_for(example, VARIANTS[arm][0], sketch)
    result, _ = model(vae, example.latent, gate, standard=example.standard)
    outside = gate == 0
    assert torch.equal(result.masked_select(outside), example.standard.masked_select(outside))
    return pixels(result)


def source_index(mode, position):
    if mode == 'mixed':
        return int(position >= 2)
    return int(mode == 'gen')


def qualify(args, vae, criterion, row, digest):
    example = load_example(args, vae, row, 'gen', digest)
    model = ResidualRefiner().to(args.device)
    assert not any(token in name for name, _ in model.named_parameters() for token in ('style', 'encoder', 'query'))
    shapes = []
    refined, raw = model(vae, example.latent, example.safe, standard=example.standard, shapes=shapes)
    assert shapes == FEATURE_SHAPES and torch.equal(raw, example.standard) and torch.equal(refined, example.standard)
    loss, terms = criterion(refined, raw, example, example.target, example.swatch, True, 'blind')
    gradients = torch.autograd.grad(loss * 256, tuple(block.output.weight for block in model.blocks.values()))
    norms = [float(g.float().norm() / 256) for g in gradients]
    assert all(math.isfinite(n) and n > 0 for n in norms) and float(terms['color']) == 0.
    assert all(not w.requires_grad and w.grad is None for w in vae.parameters())
    with torch.inference_mode():
        model.blocks['last'].output.bias.fill_(.02)
        changed, _ = model(vae, example.latent, example.safe, standard=example.standard)
        assert torch.equal(changed.masked_select(example.safe == 0), example.standard.masked_select(example.safe == 0))
        assert not torch.equal(changed, example.standard)
    report = dict(passed=True, source=row['case_id'], manifest_sha256=digest, shapes=shapes,
                  parameters=sum(w.numel() for w in model.parameters()), identity_rgb_exact=True,
                  nonzero_outside_lock_exact=True, gradient_norms=norms, unet_forwards=0)
    write(args.out / 'qualification.json', report)
    print('E20_REFINER_QUALIFIED', report, flush=True)


def contract_for(args, label, manifest_sha, order_sha):
    mask, sources, scales = VARIANTS[label]
    return dict(variant=label, mask=mask, source=sources, scales=list(scales),
                manifest_sha256=manifest_sha, order_sha256=order_sha, steps=STEPS, batch=4,
                seed=42, warmup=WARMUP, lr=[1e-4, 1e-5], weight_decay=1e-4,
                losses=LOSS_WEIGHTS, loss_support='safe', color_aug=0,
                trainer_sha256=sha(Path(__file__)), model_sha256=sha(Path('models/e20_vae_refine.py')),
                training_split='train', selection_split='select', model_base=args.base,
                matched_selection_step=args.matched_selection_step)


def selected_model(args, label, expected):
    folder = args.out / 'training' / label
    report = read(folder / 'result.json')
    assert report['contract'] == expected
    checkpoint = folder / f'step{report["selected"]["step"]:04}.pt'
    assert sha(checkpoint) == report['checkpoint_sha256']
    model = ResidualRefiner(VARIANTS[label][2]).to(args.device)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu')['weights'])
    return model.eval().requires_grad_(False)


def train_variant(args, vae, criterion, train, sketches, selection, swaps, baseline, order, label, contract):
    folder = args.out / 'training' / label
    resume = folder / 'resume.pt'
    mask_mode, sources, scales = VARIANTS[label]
    model = ResidualRefiner(scales).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=256, growth_interval=100000)
    start, history = 0, []
    if resume.is_file():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        assert state['contract'] == contract
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, history = state['step'], state['history']
    began = time.perf_counter()
    for step in range(start + 1, STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = learning_rate(step)
        losses = []
        for position, index in enumerate(order[step - 1]):
            source = source_index(sources, position)
            ex = train[index][source].to(args.device)
            gate = gate_for(ex, mask_mode, sketches[index] if sketches is not None else None)
            image, raw = model(vae, ex.latent, gate, standard=ex.standard)
            loss, _ = criterion(image, raw, ex, ex.target, ex.swatch, bool(source), 'blind')
            scaler.scale(loss / 4).backward()
            losses.append(loss.detach())
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            raise RuntimeError(f'Nonfinite gradient in {label} at step {step}; update skipped.')
        if step == 1 or step % 100 == 0:
            print('E20_REFINER_STEP', label, step, float(torch.stack(losses).mean()),
                  round(time.perf_counter() - began, 2), flush=True)
        if step % CHECKPOINT_EVERY == 0:
            stats = evaluate(args, vae, {label: model.eval()}, selection, swaps, baseline,
                             phase='select', frame_decoder=decode_frame)
            history.append(dict(step=step, metrics=stats[label]))
            weights = dict(step=step, contract=contract, weights=model.state_dict())
            data.atomic_torch(folder / f'step{step:04}.pt', weights)
            data.atomic_torch(resume, dict(weights, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history))
            write(folder / 'validation.json', history)
            print('E20_REFINER_SELECT', label, step, stats[label], flush=True)
    assert len(history) == STEPS // CHECKPOINT_EVERY and all(w.grad is None for w in vae.parameters())
    preferred = max(history, key=lambda record: select_key(record, baseline['summary']))
    best = (preferred if args.matched_selection_step is None else
            next(row for row in history if row['step'] == args.matched_selection_step))
    checkpoint = folder / f'step{best["step"]:04}.pt'
    write(folder / 'result.json', dict(contract=contract, updates=STEPS, history=history, selected=best,
                                       preferred_step=preferred['step'],
                                       parameters=sum(w.numel() for w in model.parameters()),
                                       checkpoint_sha256=sha(checkpoint), unet_forwards=0, vae_frozen=True))
    print('E20_REFINER_TRAINED', label, 'selected', best['step'], flush=True)
    return selected_model(args, label, contract)


@torch.inference_mode()
def benchmark(args, vae, model, row, digest):
    ex = load_example(args, vae, row, 'gen', digest)
    sketch = data.get_mask(args.run, row)

    def refine():
        # Inference receives the prepared sketch mask, including its distance-transform cost.
        gate = torch.as_tensor(safe_interior(sketch), device=args.device)[None, None]
        return model(vae, ex.latent, gate)[0]

    def measure(render, vae_decodes):
        for _ in range(5):
            render()
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        resident = torch.cuda.memory_allocated(args.device)
        times = []
        for _ in range(20):
            began = time.perf_counter()
            render()
            torch.cuda.synchronize(args.device)
            times.append((time.perf_counter() - began) * 1000)
        return dict(mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                    p95_ms=float(np.quantile(times, .95)), samples_ms=times,
                    resident_bytes=resident, peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                    unet_forwards=0, vae_decodes=vae_decodes)

    model.cpu()
    standard = measure(lambda: standard_decode(vae, ex.latent), 1)
    model.to(args.device)
    refined = measure(refine, 2)
    from_cache, _ = model(vae, ex.latent, ex.safe, standard=ex.standard)
    assert torch.equal(refine(), from_cache)
    write(args.out / 'decoder_timing.json', dict(case_id=row['case_id'], seed=row['seed'],
              manifest_sha256=digest, device=torch.cuda.get_device_name(args.device), precision='fp16 VAE / bf16 head',
              resolution=list(data.SIZE), warmup=5, repeats=20, scope='prepared sketch mask and latent to RGB',
              standard=standard, refined=refined, overhead_ms=refined['median_ms'] - standard['median_ms']))
    print('E20_REFINER_TIMED', row['case_id'], standard['median_ms'], refined['median_ms'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('qualify', 'canonical', 'mechanisms'))
    for key in ('run', 'out', 'vae', 'alexnet', 'inception'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--base', choices=('dtrs', 'base'), default='dtrs')
    parser.add_argument('--matched-selection-step', type=int, choices=range(CHECKPOINT_EVERY, STEPS + 1, CHECKPOINT_EVERY))
    args = parser.parse_args()
    if (args.base == 'base') != (args.matched_selection_step is not None):
        parser.error('Match the Base checkpoint step to the frozen DTRS selection.')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args.cache = args.run
    manifest_path = args.run / 'manifest.json'
    manifest, digest = read(manifest_path), sha(manifest_path)
    assert manifest.get('generator', 'dtrs') == args.base
    check = read(args.run / 'cache_qualification.json')
    assert check['passed'] and check['manifest_sha256'] == digest
    rows = {key: [p for p in manifest['pairs'] if p['split'] == key] for key in manifest['splits']}
    assert {key: len(rows[key]) for key in ('train', 'select', 'dev', 'select_palette', 'dev_palette')} == {
        'train': 1920, 'select': 128, 'dev': 246, 'select_palette': 96, 'dev_palette': 96,
    }
    vae = data.load_vae(args.vae, args.device, torch.float16)
    args.lpips = load_lpips(args.alexnet, args.device)
    criterion = V21Loss(args.lpips).to(args.device)
    sample = next(p for p in rows['select'] if p['category'] == 'pants')
    if args.stage == 'qualify' or not (args.out / 'qualification.json').is_file():
        qualify(args, vae, criterion, sample, digest)
    if args.stage == 'qualify':
        return
    args.feature_model = load_inception(args.inception, args.device)
    order = batches(len(rows['train']))
    order_sha = sha256(repr(order).encode()).hexdigest()
    contracts = {label: contract_for(args, label, digest, order_sha) for label in VARIANTS}
    labels = ('refined',) if args.stage == 'canonical' else tuple(VARIANTS)[1:]
    if args.stage == 'mechanisms':
        report = read(args.out / 'training/refined/result.json')
        assert report['contract'] == contracts['refined']
        assert (args.out / 'evaluation' / 'scores.json').is_file()
    needed = [label for label in labels if not (args.out / 'training' / label / 'result.json').is_file()]
    models = {}
    if needed:
        selection = [(p, load_example(args, vae, p, 'gen', digest).to('cpu')) for p in rows['select']]
        selection_swaps = palette_cases(args, vae, rows['select_palette'], digest)
        baseline_path = args.out / 'selection_baseline.json'
        if not baseline_path.is_file():
            scored = evaluate(args, vae, {}, selection, selection_swaps, None, phase='select')
            write(baseline_path, dict(scored, manifest_sha256=digest))
        baseline = read(baseline_path)
        assert baseline['manifest_sha256'] == digest
        train = [tuple(load_example(args, vae, p, source, digest).to('cpu') for source in ('real', 'gen'))
                 for p in rows['train']]
        sketches = [data.get_mask(args.run, p) for p in rows['train']] if 'sketch_mask' in needed else None
        for label in needed:
            train_variant(args, vae, criterion, train, sketches, selection, selection_swaps, baseline,
                          order, label, contracts[label])
        del train, selection, selection_swaps, sketches
    del criterion
    folder = args.out / ('evaluation' if args.stage == 'canonical' else 'mechanisms')
    if not (folder / 'scores.json').is_file():
        models = {label: selected_model(args, label, contracts[label]) for label in labels}
        dev = [(p, load_example(args, vae, p, 'gen', digest).to('cpu')) for p in rows['dev']]
        swaps = palette_cases(args, vae, rows['dev_palette'], digest)
        evaluate(args, vae, models, dev, swaps, None, phase='dev', frame_decoder=decode_frame,
                 output_dir=folder, write_images=False, write_visuals=args.stage == 'canonical',
                 require_archived_baseline=args.base == 'dtrs')
    if args.stage == 'canonical' and not (args.out / 'decoder_timing.json').is_file():
        model = models.get('refined') or selected_model(args, 'refined', contracts['refined'])
        benchmark(args, vae, model, sample, digest)


if __name__ == '__main__':
    main()
