"""Qualification and paired training on the fixed E20 native-latent cache."""

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from models.e2_lab_anchor import lab_to_rgb, rgb_to_lab
from models.e20_vae_edge import masked_mean, to_rgb
from models.e20_vae_fabric import FabricModulator, lock_rgb, moments, normalized_lab, safe_interior
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import load_lpips
from tools.e2_fft_experiment import read, sha, write


WEIGHTS = dict(rgb=0.20, lpips=0.50, band=0.30, color=0.15, identity=2.0)
EXPECTED_SPLITS = dict(train=128, select=32, dev=246, palette=24)
FEATURE_SHAPES = [[512, 64, 48], [256, 256, 192], [128, 512, 384]]
STEPS, CHECKPOINT_EVERY = 1000, 250
ARMS = ('blind', 'fabric')
SEED = 42


@dataclass(frozen=True)
class Example:
    latent: torch.Tensor
    standard: torch.Tensor
    swatch: torch.Tensor
    safe: torch.Tensor
    target: torch.Tensor

    def to(self, device):
        return Example(self.latent.to(device), self.standard.to(device), self.swatch.to(device),
                       self.safe.to(device), self.target.to(device))


@torch.no_grad()
def standard_decode(vae, latent):
    return to_rgb(vae.decode(latent, return_dict=False)[0])


def swatch_tensor(path):
    with Image.open(path) as image:
        resized = image.convert('RGB').resize((128, 128), Image.Resampling.BILINEAR)
    return data.rgb_tensor(resized)[None]


def load_example(args, vae, pair, source, digest):
    parent, case = args.cache, pair['case_id']
    latent_path = data.latent_path(parent, source, pair)
    if source == 'gen':
        record = read(parent / 'capture' / f'{case}.json')
        if (record['latent_sha256'] != sha(latent_path) or record['seed'] != pair['seed']
                or record['b_enabled'] or record['ddim_steps'] != 50):
            raise ValueError(f'Unexpected frozen S0 latent capture for {case}.')
    latent = data.cached_latent(parent, pair, source, digest).to(vae.decoder.conv_out.weight)
    reference = parent / 'references' / f'{pair["reference_case"]}.png'
    target_path = parent / 'bf_inputs' / pair['gt']
    data.check_rgb_source(reference, pair['reference_hashes']['original'])
    data.check_rgb_source(target_path, pair['input_sha256']['gt'])
    data.check_rgb_source(parent / 'masks' / f'{pair["mask_case"]}.png', pair['mask_sha256'])
    return Example(latent, standard_decode(vae, latent), swatch_tensor(reference).to(latent.device),
                   torch.from_numpy(safe_interior(data.get_mask(parent, pair)))[None, None].to(latent.device),
                   data.rgb_tensor(data.rgb(target_path))[None].to(latent.device))


class FabricLoss(nn.Module):
    def __init__(self, lpips):
        super().__init__()
        self.lpips = lpips
        for sigma, size in ((1, 9), (4, 33)):
            kernel = cv2.getGaussianKernel(size, sigma, cv2.CV_32F).reshape(-1)
            self.register_buffer(f'g{sigma}', torch.from_numpy(kernel))

    @staticmethod
    def blur(light, kernel):
        radius = kernel.numel() // 2
        x = F.conv2d(F.pad(light, (radius, radius, 0, 0), mode='reflect'), kernel.view(1, 1, 1, -1))
        return F.conv2d(F.pad(x, (0, 0, radius, radius), mode='reflect'), kernel.view(1, 1, -1, 1))

    def band(self, light):
        return self.blur(light, self.g1) - self.blur(light, self.g4)

    def forward(self, result, candidate, example, target, swatch):
        safe = example.safe
        lab = normalized_lab(result)
        target_band = self.band(normalized_lab(target)[:, :1])
        cloth_stats = moments(lab, safe)
        swatch_stats = moments(normalized_lab(swatch))
        valid = safe.any(dim=(1, 2, 3)).float()
        terms = dict(
            rgb=masked_mean((result - target).abs(), safe).mean(),
            lpips=self.lpips(result * 2 - 1, target * 2 - 1).mean(),
            band=masked_mean((self.band(lab[:, :1]) - target_band).abs(), safe).mean(),
            color=(F.smooth_l1_loss(cloth_stats, swatch_stats, reduction='none').mean(1) * valid).mean(),
            identity=((candidate - example.standard).abs() * (1 - safe)).mean(),
        )
        return sum(WEIGHTS[name] * loss for name, loss in terms.items()), terms


def jitter(image, turn, brightness):
    lab = rgb_to_lab(image)
    a, b = lab[:, 1:2], lab[:, 2:3]
    c, s = math.cos(turn), math.sin(turn)
    return lab_to_rgb(torch.cat(((lab[:, :1] + brightness).clamp(0, 100), c * a - s * b,
                                 s * a + c * b), 1)).clamp(0, 1)


def training_targets(example, step, position):
    if position < 2:
        block, slot = divmod(2 * (step - 1) + position, 4)
        rng = random.Random(42001000 + block)
        if rng.randrange(4) == slot:
            turn, brightness = rng.uniform(-0.13, 0.13), rng.uniform(-4, 4)
            return (lock_rgb(jitter(example.target, turn, brightness), example.target, example.safe),
                    jitter(example.swatch, turn, brightness), True)
    return example.target, example.swatch, False


def prediction(vae, model, example, swatch, arm, *, shapes=None, use_middle=True):
    condition = torch.zeros_like(swatch) if arm == 'blind' else swatch
    candidate = model.candidate(vae, example.latent, condition, example.safe, shapes=shapes,
                                use_middle=use_middle)
    return lock_rgb(candidate, example.standard, example.safe), candidate


def qualify(args, vae, criterion, pairs, digest):
    torch.manual_seed(SEED)
    branch = FabricModulator().to(args.device)
    case = next(p for p in pairs if p['category'] == 'pants')
    example = load_example(args, vae, case, 'gen', digest)
    shapes, gradients = [], {}
    count = sum(p.numel() for p in branch.parameters())
    assert 1_000_000 <= count <= 2_000_000 and example.safe.max() == 1
    heads = (branch.middle.output, *(head.output for head in branch.high))
    for arm in ARMS:
        shapes.clear()
        result, candidate = prediction(vae, branch, example, example.swatch, arm, shapes=shapes)
        assert shapes == FEATURE_SHAPES, shapes
        assert torch.equal(result, example.standard) and torch.equal(candidate, example.standard)
        loss, terms = criterion(result, candidate, example, example.target, example.swatch)
        grads = torch.autograd.grad(loss * 256, tuple(head.weight for head in heads))
        gradients[arm] = [float(g.norm() / 256) for g in grads]
        assert math.isfinite(float(loss.detach())) and all(math.isfinite(n) and n > 0 for n in gradients[arm]), gradients
        print('VAE_FABRIC_ZERO', arm, float(loss.detach()), {k: float(v.detach()) for k, v in terms.items()}, flush=True)
    with torch.no_grad():
        for head in heads:
            head.bias.fill_(0.03)
        result, candidate = prediction(vae, branch, example, example.swatch, 'fabric')
        changed = (result != example.standard).any(dim=1, keepdim=True)
        assert changed.any() and not (changed & (example.safe == 0)).any()
        unlocked = (candidate - example.standard).abs().masked_select((example.safe == 0).expand_as(candidate))
        assert unlocked.max() > 0
    assert all(not p.requires_grad and p.grad is None for p in vae.parameters())
    result = dict(passed=True, case=case['case_id'], trainable_parameters=count, feature_shapes=shapes,
                  zero_init_exact=True, zero_safe_outside_exact=True, gradient_norms=gradients,
                  raw_outside_max=float(unlocked.max()), nonzero_changed_pixels=int(changed.sum()),
                  manifest_sha256=digest, optimizer_updates=0)
    write(args.out / 'qualification.json', result)
    print('VAE_FABRIC_QUALIFIED', result, flush=True)


@torch.no_grad()
def validate(args, vae, criterion, branch, selected, arm, use_middle):
    branch.eval()
    rows = []
    for cached in selected:
        example = cached.to(args.device)
        result, candidate = prediction(vae, branch, example, example.swatch, arm, use_middle=use_middle)
        loss, terms = criterion(result, candidate, example, example.target, example.swatch)
        rows.append(dict(loss=float(loss), **{name: float(value) for name, value in terms.items()}))
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}


def fit(args, vae, criterion, train, selected, digest, arm):
    folder = args.out / 'training' / arm
    folder.mkdir(parents=True, exist_ok=True)
    use_middle = not args.high_only
    contract = dict(arm=arm, use_middle=use_middle, steps=args.steps, n_train=len(train), n_select=len(selected),
                    seed=SEED, manifest_sha256=digest, batch=4, real_per_step=2, generated_per_step=2,
                    weights=WEIGHTS, learning_rate=1e-4, terminal_lr=1e-5, weight_decay=1e-4,
                    reference_augmentation_fraction_real=0.25, band_training_scale='CIELAB L*/100',
                    identity_loss='unlocked candidate; exact output projection over frozen RGB',
                    model_sha256=sha(Path(__file__).resolve().parents[1] / 'models/e20_vae_fabric.py'),
                    trainer_sha256=sha(__file__))
    torch.manual_seed(SEED)
    model = FabricModulator().to(args.device)
    if not use_middle:
        model.middle.requires_grad_(False)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=256, growth_interval=100000)
    resume_path = folder / 'resume.pt'
    start, augmented, history = 0, 0, []
    if resume_path.is_file():
        state = torch.load(resume_path, map_location='cpu', weights_only=True)
        if state['contract'] != contract:
            raise ValueError(f'Training contract differs for {resume_path}.')
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, history, augmented = state['step'], state['history'], state['augmented']
        del state
    else:
        history.append(dict(step=0, metrics=validate(args, vae, criterion, model, selected, arm, use_middle)))
        data.atomic_torch(folder / 'step0000.pt', dict(weights=model.state_dict(), step=0, contract=contract))
    began = time.perf_counter()
    print('VAE_FABRIC_FIT', arm, 'starting_at', start, 'initial_validation', history[0], flush=True)
    for step in range(start + 1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * (step - 1) / (args.steps - 1)))
        chosen = random.Random(420000 + step).sample(train, 4)
        micro_losses = []
        for position, options in enumerate(chosen):
            example = options[int(position >= 2)].to(args.device)
            target, swatch, changed = training_targets(example, step, position)
            augmented += int(changed)
            result, candidate = prediction(vae, model, example, swatch, arm, use_middle=use_middle)
            loss, _ = criterion(result, candidate, example, target, swatch)
            scaler.scale(loss / 4).backward()
            micro_losses.append(loss.detach())
            del result, candidate, loss, _
        previous = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous:
            raise RuntimeError(f'Gradient overflow at {arm} step {step}; no update was applied.')
        if step in (1, 10) or step % 50 == 0:
            value = float(torch.stack(micro_losses).mean())
            assert math.isfinite(value)
            print('VAE_FABRIC_TRAIN', arm, step, round(value, 8), round(time.perf_counter() - began, 2),
                  'peak_gib', round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
        if step % CHECKPOINT_EVERY == 0 or step == args.steps:
            metrics = validate(args, vae, criterion, model, selected, arm, use_middle)
            history.append(dict(step=step, metrics=metrics))
            payload = dict(weights=model.state_dict(), step=step, contract=contract)
            data.atomic_torch(folder / f'step{step:04}.pt', payload)
            data.atomic_torch(resume_path, dict(payload, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                               history=history, augmented=augmented))
            write(folder / 'validation.json', history)
            print('VAE_FABRIC_VALIDATE', arm, step, metrics, flush=True)
    best = min(history, key=lambda r: (r['metrics']['loss'], r['step']))
    assert all(p.grad is None for p in vae.parameters())
    write(folder / 'selection.json', dict(contract=contract, history=history, selected=best, augmented=augmented,
                                          updates=args.steps, vae_frozen=True, unet_forwards=0))
    print('VAE_FABRIC_SELECTED', arm, best, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('fit', 'score'))
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--vae', required=True, type=Path)
    parser.add_argument('--alexnet', required=True, type=Path)
    parser.add_argument('--inception', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--high-only', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available() or not args.device.startswith('cuda') or args.steps < 2:
        parser.error('Run the fixed single-GPU protocol on usable CUDA with at least two updates.')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    path = args.cache / 'manifest.json'
    manifest, digest = read(path), sha(path)
    baseline = read(args.cache / 'vae_edge_v11_580_full_scores.json')
    assert digest == baseline['manifest_sha256'] and manifest['e20_sha256'] == data.E20_SHA
    assert manifest['splits'] == EXPECTED_SPLITS and manifest['seed'] == SEED
    vae = data.load_vae(args.vae, args.device, torch.float16)
    metric = load_lpips(args.alexnet, args.device)
    if args.action == 'score':
        if args.inception is None:
            parser.error('--inception is required for score')
        from tools.e20_vae_fabric_score import evaluate

        evaluate(args, vae, metric, manifest, digest, baseline)
        return
    groups = {split: [p for p in manifest['pairs'] if p['split'] == split] for split in EXPECTED_SPLITS}
    criterion = FabricLoss(metric).to(args.device)
    qualify(args, vae, criterion, groups['select'], digest)
    train = [tuple(load_example(args, vae, p, source, digest).to('cpu') for source in ('real', 'gen'))
             for p in groups['train']]
    selected = [load_example(args, vae, p, 'gen', digest).to('cpu') for p in groups['select']]
    print('VAE_FABRIC_REUSED', len(train), len(selected), 'zero_new_sampling', flush=True)
    for arm in ARMS:
        fit(args, vae, criterion, train, selected, digest, arm)


if __name__ == '__main__':
    main()
