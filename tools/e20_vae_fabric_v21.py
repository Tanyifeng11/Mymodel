"""Train and evaluate v2.1 on the verified frozen E20 latent cache."""

import argparse
from hashlib import sha256
import math
import os
from pathlib import Path
import random
import time

import cv2
import torch
from torch.nn import functional as F

from models.e2_lab_anchor import lab_to_rgb, rgb_to_lab
from models.e20_vae_edge import masked_mean
from models.e20_vae_fabric import FabricModulator, lock_rgb, moments
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import load_lpips
from tools.e20_vae_fabric_run import FabricLoss, load_example, prediction
from tools.e20_vae_fabric_score import load_inception
from tools.e20_vae_fabric_v21_score import evaluate, palette_cases, select_key
from tools.e2_fft_experiment import read, sha, write


STEPS, WARMUP, CHECKPOINT_EVERY = 4000, 200, 500
ARMS = ('blind', 'fabric', 'rgb_in', 'high_only')
WEIGHTS = dict(interior=0.20, lpips=0.50, band=0.30, color=0.25, identity=2.0)


class V21Loss(FabricLoss):
    def forward(self, result, candidate, example, target, swatch, generated, arm):
        safe = example.safe
        lab, truth = rgb_to_lab(result) / 100, rgb_to_lab(target) / 100
        if generated and arm != 'rgb_in':
            interior = (lab[:, :1] - truth[:, :1]).abs()
        else:
            interior = (result - target).abs()
        color = result.new_zeros(())
        if arm != 'blind':
            valid = safe.any(dim=(1, 2, 3)).float()
            cloth_stats = moments(lab, safe)
            reference_stats = moments(rgb_to_lab(swatch) / 100)
            color = (F.smooth_l1_loss(cloth_stats, reference_stats, reduction='none').mean(1) * valid).mean()
        terms = dict(
            interior=masked_mean(interior, safe).mean(),
            lpips=self.lpips(result * 2 - 1, target * 2 - 1).mean(),
            band=masked_mean((self.band(lab[:, :1]) - self.band(truth[:, :1])).abs(), safe).mean(),
            color=color,
            identity=masked_mean((candidate - example.standard).abs(), safe == 0).mean(),
        )
        return sum(WEIGHTS[key] * value for key, value in terms.items()), terms


def training_targets(example, step, position, arm):
    if position >= 2 or arm == 'blind':
        return example.target, example.swatch, False
    rng = random.Random(210042000 + 2 * (step - 1) + position)
    if rng.random() >= 0.35:
        return example.target, example.swatch, False
    shift = example.target.new_tensor([rng.uniform(-8, 8), rng.uniform(-16, 16), rng.uniform(-16, 16)])[None, :, None, None]
    target = lab_to_rgb(rgb_to_lab(example.target) + shift).clamp(0, 1)
    swatch = lab_to_rgb(rgb_to_lab(example.swatch) + shift).clamp(0, 1)
    return lock_rgb(target, example.target, example.safe), swatch, True


def batches(size):
    orders = [], []
    for source, order in enumerate(orders):
        epoch = 0
        while len(order) < 2 * STEPS:
            shuffled = list(range(size))
            random.Random(210001 + 2 * epoch + source).shuffle(shuffled)
            order.extend(shuffled)
            epoch += 1
    return [tuple(order[j] for order in orders for j in (i, i + 1)) for i in range(0, 2 * STEPS, 2)]


def learning_rate(step):
    if step <= WARMUP:
        return 1e-4 * step / WARMUP
    fraction = (step - WARMUP) / (STEPS - WARMUP)
    return 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * fraction))


def branch(arm, device):
    torch.manual_seed(42)
    model = FabricModulator().to(device)
    if arm == 'high_only':
        model.middle.requires_grad_(False)
    return model


def render(vae, model, example, swatch, arm):
    return prediction(vae, model, example, swatch, 'blind' if arm == 'blind' else 'fabric',
                      use_middle=(arm != 'high_only'))


def qualify(vae, criterion, train, device, out):
    real, generated = train[0][0].to(device), train[0][1].to(device)
    result = {}
    for arm in ('blind', 'fabric'):
        model = branch(arm, device)
        rendered, candidate = render(vae, model, generated, generated.swatch, arm)
        assert torch.equal(rendered, generated.standard) and torch.equal(candidate, generated.standard)
        loss, terms = criterion(rendered, candidate, generated, generated.target, generated.swatch, True, arm)
        heads = (model.middle.output.weight, *(head.output.weight for head in model.high))
        grads = torch.autograd.grad(loss * 256, heads)
        norms = [float(grad.float().norm() / 256) for grad in grads]
        assert all(math.isfinite(x) and x > 0 for x in norms), (arm, norms)
        loss_terms = {key: float(value.detach()) for key, value in terms.items()}
        assert all(math.isfinite(v) for v in loss_terms.values())
        if arm == 'blind':
            assert loss_terms['color'] == 0
        result[arm] = dict(zero_rgb_exact=True, gradient_norms=norms, terms=loss_terms)
        if arm == 'fabric':
            shifted = next(training_targets(real, i, 0, arm) for i in range(1, 32)
                           if training_targets(real, i, 0, arm)[-1])
            target, swatch, _ = shifted
            assert torch.equal(target.masked_select(real.safe == 0), real.target.masked_select(real.safe == 0))
            assert not torch.equal(real.swatch, swatch)
    assert all(not param.requires_grad and param.grad is None for param in vae.parameters())
    write(out / 'training_qualification.json', dict(passed=True, arms=result, vae_frozen=True))
    print('FABRIC_V21_TRAIN_QUALIFIED', result, flush=True)


def train_arm(args, vae, criterion, train, select, swaps, baseline, order, digest, arm):
    folder = args.run / 'training' / arm
    resume_path = folder / 'resume.pt'
    sha_order = sha256(repr(order).encode()).hexdigest()
    contract = dict(arm=arm, manifest_sha256=digest, updates=STEPS, seed=42, batch=4, real_per_batch=2,
                    warmup=WARMUP, learning_rates=[1e-4, 1e-5], weight_decay=1e-4, n_train=len(train),
                    n_select=len(select), sample_order_sha256=sha_order, weights=WEIGHTS,
                    code_sha256=sha(Path(__file__)), use_middle=arm != 'high_only',
                    color_augmentation=0 if arm == 'blind' else .35, selection_split='select')
    model = branch(arm, args.device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=256, growth_interval=100000)
    start, history, augmented = 0, [], 0
    if resume_path.is_file():
        state = torch.load(resume_path, map_location='cpu', weights_only=True)
        assert state['contract'] == contract
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, history, augmented = state['step'], state['history'], state['augmented']
        del state
    began = time.perf_counter()
    for step in range(start + 1, STEPS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = learning_rate(step)
        values = []
        for position, index in enumerate(order[step - 1]):
            generated = position >= 2
            example = train[index][int(generated)].to(args.device)
            target, swatch, changed = training_targets(example, step, position, arm)
            result, candidate = render(vae, model, example, swatch, arm)
            loss, _ = criterion(result, candidate, example, target, swatch, generated, arm)
            scaler.scale(loss / 4).backward()
            values.append(loss.detach())
            augmented += changed
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < old_scale:
            raise RuntimeError(f'Nonfinite {arm} gradient at step {step}; no update applied.')
        if step in (1, 10) or step % 100 == 0:
            current = float(torch.stack(values).mean())
            assert math.isfinite(current)
            print('FABRIC_V21_STEP', arm, step, current, learning_rate(step),
                  round(time.perf_counter() - began, 2), flush=True)
        if step % CHECKPOINT_EVERY == 0:
            stats = evaluate(args, vae, {arm: model.eval()}, select, swaps, baseline, phase='select')
            history.append(dict(step=step, metrics=stats[arm]))
            payload = dict(weights=model.state_dict(), step=step, contract=contract)
            data.atomic_torch(folder / f'step{step:04}.pt', payload)
            data.atomic_torch(resume_path, dict(payload, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                               history=history, augmented=augmented))
            write(folder / 'validation.json', history)
            print('FABRIC_V21_SELECT', arm, step, stats[arm], flush=True)
    assert len(history) == STEPS // CHECKPOINT_EVERY and all(p.grad is None for p in vae.parameters())
    best = max(history, key=lambda row: select_key(row, baseline['summary']))
    checkpoint = folder / f'step{best["step"]:04}.pt'
    report = dict(contract=contract, history=history, selected=best, checkpoint_sha256=sha(checkpoint), augmented=augmented,
                  updates=STEPS, e20_unet_forwards=0, vae_frozen=True, selection_uses_dev=False)
    write(folder / 'result.json', report)
    print('FABRIC_V21_TRAINED', arm, best['step'], flush=True)
    return load_selected(args, arm, digest)


def load_selected(args, arm, digest):
    folder = args.run / 'training' / arm
    result = read(folder / 'result.json')
    path = folder / f'step{result["selected"]["step"]:04}.pt'
    assert result['updates'] == STEPS and result['contract']['manifest_sha256'] == digest
    assert result['checkpoint_sha256'] == sha(path)
    model = branch(arm, args.device)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['weights'], strict=True)
    return model.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'vae', 'alexnet', 'inception'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--ablate', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args.cache = args.run
    manifest_path = args.run / 'manifest.json'
    manifest, digest = read(manifest_path), sha(manifest_path)
    check = read(args.run / 'cache_qualification.json')
    assert check['passed'] and check['manifest_sha256'] == digest and manifest['e20_sha256'] == data.E20_SHA
    rows = {key: [p for p in manifest['pairs'] if p['split'] == key] for key in manifest['splits']}
    assert len(rows['select']) == 128 and len(rows['dev']) == 246
    vae = data.load_vae(args.vae, args.device, torch.float16)
    args.lpips = load_lpips(args.alexnet, args.device)
    args.feature_model = load_inception(args.inception, args.device)
    criterion = V21Loss(args.lpips).to(args.device)
    if args.ablate:
        final = read(args.run / 'evaluation' / 'scores.json')
        assert final['acceptance']['run2_numeric_pass'], 'Complete and pass the main gate before ablations.'
    arms = ARMS[2:] if args.ablate else ARMS[:2]
    training_needed = any(not (args.run / 'training' / arm / 'result.json').is_file() for arm in arms)
    if training_needed:
        train = [tuple(load_example(args, vae, p, source, digest).to('cpu') for source in ('real', 'gen'))
                 for p in rows['train']]
        select = [(p, load_example(args, vae, p, 'gen', digest).to('cpu')) for p in rows['select']]
        swaps = palette_cases(args, vae, rows['select_palette'], digest)
        qualify(vae, criterion, train, args.device, args.run)
        baseline = evaluate(args, vae, {}, select, swaps, None, phase='select')
        assert baseline['summary']['palette']['n'] == 48
        order = batches(len(train))
    models = {}
    for arm in arms:
        if (args.run / 'training' / arm / 'result.json').is_file():
            models[arm] = load_selected(args, arm, digest)
        else:
            models[arm] = train_arm(args, vae, criterion, train, select, swaps, baseline, order, digest, arm)
    del criterion
    if training_needed:
        del train, select, swaps
    dev = [(p, load_example(args, vae, p, 'gen', digest).to('cpu')) for p in rows['dev']]
    swaps = palette_cases(args, vae, rows['dev_palette'], digest)
    evaluate(args, vae, models, dev, swaps, None, phase='ablation' if args.ablate else 'dev')


if __name__ == '__main__':
    main()
