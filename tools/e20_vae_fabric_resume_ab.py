"""Compare two 250-update continuations of the frozen-latent E20 fabric decoder."""

import argparse
from collections import Counter
from hashlib import sha256
import math
import os
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from models.e20_vae_edge import masked_mean
from models.e20_vae_fabric import FabricModulator, normalized_lab, safe_interior
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import image_sha_rgb, load_lpips, show_tiles, summarize
from tools.e20_vae_fabric_run import (EXPECTED_SPLITS, FabricLoss, WEIGHTS, load_example,
                                     prediction, swatch_tensor, training_targets, validate)
from tools.e20_vae_fabric_score import load_inception, metrics, palette_preferences, pixels
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write


ARMS = ('a', 'b')
START, UPDATES, LR, PAIR_WEIGHT = 1000, 250, 1e-5, 0.10
MIN_TEXTURE_GAP = 0.002
START_SHA = '4d04341c34a60c11327c778608921f469b09fe4af14d73efab65394d19abf6b9'
CONTRASTS = [(arm, 'start') for arm in ARMS] + [('b', 'a')]


def texture_signature(rgb, support=None):
    """Position-independent L* variation in two directions at two pixel spacings."""
    light = normalized_lab(rgb)[:, :1]
    valid = torch.ones_like(light, dtype=torch.bool) if support is None else support
    responses = []
    for stride in (2, 6):
        for axis in (-1, -2):
            x = light.transpose(axis, -1)
            v = valid.transpose(axis, -1)
            interior = v[..., stride:-stride] & v[..., :-2 * stride] & v[..., 2 * stride:]
            high = x[..., stride:-stride] - (x[..., :-2 * stride] + x[..., 2 * stride:]) * 0.5
            responses.append((masked_mean(high.square(), interior) + 1e-8).sqrt())
    return torch.stack(responses, dim=1)


def luminance_order(image):
    light = cv2.cvtColor(image.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    return np.argsort(light.ravel(), kind='stable')


def same_palette(anchor, donor):
    """Rearrange complete RGB pixels according to the luminance ranks of a real donor."""
    original, donor_rgb = pixels(anchor), pixels(donor)
    source = original.reshape(-1, 3)
    matched = np.empty_like(source)
    matched[luminance_order(donor_rgb)] = source[luminance_order(original)]
    image = matched.reshape(original.shape)
    return data.rgb_tensor(image)[None].to(anchor.device)


def training_pairs(cache, rows):
    refs = [swatch_tensor(cache / 'references' / f'{p["reference_case"]}.png') for p in rows]
    stats = texture_signature(torch.cat(refs))
    controls, descriptors = {}, []
    for i, row in enumerate(rows):
        if (safe_interior(data.get_mask(cache, row)) == 1).sum() < 256:
            continue
        dist = (stats - stats[i]).abs().mean(1)
        candidates = [j for j in dist.argsort(descending=True, stable=True).tolist()
                      if j != i and rows[j]['category'] == row['category'] and stats[j].mean() > 0.002][:4]
        if not candidates:
            continue
        candidates_rgb = [same_palette(refs[i], refs[j]) for j in candidates]
        responses = texture_signature(torch.cat(candidates_rgb)) - stats[i]
        largest = int(responses.abs().mean(1).argmax())
        target = responses[largest:largest + 1]
        if float(target.abs().mean()) < MIN_TEXTURE_GAP:
            continue
        candidate = candidates_rgb[largest]
        donor = rows[candidates[largest]]
        controls[i] = (candidate, target)
        descriptors.append(dict(anchor=row['case_id'], donor=donor['case_id'], category=row['category'],
                                swatch_rgb_sha256=image_sha_rgb(pixels(candidate)), target=target[0].tolist()))
    return controls, descriptors


def same_color_loss(vae, model, example, output, control):
    replacement, target = control
    swapped, _ = prediction(vae, model, example, replacement.to(output.device), 'fabric')
    support = example.safe >= 1
    response = texture_signature(swapped, support) - texture_signature(output, support)
    return F.l1_loss(response, target.to(output.device))


def load_start(args, digest):
    folder = args.base / 'training/fabric'
    checkpoint = folder / 'step1000.pt'
    if sha(checkpoint) != START_SHA:
        raise ValueError('The step 1000 fabric checkpoint does not match the scored baseline.')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    resume = torch.load(folder / 'resume.pt', map_location='cpu', weights_only=True)
    contract = dict(arm='fabric', manifest_sha256=digest, weights=WEIGHTS, use_middle=True)
    assert saved['step'] == resume['step'] == START and saved['contract'] == resume['contract']
    assert all(saved['contract'][k] == v for k, v in contract.items())
    assert all(torch.equal(value, resume['weights'][name]) for name, value in saved['weights'].items())
    return resume


def branch(weights, device):
    model = FabricModulator().to(device)
    model.load_state_dict(weights, strict=True)
    return model


def qualify(args, vae, anchors, train, controls, base_rows, start, digest):
    model = branch(start['weights'], args.device).eval()
    with torch.no_grad():
        for row in anchors:
            example = load_example(args, vae, row, 'gen', digest)
            output, _ = prediction(vae, model, example, example.swatch, 'fabric')
            assert image_sha_rgb(pixels(example.standard)) == base_rows[row['case_id']]['rgb_sha256']['standard']
            assert image_sha_rgb(pixels(output)) == base_rows[row['case_id']]['rgb_sha256']['fabric']
    probe = max(controls, key=lambda i: float(controls[i][1].abs().mean()))
    example = train[probe][1].to(args.device)
    with torch.enable_grad():
        output, _ = prediction(vae, model, example, example.swatch, 'fabric')
        cost = same_color_loss(vae, model, example, output, controls[probe])
        grads = torch.autograd.grad(cost * 256, tuple(model.encoder.parameters()))
        norm = math.sqrt(sum(float(g.float().square().sum()) for g in grads)) / 256
    value = float(cost.detach())
    assert math.isfinite(value) and math.isfinite(norm) and norm > 0
    assert all(not p.requires_grad and p.grad is None for p in vae.parameters())
    result = dict(passed=True, baseline_pixels_exact=len(anchors), same_color_pairs=len(controls),
                  texture_loss=value, encoder_gradient_norm=norm, manifest_sha256=digest)
    write(args.out / 'qualification.json', result)
    print('FABRIC_RESUME_QUALIFIED', result, flush=True)


def train_arm(args, vae, criterion, train, selected, controls, start, initial, digest, arm):
    folder = args.out / 'training' / arm
    resume_path = folder / 'resume.pt'
    draw = [random.Random(420000 + step).sample(range(len(train)), 4)
            for step in range(START + 1, START + UPDATES + 1)]
    contract = dict(arm=arm, start=START, updates=UPDATES, start_sha256=START_SHA, manifest_sha256=digest,
                    training_sha256=sha(Path(__file__)), original_weights=WEIGHTS, paired_weight=PAIR_WEIGHT if arm == 'b' else 0,
                    learning_rate=LR, original_optimizer=True, sample_order_sha256=sha256(repr(draw).encode()).hexdigest())
    model = branch(start['weights'], args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', init_scale=256, growth_interval=100000)
    state = torch.load(resume_path, map_location='cpu', weights_only=True) if resume_path.is_file() else start
    if resume_path.is_file():
        assert state['contract'] == contract
        model.load_state_dict(state['weights'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    optimizer.param_groups[0]['lr'] = LR
    scaler.load_state_dict(state['scaler'])
    history = state['history'] if state is not start else [dict(step=START, metrics=initial)]
    completed, paired = state['step'], state.get('paired_updates', 0)
    for step in range(completed + 1, START + UPDATES + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        chosen = draw[step - START - 1]
        pair_position = next((p for p in (2, 3) if chosen[p] in controls), None) if arm == 'b' else None
        original, pair_cost = [], None
        for position, i in enumerate(chosen):
            example = train[i][int(position >= 2)].to(args.device)
            target, swatch, _ = training_targets(example, step, position)
            result, candidate = prediction(vae, model, example, swatch, 'fabric')
            base_loss, _ = criterion(result, candidate, example, target, swatch)
            original.append(base_loss.detach())
            loss = base_loss / len(chosen)
            if position == pair_position:
                pair_loss = same_color_loss(vae, model, example, result, controls[i])
                loss = loss + PAIR_WEIGHT * pair_loss
                pair_cost = pair_loss.detach()
                paired += 1
            scaler.scale(loss).backward()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            raise RuntimeError(f'Gradient overflow at {arm} step {step}.')
        if (step - START) % 25 == 0 or step == START + 1:
            value = float(torch.stack(original).mean())
            assert math.isfinite(value)
            print('FABRIC_RESUME_STEP', arm, step, value, None if pair_cost is None else float(pair_cost), paired, flush=True)
        if (step - START) % 125 == 0:
            history.append(dict(step=step, metrics=validate(args, vae, criterion, model, selected, arm='fabric', use_middle=True)))
            payload = dict(weights=model.state_dict(), contract=contract, step=step)
            data.atomic_torch(folder / f'step{step:04}.pt', payload)
            data.atomic_torch(resume_path, dict(payload, optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                               history=history, paired_updates=paired))
    if arm == 'b':
        assert paired > 0
    assert all(p.grad is None for p in vae.parameters())
    report = dict(contract=contract, history=history, updates=UPDATES, paired_updates=paired,
                  checkpoint_sha256=sha(folder / 'step1250.pt'), unet_forwards=0, vae_frozen=True)
    write(folder / 'result.json', report)
    print('FABRIC_RESUME_TRAINED', arm, UPDATES, paired, flush=True)
    return model.eval().requires_grad_(False), report


def render(vae, model, example, swatch):
    image, _ = prediction(vae, model, example, swatch, 'fabric')
    assert torch.equal(image.masked_select(example.safe == 0), example.standard.masked_select(example.safe == 0))
    return image


def response_stats(target, actual):
    energy = float(target.square().sum())
    return dict(target_l1=float(target.abs().mean()), response_l1=float(actual.abs().mean()),
                response_error=float((actual - target).abs().mean()),
                aligned_fraction=float((target * actual).sum()) / energy if energy > 1e-12 else None)


def score_palette(args, vae, pairs, models, digest):
    prior = read(args.base / 'evaluation/palette.json')
    anchors = [p for p in pairs if p['endpoint'] == 'original']
    donors = {p['source_case']: p for p in pairs if p['endpoint'] == 'swap'}
    rows = {}
    for anchor in anchors:
        case = anchor['source_case']
        original, swapped = (load_example(args, vae, item, 'gen', digest) for item in (anchor, donors[case]))
        r0, r1 = (np.asarray(anchor[k])[1:] for k in ('source_swatch_lab', 'other_swatch_lab'))
        mask = data.get_mask(args.cache, anchor)
        color = {k: prior['per_pair'][case]['scores'][v] for k, v in (('standard', 'standard'), ('start', 'fabric'))}
        same = same_palette(original.swatch, swapped.swatch)
        target = texture_signature(same) - texture_signature(original.swatch)
        support = original.safe >= 1
        valid = int(support.sum()) >= 256 and float(target.abs().mean()) >= MIN_TEXTURE_GAP
        texture, tiles = {}, {}
        for arm, model in models.items():
            p = render(vae, model, original, original.swatch)
            if arm == 'start':
                assert abs(palette_preferences(pixels(p), mask, r0, r1) - color[arm]['original']) < 1e-8
            if arm in ARMS:
                q = render(vae, model, swapped, swapped.swatch)
                before, after = palette_preferences(pixels(p), mask, r0, r1), palette_preferences(pixels(q), mask, r1, r0)
                color[arm] = dict(original=before, swap=after, margin=(before + after) / 2, both=before > 0 and after > 0)
            matched = render(vae, model, original, same)
            actual = texture_signature(matched, support) - texture_signature(p, support)
            texture[arm] = response_stats(target, actual) if valid else None
            tiles[f'{arm} original'] = pixels(p)
            tiles[f'{arm} same-color swap'] = pixels(matched)
        show_tiles(args.out / 'evaluation/visuals' / f'{case}.png', tiles, (0, 0, *data.SIZE), 1)
        rows[case] = dict(category=anchor['category'], palette=color, texture=texture, same_color_eligible=valid,
                          same_color_target=target[0].tolist(), same_color_reference_sha256=image_sha_rgb(pixels(same)))
    assert len(rows) == 12
    groups = {}
    for group in ('all', *data.CATEGORIES):
        subset = [r for r in rows.values() if group == 'all' or group == r['category']]
        per_arm = {}
        for arm in ('standard', 'start', *ARMS):
            color = [r['palette'][arm] for r in subset]
            values = [r['texture'][arm] for r in subset if r['same_color_eligible'] and arm in models]
            per_arm[arm] = dict(success=sum(x['both'] for x in color), delta_p=float(np.mean([x['margin'] for x in color])),
                                texture_pairs=len(values), **{k: float(np.mean([x[k] for x in values]))
                                for k in ('response_error', 'response_l1', 'aligned_fraction') if values})
        groups[group] = per_arm
    result = dict(pairs=len(rows), groups=groups, per_pair=rows)
    write(args.out / 'evaluation/palette.json', result)
    return result


@torch.inference_mode()
def score(args, vae, lpips, cohort, palette_rows, models, trained, prior, digest):
    out = args.out / 'evaluation'
    inception = load_inception(args.inception, args.device)
    ids = [p['case_id'] for p in cohort]
    with np.load(args.base / 'evaluation/pool3.npz') as archive:
        assert ids == archive['case_id'].tolist()
        features = dict(gt=archive['gt'], standard=archive['standard'], start=archive['fabric'])
    rows, batches, extra = [], {a: [] for a in ARMS}, {a: [] for a in ARMS}
    for index, row in enumerate(cohort, 1):
        case = row['case_id']
        example = load_example(args, vae, row, 'gen', digest)
        saved = prior[case]
        images = {'standard': pixels(example.standard)}
        assert image_sha_rgb(images['standard']) == saved['rgb_sha256']['standard']
        for arm in ARMS:
            frame = pixels(render(vae, models[arm], example, example.swatch))
            images[arm] = frame
            path = out / 'images' / arm / f'{case}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(frame).save(path)
            batches[arm].append(frame)
        target = data.rgb(args.cache / 'bf_inputs' / row['gt'])
        safe = example.safe[0, 0].cpu().numpy()
        scores = metrics(images, target, data.get_mask(args.cache, row), safe, example.swatch, lpips, args.device)
        scores['standard'], scores['start'] = (saved['scores'][k] for k in ('standard', 'fabric'))
        hashes = {'standard': saved['rgb_sha256']['standard'], 'start': saved['rgb_sha256']['fabric']}
        hashes.update({a: image_sha_rgb(images[a]) for a in ARMS})
        rows.append(dict(case_id=case, category=row['category'], scores=scores, rgb_sha256=hashes,
                         latent_sha256=saved['latent_sha256']))
        if index % 8 == 0 or index == len(cohort):
            for arm, frames in batches.items():
                tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous().to(args.device).float() / 255
                extra[arm].append(inception(tensor)[0].flatten(1).cpu().numpy())
                frames.clear()
        if index % 32 == 0 or index == len(cohort):
            print('FABRIC_RESUME_SCORED', index, len(cohort), flush=True)
    features.update({a: np.concatenate(value) for a, value in extra.items()})
    assert len(rows) == 246 and all(x.shape == (246, 2048) and np.isfinite(x).all() for x in features.values())
    groups = summarize(rows, CONTRASTS)
    classes = np.asarray([row['category'] for row in rows])
    for name, group in groups.items():
        keep = np.ones(len(rows), dtype=bool) if name == 'all' else classes == name
        fids = _fids(features['gt'][keep], {k: v[keep] for k, v in features.items() if k != 'gt'})
        for arm, value in fids.items():
            group[arm]['fid'] = value
        for a, b in CONTRASTS:
            group[f'{a}_minus_{b}']['fid'] = {k: fids[a][k] - fids[b][k] for k in ('fid', 'mean_term', 'covariance_term')}
    for key, old in (('standard', 'standard'), ('start', 'fabric')):
        old_fid = read(args.base / 'evaluation/scores.json')['groups']['all'][old]['fid']['fid']
        assert abs(groups['all'][key]['fid']['fid'] - old_fid) < 1e-8
    write(out / 'per_pair.json', rows)
    np.savez_compressed(out / 'pool3.npz', case_id=np.asarray(ids), **features)
    palette = score_palette(args, vae, palette_rows, models, digest)
    baseline = groups['all']['start']
    assessment = {}
    for arm in ARMS:
        report = groups['all'][arm]
        assessment[arm] = dict(lpips_down=report['lpips']['mean'] < baseline['lpips']['mean'],
                               fid_down=report['fid']['fid'] < baseline['fid']['fid'],
                               band_down=report['band_mae']['mean'] < baseline['band_mae']['mean'],
                               ssim_held=report['ssim']['mean'] >= baseline['ssim']['mean'],
                               photo_f1_held=report['contour_f1_photo']['mean'] >= baseline['contour_f1_photo']['mean'],
                               support_exact=report['outside_changed']['mean'] == 0)
    write(out / 'scores.json', dict(pairs=len(rows), groups=groups, assessment=assessment, palette_pairs=palette['pairs'],
                                   training={k: trained[k]['checkpoint_sha256'] for k in ARMS},
                                   manifest_sha256=digest, unet_forwards=0, historical_baselines_reused=True))
    print('FABRIC_RESUME_COMPLETE', len(rows), palette['pairs'], assessment, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'base', 'out', 'vae', 'alexnet', 'inception'):
        parser.add_argument(f'--{key}', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest_path = args.cache / 'manifest.json'
    manifest, digest = read(manifest_path), sha(manifest_path)
    original = read(args.base / 'evaluation/scores.json')
    assert original['manifest_sha256'] == digest and manifest['e20_sha256'] == data.E20_SHA
    assert manifest['splits'] == EXPECTED_SPLITS and manifest['seed'] == 42
    groups = {k: [p for p in manifest['pairs'] if p['split'] == k] for k in EXPECTED_SPLITS}
    start = load_start(args, digest)
    prior = {r['case_id']: r for r in read(args.base / 'evaluation/per_pair.json')}
    controls, descriptions = training_pairs(args.cache, groups['train'])
    train_families = Counter(r['category'] for r in descriptions)
    assert set(train_families) == set(data.CATEGORIES)
    write(args.out / 'texture_pairs.json', dict(categories=dict(train_families), pairs=descriptions))
    print('FABRIC_RESUME_PAIRS', len(controls), dict(train_families), flush=True)
    vae = data.load_vae(args.vae, args.device, torch.float16)
    lpips = load_lpips(args.alexnet, args.device)
    criterion = FabricLoss(lpips).to(args.device)
    train = [tuple(load_example(args, vae, p, source, digest).to('cpu') for source in ('real', 'gen'))
             for p in groups['train']]
    selected = [load_example(args, vae, p, 'gen', digest).to('cpu') for p in groups['select']]
    examples = [next(p for p in groups['dev'] if p['category'] == c) for c in data.CATEGORIES]
    qualify(args, vae, examples, train, controls, prior, start, digest)
    initial = validate(args, vae, criterion, branch(start['weights'], args.device), selected, 'fabric', True)
    models, reports = {'start': branch(start['weights'], args.device).eval().requires_grad_(False)}, {}
    for arm in ARMS:
        models[arm], reports[arm] = train_arm(args, vae, criterion, train, selected, controls, start, initial, digest, arm)
    score(args, vae, lpips, groups['dev'], groups['palette'], models, reports, prior, digest)


if __name__ == '__main__':
    main()
