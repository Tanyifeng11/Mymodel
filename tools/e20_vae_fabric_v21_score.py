"""Score v2.1 with isolated checkpoint selection and paired, stratified intervals."""

from concurrent.futures import ThreadPoolExecutor
import os
import re

import cv2
import numpy as np
from PIL import Image
import torch

from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import DEEP_KERNEL, band, image_sha_rgb, show_tiles, summarize
from tools.e20_vae_fabric_run import load_example, prediction
from tools.e20_vae_fabric_score import metrics, palette_preferences, pixels, save_inspection
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, write


BOOTSTRAPS = 10000
PRIMARY = ('lpips', 'ssim', 'contour_f1_photo', 'iou_photo', 'band_mae', 'leak')


def palette_cases(args, vae, pairs, digest):
    entries = {p['source_case']: p for p in pairs if p['endpoint'] == 'swap'}
    assert len(entries) * 2 == len(pairs) == 96
    return [(p, load_example(args, vae, p, 'gen', digest).to('cpu'),
             load_example(args, vae, entries[p['source_case']], 'gen', digest).to('cpu'))
            for p in pairs if p['endpoint'] == 'original']


def decode(vae, model, example, arm, _mask=None):
    if model is None:
        return pixels(example.standard)
    result, _ = prediction(vae, model, example, example.swatch, 'blind' if arm == 'blind' else 'fabric',
                           use_middle=(arm != 'high_only'))
    outside = example.safe == 0
    assert torch.equal(result.masked_select(outside), example.standard.masked_select(outside))
    return pixels(result)


def palette_stats(rows, arms):
    return {arm: dict(n=len(rows), success=sum(row['scores'][arm]['both'] for row in rows),
                      delta_p=float(np.mean([row['scores'][arm]['delta_p'] for row in rows]))) for arm in arms}


@torch.inference_mode()
def palette_evaluate(args, vae, swaps, models, folder=None, *, frame_decoder=decode):
    results = []
    for p, first_cpu, second_cpu in swaps:
        mask = data.get_mask(args.run, p)
        r0, r1 = (np.asarray(p[k])[1:] for k in ('source_swatch_lab', 'other_swatch_lab'))
        first, second = first_cpu.to(args.device), second_cpu.to(args.device)
        row, panel = {}, {}
        for arm, model in models.items():
            x = frame_decoder(vae, model, first, arm, mask)
            y = frame_decoder(vae, model, second, arm, mask)
            before = palette_preferences(x, mask, r0, r1)
            after = palette_preferences(y, mask, r1, r0)
            row[arm] = dict(original=before, swapped=after, delta_p=(before + after) / 2, both=before > 0 and after > 0)
            panel[f'{arm} original'], panel[f'{arm} swapped'] = x, y
        if folder is not None:
            show_tiles(folder / 'visuals/palette' / f'{p["source_case"]}.png', panel, (0, 0, *data.SIZE), 1)
        results.append(dict(case_id=p['source_case'], category=p['category'], donor_case=p['donor_case'],
                            lab_gap=p['swatch_lab_gap'], scenarios=p['scenarios'], scores=row))
    groups = {category: palette_stats([r for r in results if category == 'all' or r['category'] == category], models)
              for category in ('all', *data.CATEGORIES)}
    return dict(pairs=len(results), groups=groups, per_pair=results, delta_p_space='CIELAB a*b*')


def select_key(row, baseline):
    current = row['metrics']
    stable = (current['contour_f1_photo'] >= baseline['contour_f1_photo'] - .003,
              current['iou_photo'] >= baseline['iou_photo'] - .001,
              current['palette']['success'] >= baseline['palette']['success'],
              current['palette']['delta_p'] >= baseline['palette']['delta_p'])
    signals = [('lpips', -1), ('fid', -1), ('band_mae', -1), ('ssim', 1), ('contour_f1_photo', 1)]
    improvements = [sign * (current[k] - baseline[k]) / max(abs(baseline[k]), 1e-8) for k, sign in signals]
    improvements.append((current['palette']['delta_p'] - baseline['palette']['delta_p']) /
                        max(1, abs(baseline['palette']['delta_p'])))
    return sum(stable), float(np.mean(improvements)), -row['step']


def extraction(model, images, device):
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device).float() / 255
    return model(x)[0].flatten(1).cpu().numpy()


def point_values(rows, key, arm):
    found = [r['scores'][arm][key] for r in rows if r['scores'][arm][key] is not None]
    return float(np.mean(found))


def fid_intervals(features, categories, comparisons):
    # Work in sample space, collapsing bootstrap duplicates into exact frequency weights.
    gt = features['gt'].astype(np.float64)
    arms = dict.fromkeys(arm for pair in comparisons for arm in pair)
    target_gram = gt @ gt.T
    covariances = {}
    for arm in arms:
        generated = features[arm].astype(np.float64)
        difference = generated - gt
        covariances[arm] = (generated @ generated.T, generated @ gt.T, difference @ difference.T)
    labels = np.asarray(categories)
    strata = [np.flatnonzero(labels == key) for key in sorted(set(categories))]
    rng = np.random.default_rng(42)
    indices = np.concatenate([rng.choice(s, size=(BOOTSTRAPS, len(s)), replace=True) for s in strata], 1)

    def sample(batch):
        values = []
        for selection in batch:
            i, count = np.unique(selection, return_counts=True)
            ix, n = np.ix_(i, i), len(selection)
            weight = count / n
            scale = np.sqrt(count[:, None] * count[None, :]) / (n - 1)
            g = target_gram[ix]
            trace_gt = (count @ g.diagonal() - n * (weight @ g @ weight)) / (n - 1)
            fids = {}
            for arm, (gen, cross, diff) in covariances.items():
                genotype, c = gen[ix], cross[ix]
                mean = weight @ diff[ix] @ weight
                trace = (count @ genotype.diagonal() - n * (weight @ genotype @ weight)) / (n - 1)
                center = c - (c @ weight)[:, None] - (weight @ c)[None, :] + weight @ c @ weight
                fids[arm] = mean + trace_gt + trace - 2 * np.linalg.svd(center * scale, compute_uv=False).sum()
            values.append([fids[a] - fids[b] for a, b in comparisons])
        return values

    exact = _fids(features['gt'], {arm: features[arm] for arm in arms})
    check = sample(np.arange(len(gt))[None])[0]
    assert np.allclose(check, [exact[a]['fid'] - exact[b]['fid'] for a, b in comparisons], atol=1e-9)
    blas_threads = int(os.environ.get('OPENBLAS_NUM_THREADS', '1'))
    workers = max(1, min(8, (os.cpu_count() or 1) // max(1, blas_threads)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = np.concatenate(list(pool.map(sample, np.array_split(indices, workers))), axis=0)
    intervals = np.quantile(result, (0.025, 0.975), axis=0)
    assert result.shape == (BOOTSTRAPS, len(comparisons))
    return {f'{a}_minus_{b}': intervals[:, i].tolist() for i, (a, b) in enumerate(comparisons)}


def palette_intervals(palette, comparisons):
    groups = [[r for r in palette['per_pair'] if r['category'] == category] for category in data.CATEGORIES]
    outcome = {}
    for a, b in comparisons:
        rng = np.random.default_rng(42)
        def interval(key):
            deltas = [[float(r['scores'][a][key]) - float(r['scores'][b][key]) for r in g] for g in groups]
            draws = sum(rng.choice(v, size=(BOOTSTRAPS, len(v))).sum(1) for v in deltas) / palette['pairs']
            return dict(mean=float(np.concatenate(deltas).mean()), ci95=np.quantile(draws, (.025, .975)).tolist())
        outcome[f'{a}_minus_{b}'] = {key: interval(key) for key in ('delta_p', 'both')}
    return outcome


def acceptance(groups, palette):
    group = groups['all']
    standard, blind, fabrics = (group[k] for k in ('standard', 'blind', 'fabric'))
    real_rms = groups['band_rms_target']
    observed_rms = fabrics['band_rms']['mean']
    mean = lambda arm, name: arm[name]['mean']
    fid = lambda arm: arm['fid']['fid']
    colors = palette['groups']['all']
    b0, b1 = (palette['comparisons'][key]['delta_p'] for key in ('fabric_minus_standard', 'fabric_minus_blind'))
    baseline_guards = dict(
        lpips=mean(fabrics, 'lpips') <= min(.171, .89 * mean(standard, 'lpips')),
        fid=fid(fabrics) <= min(43.5, fid(standard) - 6.5),
        pants_fid=fid(groups['pants']['fabric']) <= 48,
        ssim=mean(fabrics, 'ssim') >= .785,
        band=mean(fabrics, 'band_mae') <= min(3.05, .70 * mean(standard, 'band_mae')),
        rms=observed_rms <= real_rms and abs(observed_rms - real_rms) <= abs(mean(standard, 'band_rms') - real_rms),
        photo_f1=mean(fabrics, 'contour_f1_photo') >= .922,
        photo_iou=mean(fabrics, 'iou_photo') >= .971,
        leak=mean(fabrics, 'leak') == mean(standard, 'leak') and mean(fabrics, 'outside_changed') == 0,
        color_success=colors['fabric']['success'] >= colors['standard']['success'],
        delta_p=b0['mean'] >= 0 and b0['ci95'][1] >= 0,
    )
    net_guards = dict(
        fid=fid(fabrics) < fid(blind),
        pants_fid=fid(groups['pants']['fabric']) < fid(groups['pants']['blind']),
        lpips=mean(fabrics, 'lpips') <= mean(blind, 'lpips'),
        ssim=mean(fabrics, 'ssim') >= mean(blind, 'ssim'),
        band=mean(fabrics, 'band_mae') <= mean(blind, 'band_mae'),
        photo_f1=mean(fabrics, 'contour_f1_photo') >= mean(blind, 'contour_f1_photo'),
        photo_iou=mean(fabrics, 'iou_photo') >= mean(blind, 'iou_photo'),
        leak=mean(fabrics, 'leak') <= mean(blind, 'leak'),
        delta_p=b1['ci95'][0] > 0,
    )
    return dict(versus_standard=baseline_guards, versus_blind=net_guards,
                fid_net_target_1=fid(blind) - fid(fabrics) >= 1,
                run2_numeric_pass=all(baseline_guards.values()) and all(net_guards.values()),
                visual_review_required=True)


@torch.inference_mode()
def evaluate(args, vae, models, pairs, swaps, baseline, *, phase, frame_decoder=decode,
             output_dir=None, write_images=True, write_visuals=True, require_archived_baseline=True):
    assert all(p['split'] == ('select' if phase == 'select' else 'dev') for p, _ in pairs)
    arms = {'standard': None, **models}
    folder = None if phase == 'select' else output_dir or args.run / ('evaluation' if phase == 'dev' else 'ablation')
    final = folder is not None
    review = {'pants_153260240', 'pants_157733204', 'pants_165282261'}
    if final and write_visuals:
        for category in data.CATEGORIES:
            striped = [p['case_id'] for p, _ in pairs if p['category'] == category
                       and re.search(r'\b(?:stripe[sd]?|pinstripe[sd]?)\b', p['caption'].lower())]
            review.update(striped[:2])
    prior = ({r['case_id']: r for r in read(args.run.parent / 'vae_edge_v11_580_full_per_pair.json')}
             if final and require_archived_baseline else None)
    rows, buffers, extracted = [], {a: [] for a in ('gt', *arms)}, {a: [] for a in ('gt', *arms)}
    for index, (p, cached) in enumerate(pairs, 1):
        case = p['case_id']
        example = cached.to(args.device)
        gt = data.rgb(args.run / 'bf_inputs' / p['gt'])
        mask = data.get_mask(args.run, p)
        frames = {arm: frame_decoder(vae, model, example, arm, mask) for arm, model in arms.items()}
        deep = cv2.erode(mask.astype(np.uint8), DEEP_KERNEL).astype(bool)
        safe = example.safe[0, 0].cpu().numpy()
        observed = metrics(frames, gt, mask, safe, example.swatch, args.lpips, args.device)
        rms = lambda im: float(np.sqrt(np.mean(np.square(band(im)[deep])))) if deep.sum() >= 256 else None
        for arm, frame in frames.items():
            observed[arm]['band_rms'] = rms(frame)
            buffers[arm].append(frame)
        buffers['gt'].append(np.asarray(gt))
        rows.append(dict(case_id=case, category=p['category'], scores=observed, true_band_rms=rms(np.asarray(gt)),
                         rgb_sha256={arm: image_sha_rgb(frame) for arm, frame in frames.items()}))
        if final:
            if prior is not None:
                assert rows[-1]['rgb_sha256']['standard'] == prior[case]['rgb_sha256']['standard']
            if write_images:
                for arm in models:
                    target = folder / 'images' / arm / f'{case}.png'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(frames[arm]).save(target)
            if write_visuals and case in review:
                last = next(reversed(models))
                save_inspection(folder / 'visuals', p, {'real': np.asarray(gt), **frames}, observed[last], safe)
        if index % 8 == 0 or index == len(pairs):
            for arm, batch in buffers.items():
                extracted[arm].append(extraction(args.feature_model, batch, args.device))
                batch.clear()
        if final and index % 48 == 0:
            print('FABRIC_V21_DEV_SCORED', phase, index, len(pairs), flush=True)
    features = {arm: np.concatenate(parts) for arm, parts in extracted.items()}
    assert all(v.shape == (len(rows), 2048) and np.isfinite(v).all() for v in features.values())
    palette = palette_evaluate(args, vae, swaps, arms, folder if write_visuals else None,
                               frame_decoder=frame_decoder)
    total_fid = _fids(features['gt'], {a: features[a] for a in arms})
    measured = {arm: dict(**{key: point_values(rows, key, arm) for key in PRIMARY}, fid=total_fid[arm]['fid'],
                          palette=palette['groups']['all'][arm]) for arm in arms}
    if not final:
        if baseline is None:
            return dict(summary=measured['standard'])
        for key in (*PRIMARY, 'fid'):
            assert abs(measured['standard'][key] - baseline['summary'][key]) < 1e-8
        return measured

    comparisons = [(a, 'standard') for a in models]
    if {'fabric', 'blind'} <= models.keys():
        comparisons.append(('fabric', 'blind'))
    palette['comparisons'] = palette_intervals(palette, comparisons)
    groups = summarize(rows, comparisons)
    classes = np.asarray([r['category'] for r in rows])
    for group, result in groups.items():
        keep = np.ones(len(rows), bool) if group == 'all' else classes == group
        fs = {arm: f[keep] for arm, f in features.items()}
        fids = _fids(fs['gt'], {a: fs[a] for a in arms})
        ci = fid_intervals(fs, classes[keep].tolist(), comparisons) if group in ('all', 'pants') else {}
        for arm in arms:
            result[arm]['fid'] = fids[arm]
        for a, b in comparisons:
            key = f'{a}_minus_{b}'
            result[key]['fid'] = {k: fids[a][k] - fids[b][k] for k in ('fid', 'mean_term', 'covariance_term')}
            if key in ci:
                result[key]['fid']['ci95'] = ci[key]
    groups['band_rms_target'] = float(np.mean([r['true_band_rms'] for r in rows if r['true_band_rms'] is not None]))
    passed = acceptance(groups, palette) if phase == 'dev' and {'fabric', 'blind'} <= models.keys() else None
    write(folder / 'per_pair.json', rows)
    write(folder / 'palette.json', palette)
    np.savez_compressed(folder / 'pool3.npz', case_id=np.asarray([r['case_id'] for r in rows]), **features)
    write(folder / 'scores.json', dict(pairs=len(rows), palette_pairs=palette['pairs'], groups=groups, acceptance=passed,
                                       bootstrap_replicates=BOOTSTRAPS, visual_cases=sorted(review) if write_visuals else [],
                                       unet_forwards=0))
    print('FABRIC_V21_EVALUATED', phase, len(rows), palette['pairs'], passed, flush=True)
