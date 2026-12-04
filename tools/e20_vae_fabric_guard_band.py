"""Prepare and score two CPU-only corrections on the archived E20 fabric RGB outputs."""

import argparse
from collections import Counter
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.color import rgb2lab
import torch

from models.e20_vae_fabric import safe_interior
from tools import e20_vae_edge_data as data
from tools.e20_vae_chroma_restore import limit_to_gamut
from tools.e20_vae_edge_score import DEEP_KERNEL, image_sha_rgb, load_lpips, summarize
from tools.e20_vae_fabric_run import swatch_tensor
from tools.e20_vae_fabric_score import INCEPTION_SHA, load_inception, metrics
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write


ARMS = ('guard', 'guard_band')
BASELINES = ('standard', 'start', 'a', 'b')
CONTRASTS = [(arm, reference) for arm in ARMS for reference in ('start', 'b')]
HISTORICAL = 'same_color_resume_ab_20261204'
SMOKE_CASES = ('dress_167352008', 'outwear_37704638', 'pants_157733204', 'top_154267369')
CONFIG = dict(foreground_distance=18.0, foreground_rgb_mean=235.0, confidence_feather=[2.0, 8.0],
              deep_erosion_kernel=41, deep_feather=4.0, band_gaussian_sigmas=[1, 4], band_gain=1.0)


def background_rgb(image):
    return np.median(np.concatenate((image[0], image[-1], image[:, 0], image[:, -1])), axis=0)


def foreground_margin(image, background):
    x = image.astype(np.float32)
    distance = np.linalg.norm(x - background.astype(np.float32), axis=2)
    return np.maximum(distance - CONFIG['foreground_distance'], CONFIG['foreground_rgb_mean'] - x.mean(axis=2))


def protect_foreground(candidate, start, background, margin):
    # Preserve the start image on pixels whose RGB8 change would switch the foreground test.
    crosses = (foreground_margin(candidate, background) > 0) != (margin > 0)
    candidate[crosses] = start[crosses]
    assert np.array_equal(foreground_margin(candidate, background) > 0, margin > 0)
    return int(crosses.sum())


def corrections(start, continued, mask):
    safe = safe_interior(mask) > 0
    assert np.array_equal(start[~safe], continued[~safe]), 'Archived RGB differs outside its safe mask.'
    background = background_rgb(start)
    margin = foreground_margin(start, background)
    lo, hi = CONFIG['confidence_feather']
    confidence = ((margin - lo) / (hi - lo)).clip(0, 1) * safe
    rgb_delta = continued.astype(np.float32) - start
    guarded = np.rint(start + confidence[..., None] * rgb_delta).astype(np.uint8)
    fallback_guard = protect_foreground(guarded, start, background, margin)

    deep = cv2.erode(mask.astype(np.uint8), DEEP_KERNEL).astype(bool) & safe
    distance = distance_transform_edt(np.pad(deep, 1))[1:-1, 1:-1]
    gate = (distance / CONFIG['deep_feather']).clip(0, 1) * confidence
    lab_start = rgb2lab(start.astype(np.float64) / 255)
    lab_b = rgb2lab(continued.astype(np.float64) / 255)
    light = lab_b[..., 0] - lab_start[..., 0]
    band = cv2.GaussianBlur(light, (9, 9), 1) - cv2.GaussianBlur(light, (33, 33), 4)
    light_delta = gate * band * CONFIG['band_gain']
    active = np.abs(light_delta) > 1e-10
    banded = start.copy()
    limited = 0
    if active.any():
        delta = np.zeros((int(active.sum()), 3), dtype=np.float64)
        delta[:, 0] = light_delta[active]
        rgb, limited = limit_to_gamut(lab_start[active], delta)
        banded[active] = np.rint(rgb * 255).astype(np.uint8)
    fallback_band = protect_foreground(banded, start, background, margin)
    assert np.array_equal(guarded[~safe], start[~safe])
    assert np.array_equal(banded[~deep], start[~deep])
    images = dict(guard=guarded, guard_band=banded)
    audit = dict(safe_pixels=int(safe.sum()), deep_pixels=int(deep.sum()),
                 guard_threshold_reversions=fallback_guard, band_threshold_reversions=fallback_band,
                 band_gamut_limited=limited,
                 source_threshold_crossings=int(((foreground_margin(continued, background) > 0) != (margin > 0)).sum()),
                 changed_pixels={k: int(np.any(x != start, axis=2).sum()) for k, x in images.items()})
    return images, audit


def input_rows(args):
    manifest_path = args.cache / 'manifest.json'
    manifest = read(manifest_path)
    old = args.run / 'evaluation'
    scores, rows = read(old / 'scores.json'), read(old / 'per_pair.json')
    assert scores['manifest_sha256'] == sha(manifest_path)
    pairs = [p for p in manifest['pairs'] if p['split'] == 'dev']
    assert len(pairs) == len(rows) == scores['pairs'] == 246
    assert [p['case_id'] for p in pairs] == [r['case_id'] for r in rows]
    with np.load(old / 'pool3.npz') as features:
        assert features['case_id'].tolist() == [p['case_id'] for p in pairs]
        assert all(features[a].shape == (246, 2048) and np.isfinite(features[a]).all()
                   for a in ('gt', *BASELINES))
    return pairs, rows, scores


def frame(folder, case, expected):
    path = folder / f'{case}.png'
    with Image.open(path) as image:
        assert image.size == data.SIZE, path
        rgb = np.asarray(image.convert('RGB'))
    assert image_sha_rgb(rgb) == expected, path
    return rgb


def source_paths(args):
    return dict(standard=args.cache / 'evaluation/dev/images/standard',
                start=args.v2 / 'evaluation/images/fabric',
                a=args.run / 'evaluation/images/a', b=args.run / 'evaluation/images/b')


def palette_inputs(args):
    folder = args.run / 'evaluation'
    palette = read(folder / 'palette.json')
    assert palette['pairs'] == len(palette['per_pair']) == 12
    sheets = {}
    for case in palette['per_pair']:
        path = folder / 'visuals' / f'{case}.png'
        with Image.open(path) as image:
            assert image.size == (6 * data.SIZE[0], data.SIZE[1] + 22), path
            image.verify()
        sheets[case] = sha(path)
    return dict(pairs=12, fixed_latent_eligible=palette['groups']['all']['b']['texture_pairs'],
                palette_sha256=sha(folder / 'palette.json'), sheet_sha256=sheets)


def prepare(args, pairs, rows, scores):
    palette = palette_inputs(args)
    sources = source_paths(args)
    audit = []
    for p, saved in zip(pairs, rows):
        case = p['case_id']
        mask = data.get_mask(args.cache, p)
        data.check_rgb_source(args.cache / 'masks' / f'{p["mask_case"]}.png', p['mask_sha256'])
        data.check_rgb_source(args.cache / 'bf_inputs' / p['gt'], p['input_sha256']['gt'])
        data.check_rgb_source(args.cache / 'references' / f'{p["reference_case"]}.png', p['reference_hashes']['original'])
        frames = {k: frame(folder, case, saved['rgb_sha256'][k]) for k, folder in sources.items()}
        safe = safe_interior(mask) > 0
        assert all(np.array_equal(a[~safe], frames['start'][~safe]) for a in frames.values())
        images, details = corrections(frames['start'], frames['b'], mask)
        for arm, rgb in images.items():
            path = args.out / 'images' / arm / f'{case}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(path)
        audit.append(dict(case_id=case, category=p['category'], **details,
                          rgb_sha256={k: image_sha_rgb(v) for k, v in images.items()}))
        if len(audit) % 48 == 0 or len(audit) == len(pairs):
            print('GUARD_BAND_PREPARED', len(audit), len(pairs), flush=True)
    metadata = dict(pairs=len(audit), categories=dict(Counter(p['category'] for p in pairs)), palette=palette,
                    config=CONFIG, source_rgb_verified=len(sources) * len(audit), gt_mask_ref_verified=len(audit),
                    source_manifest_sha256=scores['manifest_sha256'], source_features_sha256=sha(args.run / 'evaluation/pool3.npz'),
                    same_foreground_threshold=True, outside_rgb_exact=True, new_e20_samples=0, optimizer_updates=0,
                    cases=audit)
    write(args.out / 'prepared.json', metadata)


def features(inception, frames):
    images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous().float() / 255
    return inception(images)[0].flatten(1).numpy()


@torch.inference_mode()
def evaluate(args, pairs, rows, scores, smoke):
    prepared = read(args.out / 'prepared.json')
    assert prepared['source_manifest_sha256'] == scores['manifest_sha256'] and prepared['config'] == CONFIG
    cache = args.run / 'evaluation/pool3.npz'
    assert prepared['source_features_sha256'] == sha(cache)
    lpips = load_lpips(args.alexnet, 'cpu')
    inception = load_inception(args.inception, 'cpu')
    sources = source_paths(args)
    archive = np.load(cache)
    results, extracted, verify = [], {a: [] for a in ARMS}, []
    for i, (p, saved, prep) in enumerate(zip(pairs, rows, prepared['cases'])):
        case = p['case_id']
        assert case == prep['case_id']
        if smoke and case not in SMOKE_CASES:
            continue
        std = frame(sources['standard'], case, saved['rgb_sha256']['standard'])
        start = frame(sources['start'], case, saved['rgb_sha256']['start'])
        images = {k: frame(args.out / 'images' / k, case, prep['rgb_sha256'][k]) for k in ARMS}
        mask = data.get_mask(args.cache, p)
        truth = data.rgb(args.cache / 'bf_inputs' / p['gt'])
        rgb_ref = swatch_tensor(args.cache / 'references' / f'{p["reference_case"]}.png')
        observed = metrics(dict(standard=std, start=start, **images), truth, mask, safe_interior(mask), rgb_ref, lpips, 'cpu')
        assert all(observed[a]['contour_f1_photo'] == saved['scores']['start']['contour_f1_photo']
                   and observed[a]['outside_changed'] == 0 for a in ARMS)
        if smoke:
            old = saved['scores']['start']
            lpips_err = abs(observed['start']['lpips'] - old['lpips'])
            assert lpips_err <= 1e-6 and abs(observed['start']['ssim'] - old['ssim']) < 1e-10
            prior = archive['start'][i]
            current = features(inception, [start])[0]
            assert np.allclose(current, prior, atol=1e-4, rtol=1e-4), case
            verify.append(dict(case_id=case, baseline_lpips_error=lpips_err,
                               pool3_max_absolute_error=float(np.abs(current - prior).max()), scores=observed))
        else:
            for arm, value in zip(ARMS, features(inception, [images[a] for a in ARMS])):
                extracted[arm].append(value)
            results.append(dict(case_id=case, category=p['category'], scores={**saved['scores'], **{k: observed[k] for k in ARMS}}))
        if len(results) and len(results) % 48 == 0:
            print('GUARD_BAND_SCORED', len(results), len(pairs), flush=True)
    if smoke:
        assert len(verify) == len(SMOKE_CASES)
        write(args.out / 'qualification.json', dict(passed=True, samples=verify, inception_sha256=INCEPTION_SHA,
                                                   device='cpu', held_out_full_scoring=False))
        print('GUARD_BAND_QUALIFIED', len(verify), flush=True)
        return
    assert len(results) == 246
    pooled = {a: archive[a] for a in ('gt', *BASELINES)}
    pooled.update({a: np.stack(extracted[a]) for a in ARMS})
    labels = np.array([p['category'] for p in pairs])
    groups = summarize(results, CONTRASTS)
    for label, group in groups.items():
        chosen = np.ones(len(pairs), dtype=bool) if label == 'all' else labels == label
        fids = _fids(pooled['gt'][chosen], {k: pooled[k][chosen] for k in (*BASELINES, *ARMS)})
        for arm, result in fids.items():
            group[arm]['fid'] = result
        for arm, ref in CONTRASTS:
            group[f'{arm}_minus_{ref}']['fid'] = {k: fids[arm][k] - fids[ref][k]
                                                 for k in ('fid', 'mean_term', 'covariance_term')}
    for arm in BASELINES:
        assert abs(groups['all'][arm]['fid']['fid'] - scores['groups']['all'][arm]['fid']['fid']) < 1e-8
    whole = groups['all']
    assessment = {a: dict(fid_benefit_retained=whole[a]['fid']['fid'] < whole['start']['fid']['fid'],
                          band_benefit_retained=whole[a]['band_mae']['mean'] < whole['start']['band_mae']['mean'],
                          fid_at_least_b=whole[a]['fid']['fid'] <= whole['b']['fid']['fid'],
                          band_at_least_b=whole[a]['band_mae']['mean'] <= whole['b']['band_mae']['mean'],
                          lpips_restored=whole[a]['lpips']['mean'] <= whole['start']['lpips']['mean'],
                          ssim_restored=whole[a]['ssim']['mean'] >= whole['start']['ssim']['mean'],
                          photo_f1_restored=whole[a]['contour_f1_photo']['mean'] >= whole['start']['contour_f1_photo']['mean'])
                  for a in ARMS}
    write(args.out / 'scores.json', dict(pairs=len(results), groups=groups, assessment=assessment,
                                        manifest_sha256=prepared['source_manifest_sha256'], unet_forwards=0))
    write(args.out / 'per_pair.json', results)
    np.savez_compressed(args.out / 'pool3.npz', case_id=np.asarray(archive['case_id']), **pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'qualify', 'score'))
    parser.add_argument('--v2', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--alexnet', type=Path)
    parser.add_argument('--inception', type=Path)
    args = parser.parse_args()
    if args.action != 'prepare' and (args.alexnet is None or args.inception is None):
        parser.error('--alexnet and --inception are required for qualification and scoring')
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    args.cache, args.run = args.v2.parent, args.v2 / HISTORICAL
    pairs, rows, scores = input_rows(args)
    if args.action == 'prepare':
        prepare(args, pairs, rows, scores)
    else:
        evaluate(args, pairs, rows, scores, smoke=args.action == 'qualify')


if __name__ == '__main__':
    main()
