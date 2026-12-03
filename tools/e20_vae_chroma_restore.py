"""Evaluate a low-frequency chroma-only correction on the saved E20 VAE v2 images."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
from skimage.color.colorconv import rgb_from_xyz, xyz_tristimulus_values
from skimage.metrics import structural_similarity
import torch

from eval.eval_utils import estimate_foreground_mask
from models.e20_vae_fabric import safe_interior
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import DEEP_KERNEL, band, image_sha_rgb, load_lpips, show_tiles, summarize
from tools.e20_vae_fabric_score import load_inception, palette_preferences
from tools.e2_a_evaluation import boundary_f1
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write


LEVELS = {'zero': 0.0, 'quarter': 0.25, 'half': 0.50}
NEW = ('quarter', 'half')
QUALITY = {'lpips': -1, 'fid': -1, 'ssim': 1, 'contour_f1_photo': 1}
WHITE = xyz_tristimulus_values(illuminant='D65', observer='2')


def lab_to_linear(lab):
    l, a, b = lab.T
    y = (l + 16) / 116
    f = np.column_stack((y + a / 500, y, y - b / 200))
    xyz = np.where(f > np.cbrt(0.008856), f ** 3, (f - 16 / 116) / 7.787) * WHITE
    return xyz @ rgb_from_xyz.T


def limit_to_gamut(lab, delta):
    requested = lab_to_linear(lab + delta)
    limited = ((requested < -1e-8) | (requested > 1 + 1e-8)).any(axis=1)
    if limited.any():
        start, movement = lab[limited], delta[limited]
        lower = np.zeros(len(start))
        upper = np.ones(len(start))
        for _ in range(14):
            middle = (lower + upper) * 0.5
            trial = lab_to_linear(start + middle[:, None] * movement)
            valid = ((trial >= -1e-8) & (trial <= 1 + 1e-8)).all(axis=1)
            lower = np.where(valid, middle, lower)
            upper = np.where(valid, upper, middle)
        requested[limited] = lab_to_linear(start + lower[:, None] * movement)
    linear = requested.clip(0, 1)
    rgb = np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, linear * 12.92)
    return rgb, int(limited.sum())


def variants(standard, fabric, mask, reference_ab):
    """Feather a single garment-wide a*b* offset, moving along the current swatch direction."""
    safe = safe_interior(mask)
    active = safe > 0
    assert np.array_equal(standard[~active], fabric[~active])
    lab = rgb2lab(fabric.astype(np.float64) / 255)
    lab_standard = rgb2lab(standard.astype(np.float64) / 255)
    direction = reference_ab / max(np.linalg.norm(reference_ab), 1e-12)
    deficit = max(0.0, float((lab_standard[mask, 1:] - lab[mask, 1:]).mean(axis=0) @ direction))
    images, details = {'zero': fabric}, {}
    for name, level in LEVELS.items():
        image = fabric.copy()
        requested = np.zeros((int(active.sum()), 3), dtype=np.float64)
        requested[:, 1:] = (level * deficit * safe[active, None]) * direction
        limited = 0
        continuous_l_error = 0.0
        if requested.any():
            rgb, limited = limit_to_gamut(lab[active], requested)
            continuous_l_error = float(np.abs(rgb2lab(rgb)[:, 0] - lab[active, 0]).max())
            assert continuous_l_error < 1e-4, continuous_l_error
            image[active] = np.rint(rgb * 255).astype(np.uint8)
        after = rgb2lab(image.astype(np.float64) / 255)
        delta_l = np.abs(after[mask, 0] - lab[mask, 0])
        changed = (image != fabric).any(axis=2)
        outside_changed = int((changed & ~active).sum())
        assert outside_changed == 0 and np.array_equal(image[~active], standard[~active])
        images[name] = image
        details[name] = dict(changed_pixels=int(changed.sum()), outside_checked=int((~active).sum()),
                             outside_changed=outside_changed, active_pixels=int(active.sum()), gamut_limited=limited,
                             projected_ab_restore=float((after[mask, 1:] - lab[mask, 1:]).mean(axis=0) @ direction),
                             requested_core_restore=level * deficit, continuous_lstar_delta_max=continuous_l_error,
                             rgb8_lstar_delta_mae=float(delta_l.mean()), rgb8_lstar_delta_max=float(delta_l.max()))
    return images, details


def mean_swatch_ab(path):
    swatch = data.rgb(path).resize((48, 64), Image.Resampling.BOX)
    return rgb2lab(np.asarray(swatch, dtype=np.float32) / 255).mean(axis=(0, 1))[1:]


def palette_evaluation(args, manifest):
    prior = read(args.v2 / 'evaluation/palette.json')
    cases = {p['source_case']: p for p in manifest['pairs'] if p['split'] == 'palette' and p['endpoint'] == 'original'}
    assert len(cases) == len(prior['per_pair']) == 12
    result = []
    width, height = data.SIZE
    for case, saved in prior['per_pair'].items():
        p = cases[case]
        mask = data.get_mask(args.cache, p)
        data.check_rgb_source(args.cache / 'masks' / f'{p["mask_case"]}.png', p['mask_sha256'])
        refs = [np.asarray(p[key])[1:] for key in ('source_swatch_lab', 'other_swatch_lab')]
        with Image.open(args.v2 / 'evaluation/visuals/palette' / f'{case}.png') as sheet:
            assert sheet.size == (5 * width, height + 22)
            frames = [np.asarray(sheet.crop((i * width, 22, (i + 1) * width, 22 + height)).convert('RGB'))
                      for i in range(4)]
        row = dict(case_id=case, category=p['category'], endpoints={})
        for index, label in enumerate(('original', 'swap')):
            native, original = frames[index], frames[index + 2]
            endpoint = saved['pair' if index == 0 else 'swap']
            previous = np.asarray(data.rgb(args.cache / 'evaluation/dev/images/standard' / f'{endpoint}.png'))
            assert np.array_equal(native, previous)
            target, other = refs[index], refs[1 - index]
            images, audit = variants(native, original, mask, target)
            values = {name: palette_preferences(image, mask, target, other)
                      for name, image in {'standard': native, **images}.items()}
            assert abs(values['standard'] - saved['scores']['standard'][label]) < 1e-8
            assert abs(values['zero'] - saved['scores']['fabric'][label]) < 1e-8
            for name in NEW:
                path = args.out / 'images' / name / f'{endpoint}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(images[name]).save(path)
            if p['category'] in ('outwear', 'pants'):
                show_tiles(args.out / 'visuals' / f'{endpoint}.png', {'standard': native, **images},
                           (0, 0, width, height), 1)
            row['endpoints'][label] = dict(case_id=endpoint, margin=values, audit=audit,
                                           rgb_sha256={name: image_sha_rgb(image) for name, image in images.items()})
        result.append(row)
    groups = {}
    for label in ('all', *data.CATEGORIES):
        selected = [row for row in result if label == 'all' or row['category'] == label]
        table = {}
        for a in ('standard', *LEVELS):
            pair_values = [[e['margin'][a] for e in r['endpoints'].values()] for r in selected]
            table[a] = dict(n=len(selected), delta_p=float(np.mean(pair_values)),
                            correct_both=int(np.all(np.asarray(pair_values) > 0, axis=1).sum()))
        groups[label] = table
    for arm, prior_arm in (('standard', 'standard'), ('zero', 'fabric')):
        assert abs(groups['all'][arm]['delta_p'] - prior['groups'][prior_arm]['delta_p']) < 1e-8
    return dict(pairs=len(result), groups=groups, per_pair=result)


def batch_tensor(images, device):
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().to(device).float() / 255


@torch.inference_mode()
def image_evaluation(args, manifest, prior, old):
    cohort = [p for p in manifest['pairs'] if p['split'] == 'dev']
    assert len(cohort) == len(old) == 246 and [p['case_id'] for p in cohort] == list(old)
    with np.load(args.v2 / 'evaluation/pool3.npz') as cache:
        assert cache['case_id'].tolist() == list(old)
        features = {'gt': cache['gt'], 'zero': cache['fabric'], 'standard': cache['standard']}
    lpips = load_lpips(args.alexnet, args.device)
    inception = load_inception(args.inception, args.device)
    collected = {name: [] for name in NEW}
    rows = []
    for start in range(0, len(cohort), 8):
        tensors = {name: [] for name in ('gt', *NEW)}
        batch = []
        for pair in cohort[start:start + 8]:
            case = pair['case_id']
            cached = old[case]
            std = np.asarray(data.rgb(args.cache / 'evaluation/dev/images/standard' / f'{case}.png'))
            fab = np.asarray(data.rgb(args.v2 / 'evaluation/images/fabric' / f'{case}.png'))
            assert image_sha_rgb(std) == cached['rgb_sha256']['standard']
            assert image_sha_rgb(fab) == cached['rgb_sha256']['fabric']
            gt_path = args.cache / 'bf_inputs' / pair['gt']
            ref_path = args.cache / 'references' / f'{pair["reference_case"]}.png'
            data.check_rgb_source(gt_path, pair['input_sha256']['gt'])
            data.check_rgb_source(ref_path, pair['reference_hashes']['original'])
            data.check_rgb_source(args.cache / 'masks' / f'{pair["mask_case"]}.png', pair['mask_sha256'])
            mask = data.get_mask(args.cache, pair)
            images, audits = variants(std, fab, mask, mean_swatch_ab(ref_path))
            assert image_sha_rgb(images['zero']) == cached['rgb_sha256']['fabric']
            truth = data.rgb(gt_path)
            gt = np.asarray(truth)
            photo = estimate_foreground_mask(truth, data.SIZE)
            deep = cv2.erode(mask.astype(np.uint8), DEEP_KERNEL).astype(bool)
            target_band, baseline_band = band(gt), band(fab)
            row = dict(case_id=case, category=pair['category'], src_rgb=cached['rgb_sha256'], scores={},
                       audit=audits, rgb_sha256={name: image_sha_rgb(image) for name, image in images.items()})
            tensors['gt'].append(gt)
            for name, source in (('standard', 'standard'), ('zero', 'fabric')):
                row['scores'][name] = {k: cached['scores'][source][k]
                                       for k in ('lpips', 'ssim', 'contour_f1_photo', 'band_mae')}
                row['scores'][name]['band_delta_mae'] = 0.0 if deep.sum() >= 256 else None
                row['scores'][name]['outside_changed'] = 0
            for name in NEW:
                image = images[name]
                pixel = Image.fromarray(image)
                prediction = estimate_foreground_mask(pixel, data.SIZE)
                texture = band(image)
                row['scores'][name] = dict(
                    lpips=None, ssim=float(structural_similarity(image, gt, data_range=255, channel_axis=2)),
                    contour_f1_photo=boundary_f1(prediction, photo, 3) if photo.any() else None,
                    band_mae=float(np.abs((texture - target_band)[deep]).mean()) if deep.sum() >= 256 else None,
                    band_delta_mae=float(np.abs((texture - baseline_band)[deep]).mean()) if deep.sum() >= 256 else None,
                    outside_changed=audits[name]['outside_changed'])
                path = args.out / 'images' / name / f'{case}.png'
                path.parent.mkdir(parents=True, exist_ok=True)
                pixel.save(path)
                tensors[name].append(image)
            batch.append(row)
        ground = batch_tensor(tensors['gt'], args.device)
        for name in NEW:
            pixels = batch_tensor(tensors[name], args.device)
            collected[name].append(inception(pixels)[0].flatten(1).cpu().numpy())
            distances = lpips(pixels * 2 - 1, ground * 2 - 1).flatten().cpu().tolist()
            for row, lpips_score in zip(batch, distances):
                row['scores'][name]['lpips'] = row['scores']['zero']['lpips'] if not row['audit'][name]['changed_pixels'] else lpips_score
        rows.extend(batch)
        if len(rows) % 32 == 0 or len(rows) == len(cohort):
            print('CHROMA_SCORED', len(rows), len(cohort), flush=True)
    features.update({name: np.concatenate(parts) for name, parts in collected.items()})
    assert all(emb.shape == (246, 2048) and np.isfinite(emb).all() for emb in features.values())
    groups = summarize(rows, [(name, 'zero') for name in NEW])
    labels = np.asarray([r['category'] for r in rows])
    for label, table in groups.items():
        keep = np.ones(len(rows), bool) if label == 'all' else labels == label
        fids = _fids(features['gt'][keep], {name: features[name][keep] for name in ('standard', *LEVELS)})
        for name, result in fids.items():
            table[name]['fid'] = result
        for name in NEW:
            table[f'{name}_minus_zero']['fid'] = {k: fids[name][k] - fids['zero'][k]
                                                  for k in ('fid', 'mean_term', 'covariance_term')}
        for metric in ('lpips', 'ssim', 'contour_f1_photo', 'band_mae'):
            assert abs(table['zero'][metric]['mean'] - prior['groups'][label]['fabric'][metric]['mean']) < 1e-8
        assert abs(table['zero']['fid']['fid'] - prior['groups'][label]['fabric']['fid']['fid']) < 1e-8
    return groups, rows, features


def verification(rows, palette):
    audit = [r['audit'] for r in rows] + [e['audit'] for r in palette['per_pair'] for e in r['endpoints'].values()]
    result = {}
    for name in LEVELS:
        data_rows = [r[name] for r in audit]
        result[name] = dict(
            images=len(data_rows), changed_images=sum(r['changed_pixels'] > 0 for r in data_rows),
            outside_pixels_checked=sum(r['outside_checked'] for r in data_rows),
            outside_pixels_changed=sum(r['outside_changed'] for r in data_rows),
            max_continuous_lstar_error=max(r['continuous_lstar_delta_max'] for r in data_rows),
            rgb8_lstar_mae=float(np.mean([r['rgb8_lstar_delta_mae'] for r in data_rows])),
            rgb8_lstar_max=max(r['rgb8_lstar_delta_max'] for r in data_rows),
            gamut_limited_pixels=sum(r['gamut_limited'] for r in data_rows),
            active_pixels=sum(r['active_pixels'] for r in data_rows))
        assert result[name]['images'] == 270 and result[name]['outside_pixels_changed'] == 0
    return result


def decide(groups, palette):
    def value(scores, metric):
        return scores[metric]['fid' if metric == 'fid' else 'mean']

    total = groups['all']
    result = {}
    for name in LEVELS:
        quality = {metric: (value(total[name], metric) - value(total['zero'], metric)) * sign >= 0
                   for metric, sign in QUALITY.items()}
        recovery = {group: p[name]['delta_p'] >= p['standard']['delta_p']
                    for group, p in palette['groups'].items() if group in ('all', 'outwear', 'pants')}
        result[name] = dict(quality=quality, palette_reaches_standard=recovery,
                            full_batch_pass=all(quality.values()) and recovery['all'],
                            all_pass=all(quality.values()) and all(recovery.values()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'v2', 'out', 'alexnet', 'inception'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    manifest_path = args.cache / 'manifest.json'
    manifest = read(manifest_path)
    prior_path = args.v2 / 'evaluation/scores.json'
    prior = read(prior_path)
    assert prior['manifest_sha256'] == sha(manifest_path)
    old = {row['case_id']: row for row in read(args.v2 / 'evaluation/per_pair.json')}
    palette = palette_evaluation(args, manifest)
    print('CHROMA_PALETTE', palette['pairs'], palette['groups']['all'], flush=True)
    write(args.out / 'palette.json', palette)
    groups, rows, features = image_evaluation(args, manifest, prior, old)
    verified = verification(rows, palette)
    decision = decide(groups, palette)
    scores = dict(pairs=len(rows), palette_pairs=palette['pairs'], levels=LEVELS, groups=groups, audit=verified,
                  decision=decision, manifest_sha256=sha(manifest_path), v2_scores_sha256=sha(prior_path),
                  v2_palette_sha256=sha(args.v2 / 'evaluation/palette.json'),
                  script_sha256=sha(__file__), unet_forwards=0, vae_decodes=0, optimizer_updates=0)
    write(args.out / 'per_pair.json', rows)
    np.savez_compressed(args.out / 'pool3.npz', case_id=np.array(list(old)), **features)
    write(args.out / 'scores.json', scores)
    print('CHROMA_COMPLETE', len(rows), palette['pairs'], decision, flush=True)


if __name__ == '__main__':
    main()
