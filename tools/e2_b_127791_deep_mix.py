"""复用 E2 关 B 和 127791 B 开图，只缩放深衣内的 RGB 残差。"""
import argparse
from collections import Counter
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from tools import e2_b_127791_latency_metrics as frozen
from tools import e2_b_127791_region_diagnostic as source
from tools.e2_b_single_pants_roi import CORE_RADIUS, FEATHER_WIDTH


tail, roi, init, fusion = source.tail, source.roi, source.init, source.prior.fusion
RUN = 'deep_interior_retention75_50_20261130'
FRACTIONS = {'retain75': .75, 'retain50': .50}
BASE = 'retain100'


def mix(off, on, core, fraction):
    weight = np.minimum(cv2.distanceTransform(core.astype('uint8'), cv2.DIST_L2, 5) / FEATHER_WIDTH, 1)
    result = frozen.single.ft.fused.pixels_mixed(on, off, (1 - fraction) * weight)
    np.testing.assert_array_equal(result[~core], on[~core])
    return result


def validation_rows(pairs, albums):
    rows, paths = [], {}
    for i, pair in enumerate(pairs):
        case = pair['case_id']
        row = dict(case_id=case, category=pair['category'], pngs={}, scores={}, texture={})
        paths[case] = {}
        for arm, archived in (('off', 'off'), (BASE, 'B')):
            directory, key, originals = albums[archived]
            old = originals[i]
            assert case == old['case_id'] and pair['category'] == old['category']
            assert row.setdefault('interior_px', old['interior_px']) == old['interior_px']
            for field in frozen.FIELDS:
                row[field][arm] = old[field][key]
            assert row['texture'].setdefault('gt', old['texture']['gt']) == old['texture']['gt']
            paths[case][arm] = directory / (case + '.png')
        rows.append(row)
    return rows, paths


def test_rows(args, run, control_digest):
    cohort = tail.read(args.out / 'protocol.json')
    pairs = [p for p in cohort['pairs'] if p['split'] == 'test64']
    assert Counter(p['category'] for p in pairs) == dict.fromkeys(source.CATEGORIES, 16)
    args.pairs, args.control_digest = {'test64': pairs}, control_digest
    rows, features, refs = frozen.load(args, run / frozen.source.RUN)
    names = {'off': 'off', 'single': BASE, 'fusion': 'four_image'}
    paths = {}
    for pair, row in zip(pairs, rows):
        case = pair['case_id']
        for field in frozen.FIELDS:
            row[field] = {new: row[field][old] for old, new in names.items()} | (
                {'gt': row[field]['gt']} if field == 'texture' else {}
            )
        paths[case] = {'off': frozen.single.test_paths(args, pair, 'test64')['off'],
                       BASE: refs[case]['single']}
    return pairs, rows, paths, {'gt': features['gt'], **{b: features[a] for a, b in names.items()}}


@torch.inference_mode()
def score(args, dest, pairs, hashes, rows, paths, features, variants, models):
    lpips, inception = models
    counts = dict.fromkeys(variants, 0)
    for name in variants:
        features[name] = features[BASE].copy()
        (dest / 'images' / name).mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(pairs), 4):
        pending = {name: [] for name in variants}
        for i in range(offset, min(offset + 4, len(pairs))):
            pair, row = pairs[i], rows[i]
            case = pair['case_id']
            images = {}
            for arm, path in paths[case].items():
                assert tail.sha(path) == row['pngs'][arm], path
                images[arm] = np.asarray(tail.rgb(path))
            target = args.data / pair['gt']
            assert tail.sha(target) == hashes[case], target
            truth = tail.rgb(target).resize(tail.SIZE, Image.Resampling.BILINEAR)
            mask = tail.case_mask(args, pair)
            core = roi.regions(mask, CORE_RADIUS)[0]
            assert int(core.sum()) == row['interior_px']
            target_rgb, target_lab = np.asarray(truth), roi.lab(np.asarray(truth))
            on = images[BASE]
            assert on.shape == images['off'].shape == target_rgb.shape
            row['changed_pixels'] = {}
            for name in variants:
                image = mix(images['off'], on, core, FRACTIONS[name])
                changed = int(np.any(image != on, axis=-1).sum())
                row['changed_pixels'][name] = changed
                if not changed:
                    for field in frozen.FIELDS:
                        row[field][name] = row[field][BASE]
                    continue
                counts[name] += 1
                path = dest / 'images' / name / (case + '.png')
                picture = Image.fromarray(image)
                picture.save(path)
                row['pngs'][name] = tail.sha(path)
                row['scores'][name] = tail.image_scores(picture, truth, path, target, mask)
                row['texture'][name] = tail.appearance(image, target_lab, core)
                pending[name].append((i, image, target_rgb))

        for name, batch in pending.items():
            if not batch:
                continue
            indices, actual, target = zip(*batch)
            fake, real = roi.tensors(actual), roi.tensors(target)
            features[name][list(indices)] = inception(fake)[0].flatten(1).numpy()
            distances = lpips(fake * 2 - 1, real * 2 - 1).flatten().tolist()
            for i, value in zip(indices, distances):
                rows[i]['scores'][name]['lpips'] = value
        if (offset + 4) % 32 == 0:
            print('MIX_PROGRESS', dest.name, offset + 4, counts, flush=True)

    assert all(x.shape == (len(pairs), 2048) and np.isfinite(x).all() for x in features.values())
    summary = fusion.summarize(rows, features, [name for name in features if name != 'gt'])
    pool = dest / 'pool3.npz'
    np.savez_compressed(pool, **features)
    tail.write(dest / 'per_pair.json', rows)
    return dict(summary, pairs=len(pairs), modified_cases=counts, pixels_outside_core_changed=0,
                pool3_sha256=tail.sha(pool))


def gates(result, limits):
    groups = result['groups']
    off, on = [init.metrics_from_group(groups['all'], arm) for arm in ('off', BASE)]
    np.testing.assert_allclose(off['fid'], limits['fid'], rtol=1e-8, atol=1e-8)
    targets = dict(fid=off['fid'], lpips=min(limits['lpips'], on['lpips']),
                   ssim=max(limits['ssim'], on['ssim'] * (1 - init.rules.TOLERANCE)),
                   contour_f1=max(limits['contour_f1'], on['contour_f1'] * (1 - init.rules.TOLERANCE)),
                   band_mae=on['band_mae'], classes=limits['band_mae'])
    checks = {}
    for name in FRACTIONS:
        v = init.metrics_from_group(groups['all'], name)
        by_class = {c: groups[c]['texture'][name]['band_mae'] <= targets['classes'][c]
                    for c in source.CATEGORIES}
        passed = dict(fid=v['fid'] < targets['fid'], lpips=v['lpips'] <= targets['lpips'],
                      ssim=v['ssim'] >= targets['ssim'], contour_f1=v['contour_f1'] >= targets['contour_f1'],
                      band_mae=v['band_mae'] <= targets['band_mae'], **by_class)
        checks[name] = dict(checks=passed, passed=all(passed.values()))
    return dict(thresholds=targets, checks=checks)


def run(data):
    args, origin, pairs, hashes, albums, archived, expected, assets, limits, *_ = data
    root = origin.parent
    out = root / RUN
    if (out / 'review.zip').is_file():
        manifest = tail.read(out / 'review_manifest.json')
        assert all(tail.sha(out / name) == sha for name, sha in manifest.items())
        return
    rows, paths = validation_rows(pairs, albums)
    features = dict(off=archived['off'], retain100=archived['B'], gt=archived['gt'])
    val = out / 'val256'
    val.mkdir(parents=True, exist_ok=True)
    protocol = dict(cohort_sha256=tail.sha(args.out / 'protocol.json'),
                    source_127791_review_sha256=source.RUN_SHA,
                    source_b_off_review_sha256=source.prior.BASELINE_SHA, fractions=FRACTIONS,
                    radius=CORE_RADIUS, inward_feather=FEATHER_WIDTH, categories=source.CATEGORIES,
                    roi='fixed archived sketch mask', control_digest=albums['B'][0].name,
                    nominal_ssim_f1_tolerance=init.rules.TOLERANCE,
                    metrics_assets=assets, new_diffusion_samples=0, optimizer_steps=0,
                    test64='only for each passing retention, with original four-image 0.125 control',
                    slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    tail.write(out / 'protocol.json', protocol)
    models = tail.metric_models('cpu', assets)
    result = score(args, val, pairs, hashes, rows, paths, features, FRACTIONS, models)
    for arm, original in (('off', 'off'), (BASE, 'B')):
        for c in ('all', *source.CATEGORIES):
            actual = init.metrics_from_group(result['groups'][c], arm)
            ref = init.metrics_from_group(expected[original][c], albums[original][1])
            np.testing.assert_allclose(list(actual.values()), list(ref.values()), rtol=1e-8, atol=1e-8)
    result['acceptance'] = gates(result, limits)
    tail.write(val / 'result.json', result)
    eligible = [name for name, state in result['acceptance']['checks'].items() if state['passed']]
    print('MIX_VALIDATION_GATE', result['acceptance'], flush=True)
    files = ['protocol.json', 'val256/result.json', 'val256/per_pair.json', 'val256/pool3.npz']
    if eligible:
        test = out / 'eval64'
        pairs, rows, paths, features = test_rows(args, root, protocol['control_digest'])
        result64 = score(args, test, pairs, hashes, rows, paths, features, eligible, models)
        tail.write(test / 'result.json', result64)
        files.extend(f'eval64/{name}' for name in ('result.json', 'per_pair.json', 'pool3.npz'))
    completion = dict(eligible=eligible, evaluated64=eligible, new_diffusion_samples=0, optimizer_steps=0,
                      pixels_outside_core_changed=0)
    tail.write(out / 'completion.json', completion)
    init.fid.pack(out, [*files, 'completion.json'])
    print('MIX_DONE', tail.sha(out / 'review.zip'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path)
    options = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    run(source.load(options.prior))
