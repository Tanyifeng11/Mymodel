"""Compare the frozen decoder and mechanism arms from existing validation caches."""

import argparse
from pathlib import Path

import numpy as np

from tools.e20_vae_edge_score import summarize
from tools.e20_vae_fabric_v21_score import BOOTSTRAPS, fid_intervals, palette_intervals, palette_stats
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--canonical', type=Path, required=True)
    parser.add_argument('--controls', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = args.canonical
    rows = read(base / 'per_pair.json')
    palette = read(base / 'palette.json')
    assert len(rows) == 246 and len(palette['per_pair']) == 48
    ids = [row['case_id'] for row in rows]
    labels = np.asarray([row['category'] for row in rows])
    features = {}
    artifacts = {}

    for folder in (base, *args.controls):
        reported = read(folder / 'scores.json')
        assert reported['pairs'] == 246 and reported['palette_pairs'] == 48
        next_rows = {r['case_id']: r for r in read(folder / 'per_pair.json')}
        next_palette = {r['case_id']: r for r in read(folder / 'palette.json')['per_pair']}
        assert set(next_rows) == set(ids) and set(next_palette) == {r['case_id'] for r in palette['per_pair']}
        new_arms = sorted(set(next(iter(next_rows.values()))['scores']) - {'standard'})
        assert set(new_arms) <= reported['groups']['all'].keys()
        for row in rows:
            matched = next_rows[row['case_id']]
            assert matched['category'] == row['category']
            assert matched['rgb_sha256']['standard'] == row['rgb_sha256']['standard']
            row['scores'].update({k: matched['scores'][k] for k in new_arms})
        for row in palette['per_pair']:
            matched = next_palette[row['case_id']]
            assert matched['donor_case'] == row['donor_case'] and matched['scores']['standard'] == row['scores']['standard']
            row['scores'].update({k: matched['scores'][k] for k in new_arms})
        with np.load(folder / 'pool3.npz') as archive:
            index = {key: i for i, key in enumerate(archive['case_id'].tolist())}
            ordered = [index[key] for key in ids]
            for key in ('gt', 'standard', *new_arms):
                value = archive[key][ordered]
                assert value.shape == (246, 2048) and np.isfinite(value).all()
                if key in ('gt', 'standard') and key in features:
                    np.testing.assert_allclose(value, features[key], rtol=1e-4, atol=1e-4)
                else:
                    features[key] = value
        artifacts[str(folder)] = {name: sha(folder / name) for name in ('per_pair.json', 'palette.json', 'pool3.npz')}

    arms = tuple(key for key in features if key != 'gt')
    comparisons = [('refined', 'standard')] + [(key, 'refined') for key in arms if key not in ('refined', 'standard')]
    groups = summarize(rows, comparisons)
    for group, results in groups.items():
        keep = np.ones(len(rows), bool) if group == 'all' else labels == group
        pool = {key: value[keep] for key, value in features.items()}
        fid = _fids(pool['gt'], {key: pool[key] for key in arms})
        for key in arms:
            results[key]['fid'] = fid[key]
        if group in ('all', 'pants'):
            intervals = fid_intervals(pool, labels[keep].tolist(), comparisons)
            for a, b in comparisons:
                contrast = f'{a}_minus_{b}'
                results[contrast]['fid'] = dict(mean=fid[a]['fid'] - fid[b]['fid'], ci95=intervals[contrast])
    palette_summary = {category: palette_stats([row for row in palette['per_pair']
                                               if category == 'all' or row['category'] == category], arms)
                       for category in groups}
    write(args.out, dict(pairs=len(rows), palette_pairs=palette['pairs'], matched_sources=artifacts,
                         bootstrap_replicates=BOOTSTRAPS, groups=groups, palette=palette_summary,
                         palette_contrasts=palette_intervals(palette, comparisons)))


if __name__ == '__main__':
    main()
