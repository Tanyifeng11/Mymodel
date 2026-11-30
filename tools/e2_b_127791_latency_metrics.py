"""复用原 64 对评分，仅重算实际受到 RMS 门控影响的图像。"""
import numpy as np
from PIL import Image
import torch

from tools import e2_b_fixed_band_continue64 as source


single, tail = source.single, source.tail
FROZEN_REVIEW_SHA = '0a63c3ff476877002ca4b7dd278ab5c2cb3b190934215a650737b3ca9e00a47a'
CONTROLS = ('off', 'on', 'blend')
ARMS = (*CONTROLS, 'single', 'fusion')
FIELDS = ('pngs', 'scores', 'texture')


def load(args, frozen_run):
    """返回按原 test64 清单排序的记录、特征与两路归档图像路径。"""
    assert tail.sha(frozen_run / 'review.zip') == FROZEN_REVIEW_SHA
    manifest = tail.read(frozen_run / 'review_manifest.json')
    checked = single.fusion.read_checked

    def read_record(name):
        return checked(frozen_run / name, manifest[name])

    protocol = read_record('protocol.json')
    assert protocol['control_job'] == 127791 and protocol['control_head_digest'] == args.control_digest
    completion = read_record('completion.json')
    assert completion['additional_updates'] == 0 and set(completion['evaluation']) == {'frozen64'}
    result = read_record('frozen64/result.json')
    assert result['protocol_sha256'] == manifest['protocol.json']
    assert result['head_sha256'] == {source.CONTROL: args.control_digest}
    original = read_record('frozen64/per_pair.json')
    pairs = args.pairs['test64']
    assert len(original) == len(pairs) == result['pairs'] == 64
    archived, archived_features = single.archived64(args, pairs)

    pool = frozen_run / 'frozen64/pool3.npz'
    assert tail.sha(pool) == result['pool3_sha256'] == manifest['frozen64/pool3.npz']
    names = {**{arm: arm for arm in CONTROLS}, 'single': source.CONTROL, 'fusion': 'four_image'}
    with np.load(pool, allow_pickle=False) as saved:
        features = {arm: saved[key] for arm, key in names.items()}
        features['gt'] = saved['gt']
    for arm, key in (*zip(CONTROLS, CONTROLS), ('fusion', 'four_image'), ('gt', 'gt')):
        np.testing.assert_array_equal(features[arm], archived_features[key])

    rows, refs = [], {}
    for pair, row in zip(pairs, original):
        case = pair['case_id']
        assert (row['case_id'], row['category']) == (case, pair['category'])
        baseline = archived[case]
        assert row['interior_px'] == baseline['interior_px']
        for field in FIELDS:
            for arm in (*CONTROLS, 'four_image'):
                key = 'f68_zero' if arm == 'four_image' else arm
                assert row[field][arm] == baseline[field][key]
        refs[case] = dict(single=frozen_run / 'renders' / args.control_digest / (case + '.png'),
                          fusion=single.test_paths(args, pair, 'test64')['four_image'])
        assert all(tail.sha(path) == row['pngs'][names[arm]] for arm, path in refs[case].items())
        renamed = {field: {arm: row[field][key] for arm, key in names.items()} for field in FIELDS}
        renamed['texture']['gt'] = row['texture']['gt']
        rows.append(dict(case_id=case, category=row['category'], interior_px=row['interior_px'], **renamed))
    return rows, features, refs


@torch.no_grad()
def evaluate(args, rows, features, edits, *, candidate='rms', controls=ARMS):
    """返回七项和纹理汇总、逐对记录、Pool3 特征。差值可从同一结果表计算。"""
    pairs = args.pairs['test64']
    ids = [p['case_id'] for p in pairs]
    assert ids == [row['case_id'] for row in rows] and set(edits).issubset(ids)
    scored = [dict(row, **{field: dict(row[field], **{candidate: row[field]['fusion']}) for field in FIELDS})
              for row in rows]
    pool = dict(features, **{candidate: features['fusion'].copy()})
    changed = [i for i, case in enumerate(ids) if case in edits]
    if changed:
        assets = args.protocol['metric_assets']
        assert tail.metric_assets() == assets
        lpips, inception = tail.metric_models('cpu', assets)
        roi = tail.roi
        for start in range(0, len(changed), 4):
            indices = changed[start:start + 4]
            predictions, targets = [], []
            for i in indices:
                pair, row = pairs[i], scored[i]
                path = edits[row['case_id']]
                target = args.data / pair['gt']
                assert tail.sha(target) == args.gt_hashes[row['case_id']]
                prediction = tail.rgb(path)
                truth = tail.rgb(target).resize(tail.SIZE, Image.Resampling.BILINEAR)
                rgb, real = np.asarray(prediction), np.asarray(truth)
                fusion = single.test_paths(args, pair, 'test64')['four_image']
                assert rgb.shape == real.shape and not np.array_equal(rgb, np.asarray(tail.rgb(fusion)))
                mask = tail.case_mask(args, pair)
                core = roi.regions(mask, 20)[0]
                assert int(core.sum()) == row['interior_px']
                row['pngs'][candidate] = tail.sha(path)
                row['scores'][candidate] = tail.image_scores(prediction, truth, path, target, mask)
                row['texture'][candidate] = tail.appearance(rgb, roi.lab(real), core)
                predictions.append(rgb)
                targets.append(real)

            fake, real = roi.tensors(predictions), roi.tensors(targets)
            pool[candidate][indices] = inception(fake)[0].flatten(1).numpy()
            distances = lpips(fake * 2 - 1, real * 2 - 1).flatten().tolist()
            for i, distance in zip(indices, distances):
                scored[i]['scores'][candidate]['lpips'] = distance

    assert all(value.shape == (len(rows), 2048) and np.isfinite(value).all() for value in pool.values())
    result = single.fusion.summarize(scored, pool, (*controls, candidate))
    result.update(pairs=len(rows), **{candidate + '_edited_cases': [ids[i] for i in changed]})
    return result, scored, pool
