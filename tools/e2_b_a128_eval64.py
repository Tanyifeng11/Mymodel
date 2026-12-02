"""使用 CPU 对 E2 第 20 轮的 A128 原始候选图评分。"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from tools import e2_b_sketch_kv as kv


shared, tail, init = kv.shared, kv.tail, kv.init
RUN = 'a128_raw_e2_epoch20_eval64_20261202'
QUALITY_SHA = '63d9c345753f38bee14eb57a0446938136754b8861102648dd3abf993869552d'
CANDIDATE = 'A128'
CONTROLS = ('off', 'fusion')


def verify_current_four(args, rows, features):
    archive = args.run
    assert tail.sha(archive / 'review.zip') == QUALITY_SHA
    manifest = tail.read(archive / 'review_manifest.json')

    def checked(name):
        return shared.fusion.read_checked(archive / name, manifest[name])

    protocol = checked('protocol.json')
    assert protocol['source_protocol_sha256'] == args.source_sha
    assert protocol['heads'] == args.heads and protocol['base_sha256'] == init.BASE_SHA
    assert protocol['sampler'] == args.protocol['sampler']
    assert protocol['pairs'] == [dict(case_id=r['case_id'], category=r['category']) for r in rows]
    pixels = checked('pixel_checks.json')
    assert len(pixels) == len(rows)
    for row, pixel in zip(rows, pixels):
        assert (pixel['case_id'], pixel['category']) == (row['case_id'], row['category'])
        assert pixel['final_png_sha256'] == row['pngs']['fusion']
        assert pixel['changed_rgb_pixels']['A'] == pixel['changed_rgb_pixels']['fusion'] == 0

    pool_path = archive / 'pool3.npz'
    assert tail.sha(pool_path) == manifest['pool3.npz']
    with np.load(pool_path, allow_pickle=False) as pool:
        for current, previous in (('gt', 'gt'), ('off', 'off'), (kv.CACHED, 'fusion')):
            np.testing.assert_array_equal(pool[current], features[previous])
    result = checked('metrics.json')
    assert result['pairs'] == result['exact_five_image_pairs'] == 64
    return result['groups']['all']


def run(prior):
    args, rows, features, archives, _ = kv.quality_inputs(prior)
    four = verify_current_four(args, rows, features)
    out = args.baseline / RUN
    if (out / 'review.zip').is_file():
        manifest = tail.read(out / 'review_manifest.json')
        assert all(tail.sha(out / name) == digest for name, digest in manifest.items())
        print('A128_SCORE_REUSED', len(rows), tail.sha(out / 'review.zip'), flush=True)
        return

    paths = {case: images['A'] for case, images in archives.items()}
    # 像素与终图一致的样本复用终图分数，仍记录 A128 源文件摘要。
    differing = {case: path for case, path in paths.items()
                 if not np.array_equal(np.asarray(tail.rgb(path)),
                                       np.asarray(tail.rgb(archives[case]['fusion'])))}
    names = (*CONTROLS, 'gt')
    for row in rows:
        for field in shared.quality.FIELDS:
            row[field] = {key: row[field][key] for key in names if key in row[field]}
    features = {key: features[key] for key in names}
    print('A128_INPUTS_VERIFIED', len(rows), 'score_on_cpu', len(differing), flush=True)
    result, scored, pool = shared.quality.evaluate(
        args, rows, features, differing, candidate=CANDIDATE, controls=CONTROLS)
    for row in scored:
        row['pngs'][CANDIDATE] = tail.sha(paths[row['case_id']])

    group = result['groups']['all']
    acceptance_group = dict(
        arms={**group['arms'], 'blend': four['arms']['blend']},
        texture={**group['texture'], 'on': four['texture']['on']},
    )
    result[CANDIDATE + '_scored_cases'] = result.pop(CANDIDATE + '_edited_cases')
    result.update(
        acceptance=init.gates(acceptance_group, CANDIDATE),
        newly_scored=len(differing), new_diffusion_images=0, optimizer_updates=0,
    )
    out.mkdir(parents=True, exist_ok=True)
    tail.write(out / 'protocol.json', dict(
        run=RUN, pairs=[dict(case_id=r['case_id'], category=r['category']) for r in rows],
        source_protocol_sha256=args.source_sha, current_four_review_sha256=QUALITY_SHA,
        base_sha256=init.BASE_SHA, a_checkpoint_sha256=init.A_SHA, a_head_digest=args.heads['A'],
        sampler=args.protocol['sampler'], metric_device='cpu', job_id=os.environ.get('SLURM_JOB_ID'),
        new_diffusion_images=0, optimizer_updates=0,
    ))
    tail.write(out / 'metrics.json', result)
    tail.write(out / 'per_pair.json', scored)
    np.savez_compressed(out / 'pool3.npz', **pool)
    init.fid.pack(out, ['protocol.json', 'metrics.json', 'per_pair.json', 'pool3.npz'])
    print('A128_SCORE_COMPLETE', len(rows), 'pairs', tail.sha(out / 'review.zip'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path)
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    run(parser.parse_args().prior)
