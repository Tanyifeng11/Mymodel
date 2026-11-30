"""E2 四图共享 S0 前段的逐像素验证、单卡计时和三图离线对照。"""
import argparse
from collections import Counter
import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from tools import e2_b_127791_latency as original
from tools.e2_fft_experiment import environment


init, tail, ft = original.init, original.tail, original.ft
quality, fusion = original.quality, original.single.fusion
RUN = 'shared_s0_four_and_three_20261130'
INIT_REVIEW_SHA = '9cbe3d0aad85e8327f4f9a414f21e2ea80eb321b5d4c273f8fe5495b059f7b93'
CONTROL = 'fusion'
THREE = 'three_image'
ARCHIVED = dict(off='off', on='on', blend='blend', offline25='offline25', fusion='f68_zero')
ROUTES = ('off', 'on', 'A', 'gated_f68')
COUNTS = {'original_four': (310, 4), 'shared_four': (206, 4), THREE: (158, 3)}


def same_condition(a, b):
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_condition(v, b[k]) for k, v in a.items())
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_condition(x, y) for x, y in zip(a, b))
    return a == b


class SharedPrefix:
    """同一配对在 B 首次修正之前共享两路 CFG 输出，沿用原 scheduler 调用。"""

    def __init__(self, pipe, adapter, first_b_step):
        self.unet = pipe.unet
        self.adapter = adapter
        self.forward = pipe.unet.forward
        self.limit = 2 * (first_b_step + 1)
        self.entries = []
        self.condition = []
        self.reused = 0

    def run(self, function, expected_calls, *args, **kwargs):
        filling = not self.entries
        calls = 0

        def forward(sample, timestep, **inputs):
            nonlocal calls
            i = calls
            calls += 1
            if i >= self.limit:
                return self.forward(sample, timestep, **inputs)
            if filling:
                output = self.forward(sample, timestep, **inputs)
                assert isinstance(output, tuple) and len(output) == 1
                self.entries.append((sample.clone(), timestep.clone(), output[0].clone()))
                if i < 2:
                    self.condition.append((inputs, self.adapter.features))
                return output

            # 在同一 pipeline 调用内，文本、草图注意力与 BFM 特征在循环外确定。
            if i < 2:
                assert same_condition((inputs, self.adapter.features), self.condition[i]), i
            x, t, eps = self.entries[i]
            assert same_condition(sample, x) and same_condition(timestep, t), i
            self.reused += 1
            return (eps.clone(),)

        with patch.object(self.unet, 'forward', forward):
            output = function(*args, **kwargs)
        assert calls == expected_calls and len(self.entries) == self.limit, calls
        return output


def shared_images(args, models, pair, mask, a, start, skip_full):
    core, pipe, net, f68 = models[:4]
    memo = SharedPrefix(pipe, net.adapter, args.protocol['sampler']['b_active'][0])
    off, noise, _ = memo.run(tail.joint.sample, 100, args, core, pipe, net, pair, tail.CONDITION)
    if not skip_full:
        on, other, _ = memo.run(tail.joint.sample, 100, args, core, pipe, net, pair, tail.CONDITION, b=f68)
        assert noise == other
    state = memo.run(tail.cache_prefix, 2 * (tail.FIRST + 1), args, core, pipe, net, f68, pair)
    assert memo.reused == memo.limit * (1 if skip_full else 2)
    images = []
    for head in (a, start):
        image = tail.decode(pipe, tail.trajectory(args, models, head, pair, state, mask))
        images.append(ft.rgb8(image))
        net.adapter.clear()
    return np.asarray(off), images[1] if skip_full else np.asarray(on), *images


@torch.no_grad()
def get_heads(args, models):
    a, _ = init.head_for(args, models, 'A')
    start, parameters = init.head_for(args, models, 'f68')
    snapshot = torch.load(args.start, map_location='cpu', weights_only=True)
    assert parameters.keys() == snapshot.keys()
    assert all(torch.equal(value.detach().cpu(), snapshot[key]) for key, value in parameters.items())
    return a.eval().requires_grad_(False), start.eval().requires_grad_(False)


@torch.no_grad()
def setup(prior):
    args = fusion.paths(prior, 'cuda:0')
    args.out = args.source
    args.run = (args.baseline / original.single.RUN / 'direct_h2_alexnet_960/scaled_qualification_retry'
                / 'fixed_band50_ab_64/gradient_qualification_retry' / RUN)
    assert tail.sha(args.source / 'review.zip') == INIT_REVIEW_SHA
    manifest = tail.read(args.source / 'review_manifest.json')
    args.protocol = fusion.read_checked(args.source / 'protocol.json', manifest['protocol.json'])
    args.source_sha = manifest['protocol.json']
    args.gt_hashes = args.protocol['gt_sha256']
    pairs = [p for p in args.protocol['pairs'] if p['split'] == 'test']
    args.pairs = {'test64': pairs}
    assert Counter(p['category'] for p in pairs) == dict.fromkeys(tail.distill.CATEGORIES, 16)
    assert len(set(p['case_id'] for p in pairs)) == 64 and all(p['seed'] == 42 for p in pairs)
    assert args.protocol['sampler']['steps'] == tail.LAST == 50
    assert args.protocol['sampler']['b_active'] == [25, 50] and args.protocol['retention'] == .125
    assets = args.protocol['metric_assets']
    assert tail.metric_assets() == assets
    for path, digest in ((args.checkpoint, tail.CHECKPOINT_SHA), (args.start, fusion.START_SHA),
                         (args.a_checkpoint, init.A_SHA)):
        assert tail.sha(path) == digest, path
    raw = fusion.read_checked(args.source / 'eval64/per_pair.json', manifest['eval64/per_pair.json'])
    assert [p['case_id'] for p in pairs] == [r['case_id'] for r in raw]
    pool_path = args.source / 'eval64/pool3.npz'
    assert tail.sha(pool_path) == manifest['eval64/pool3.npz']
    with np.load(pool_path, allow_pickle=False) as pool:
        features = {name: pool[key] for name, key in dict(ARCHIVED, gt='gt').items()}

    f68 = tail.StateTextureB(color_channels=2, reference_channels=192)
    f68.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=False)['b'])
    f68.eval().requires_grad_(False)
    a, start = get_heads(args, (None, None, None, f68))
    args.heads = dict(A=init.head_hash(a), gated_f68=init.head_hash(start))
    assert args.heads['gated_f68'] == init.head_hash(f68)

    rows, archives = [], {}
    for p, row in zip(pairs, raw):
        case = p['case_id']
        assert row['category'] == p['category'] and row['pngs']['f68_selected'] == row['pngs']['f68_zero']
        store = args.source / 'fixed' / case
        paths = {name: store / (name + '.png') for name in ARCHIVED if name != CONTROL}
        paths[CONTROL] = original.single.test_paths(args, p, 'test64')['four_image']
        assert all(tail.sha(paths[key]) == row['pngs'][name] for key, name in ARCHIVED.items()), case
        for name, digest in args.heads.items():
            path = args.source / 'raw' / digest / (case + '.png')
            record = tail.read(path.with_suffix('.json'))
            assert (record['protocol_sha256'], record['case'], record['head_sha256']) == (
                args.source_sha, case, digest)
            assert tail.sha(path) == record['png_sha256'], path
            paths[name] = path
        renamed = {key: {name: row[key][old] for name, old in ARCHIVED.items()} for key in quality.FIELDS}
        renamed['texture']['gt'] = row['texture']['gt']
        rows.append(dict(case_id=case, category=p['category'], interior_px=row['interior_px'], **renamed))
        archives[case] = paths
    args.original_model = fusion.read_checked(args.source / 'model.json', manifest['model.json'])
    return args, rows, features, archives


def exact(actual, expected, label):
    assert actual.shape == expected.shape, label
    if not np.array_equal(actual, expected):
        difference = np.abs(actual.astype('int16') - expected.astype('int16'))
        changed = int(np.any(difference, axis=2).sum())
        raise RuntimeError(f'{label}: {changed} RGB pixels differ, maximum channel L1 {int(difference.max())}')


def recompose(args, archives, write_edits):
    edits = {}
    for p in args.pairs['test64']:
        case = p['case_id']
        mask = tail.case_mask(args, p)
        paths = archives[case]
        pictures = tuple(np.asarray(tail.rgb(paths[k])) for k in ROUTES)
        baseline = np.asarray(tail.rgb(paths[CONTROL]))
        exact(original.fuse(pictures, mask), baseline, (case, 'archived RGB recomposition'))
        if write_edits:
            off, _, a, gated = pictures
            image = original.fuse((off, gated, a, gated), mask)
            if not np.array_equal(image, baseline):
                path = args.run / 'three_images' / (case + '.png')
                ft.fused.save_png(path, image)
                edits[case] = path
    return edits


def score_three(args, rows, features, archives):
    scores, per_pair, pool_path = (args.run / name for name in ('metrics.json', 'per_pair.json', 'pool3.npz'))
    if all(p.is_file() for p in (scores, per_pair, pool_path)):
        result, scored = tail.read(scores), tail.read(per_pair)
        assert result['pairs'] == len(scored) == len(rows)
        assert [r['case_id'] for r in scored] == [r['case_id'] for r in rows]
        assert result['replacement_pass'] == all(result['replacement_checks'].values())
        edits = {case: args.run / 'three_images' / (case + '.png') for case in result[THREE + '_edited_cases']}
        for archived, original_row in zip(scored, rows):
            for field in quality.FIELDS:
                assert all(archived[field][k] == v for k, v in original_row[field].items())
            case = archived['case_id']
            if case in edits:
                assert tail.sha(edits[case]) == archived['pngs'][THREE]
        with np.load(pool_path, allow_pickle=False) as pool:
            assert pool[THREE].shape == (len(rows), 2048) and np.isfinite(pool[THREE]).all()
            for arm, vectors in features.items():
                np.testing.assert_array_equal(pool[arm], vectors)
        print('SHARE_THREE_REUSED', len(scored), len(edits), flush=True)
        return result, edits

    edits = recompose(args, archives, write_edits=True)
    print('SHARE_ARCHIVE_RGB_EXACT', len(rows), 'offline_changed', len(edits), flush=True)
    result, scored, pool = quality.evaluate(args, rows, features, edits, candidate=THREE, controls=tuple(ARCHIVED))
    g = result['groups']['all']
    base, three = [init.metrics_from_group(g, arm) for arm in (CONTROL, THREE)]
    tol = init.rules.TOLERANCE
    checks = dict(fid=three['fid'] <= base['fid'], band_mae=three['band_mae'] <= base['band_mae'],
                  contour_f1=three['contour_f1'] >= base['contour_f1'] * (1 - tol),
                  ssim=three['ssim'] >= base['ssim'] * (1 - tol))
    result.update(replacement_checks=checks, replacement_pass=all(checks.values()),
                  original_eight_gate=init.gates(g, THREE),
                  delta_vs_four={k: three[k] - base[k] for k in three},
                  structure_relative_tolerance=tol, new_diffusion_images=0)
    tail.write(per_pair, scored)
    np.savez_compressed(pool_path, **pool)
    tail.write(scores, result)
    print('SHARE_THREE_SCORED', len(rows), checks, flush=True)
    return result, edits


def benchmark_case(args, models, pair, mask, a, start, mode):
    pipe = models[1]
    fwd, decode = pipe.unet.forward, pipe.vae.decode
    unet_calls, events = 0, []

    def counted_unet(*pos, **named):
        nonlocal unet_calls
        unet_calls += 1
        return fwd(*pos, **named)

    def timed_decode(*pos, **named):
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        begin.record()
        image = decode(*pos, **named)
        end.record()
        events.append((begin, end))
        return image

    with patch.object(pipe.unet, 'forward', counted_unet), patch.object(pipe.vae, 'decode', timed_decode):
        if mode == 'original_four':
            images, generation = original.timed(original.four_images, args, models, pair, mask, a, start, cuda=True)
        else:
            images, generation = original.timed(shared_images, args, models, pair, mask, a, start,
                                                mode == THREE, cuda=True)
    fused, merge = original.timed(original.fuse, images, mask)
    assert (unet_calls, len(events)) == COUNTS[mode], (mode, unet_calls, len(events))
    row = dict(generation_ms=generation, vae_decode_gpu_ms=sum(b.elapsed_time(e) for b, e in events),
               fusion_ms=merge, total_ms=generation + merge, unet_calls=unet_calls, vae_decodes=len(events))
    return images, fused, row


@torch.no_grad()
def benchmark(args, archives, edits, pass_three):
    assert torch.cuda.device_count() == 1
    assert tail.sha(args.base_checkpoint) == init.BASE_SHA
    models = init.load(args)
    assert args.original == args.original_model
    models[1].set_progress_bar_config(disable=True)
    a, start = get_heads(args, models)
    assert (init.head_hash(a), init.head_hash(start)) == (args.heads['A'], args.heads['gated_f68'])
    modes = ('original_four', 'shared_four', THREE) if pass_three else ('original_four', 'shared_four')
    pairs = args.pairs['test64']

    def one(pair, index):
        case = pair['case_id']
        mask = tail.case_mask(args, pair)
        paths = archives[case]
        old = {name: np.asarray(tail.rgb(paths[name])) for name in (*ROUTES, CONTROL)}
        rotated = index % len(modes)
        order = modes[rotated:] + modes[:rotated]
        info = dict(case_id=case, category=pair['category'], order=order, arms={})
        for mode in order:
            images, final, timing = benchmark_case(args, models, pair, mask, a, start, mode)
            references = ('off', 'gated_f68', 'A', 'gated_f68') if mode == THREE else ROUTES
            for name, image in zip(references, images):
                exact(image, old[name], (case, mode, name))
            reference = np.asarray(tail.rgb(edits[case])) if mode == THREE and case in edits else old[CONTROL]
            exact(final, reference, (case, mode, 'fused'))
            info['arms'][mode] = timing
        return info

    warmup = [next(p for p in pairs if p['category'] == c) for c in tail.distill.CATEGORIES]
    qualification = []
    for i, pair in enumerate(warmup):
        qualification.append(one(pair, i))
        print('SHARE_GPU_WARMUP_EXACT', i + 1, 'of', len(warmup), flush=True)
    tail.write(args.run / 'qualification.json', dict(
        exact_archived_raw_and_fused=True, warmup=qualification, gpu=torch.cuda.get_device_name()))
    rows = []
    for i, pair in enumerate(pairs):
        rows.append(one(pair, i))
        if len(rows) % 8 == 0:
            tail.write(args.run / 'timing_rows.json', rows)
            print('SHARE_GPU_TIMED_EXACT', len(rows), 'of', len(pairs), flush=True)
    fields = ('generation_ms', 'vae_decode_gpu_ms', 'fusion_ms', 'total_ms')
    stats = {mode: {k: original.describe([r['arms'][mode][k] for r in rows]) for k in fields} for mode in modes}
    for mode in modes[1:]:
        stats[mode]['paired_speedup'] = original.describe(
            [r['arms']['original_four']['total_ms'] / r['arms'][mode]['total_ms'] for r in rows])
    assert tail.tensor_set(models[-1]) == args.original_model['frozen_model_hashes']
    assert (init.head_hash(a), init.head_hash(start)) == (args.heads['A'], args.heads['gated_f68'])
    tail.write(args.run / 'latency.json', dict(pairs=len(rows), gpu=torch.cuda.get_device_name(), modes=modes,
        exact_archived_raw_and_fused=True, stats=stats, counts={k: COUNTS[k] for k in modes},
        optimizer_updates=0, environment=environment()))
    return modes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('prior', type=Path)
    cli.add_argument('--check', action='store_true')
    opt = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    args, rows, features, archives = setup(opt.prior)
    if opt.check:
        recompose(args, archives, write_edits=False)
        print('SHARE_PRECHECK', len(rows), 'archived four outputs exact', flush=True)
        return
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / 'review.zip').is_file():
        manifest = tail.read(args.run / 'review_manifest.json')
        assert all(tail.sha(args.run / name) == sha for name, sha in manifest.items())
        return
    tail.write(args.run / 'protocol.json', dict(experiment=RUN, base_sha256=init.BASE_SHA,
        source_sha256=args.source_sha, archive_sha256=INIT_REVIEW_SHA, sampler=args.protocol['sampler'],
        pairs=[p['case_id'] for p in args.pairs['test64']], heads=args.heads, count_targets=COUNTS,
        three_change='replace original ungated f68 with the gated f68 image in the existing donor only',
        timing='batch=1, four per-class warmups, rotate route order, synchronized generation, CPU fusion separately',
        vae_timing='sum of decode CUDA event times, included in generation wall time',
        gates='FID and band MAE no higher than four, SSIM and contour F1 within 0.5% of four',
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), optimizer_updates=0))
    result, edits = score_three(args, rows, features, archives)
    modes = benchmark(args, archives, edits, result['replacement_pass'])
    tail.write(args.run / 'completion.json', dict(pairs=64, exact_four_archive=True, modes=modes,
        offline_three_passed=result['replacement_pass'], optimizer_updates=0))
    init.fid.pack(args.run, ['protocol.json', 'metrics.json', 'per_pair.json', 'pool3.npz',
                            'qualification.json', 'timing_rows.json', 'latency.json', 'completion.json'])
    print('SHARE_COMPLETE', tail.sha(args.run / 'review.zip'), flush=True)


if __name__ == '__main__':
    main()
