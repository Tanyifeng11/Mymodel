"""同卡比较直接分叉四图和单样本草图注意力 K/V 缓存。"""
import argparse
from contextlib import contextmanager, ExitStack
from functools import wraps
import os
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from adapter.attention_processor import LogoRefSAttnProcessor2_0
from tools import e2_b_shared_s0_direct as direct
from tools.e2_fft_experiment import environment


shared, tail, init = direct.shared, direct.tail, direct.init
RUN = 'shared_s0_sketch_kv_20261130'
PRIOR_SHA = 'c7bdd5d538a2d4ebcb5687e408d94498c3189de13c1968c96587775b268289d8'
TIMING_SHA = 'b379bfcec487f3bf611a861518be4cf398feacdf026ae37f9365a81faf334d19'
BASE, CACHED = 'direct_fork', 'sketch_kv'
ARMS = (BASE, CACHED)
FIELDS = (*direct.FIELDS, 'peak_allocated_bytes', 'peak_above_start_bytes')
IMAGES = (*shared.ROUTES, shared.CONTROL)


@contextmanager
def sketch_projections(unet, reuse, audit):
    """只在当前样本的冻结推理内复用同一草图张量的参考 K/V。"""
    assert not torch.is_grad_enabled()

    def monitor(projection, row):
        forward = projection.forward
        source = value = None
        version = None

        @wraps(forward)
        def project(tensor):
            nonlocal source, value, version
            row['requests'] += 1
            if reuse:
                # 推理张量没有版本计数，参考状态在本次调用中只读。
                current_version = None if tensor.is_inference() else tensor._version
                if tensor is source and current_version == version:
                    return value
            result = forward(tensor)
            row['computed'] += 1
            if reuse:
                source, version, value = tensor, current_version, result
                row['cached_bytes'] = value.numel() * value.element_size()
            return result

        return project

    with ExitStack() as stack:
        for name, processor in unet.attn_processors.items():
            if isinstance(processor, LogoRefSAttnProcessor2_0):
                for key in ('to_k_ref', 'to_v_ref'):
                    projection = getattr(processor, key)
                    assert not projection.weight.requires_grad
                    row = audit[name + '/' + key] = dict(requests=0, computed=0, cached_bytes=0)
                    stack.enter_context(patch.object(projection, 'forward', monitor(projection, row)))
        assert audit
        yield


def setup(prior):
    args, archives = direct.setup(prior)
    before = args.run
    assert tail.sha(before / 'review.zip') == PRIOR_SHA
    manifest = tail.read(before / 'review_manifest.json')
    protocol = shared.fusion.read_checked(before / 'protocol.json', manifest['protocol.json'])
    pairs = [dict(case=p['case_id'], category=p['category']) for p in args.pairs['test64']]
    assert protocol['pairs'] == pairs and protocol['sampler'] == args.protocol['sampler']
    assert protocol['base_sha256'] == init.BASE_SHA and protocol['batch'] == 1
    args.run = before.parent / RUN
    return args, archives, pairs


def render_case(args, models, pair, mask, heads, arm, timed):
    projections = {}
    cache = sketch_projections(models[1].unet, arm == CACHED, projections)
    images, final, record = direct.render(args, models, pair, mask, (*heads, None),
                                          direct.DIRECT, timed, reference_projections=cache)
    calls = record['unet_calls'] // 2
    assert all(r['requests'] == calls and r['computed'] == (1 if arm == CACHED else calls)
               for r in projections.values()), (pair['case_id'], arm, projections)
    totals = {k: sum(row[k] for row in projections.values()) for k in ('requests', 'computed', 'cached_bytes')}
    record.update(projection_layers=len(projections) // 2, sketch_kv=totals)
    return (*images, final), record


def one(args, models, pair, mask, heads, expected, arm, timed):
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    pictures, record = render_case(args, models, pair, mask, heads, arm, timed)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    for name, picture in zip(IMAGES, pictures):
        shared.exact(picture, expected[name], (pair['case_id'], arm, name))
    record.update(peak_allocated_bytes=peak, peak_above_start_bytes=peak - start)
    return record


@torch.no_grad()
def benchmark(args, archives):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'NVIDIA A30'
    assert tail.sha(args.base_checkpoint) == init.BASE_SHA
    models = init.load(args)
    assert args.original == args.original_model
    models[1].set_progress_bar_config(disable=True)
    heads = shared.get_heads(args, models)
    head_hashes = (args.heads['A'], args.heads['gated_f68'])
    assert tuple(init.head_hash(h) for h in heads) == head_hashes
    pairs = args.pairs['test64']

    def inputs(pair):
        case = pair['case_id']
        mask = tail.case_mask(args, pair)
        expected = {n: np.asarray(tail.rgb(archives[case][n])) for n in (*shared.ROUTES, shared.CONTROL)}
        return mask, expected

    qualification = []
    for pair in pairs:
        mask, expected = inputs(pair)
        value = one(args, models, pair, mask, heads, expected, CACHED, timed=False)
        qualification.append(dict(case_id=pair['case_id'], category=pair['category'], audit=value))
        print('SKETCH_KV_EXACT', len(qualification), 'of', len(pairs), flush=True)
    tail.write(args.run / 'qualification.json', dict(rows=qualification, exact_images=True))

    timings = []
    for index, pair in enumerate(pairs):
        mask, expected = inputs(pair)
        order = ARMS if index % 2 == 0 else ARMS[::-1]
        scored = {arm: one(args, models, pair, mask, heads, expected, arm, timed=True) for arm in order}
        timings.append(dict(case_id=pair['case_id'], category=pair['category'], order=order, arms=scored))
        tail.write(args.run / 'timing_rows.json', timings)
        print('SKETCH_KV_TIMED', len(timings), 'of', len(pairs), flush=True)

    describe = direct.original.describe
    summary = {mode: {key: describe([r['arms'][mode][key] for r in timings]) for key in FIELDS} for mode in ARMS}
    differences = {}
    for key in ('denoise_ms', 'total_ms', 'peak_allocated_bytes'):
        values = [r['arms'][BASE][key] - r['arms'][CACHED][key] for r in timings]
        differences[key] = dict(describe(values), cached_lower=sum(value > 0 for value in values))
    assert tail.tensor_set(models[-1]) == args.original_model['frozen_model_hashes']
    assert tuple(init.head_hash(h) for h in heads) == head_hashes
    tail.write(args.run / 'latency.json', dict(pairs=len(timings), gpu=torch.cuda.get_device_name(),
        summary=summary, paired_base_minus_cached=differences, exact_images=True,
        optimizer_updates=0, environment=environment()))


def quality_inputs(prior):
    args, rows, features, archives = shared.setup(prior)
    timing = args.run.parent / RUN
    assert tail.sha(timing / 'review.zip') == TIMING_SHA
    manifest = tail.read(timing / 'review_manifest.json')
    checked = shared.fusion.read_checked
    run = checked(timing / 'protocol.json', manifest['protocol.json'])
    qualified = checked(timing / 'qualification.json', manifest['qualification.json'])
    latency = checked(timing / 'latency.json', manifest['latency.json'])
    pairs = args.pairs['test64']
    selected = [row for cat in tail.distill.CATEGORIES for row in [p for p in pairs if p['category'] == cat][:2]]
    assert run['pairs'] == [dict(case=p['case_id'], category=p['category']) for p in selected]
    assert run['source_protocol_sha256'] == args.source_sha and run['heads'] == args.heads
    assert run['sampler'] == args.protocol['sampler'] and run['base_sha256'] == init.BASE_SHA
    assert run['batch'] == 1 and run['job_id'] == '128385' and run['f68_sha256'] == tail.CHECKPOINT_SHA
    assert qualified['exact_images'] and latency['exact_images'] and latency['pairs'] == len(selected) == 8
    assert [r['case_id'] for r in qualified['rows']] == [p['case_id'] for p in selected]
    for pair in pairs:
        assert tail.sha(args.data / pair['gt']) == args.gt_hashes[pair['case_id']]
    args.run = timing / 'quality64'
    return args, rows, features, archives, {r['case_id']: r['audit'] for r in qualified['rows']}


@torch.no_grad()
def quality64(prior, check):
    args, rows, features, archives, reused = quality_inputs(prior)
    if check:
        shared.recompose(args, archives, write_edits=False)
        print('SKETCH_KV_SCORE_PRECHECK', len(rows), len(reused), flush=True)
        return
    if (args.run / 'review.zip').is_file():
        manifest = tail.read(args.run / 'review_manifest.json')
        assert all(tail.sha(args.run / name) == digest for name, digest in manifest.items())
        return

    progress = args.run / 'cases'
    progress.mkdir(parents=True, exist_ok=True)
    protocol_path = args.run / 'protocol.json'
    protocol = dict(pairs=[dict(case_id=r['case_id'], category=r['category']) for r in rows],
                    source_protocol_sha256=args.source_sha, timing_review_sha256=TIMING_SHA,
                    base_sha256=init.BASE_SHA, heads=args.heads, sampler=args.protocol['sampler'], batch=1,
                    verified_in_128385=list(reused), optimizer_updates=0)
    if protocol_path.is_file():
        assert tail.read(protocol_path) == protocol
    else:
        tail.write(protocol_path, protocol)
    digest = tail.sha(protocol_path)
    pairs = args.pairs['test64']
    models = None
    if any(case not in reused and not (progress / (case + '.json')).exists() for case in archives):
        assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'NVIDIA A30'
        assert tail.sha(args.base_checkpoint) == init.BASE_SHA
        models = init.load(args)
        assert args.original == args.original_model
        models[1].set_progress_bar_config(disable=True)
        heads = shared.get_heads(args, models)
        assert tuple(init.head_hash(h) for h in heads) == (args.heads['A'], args.heads['gated_f68'])

    records, edits = [], {}
    for pair, row in zip(pairs, rows):
        case = pair['case_id']
        saved = progress / (case + '.json')
        candidate = args.run / 'edited_images' / (case + '.png')
        if saved.is_file():
            record = tail.read(saved)
            assert (record['protocol_sha256'], record['case_id']) == (digest, case)
        else:
            changed = dict.fromkeys(IMAGES, 0)
            png = row['pngs'][shared.CONTROL]
            if case in reused:
                audit = reused[case]
            else:
                mask = tail.case_mask(args, pair)
                pictures, audit = render_case(args, models, pair, mask, heads, CACHED, timed=False)
                for name, picture in zip(IMAGES, pictures):
                    expected = np.asarray(tail.rgb(archives[case][name]))
                    assert picture.shape == expected.shape
                    changed[name] = int(np.count_nonzero(np.any(picture != expected, axis=2)))
                if changed[shared.CONTROL]:
                    shared.ft.fused.save_png(candidate, pictures[-1])
                    png = tail.sha(candidate)
            record = dict(case_id=case, category=pair['category'], protocol_sha256=digest,
                          from_128385=case in reused, changed_rgb_pixels=changed, final_png_sha256=png,
                          audit=audit)
            tail.write(saved, record)
        if record['changed_rgb_pixels'][shared.CONTROL]:
            assert tail.sha(candidate) == record['final_png_sha256']
            edits[case] = candidate
        else:
            assert record['final_png_sha256'] == row['pngs'][shared.CONTROL]
        records.append(record)
        print('SKETCH_KV_SCORE_VERIFIED', len(records), 'of', len(pairs), 'changed', len(edits), flush=True)

    if models is not None:
        assert tail.tensor_set(models[-1]) == args.original_model['frozen_model_hashes']
        assert tuple(init.head_hash(h) for h in heads) == (args.heads['A'], args.heads['gated_f68'])
    result, per_pair, pool = shared.quality.evaluate(args, rows, features, edits,
        candidate=CACHED, controls=('off', 'on', 'blend', shared.CONTROL))
    groups = result['groups']['all']
    compared = {name: init.metrics_from_group(groups, name) for name in ('off', shared.CONTROL, CACHED)}
    result.update(summary=compared, acceptance=init.gates(groups, CACHED),
                  exact_final_pairs=len(rows) - len(edits),
                  exact_five_image_pairs=sum(not any(r['changed_rgb_pixels'].values()) for r in records),
                  prior_pairs=len(reused), new_pairs=len(rows) - len(reused),
                  job_id=os.environ.get('SLURM_JOB_ID'), optimizer_updates=0)
    tail.write(args.run / 'pixel_checks.json', records)
    tail.write(args.run / 'per_pair.json', per_pair)
    np.savez_compressed(args.run / 'pool3.npz', **pool)
    tail.write(args.run / 'metrics.json', result)
    init.fid.pack(args.run, ['protocol.json', 'pixel_checks.json', 'per_pair.json', 'pool3.npz', 'metrics.json'])
    print('SKETCH_KV_SCORE_COMPLETE', tail.sha(args.run / 'review.zip'), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('prior', type=Path)
    cli.add_argument('--check', action='store_true')
    cli.add_argument('--quality64', action='store_true')
    opt = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    if opt.quality64:
        quality64(opt.prior, opt.check)
        return
    args, archives, pairs = setup(opt.prior)
    if opt.check:
        shared.recompose(args, archives, write_edits=False)
        print('SKETCH_KV_PRECHECK', len(pairs), flush=True)
        return
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / 'review.zip').is_file():
        manifest = tail.read(args.run / 'review_manifest.json')
        assert all(tail.sha(args.run / name) == sha for name, sha in manifest.items())
        return
    tail.write(args.run / 'protocol.json', dict(pairs=pairs, arms=ARMS, batch=1, sampler=args.protocol['sampler'],
        source_protocol_sha256=args.source_sha, previous_review_sha256=PRIOR_SHA, base_sha256=init.BASE_SHA,
        f68_sha256=tail.CHECKPOINT_SHA, heads=args.heads, direct_counts=direct.COUNTS[direct.DIRECT],
        cache='only sketch-reference K/V from frozen linear layers, one sample per scope',
        timing='qualify all eight using the archive then pair both arms on the same card, alternate order',
        memory='PyTorch peak allocated bytes including weights, reset per arm after sync',
        job_id=os.environ.get('SLURM_JOB_ID'), optimizer_updates=0))
    benchmark(args, archives)
    init.fid.pack(args.run, ['protocol.json', 'qualification.json', 'timing_rows.json', 'latency.json'])
    print('SKETCH_KV_COMPLETE', tail.sha(args.run / 'review.zip'), flush=True)


if __name__ == '__main__':
    main()
