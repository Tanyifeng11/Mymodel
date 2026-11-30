"""原 64 对每类前两对的 E2 四图无损优化及 127791 单头同卡计时。"""
import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from functools import wraps
from inspect import signature
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import cv2
import numpy as np
import torch

from tools import e2_b_shared_s0_fusion as shared
from tools.e2_b_127791_full import WEIGHTS_SHA
from tools.e2_fft_experiment import environment


init, tail, ft = shared.init, shared.tail, shared.ft
original, single = shared.original, shared.original.single
RUN = 'shared_s0_conditions_direct_20261130'
CURRENT, PREP, DIRECT, SINGLE = 'shared_four', 'shared_conditions', 'direct_fork', 'single_127791'
MODES = (CURRENT, PREP, DIRECT, SINGLE)
COUNTS = {CURRENT: (206, 156, 4), PREP: (206, 156, 4), DIRECT: (206, 106, 4), SINGLE: (100, 50, 1)}
CONDITION_KEYS = ('text', 'sketch_vae', 'sketch_unet', 'bfm', 'b_inputs')
FIELDS = ('condition_ms', 'denoise_ms', 'vae_decode_ms', 'fusion_ms', 'generation_ms', 'total_ms', 'other_ms')


class Stages:
    """同步计时仅放在阶段边界，连续去噪保持原来的调度。"""

    def __init__(self, enabled):
        self.enabled = enabled
        self.values = dict.fromkeys(FIELDS[:4], 0.0)
        self.denoise_start = None
        self.depth = 0

    def pre_unet(self, _module, _pos):
        if self.enabled and self.denoise_start is None:
            assert not self.depth
            torch.cuda.synchronize()
            self.denoise_start = perf_counter_ns()

    def finish_denoise(self):
        if self.denoise_start is not None:
            torch.cuda.synchronize()
            self.values['denoise_ms'] += (perf_counter_ns() - self.denoise_start) / 1e6
            self.denoise_start = None

    def span(self, name, fn, *pos, **named):
        if not self.enabled or self.depth:
            return fn(*pos, **named)
        self.finish_denoise()
        torch.cuda.synchronize()
        begin = perf_counter_ns()
        self.depth += 1
        try:
            return fn(*pos, **named)
        finally:
            self.depth -= 1
            torch.cuda.synchronize()
            self.values[name] += (perf_counter_ns() - begin) / 1e6


def normalized_arguments(sig, pos, named):
    bound = sig.bind(*pos, **named)
    bound.apply_defaults()
    return {k: str(v) if isinstance(v, torch.device) else torch.from_numpy(v) if isinstance(v, np.ndarray) else v
            for k, v in bound.arguments.items()}


def condition_hooks(stack, stage, core, pipe, adapter, reuse):
    """缓存限于当前配对，保留 BFM 与参考注意力写入的状态。"""
    counts = Counter()

    def install(owner, attr, name, multi_path=False, state=None, cacheable=True):
        fn = getattr(owner, attr)
        sig = signature(fn)
        cache = {}

        @wraps(fn)
        def operation(*pos, **named):
            if not reuse or not cacheable:
                counts[name] += 1
                return fn(*pos, **named)
            inputs = normalized_arguments(sig, pos, named)
            key = str(inputs['path']) if multi_path else None
            if key in cache:
                original_inputs, value, saved_state = cache[key]
                assert shared.same_condition(inputs, original_inputs), name
                if state is not None:
                    state[1](saved_state)
                return value
            counts[name] += 1
            value = fn(*pos, **named)
            cache[key] = (inputs, value, state[0]() if state is not None else None)
            return value

        @wraps(fn)
        def wrapped(*pos, **named):
            return stage.span('condition_ms', operation, *pos, **named)

        stack.enter_context(patch.object(owner, attr, wrapped))

    def snapshot_reference():
        return {name: p.cache['hidden_states'] for name, p in pipe.reference_unet.attn_processors.items()
                if 'attn1' in name}

    def restore_reference(saved):
        for name, value in saved.items():
            pipe.reference_unet.attn_processors[name].cache['hidden_states'] = value

    def restore_bfm(saved):
        adapter.features = saved

    install(core, 'tensor', 'image_tensor', multi_path=True)
    install(pipe, 'encode_prompt', 'text')
    install(pipe.vae, 'encode', 'sketch_vae')
    install(pipe.reference_unet, 'forward', 'sketch_unet', state=(snapshot_reference, restore_reference))
    install(adapter, 'condition', 'bfm', state=(lambda: adapter.features, restore_bfm))
    install(tail.joint.data, 'inputs', 'b_inputs')
    install(tail, 'case_mask', 'mask', cacheable=False)
    install(tail, 'latent_gate', 'gate')
    install(single, 'conditions', 'single_mask', cacheable=False)
    return counts


@dataclass
class ForkState:
    index: int
    z: torch.Tensor
    epsilon: torch.Tensor


class SnapshotTap(tail.repair.Tap):
    def __init__(self, pipe, values, split):
        super().__init__(pipe, None, values, end=tail.LAST)
        self.split = split
        self.fork = None

    def step(self, epsilon, timestep, sample, *pos, **named):
        if self.index == self.split:
            self.fork = ForkState(self.index, sample.clone(), epsilon.clone())
        return super().step(epsilon, timestep, sample, *pos, **named)


def continue_s0(pipe, adapter, context, values, state, module, stop):
    """从修正前状态回放，分叉步沿用原 CFG 噪声预测。"""
    tap = tail.repair.Tap(pipe, module, values, end=tail.LAST)
    tap.original = pipe.scheduler.step
    tap.index = state.index
    z = state.z
    for index in range(state.index, min(stop + 1, tail.LAST)):
        t = pipe.scheduler.timesteps[index]
        if index == state.index:
            epsilon = state.epsilon
        else:
            latent = pipe.scheduler.scale_model_input(torch.cat([z, z]), t)
            outputs = []
            for i, (inputs, features) in enumerate(context):
                adapter.features = features
                outputs.append(pipe.unet(latent[i].unsqueeze(0), t, **inputs)[0])
            conditioned, unconditioned = outputs
            epsilon = unconditioned + 7.0 * (conditioned - unconditioned)
        if index == stop:
            return ForkState(index, z, epsilon)
        z = tap.step(epsilon, t, z, eta=0.0, return_dict=False)[0]
    assert stop == tail.LAST == tap.index
    return z


def direct_images(args, models, pair, mask, a, start):
    core, pipe, net, f68 = models[:4]
    values, _ = tail.joint.data.inputs(args, pair, tail.CONDITION, 'raw')
    ref = args.out / 'cases' / pair['case_id'] / (tail.CONDITION + '_ref.png')
    features = tail.joint.projected(net, core.tensor(args.data / pair['sketch']).to(args.device).half(),
                                    core.tensor(ref).to(args.device).half())
    fn, context = pipe.unet.forward, []

    def record(sample, t, **named):
        if len(context) < 2:
            context.append((named, net.adapter.features))
        return fn(sample, t, **named)

    split = args.protocol['sampler']['b_active'][0]
    try:
        with SnapshotTap(pipe, values, split) as tap, patch.object(pipe.unet, 'forward', record):
            off, _ = tail.joint.image(args, core, pipe, net, pair, features)
        assert tap.index == tail.LAST and tap.fork.index == split and len(context) == 2
        assert type(pipe.scheduler).__name__ == 'DDIMScheduler'
        on_z = continue_s0(pipe, net.adapter, context, values, tap.fork, f68, tail.LAST)
        on = ft.rgb8(tail.decode(pipe, on_z))
        gate = tail.latent_gate(mask, args.device)
        coarse = tail.TailResidual(f68, None, gate, index=split)
        fork44 = continue_s0(pipe, net.adapter, context, values, tap.fork, coarse, tail.FIRST)
        branches = [np.asarray(off), on]
        for head in (a, start):
            module = tail.TailResidual(f68, head, gate, index=tail.FIRST)
            z = continue_s0(pipe, net.adapter, context, values, fork44, module, tail.LAST)
            branches.append(ft.rgb8(tail.decode(pipe, z)))
        return tuple(branches)
    finally:
        net.adapter.clear()


def render(args, models, pair, mask, heads, mode, timed, *, reference_projections=None):
    core, pipe, net = models[:3]
    a, start, single_b = heads
    stage = Stages(timed)
    unet, decode, step = pipe.unet.forward, pipe.vae.decode, pipe.scheduler.step
    counts = Counter()

    @wraps(unet)
    def count_unet(*pos, **named):
        counts['unet'] += 1
        return unet(*pos, **named)

    @wraps(step)
    def count_step(*pos, **named):
        counts['scheduler'] += 1
        return step(*pos, **named)

    @wraps(decode)
    def measure_decode(*pos, **named):
        counts['decode'] += 1
        return stage.span('vae_decode_ms', decode, *pos, **named)

    reuse = mode in (PREP, DIRECT)
    if timed:
        torch.cuda.synchronize()
        begin = perf_counter_ns()
    with ExitStack() as stack:
        if reference_projections is not None:
            stack.enter_context(reference_projections)
        stack.enter_context(patch.object(pipe.unet, 'forward', count_unet))
        stack.enter_context(patch.object(pipe.vae, 'decode', measure_decode))
        stack.enter_context(patch.object(pipe.scheduler, 'step', count_step))
        hook = pipe.unet.register_forward_pre_hook(stage.pre_unet)
        stack.callback(hook.remove)
        condition_counts = condition_hooks(stack, stage, core, pipe, net.adapter, reuse)
        if mode == DIRECT:
            images = direct_images(args, models, pair, mask, a, start)
        elif mode == SINGLE:
            images = (single.full(args, models, pair, single_b)[2],)
        else:
            images = shared.shared_images(args, models, pair, mask, a, start, False)
        stage.finish_denoise()
    observed = tuple(counts[key] for key in ('unet', 'scheduler', 'decode'))
    assert observed == COUNTS[mode], (mode, observed)
    expected_prep = 5 if mode == CURRENT else 1
    assert all(condition_counts[k] == expected_prep for k in CONDITION_KEYS), (mode, condition_counts)
    if timed:
        torch.cuda.synchronize()
        generation = (perf_counter_ns() - begin) / 1e6
    final = images[0] if mode == SINGLE else stage.span('fusion_ms', original.fuse, images, mask)
    record = dict(unet_calls=observed[0], scheduler_steps=observed[1], vae_decodes=observed[2],
                  condition_calls=dict(condition_counts))
    if timed:
        parts = stage.values
        other = generation - sum(parts[k] for k in ('condition_ms', 'denoise_ms', 'vae_decode_ms'))
        assert other >= 0
        record.update(parts, generation_ms=generation, total_ms=generation + parts['fusion_ms'], other_ms=other)
    return images, final, record


def setup(prior):
    args, _, _, archives = shared.setup(prior)
    origin = args.run.parent
    args.run = origin / RUN
    frozen = origin / original.source.RUN
    manifest = tail.read(frozen / 'review_manifest.json')
    contract = shared.fusion.read_checked(frozen / 'protocol.json', manifest['protocol.json'])
    args.control_digest = contract['control_head_digest']
    args.control_weights = origin / 'validation/step64/B.pt'
    assert tail.sha(args.control_weights) == contract['control_weights_sha256'] == WEIGHTS_SHA
    _, _, refs = shared.quality.load(args, frozen)
    pairs = args.pairs['test64']
    selected = [p for c in tail.distill.CATEGORIES for p in [q for q in pairs if q['category'] == c][:2]]
    assert len(selected) == 8 and Counter(p['category'] for p in selected) == dict.fromkeys(tail.distill.CATEGORIES, 2)
    args.pairs['test64'] = selected
    for pair in selected:
        case = pair['case_id']
        archives[case][SINGLE] = refs[case]['single']
    return args, archives


@torch.no_grad()
def benchmark(args, archives):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'NVIDIA A30'
    assert tail.sha(args.base_checkpoint) == init.BASE_SHA
    models = init.load(args)
    assert args.original == args.original_model
    models[1].set_progress_bar_config(disable=True)
    a, start = shared.get_heads(args, models)
    single_b, _ = original.source.restore_control(args, models)
    single_b.eval().requires_grad_(False)
    heads = (a, start, single_b)
    digests = (args.heads['A'], args.heads['gated_f68'], args.control_digest)
    assert tuple(init.head_hash(h) for h in heads) == digests
    pairs = args.pairs['test64']

    def one(pair, index, timed):
        case = pair['case_id']
        mask = tail.case_mask(args, pair)
        old = {n: np.asarray(tail.rgb(archives[case][n])) for n in (*shared.ROUTES, shared.CONTROL, SINGLE)}
        rotation = index % len(MODES)
        order = MODES[rotation:] + MODES[:rotation]
        info = dict(case_id=case, category=pair['category'], order=order, arms={})
        for mode in order:
            images, final, measured = render(args, models, pair, mask, heads, mode, timed)
            raw = (SINGLE,) if mode == SINGLE else shared.ROUTES
            for name, image in zip(raw, images):
                shared.exact(image, old[name], (case, mode, name))
            target = SINGLE if mode == SINGLE else shared.CONTROL
            shared.exact(final, old[target], (case, mode, 'final'))
            info['arms'][mode] = measured
        return info

    qualification = []
    for i, pair in enumerate(pairs):
        qualification.append(one(pair, i, timed=False))
        print('DIRECT_EXACT', len(qualification), 'of', len(pairs), pair['category'], flush=True)
    tail.write(args.run / 'qualification.json', dict(pairs=len(qualification), rows=qualification,
        all_pixels_exact=True, gpu=torch.cuda.get_device_name()))

    rows = []
    for i, pair in enumerate(pairs):
        rows.append(one(pair, i, timed=True))
        tail.write(args.run / 'timing_rows.json', rows)
        print('DIRECT_TIMED', len(rows), 'of', len(pairs), flush=True)
    stats = {mode: {k: original.describe([r['arms'][mode][k] for r in rows]) for k in FIELDS} for mode in MODES}
    for mode in MODES[1:]:
        stats[mode]['paired_difference_ms'] = original.describe(
            [r['arms'][CURRENT]['total_ms'] - r['arms'][mode]['total_ms'] for r in rows])
        stats[mode]['paired_speedup'] = original.describe(
            [r['arms'][CURRENT]['total_ms'] / r['arms'][mode]['total_ms'] for r in rows])
    assert tail.tensor_set(models[-1]) == args.original_model['frozen_model_hashes']
    assert tuple(init.head_hash(h) for h in heads) == digests
    tail.write(args.run / 'latency.json', dict(pairs=len(rows), modes=MODES, stats=stats, counts=COUNTS,
        gpu=torch.cuda.get_device_name(), exact_archived_pixels=True, optimizer_updates=0, environment=environment()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('prior', type=Path)
    cli.add_argument('--check', action='store_true')
    opt = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    args, archives = setup(opt.prior)
    if opt.check:
        shared.recompose(args, archives, write_edits=False)
        print('DIRECT_PRECHECK', len(args.pairs['test64']), 'four-image and single archives verified', flush=True)
        return
    args.run.mkdir(parents=True, exist_ok=True)
    if (args.run / 'review.zip').is_file():
        manifest = tail.read(args.run / 'review_manifest.json')
        assert all(tail.sha(args.run / name) == sha for name, sha in manifest.items())
        return
    tail.write(args.run / 'protocol.json', dict(experiment=RUN, source_protocol_sha256=args.source_sha,
        base_sha256=init.BASE_SHA, f68_sha256=tail.CHECKPOINT_SHA, weights_127791_sha256=WEIGHTS_SHA,
        heads=dict(args.heads, single_127791=args.control_digest), sampler=args.protocol['sampler'],
        pairs=[dict(case=p['case_id'], category=p['category']) for p in args.pairs['test64']], modes=MODES,
        count_targets=COUNTS, batch=1, before_timing='8 pairs checked per mode against archived RGB8',
        timing='synchronized wall clock by stage with identical hooks, conditioning output cached only in prep and direct',
        denoise='contiguous from first main UNet call to condition or VAE boundary; includes between-call DDIM and B',
        original_fusion=True, shared_prefix_b_active_index=25, split_gated_index=44,
        slurm_job_id=os.environ.get('SLURM_JOB_ID'), optimizer_updates=0))
    benchmark(args, archives)
    init.fid.pack(args.run, ['protocol.json', 'qualification.json', 'timing_rows.json', 'latency.json'])
    print('DIRECT_COMPLETE', tail.sha(args.run / 'review.zip'), flush=True)


if __name__ == '__main__':
    main()
