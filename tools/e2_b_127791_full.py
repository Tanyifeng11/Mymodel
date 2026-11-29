"""用冻结的 127791 B 对 BF 正式测试集做同初噪开关评测。"""
import argparse
from collections import Counter
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

from tools import e2_b_fixed_band_continue64 as source
from tools import e2_b_127791_full_inputs as inputs
from tools import e2_b_127791_full_metrics as metrics


single, init, tail = source.single, source.init, source.tail
ARMS = ('off', 'on')
FEATURES = (*ARMS, 'gt')
SHARD_SIZE = 32
WEIGHTS_SHA = '31355b8e02a5328c62fabfc71f50a202f6cd79541baeb38b25a693f61207dab5'
RUN = 'full_clean_test_b_on_off_20261129'


def setup(prior, device):
    args, _, original, _ = source.setup(prior, device)
    assert original['control_weights_sha256'] == WEIGHTS_SHA
    frozen = args.run
    assert tail.read(frozen/'completion.json')['additional_updates'] == 0
    audit64 = tail.read(frozen/'review_manifest.json')
    known64 = single.fusion.read_checked(frozen/'frozen64/per_pair.json', audit64['frozen64/per_pair.json'])
    assert len(known64) == len(args.pairs['test64']) == 64
    args.cached = {}
    for pair, row in zip(args.pairs['test64'], known64):
        assert pair['case_id'] == row['case_id']
        off = single.test_paths(args, pair, 'test64')['off']
        on = frozen/'renders'/args.control_digest/(pair['case_id']+'.png')
        hashes = dict(off=row['pngs']['off'], on=row['pngs'][source.CONTROL])
        args.cached[pair['case_id']] = (pair, dict(off=off, on=on), hashes)

    args.validation_protocol = args.out/'protocol.json'
    origin = args.control_weights.parents[4]
    ancestor = tail.read(origin/'protocol.json')
    args.b_training_cases = [*ancestor['training_order'], *(p['case_id'] for p in args.train_order)]
    pairs, audit = inputs.manifest(args)
    args.run = args.control_weights.parents[2]/RUN
    args.out = args.run/'inputs'
    args.spec = args.run/'protocol.json'
    spec = dict(
        job=127791, step=64, checkpoint_sha256=WEIGHTS_SHA, head_sha256=args.control_digest,
        base_sha256=init.BASE_SHA, f68_template_sha256=tail.CHECKPOINT_SHA,
        sampler=args.protocol['sampler'], injected_steps=list(range(tail.FIRST, tail.LAST)),
        seed=42, prebranch_steps=tail.FIRST, optimizer_updates=0, metric_assets=args.protocol['metric_assets'],
        input_audit=audit, pairs=len(pairs), manifest_blocks=SHARD_SIZE,
        code={name:tail.sha(Path(__file__).with_name(name)) for name in (
            'e2_b_127791_full.py', 'e2_b_127791_full_inputs.py', 'e2_b_127791_full_metrics.py',
            'e2_b_epoch20_single.py', 'e2_f68_real_paired.py')})
    return args, pairs, spec


def png(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    Image.fromarray(data).save(temporary, format='PNG')
    temporary.replace(path)


def materialize(args, pair):
    pair = dict(pair)
    case = args.out/'cases'/pair['case_id']
    sketch = args.data/pair['sketch']
    mask_path, ref_path = case/'mask.png', case/'original_ref.png'
    mask = tail.distill.prepare_evaluation_masks(tail.SIZE, sketch_path=str(sketch),
                                                mask_policy='sketch_only')['garment']
    if mask is None:
        mask = np.zeros(tail.SIZE[::-1], dtype=bool)
    png(mask_path, mask.astype(np.uint8)*255)
    ref = tail.rgb(args.data/pair['texture']).resize(tail.SIZE, Image.Resampling.BICUBIC)
    png(ref_path, np.asarray(ref))
    pair.update(mask_sha256=tail.sha(mask_path),
                reference_hashes={tail.CONDITION:tail.sha(ref_path)},
                input_sha256={key:tail.sha(args.data/pair[key]) for key in ('sketch', 'texture', 'gt')})
    return pair, mask


@torch.no_grad()
def render(args, models, head, pair, mask):
    core, pipe, net = models[:3]
    start = single.full(args, models, pair, stop_at_prefix=True)
    try:
        predictor = tail.repair.FrozenPredictor(args, core, pipe, net, [pair], (tail.CONDITION,))
        entry = dict(pair=pair, condition=tail.CONDITION)
        values = single.conditions(args, pair, mask)
        pipe.scheduler.set_timesteps(tail.LAST, device=args.device)
        first, epsilon = (start[key].to(args.device) for key in ('z', 'epsilon'))
        times = pipe.scheduler.timesteps
        assert int(times[tail.FIRST]) == start['t']
        result = {}
        for arm in ARMS:
            latent, predicted = first, epsilon
            for index, t in enumerate(times[tail.FIRST:], tail.FIRST):
                if index > tail.FIRST:
                    predicted = predictor.epsilon(latent, t, entry)
                if arm == 'on':
                    alpha = pipe.scheduler.alphas_cumprod[int(t)].to(latent.device).float()
                    x0 = (latent.float()-(1-alpha).sqrt()*predicted.float())/alpha.sqrt()
                    delta = head(latent.float(), x0, timestep=t.reshape(1), **values)
                    predicted = (predicted.float()-(alpha/(1-alpha)).sqrt()*delta).to(predicted.dtype)
                latent = pipe.scheduler.step(predicted, t, latent, eta=0, return_dict=False)[0]
            result[arm] = (latent.cpu(), single.ft.rgb8(tail.decode(pipe, latent)))
        return result
    finally:
        net.adapter.clear()


def same_inputs(a, b):
    return all(a[key] == b[key] for key in ('case_id', 'sketch', 'texture', 'gt', 'caption', 'seed'))


def qualify(args, models, head, pairs):
    reps = {}
    for pair in pairs:
        previous = args.cached.get(pair['case_id'])
        if pair['category'] not in reps or (previous and same_inputs(pair, previous[0])):
            reps[pair['category']] = pair
    checks, validated_archive = [], set()
    for row in reps.values():
        pair, mask = materialize(args, row)
        outputs = render(args, models, head, pair, mask)
        check = dict(case_id=pair['case_id'], category=pair['category'], exact_pipeline_replay={})
        noises = {}
        for arm, module in (('off', None), ('on', head)):
            _, latent, pixels, noises[arm] = single.full(args, models, pair, module)
            assert torch.equal(latent, outputs[arm][0]), (row['case_id'], arm, 'latent')
            np.testing.assert_array_equal(pixels, outputs[arm][1])
            check['exact_pipeline_replay'][arm] = True
        assert noises['off'] == noises['on']
        old = args.cached.get(pair['case_id'])
        if old and same_inputs(pair, old[0]):
            check['exact_64_archive_pixels'] = {
                arm: tail.sha(old[1][arm]) == old[2][arm] and
                bool(np.array_equal(outputs[arm][1], np.asarray(tail.rgb(old[1][arm]))))
                for arm in ARMS}
            if all(check['exact_64_archive_pixels'].values()):
                validated_archive.add(pair['category'])
        checks.append(check)
        print('FULL_QUALIFIED', check, flush=True)
    tail.write(args.run/'qualification.json', dict(protocol_sha256=args.spec_sha, probes=checks,
        archive_categories=sorted(validated_archive), optimizer_updates=0))


def render_cached(args, models, head, pair, mask, archive_categories):
    case = pair['case_id']
    paths = {arm:args.run/'images'/arm/(case+'.png') for arm in ARMS}
    marker = args.run/'images'/'metadata'/(case+'.json')
    binding = dict(protocol_sha256=args.spec_sha, case_id=case, input_sha256=pair['input_sha256'],
                   mask_sha256=pair['mask_sha256'], reference_sha256=pair['reference_hashes'][tail.CONDITION],
                   seed=pair['seed'])
    if marker.exists():
        row = tail.read(marker)
        assert all(row[key] == value for key, value in binding.items()), marker
        assert all(tail.sha(paths[arm]) == row['pngs'][arm] for arm in ARMS), marker
        return paths
    old = args.cached.get(case)
    reuse = (pair['category'] in archive_categories and old and same_inputs(pair, old[0]) and
             old[0]['input_sha256'] == pair['input_sha256'] and old[0]['mask_sha256'] == pair['mask_sha256'] and
             old[0]['reference_hashes'] == pair['reference_hashes'])
    if reuse:
        for arm in ARMS:
            assert tail.sha(old[1][arm]) == old[2][arm], old[1][arm]
            paths[arm].parent.mkdir(parents=True, exist_ok=True)
            paths[arm].unlink(missing_ok=True)
            paths[arm].symlink_to(old[1][arm])
    else:
        result = render(args, models, head, pair, mask)
        for arm in ARMS:
            png(paths[arm], result[arm][1])
    marker.parent.mkdir(parents=True, exist_ok=True)
    tail.write(marker, dict(binding, reused_original64=bool(reuse),
                            pngs={arm:tail.sha(paths[arm]) for arm in ARMS}))
    return paths


def batches(pairs):
    return [pairs[i:i+SHARD_SIZE] for i in range(0, len(pairs), SHARD_SIZE)]


def shard_paths(args, index):
    table = args.run/'scores'/f'{index:05}.json'
    return table, table.with_suffix('.npz')


def generate(args, models, head, pairs, rank, workers):
    q = tail.read(args.run/'qualification.json')
    assert q['protocol_sha256'] == args.spec_sha
    model_scores = tail.metric_models(args.device, args.protocol['metric_assets'])
    blocks = batches(pairs)
    for index in range(rank, len(blocks), workers):
        block = blocks[index]
        table, archive = shard_paths(args, index)
        if table.exists():
            done = tail.read(table)
            assert done['protocol_sha256'] == args.spec_sha
            assert done['case_ids'] == [p['case_id'] for p in block] and done['pool3_sha256'] == tail.sha(archive)
            continue
        start = time.monotonic()
        rows, features = [], {key:[] for key in FEATURES}
        for i in range(0, len(block), 4):
            group, masks = zip(*(materialize(args, pair) for pair in block[i:i+4]))
            paths = [render_cached(args, models, head, pair, mask, q['archive_categories'])
                     for pair, mask in zip(group, masks)]
            scores, pool = metrics.score_batch(args, group, masks, paths, model_scores)
            rows.extend(scores)
            for key in FEATURES:
                features[key].append(pool[key])
        table.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix('.tmp')
        with temporary.open('wb') as sink:
            np.savez(sink, **{key:np.concatenate(val) for key, val in features.items()})
        temporary.replace(archive)
        tail.write(table, dict(protocol_sha256=args.spec_sha, case_ids=[p['case_id'] for p in block],
                              pool3_sha256=tail.sha(archive), rows=rows))
        print('FULL_SCORED', rank, index, len(blocks), len(rows), round(time.monotonic()-start, 1), flush=True)


def aggregate(args, pairs):
    rows, features = [], {key:[] for key in FEATURES}
    for index, block in enumerate(batches(pairs)):
        table, archive = shard_paths(args, index)
        done = tail.read(table)
        ids = [p['case_id'] for p in block]
        assert done['protocol_sha256'] == args.spec_sha and done['pool3_sha256'] == tail.sha(archive)
        assert done['case_ids'] == ids == [r['case_id'] for r in done['rows']]
        rows.extend(done['rows'])
        with np.load(archive, allow_pickle=False) as block_features:
            for key in FEATURES:
                features[key].append(block_features[key])
    features = {key:np.concatenate(value) for key, value in features.items()}
    keep = np.array([not p['seen_known_training'] for p in pairs], dtype=bool)
    result = dict(metrics.aggregate(rows, features), protocol_sha256=args.spec_sha, pairs=len(pairs),
                  reuse_original64=sum(tail.read(args.run/'images'/'metadata'/(r['case_id']+'.json'))
                                       ['reused_original64'] for r in rows))
    if not keep.all():
        independent = metrics.aggregate([row for row, valid in zip(rows, keep) if valid],
                                        {key:value[keep] for key, value in features.items()})
        result['excluding_known_training_products'] = dict(independent, pairs=int(keep.sum()))
    for row, pair, unseen in zip(rows, pairs, keep):
        row.update(sample_id=pair['sample_id'], product=pair['product'], seen_known_training=not bool(unseen))
    tail.write(args.run/'per_pair.json', rows)
    tail.write(args.run/'result.json', result)
    tail.write(args.run/'completion.json', dict(protocol_sha256=args.spec_sha, pairs=len(rows),
        optimizer_updates=0, score_shards=len(batches(pairs)), reused_original64=result['reuse_original64']))
    init.fid.pack(args.run, ['protocol.json', 'qualification.json', 'completion.json', 'result.json', 'per_pair.json'])
    print('FULL_COMPLETED', len(pairs), Counter(p['category'] for p in pairs), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('prior', type=Path)
    cli.add_argument('--action', choices=('check', 'qualify', 'generate', 'aggregate'), required=True)
    cli.add_argument('--rank', type=int, default=0)
    cli.add_argument('--workers', type=int, default=1)
    options = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    cpu = options.action in ('check', 'aggregate')
    args, pairs, spec = setup(options.prior, 'cpu' if cpu else 'cuda:0')
    if options.action == 'check':
        print('FULL_PRECHECK', len(pairs), Counter(p['category'] for p in pairs), args.run, flush=True)
        return
    if options.action == 'qualify' and not args.spec.exists():
        args.run.mkdir(parents=True, exist_ok=True)
        tail.write(args.spec, spec)
    assert tail.read(args.spec) == spec
    args.spec_sha = tail.sha(args.spec)
    if options.action == 'aggregate':
        aggregate(args, pairs)
        return
    models = init.load(args)
    head, parameters = source.restore_control(args, models)
    source.ab.audit_frozen(args, models, head, parameters)
    head.eval().requires_grad_(False)
    if options.action == 'qualify':
        qualify(args, models, head, pairs)
    else:
        generate(args, models, head, pairs, options.rank, options.workers)
        assert init.head_hash(head) == args.control_digest
    assert tail.tensor_set(models[-1]) == args.original['frozen_model_hashes']


if __name__ == '__main__':
    main()
