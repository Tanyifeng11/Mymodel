"""在 BF 官方测试集的全部四类服装上复验草图 K/V 缓存四图方案。"""

import argparse
from collections import Counter
import os
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from tools import e2_b_127791_full as full
from tools import e2_b_sketch_kv as kv


shared, tail, init = kv.shared, kv.tail, kv.init
metrics = full.metrics
RUN = 'full_garment_test_20261130'
TEST_SHA = '187adf735d583eb1da5ffbd44fc83b4db9b07d244a1f1bac6095a9460be385c7'
QUALITY_SHA = '63d9c345753f38bee14eb57a0446938136754b8861102648dd3abf993869552d'
COUNTS = dict(dress=2531, outwear=2834, pants=2531, top=5307)
RESTORED_OUTWEAR = ('3028226', '8003188')
IMAGE_DIRS = dict(off='off', on='four_image_sketch_kv')


def official_pairs(args):
    path = args.project / 'data/processed/bf_full_audit_v1/test_clean.json'
    source = shared.fusion.read_checked(path, TEST_SHA)
    assert len(source) == 18002
    restored = {}
    for stem in RESTORED_OUTWEAR:
        folder = Path('test/outwear')
        files = {key: (folder / kind / (stem + '.jpg')).as_posix()
                 for key, kind in (('sketch', 'sketch'), ('texture', 'texture'), ('cloth', 'gt'))}
        text = args.data / folder / 'text' / (stem + '.txt')
        source.append(dict(sample_id=f'test/outwear/{stem}', caption=text.read_text(encoding='utf-8-sig').strip(),
                           **files))
        restored[stem] = {**{k: tail.sha(args.data / v) for k, v in files.items()}, 'text': tail.sha(text)}
    manifest = args.base_checkpoint.parents[4] / 'training_manifest.json'
    training_sha = args.protocol['base_train_manifest_sha256']
    training = shared.fusion.read_checked(manifest, training_sha)
    trained = {full.inputs.product(row['cloth']) for row in training}
    pairs = []
    counts = Counter()
    for row in source:
        split, category, stem = row['sample_id'].split('/')
        assert split == 'test' and category in full.inputs.CATEGORIES
        counts[category] += 1
        if category == 'bag':
            continue
        paths = {name: full.inputs.paired_path(row[key], category, kind, stem)
                 for name, key, kind in (('sketch', 'sketch', 'sketch'), ('texture', 'texture', 'texture'),
                                         ('gt', 'cloth', 'gt'))}
        assert isinstance(row['caption'], str) and row['caption'].strip()
        product = full.inputs.product(paths['gt'])
        assert product is not None
        pairs.append(dict(case_id=f'{category}_{stem}', sample_id=row['sample_id'], category=category,
                          seed=full.inputs.SEED, caption=row['caption'], product=product,
                          seen_e2_training=product in trained, **paths))
    assert dict(counts) == dict(COUNTS, bag=4801) and len(source) == 18004
    assert len({p['case_id'] for p in pairs}) == len(pairs) == sum(COUNTS.values())
    overlap = Counter(p['category'] for p in pairs if p['seen_e2_training'])
    audit = dict(official_count=len(source), selected_count=len(pairs), excluded_bags=counts['bag'],
                 cleaned_manifest_sha256=TEST_SHA, restored_outwear=restored, classes=COUNTS,
                 e2_training_manifest_sha256=training_sha,
                 e2_training_product_overlap={c: overlap[c] for c in COUNTS})
    return pairs, audit


def setup(prior, device):
    args, _, _, archives = shared.setup(prior)
    root = args.run.parent / kv.RUN
    quality = root / 'quality64'
    assert tail.sha(quality / 'review.zip') == QUALITY_SHA
    manifest = tail.read(quality / 'review_manifest.json')
    report = shared.fusion.read_checked(quality / 'metrics.json', manifest['metrics.json'])
    assert report['exact_five_image_pairs'] == report['pairs'] == 64 and report['optimizer_updates'] == 0

    pairs, audit = official_pairs(args)
    old = {p['case_id']: p for p in args.pairs['test64']}
    overlap = [p for p in pairs if p['case_id'] in old]
    assert len(overlap) == len(old) == 64 and all(full.same_inputs(p, old[p['case_id']]) for p in overlap)
    representatives = [next(p for p in overlap if p['category'] == category) for category in COUNTS]
    args.device = device
    args.run = root / RUN
    args.out = args.run / 'inputs'
    args.spec = args.run / 'protocol.json'
    spec = dict(input_audit=audit, base_sha256=init.BASE_SHA, f68_sha256=tail.CHECKPOINT_SHA,
                heads=args.heads, source64_protocol_sha256=args.source_sha, quality64_review_sha256=QUALITY_SHA,
                sampler=args.protocol['sampler'], seed=full.inputs.SEED, batch=1, image_size=list(tail.SIZE),
                retention=args.protocol['retention'], metric_assets=args.protocol['metric_assets'],
                arm_definition=dict(off='E2 epoch20 B off', on='four-image uniform 12.5% with cached sketch K/V'),
                counts=list(kv.direct.COUNTS[kv.direct.DIRECT]), blocks=full.SHARD_SIZE,
                qualification_cases=[p['case_id'] for p in representatives], optimizer_updates=0)
    return args, pairs, spec, old, archives, representatives


def precheck(args, pairs):
    missing = [(p['case_id'], name) for p in pairs for name in ('sketch', 'texture', 'gt')
               if not (args.data / p[name]).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} 个测试配对文件缺失，首批为 {missing[:10]}')
    for category in COUNTS:
        stored = (args.data / 'test' / category / 'gt').iterdir()
        actual = {p.stem for p in stored if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')}
        assert actual == {Path(p['gt']).stem for p in pairs if p['category'] == category}, category
    assert tail.sha(args.base_checkpoint) == init.BASE_SHA
    print('SKETCH_KV_FULL_PRECHECK', len(pairs), 'excluded_bags', 4801, flush=True)


def model(args):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == 'NVIDIA A30'
    models = init.load(args)
    assert args.original == args.original_model
    models[1].set_progress_bar_config(disable=True)
    heads = shared.get_heads(args, models)
    assert tuple(init.head_hash(h) for h in heads) == (args.heads['A'], args.heads['gated_f68'])
    return models, heads


def audit_model(args, models, heads):
    assert tail.tensor_set(models[-1]) == args.original_model['frozen_model_hashes']
    assert tuple(init.head_hash(h) for h in heads) == (args.heads['A'], args.heads['gated_f68'])


def render(args, models, heads, pair, mask, old, archives):
    case = pair['case_id']
    paths = {arm: args.run / 'images' / name / (case + '.png') for arm, name in IMAGE_DIRS.items()}
    marker = args.run / 'rendered' / (case + '.json')
    binding = dict(protocol_sha256=args.spec_sha, case_id=case, input_sha256=pair['input_sha256'],
                   mask_sha256=pair['mask_sha256'], reference_sha256=pair['reference_hashes'][tail.CONDITION])
    if marker.is_file():
        record = tail.read(marker)
        assert all(record[key] == value for key, value in binding.items())
        assert all(tail.sha(path) == record['pngs'][arm] for arm, path in paths.items())
        return paths, record

    pictures, audit = kv.render_case(args, models, pair, mask, heads, kv.CACHED, timed=False)
    if case in old:
        assert pair['input_sha256'] == old[case]['input_sha256'], case
        for name, image in zip(kv.IMAGES, pictures):
            shared.exact(image, np.asarray(tail.rgb(archives[case][name])), (case, name))
    full.png(paths['off'], pictures[0])
    full.png(paths['on'], pictures[-1])
    record = dict(binding, exact_original64=case in old, sketch_kv=audit['sketch_kv'],
                  pngs={arm: tail.sha(path) for arm, path in paths.items()})
    marker.parent.mkdir(parents=True, exist_ok=True)
    tail.write(marker, record)
    return paths, record


@torch.no_grad()
def qualify(args, representatives, old, archives):
    path = args.run / 'qualification.json'
    cases = [p['case_id'] for p in representatives]
    if path.is_file():
        report = tail.read(path)
        assert report['protocol_sha256'] == args.spec_sha and report['exact_cases'] == cases
        return
    models, heads = model(args)
    group, masks = zip(*(full.materialize(args, p) for p in representatives))
    paths, records = zip(*(render(args, models, heads, p, mask, old, archives)
                           for p, mask in zip(group, masks)))
    assert len(records) == len(COUNTS) and all(r['exact_original64'] for r in records)
    scores, pool = metrics.score_batch(args, group, masks, paths,
                                       tail.metric_models(args.device, args.protocol['metric_assets']))
    assert len(scores) == len(COUNTS) and pool['gt'].shape == (len(COUNTS), 2048)
    audit_model(args, models, heads)
    tail.write(path, dict(protocol_sha256=args.spec_sha, exact_cases=cases, scores=scores,
                          gpu=torch.cuda.get_device_name(), optimizer_updates=0))
    print('SKETCH_KV_FULL_QUALIFIED', len(COUNTS), 'original_pixel_matches', flush=True)


def score_block(args, table, archive, cases):
    block = tail.read(table)
    assert block['protocol_sha256'] == args.spec_sha and block['pool3_sha256'] == tail.sha(archive)
    assert block['case_ids'] == cases == [r['case_id'] for r in block['rows']]
    return block['rows']


@torch.no_grad()
def generate(args, pairs, old, archives, rank, workers):
    models, heads = model(args)
    scorers = tail.metric_models(args.device, args.protocol['metric_assets'])
    blocks = full.batches(pairs)
    for index in range(rank, len(blocks), workers):
        block = blocks[index]
        table, archive = full.shard_paths(args, index)
        cases = [p['case_id'] for p in block]
        if table.is_file():
            score_block(args, table, archive, cases)
            continue
        start = time.monotonic()
        rows = []
        features = {key: [] for key in full.FEATURES}
        for begin in range(0, len(block), 4):
            group, masks = zip(*(full.materialize(args, p) for p in block[begin:begin+4]))
            rendered = [render(args, models, heads, p, mask, old, archives) for p, mask in zip(group, masks)]
            scores, pool = metrics.score_batch(args, group, masks, [paths for paths, _ in rendered], scorers)
            for row, (_, record) in zip(scores, rendered):
                assert row['pngs'] == record['pngs']
                row['exact_original64'] = record['exact_original64']
            rows.extend(scores)
            for key in features:
                features[key].append(pool[key])
        table.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix('.tmp')
        with temporary.open('wb') as sink:
            np.savez(sink, **{k: np.concatenate(v) for k, v in features.items()})
        temporary.replace(archive)
        tail.write(table, dict(protocol_sha256=args.spec_sha, case_ids=cases, rows=rows,
                              pool3_sha256=tail.sha(archive)))
        print('SKETCH_KV_FULL_SCORED', rank, index, len(blocks), len(rows), round(time.monotonic()-start, 1),
              flush=True)
    audit_model(args, models, heads)
    tail.write(args.run / f'worker_{rank}_of_{workers}.json', dict(protocol_sha256=args.spec_sha, rank=rank,
        blocks=list(range(rank, len(blocks), workers)), job_id=os.environ.get('SLURM_JOB_ID'), optimizer_updates=0))


def aggregate(args, pairs, workers):
    blocks = full.batches(pairs)
    for rank in range(workers):
        audit = tail.read(args.run / f'worker_{rank}_of_{workers}.json')
        assert audit['protocol_sha256'] == args.spec_sha and audit['optimizer_updates'] == 0
        assert audit['blocks'] == list(range(rank, len(blocks), workers))
    rows = []
    features = {key: [] for key in full.FEATURES}
    for index, block in enumerate(blocks):
        table, archive = full.shard_paths(args, index)
        rows.extend(score_block(args, table, archive, [p['case_id'] for p in block]))
        with np.load(archive, allow_pickle=False) as data:
            for key in features:
                features[key].append(data[key])
    assert len(rows) == len(pairs) and all(r['case_id'] == p['case_id'] for r, p in zip(rows, pairs))
    assert sum(r['exact_original64'] for r in rows) == 64
    for row, pair in zip(rows, pairs):
        row.update(sample_id=pair['sample_id'], seen_e2_training=pair['seen_e2_training'])
    features = {key: np.concatenate(value) for key, value in features.items()}
    result = metrics.aggregate(rows, features)
    assert result['groups']['all']['n'] == len(pairs) and 'bag' not in result['groups']
    pool = args.run / 'pool3.npz'
    np.savez_compressed(pool, **features)
    result.update(protocol_sha256=args.spec_sha, pool3_sha256=tail.sha(pool), optimizer_updates=0,
                  exact_original64=64, job_id=os.environ.get('SLURM_JOB_ID'), workers=workers)
    tail.write(args.run / 'per_pair.json', rows)
    tail.write(args.run / 'result.json', result)
    init.fid.pack(args.run, ['protocol.json', 'qualification.json', 'per_pair.json', 'result.json'])
    print('SKETCH_KV_FULL_COMPLETE', len(rows), tail.sha(args.run / 'review.zip'), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('prior', type=Path)
    cli.add_argument('--action', choices=('check', 'qualify', 'generate', 'aggregate'), required=True)
    cli.add_argument('--rank', type=int, default=0)
    cli.add_argument('--workers', type=int, default=1)
    opt = cli.parse_args()
    assert 0 <= opt.rank < opt.workers
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    device = 'cpu' if opt.action in ('check', 'aggregate') else 'cuda:0'
    args, pairs, spec, old, archives, representatives = setup(opt.prior, device)
    if opt.action == 'check':
        precheck(args, pairs)
        return
    if opt.action == 'qualify' and not args.spec.is_file():
        args.run.mkdir(parents=True, exist_ok=True)
        tail.write(args.spec, spec)
    assert tail.read(args.spec) == spec
    args.spec_sha = tail.sha(args.spec)
    if opt.action == 'qualify':
        qualify(args, representatives, old, archives)
    elif opt.action == 'generate':
        certificate = tail.read(args.run / 'qualification.json')
        assert certificate['protocol_sha256'] == args.spec_sha
        generate(args, pairs, old, archives, opt.rank, opt.workers)
    else:
        aggregate(args, pairs, opt.workers)


if __name__ == '__main__':
    main()
