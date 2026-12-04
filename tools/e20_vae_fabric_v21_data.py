"""Freeze product-isolated v2.1 splits and reuse compatible E20 native latents."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
import torch

from eval.eval_utils import prepare_evaluation_masks
from models.e20_vae_edge import to_rgb
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import image_sha_rgb
from tools.e2_fft_experiment import read, sha, write


SEED = 42
SELECT_PER_CATEGORY, SWAPS_PER_CATEGORY = 32, 12
SCENES = ('light_to_dark', 'dark_to_light', 'blue', 'red')


def split_cohort(cohort, original):
    train_head = [p for p in cohort['pairs'] if p['split'] == 'train']
    dev = [p for p in original['pairs'] if p['split'] == 'dev']
    assert len(train_head) == 2048 and len(dev) == 246
    assert Counter(p['category'] for p in train_head) == dict.fromkeys(data.CATEGORIES, 512)
    products = {p.get('product', Path(p['gt']).stem.split('_')[0]) for p in train_head}
    assert len(products) == len(train_head) and products.isdisjoint(p['product'] for p in dev)
    excluded = [p['case_id'] for p in train_head if not data.is_garment(p)]
    clean = [dict(p, product=p.get('product', Path(p['gt']).stem.split('_')[0]))
             for p in train_head if p['case_id'] not in excluded]
    early_select = {p['case_id'] for p in original['pairs'] if p['split'] == 'select'}
    early_train = {p['case_id'] for p in original['pairs'] if p['split'] == 'train'}
    select = set()
    for label in data.CATEGORIES:
        members = [p['case_id'] for p in clean if p['category'] == label and p['case_id'] not in early_train]
        members.sort(key=lambda x: (x not in early_select, sha256(f'v21-select:{x}'.encode()).hexdigest()))
        assert len(members) >= SELECT_PER_CATEGORY
        select.update(members[:SELECT_PER_CATEGORY])
    assert early_select <= select and not select & early_train and len(select) == 128
    for row in clean:
        row['split'] = 'select' if row['case_id'] in select else 'train'
    return clean, dev, excluded


def link_checked(source, destination, expected):
    data.check_rgb_source(source, expected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        data.check_rgb_source(destination, expected)
    else:
        destination.symlink_to(source.resolve())


def materialize(args, p, prior):
    case = p['case_id']
    for field in ('gt', 'sketch', 'texture'):
        rel = p[field]
        source = args.previous / 'bf_inputs' / rel
        if not source.is_file():
            source = args.data / rel
        link_checked(source, args.run / 'bf_inputs' / rel, p['input_sha256'][field])
    mask = args.run / 'masks' / f'{case}.png'
    texture = args.run / 'references' / f'{case}.png'
    if prior is not None:
        link_checked(args.previous / 'masks' / f'{case}.png', mask, prior['mask_sha256'])
        link_checked(args.previous / 'references' / f'{case}.png', texture, prior['reference_hashes']['original'])
    elif args.assets is not None:
        folder = args.assets / 'cases' / case
        link_checked(folder / 'mask.png', mask, p['mask_sha256'])
        link_checked(folder / 'original_ref.png', texture, p['reference_hashes']['original'])
    else:
        if not mask.is_file():
            mask.parent.mkdir(parents=True, exist_ok=True)
            sketch = args.run / 'bf_inputs' / p['sketch']
            garment = prepare_evaluation_masks(data.SIZE, sketch_path=str(sketch), mask_policy='sketch_only')['garment']
            assert garment is not None and garment.any(), case
            Image.fromarray(garment.astype(np.uint8) * 255).save(mask)
        if not texture.is_file():
            texture.parent.mkdir(parents=True, exist_ok=True)
            data.rgb(args.run / 'bf_inputs' / p['texture'], Image.Resampling.BICUBIC).save(texture)
        data.check_rgb_source(mask, p['mask_sha256'])
        data.check_rgb_source(texture, p['reference_hashes']['original'])
    return dict(p, mask_case=case, reference_case=case,
                mask_sha256=sha(mask), reference_hashes=dict(original=sha(texture)))


def scenes(source, target):
    lightness, a, b = target
    result = []
    if source[0] - lightness >= 15:
        result.append('light_to_dark')
    if lightness - source[0] >= 15:
        result.append('dark_to_light')
    chroma = np.hypot(a, b)
    if chroma >= 30 and b < -15:
        result.append('blue')
    if chroma >= 30 and a > 20 and abs(a) > abs(b):
        result.append('red')
    return result


def make_palette(run, cohort, split, earlier=()):
    lookup = {p['case_id']: p for p in cohort}
    means = {}
    for case in lookup:
        swatch = data.rgb(run / 'references' / f'{case}.png').resize((48, 64), Image.Resampling.BOX)
        means[case] = rgb2lab(np.asarray(swatch, dtype=np.float32) / 255).mean((0, 1))
    pool = []
    for category in data.CATEGORIES:
        members = [p['case_id'] for p in cohort if p['category'] == category]
        pool_for_category = []
        for first in members:
            for other in members:
                if first == other:
                    continue
                gap = float(np.linalg.norm(means[first] - means[other]))
                if gap >= 15:
                    pool_for_category.append((first, other, gap, scenes(means[first], means[other])))
        pool_for_category.sort(key=lambda item: (-item[2], item[0], item[1]))
        choices, used = [], set()

        def add(entry):
            choices.append(entry)
            used.update(entry[:2])

        reuse = {(p['source_case'], p['donor_case']) for p in earlier if p['endpoint'] == 'original'
                 and p['category'] == category}
        for entry in pool_for_category:
            if (entry[0], entry[1]) in reuse and not used.intersection(entry[:2]):
                add(entry)
        for scene in SCENES:
            if any(scene in entry[3] for entry in choices):
                continue
            candidate = next((e for e in pool_for_category if scene in e[3] and not used.intersection(e[:2])), None)
            if candidate:
                add(candidate)
        for entry in pool_for_category:
            if len(choices) == SWAPS_PER_CATEGORY:
                break
            if not used.intersection(entry[:2]):
                add(entry)
        # A donor can be reused if a category has fewer than 24 separated swatches.
        anchors = {e[0] for e in choices}
        for entry in pool_for_category:
            if len(choices) == SWAPS_PER_CATEGORY:
                break
            if entry[0] not in anchors:
                add(entry)
                anchors.add(entry[0])
        assert len(choices) == SWAPS_PER_CATEGORY, (split, category, len(choices))
        for first, other, gap, labels in choices:
            src, donor = lookup[first], lookup[other]
            common = dict(src, split=split, caption=data.CAPTIONS[category], source_case=first, donor_case=other,
                          source_swatch_lab=means[first].tolist(), other_swatch_lab=means[other].tolist(),
                          swatch_lab_gap=gap, scenarios=labels)
            pool.append(dict(common, case_id=f'{first}__original', endpoint='original'))
            pool.append(dict(common, case_id=f'{first}__swap', endpoint='swap', texture=donor['texture'],
                             reference_case=other, reference_hashes=donor['reference_hashes'],
                             input_sha256=dict(common['input_sha256'], texture=donor['input_sha256']['texture'])))
    assert len(pool) == 96 and len({p['case_id'] for p in pool}) == 96
    return pool


def reuse_latents(args, manifest, old_manifest, digest, old_digest):
    originals = {p['case_id']: p for p in old_manifest['pairs']}
    keys = ('seed', 'caption', 'reference_case', 'reference_hashes', 'mask_sha256', 'input_sha256')
    counts = Counter()
    for row in manifest['pairs']:
        previous = originals.get(row['case_id'])
        if previous is None or any(row[k] != previous[k] for k in keys):
            continue
        for source in ('real', 'gen'):
            if source == 'real' and row['split'] not in ('train', 'select'):
                continue
            path = data.latent_path(args.previous, source, previous)
            if not path.is_file():
                continue
            old_latent = data.cached_latent(args.previous, previous, source, old_digest)
            dst = data.latent_path(args.run, source, row)
            if not dst.is_file():
                data.save_latent(args.run, row, source, digest, old_latent)
            assert torch.equal(data.cached_latent(args.run, row, source, digest), old_latent)
            if source == 'gen':
                meta = read(args.previous / 'capture' / f'{row["case_id"]}.json')
                assert meta['latent_sha256'] == sha(path) and meta['manifest_sha256'] == old_digest
                assert meta['b_enabled'] is False and meta['ddim_steps'] == 50
                write(args.run / 'capture' / f'{row["case_id"]}.json',
                      dict(meta, manifest_sha256=digest, latent_sha256=sha(dst), reused_from=str(path)))
            counts[source] += 1
    return counts


def prepare(args):
    data.check_rgb_source(args.cohort, data.COHORT_SHA)
    previous_path = args.previous / 'manifest.json'
    old = read(previous_path)
    source = read(args.cohort)
    assert source['base_sha256'] == old['e20_sha256'] == data.E20_SHA
    assert source['sampler'] == old['sampler']
    training, dev, excluded = split_cohort(source, old)
    originals = {p['case_id']: p for p in old['pairs']}
    cases = [materialize(args, p, originals.get(p['case_id'])) for p in (*training, *dev)]
    panel = [p for p in old['pairs'] if p['split'] == 'palette']
    selections = {key: make_palette(args.run, [p for p in cases if p['split'] == parent], key,
                                    earlier=panel if parent == 'dev' else ())
                  for key, parent in (('select_palette', 'select'), ('dev_palette', 'dev'))}
    pairs = cases + selections['select_palette'] + selections['dev_palette']
    manifest = dict(cohort_sha256=data.COHORT_SHA, previous_manifest_sha256=sha(previous_path), e20_sha256=data.E20_SHA,
                    vae_weights_sha256=data.VAE_WEIGHTS, sampler=old['sampler'], seed=SEED, bags_excluded=sorted(excluded),
                    splits=dict(Counter(p['split'] for p in pairs)), pairs=pairs)
    path = args.run / 'manifest.json'
    if path.is_file() and read(path) != manifest:
        raise ValueError('Prepared v2.1 split changed.')
    write(path, manifest)
    reused = reuse_latents(args, manifest, old, sha(path), sha(previous_path))
    stats = {key: dict(Counter(s for p in rows if p['endpoint'] == 'original' for s in p['scenarios']))
             for key, rows in selections.items()}
    report = dict(train_head=2048, filtered=len(excluded), splits=manifest['splits'], reused=dict(reused),
                  train_by_category=dict(Counter(p['category'] for p in training if p['split'] == 'train')),
                  selection_uses_dev=False, palette_scenarios=stats, manifest_sha256=sha(path))
    assert reused['gen'] >= 406, reused
    assert all(set(counts) == set(SCENES) for counts in stats.values()), stats
    write(args.run / 'data_preparation.json', report)
    print('FABRIC_V21_DATA', report, flush=True)


@torch.inference_mode()
def qualify_cache(args, manifest, digest):
    rows = [p for p in manifest['pairs'] if p['split'] in ('train', 'select')]
    tests = []
    model = data.load_vae(args.vae, args.device, torch.float16)
    for cat in data.CATEGORIES:
        eligible = []
        for p in rows:
            if p['category'] == cat:
                record = read(args.run / 'capture' / f'{p["case_id"]}.json')
                if 'online_rgb_sha256' in record:
                    eligible.append((p, record))
        for p, record in eligible[:2]:
            latent = data.cached_latent(args.run, p, 'gen', digest).to(model.decoder.conv_out.weight)
            image = to_rgb(model.decode(latent, return_dict=False)[0])
            rgb = (image[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            assert image_sha_rgb(rgb) == record['online_rgb_sha256'], p['case_id']
            tests.append(p['case_id'])
    assert len(tests) == 8
    for p in manifest['pairs']:
        record = read(args.run / 'capture' / f'{p["case_id"]}.json')
        assert record['manifest_sha256'] == digest and record['b_enabled'] is False
        assert record['latent_sha256'] == sha(data.latent_path(args.run, 'gen', p))
        if p['split'] in ('train', 'select'):
            data.cached_latent(args.run, p, 'real', digest)
    for name in ('select_palette', 'dev_palette'):
        switches = {}
        for p in manifest['pairs']:
            if p['split'] == name:
                row = read(args.run / 'capture' / f'{p["case_id"]}.json')
                switches.setdefault(p['source_case'], []).append(row['noise_sha256'])
        assert len(switches) == 48 and all(len(v) == 2 and v[0] == v[1] for v in switches.values())
    write(args.run / 'cache_qualification.json', dict(passed=True, rgb_exact=tests, splits=manifest['splits'],
                                                      manifest_sha256=digest, paired_noise=True))
    print('FABRIC_V21_CACHE_QUALIFIED', len(tests), manifest['splits'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'encode_real', 'qualify'))
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--previous', type=Path)
    parser.add_argument('--cohort', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--assets', type=Path, help='Verified original Train-Head case assets.')
    parser.add_argument('--vae', type=Path)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.action == 'prepare':
        prepare(args)
        return
    p = args.run / 'manifest.json'
    manifest, digest = read(p), sha(p)
    if args.action == 'encode_real':
        vae = data.load_vae(args.vae, args.device, torch.float32)
        data.cache_real(args.run, args.run / 'bf_inputs', vae, manifest, digest)
    else:
        qualify_cache(args, manifest, digest)


if __name__ == '__main__':
    main()
