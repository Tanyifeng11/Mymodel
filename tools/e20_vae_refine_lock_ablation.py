"""Compare raw and RGB-locked E20 refinement using only cached final latents."""

import argparse
from collections import Counter
from pathlib import Path
import tarfile
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from skimage.color import rgb2lab
import torch

from models.e20_vae_fabric import lock_rgb, safe_interior
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import average, image_sha_rgb, load_lpips, summarize
from tools.e20_vae_fabric_run import standard_decode, swatch_tensor
from tools.e20_vae_fabric_score import INCEPTION_SHA, load_inception, metrics, palette_preferences, pixels
from tools.e20_vae_fabric_v21_score import extraction, palette_intervals, palette_stats
from tools.e20_vae_refine_full import CHECKPOINT_STEP, load_final_refiner
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write


MANIFEST_SHA = '0e044d64185e6108a8d13beabdd03d6347e6b7d21bf574bc3ab9d027ca03aa88'
REFINER_SHA = '13fe8e0a4607711cbeb1d15fbe89815b54ecd44d7be2daf0789cb50bdc9a0b28'
CHECKPOINT = Path('training/refined') / f'step{CHECKPOINT_STEP:04}.pt'
TIMING_CASE = 'pants_183792473'
ARMS = ('standard', 'raw', 'locked')
COMPARISONS = (('raw', 'standard'), ('locked', 'standard'), ('locked', 'raw'))
PROFILE_BINS = ((4, 6), (6, 8), (8, 10), (10, 12), (12, 14), (14, 18))


def cohorts(args):
    manifest = read(args.cache / 'manifest.json')
    assert manifest['e20_sha256'] == data.E20_SHA and manifest['vae_weights_sha256'] == data.VAE_WEIGHTS
    pairs = [p for p in manifest['pairs'] if p['split'] == 'dev']
    endpoints = [p for p in manifest['pairs'] if p['split'] == 'dev_palette']
    lookup = {(p['source_case'], p['endpoint']): p for p in endpoints}
    swaps = [(p, lookup[p['source_case'], 'swap']) for p in endpoints if p['endpoint'] == 'original']
    assert len({p['case_id'] for p in pairs}) == len(pairs) == 246
    assert len(lookup) == len(endpoints) == 96 and len(swaps) == 48
    assert Counter(p['category'] for p, _ in swaps) == dict.fromkeys(data.CATEGORIES, 12)
    timing = next(p for p in manifest['pairs'] if p['split'] == 'select' and p['case_id'] == TIMING_CASE)
    return pairs, swaps, timing


def sources(cache, pair):
    return (data.latent_path(cache, 'gen', pair), cache / 'capture' / f"{pair['case_id']}.json",
            cache / 'masks' / f"{pair['mask_case']}.png",
            cache / 'references' / f"{pair['reference_case']}.png", cache / 'bf_inputs' / pair['gt'])


def check_capture(cache, pair):
    latent, capture, mask, reference, truth = sources(cache, pair)
    record = read(capture)
    assert (record['case'], record['manifest_sha256'], record['seed']) == (
        pair['case_id'], MANIFEST_SHA, pair['seed'])
    assert record['b_enabled'] is False and record['ddim_steps'] == 50
    assert (record['cfg'], record['sketch_scale']) == (7., .6)
    assert record.get('generator_sha256', data.E20_SHA) == data.E20_SHA
    data.check_rgb_source(latent, record['latent_sha256'])
    data.check_rgb_source(mask, pair['mask_sha256'])
    data.check_rgb_source(reference, pair['reference_hashes']['original'])
    data.check_rgb_source(truth, pair['input_sha256']['gt'])
    return record


def pack(args, pairs, swaps, timing):
    rows = pairs + [p for pair in swaps for p in pair] + [timing]
    assert len({p['case_id'] for p in rows}) == 343
    for pair in rows:
        check_capture(args.cache, pair)
    members = {path for pair in rows for path in sources(args.cache, pair)}
    archive = args.out / 'cpu_inputs.tar.gz'
    partial = archive.with_suffix('.tmp')
    with tarfile.open(partial, 'w:gz', compresslevel=3, dereference=True) as tar:
        for path in sorted({args.cache / 'manifest.json', *members}):
            tar.add(path, arcname='cache/' + path.relative_to(args.cache).as_posix(), recursive=False)
        for rel in (CHECKPOINT, CHECKPOINT.parent / 'result.json'):
            tar.add(args.trained / rel, arcname='trained/' + rel.as_posix(), recursive=False)
    partial.replace(archive)
    print('VAE_LOCK_CPU_INPUTS', len(rows), archive, sha(archive), flush=True)


def load_case(args, vae, pair):
    record = check_capture(args.cache, pair)
    sketch = data.get_mask(args.cache, pair)
    latent = data.cached_latent(args.cache, pair, 'gen', MANIFEST_SHA).to(vae.decoder.conv_out.weight)
    return latent, sketch, record


def gate_for(sketch, device):
    return torch.from_numpy(safe_interior(sketch))[None, None].to(device)


def frames_for(vae, model, latent, gate):
    base = standard_decode(vae, latent)
    locked, raw = model(vae, latent, gate, standard=base)
    exterior = gate == 0
    assert torch.equal(locked.masked_select(exterior), base.masked_select(exterior))
    core = gate == 1
    assert torch.allclose(locked.masked_select(core), raw.masked_select(core), atol=1e-7, rtol=0)
    return dict(zip(ARMS, (base, raw, locked)))


def feather_scores(light, baseline, truth, distance):
    feather = (distance > 6) & (distance < 14)
    delta = light - baseline
    target_delta = light - truth
    scores = dict(feather_l_signed=average(delta[feather]),
                  feather_l_abs=average(np.abs(delta[feather])),
                  feather_l_p05=float(np.quantile(delta[feather], .05)) if feather.any() else None,
                  feather_dark_fraction=average(delta[feather] < -1),
                  feather_l_signed_vs_photo=average(target_delta[feather]),
                  feather_l_abs_vs_photo=average(np.abs(target_delta[feather])))
    for start, end in PROFILE_BINS:
        region = (distance > start) & (distance <= end)
        if start == 6:
            region &= feather
        if end == 14:
            region &= feather
        scores[f'l_signed_{start}_{end}px'] = average(delta[region])
    jumps = []
    for axis, low, high in ((0, np.s_[:-1, :], np.s_[1:, :]), (1, np.s_[:, :-1], np.s_[:, 1:])):
        # Measure adjacent L* jumps across distance contours, including both ends of the ramp.
        near = (feather[low] | feather[high]) & (np.abs(np.diff(distance, axis=axis)) >= .4)
        jumps.append((np.abs(np.diff(light, axis=axis)) - np.abs(np.diff(baseline, axis=axis)))[near])
    jump = np.concatenate(jumps)
    scores['feather_l_jump_excess_p95'] = float(np.quantile(jump.clip(0), .95)) if jump.size else None
    return scores


def score_case(args, vae, model, pair, lpips, inception):
    latent, sketch, record = load_case(args, vae, pair)
    gate = gate_for(sketch, args.device)
    native = frames_for(vae, model, latent, gate)
    images = {arm: pixels(frame) for arm, frame in native.items()}
    _, _, _, reference, target = sources(args.cache, pair)
    truth = data.rgb(target)
    safe = gate[0, 0].numpy()
    scores = metrics(images, truth, sketch, safe, swatch_tensor(reference), lpips, args.device)
    distance = distance_transform_edt(np.pad(sketch, 1))[1:-1, 1:-1]
    outer_ring = sketch & (distance <= 6)
    base_l = rgb2lab(images['standard'].astype(np.float32) / 255)[..., 0]
    true_l = rgb2lab(np.asarray(truth, dtype=np.float32) / 255)[..., 0]
    for arm, image in images.items():
        difference = np.abs(image.astype(np.int16) - images['standard'])
        outside = safe == 0
        pixel_changed = difference.any(2)
        change_float = (native[arm] - native['standard']).abs().masked_select(gate == 0)
        light = base_l if arm == 'standard' else rgb2lab(image.astype(np.float32) / 255)[..., 0]
        scores[arm].update(
            outside_changed_fraction=average(pixel_changed[outside]),
            outside_rgb_mae_u8=average(difference[outside]),
            outside_rgb_max_u8=int(difference[outside].max()),
            outside_float_changed_pixels=int(((native[arm] != native['standard']).any(1)[0].numpy() & outside).sum()),
            outside_float_max=float(change_float.max()),
            inner_ring_rgb_mae_u8=average(difference[outer_ring]),
            inner_ring_changed_fraction=average(pixel_changed[outer_ring]),
            **feather_scores(light, base_l, true_l, distance),
        )
    hashes = {arm: image_sha_rgb(image) for arm, image in images.items()}
    if pair['case_id'] in {'pants_153260240', 'pants_157733204', 'pants_165282261'}:
        folder = args.out / 'inspection' / pair['case_id']
        folder.mkdir(parents=True, exist_ok=True)
        for arm, image in images.items():
            Image.fromarray(image).save(folder / f'{arm}.png')
        truth.save(folder / 'photo.png')
        Image.fromarray(np.rint(safe * 255).astype(np.uint8)).save(folder / 'safe.png')
    features = extraction(inception, [np.asarray(truth), *(images[a] for a in ARMS)], args.device)
    return dict(case_id=pair['case_id'], category=pair['category'], scores=scores, rgb_sha256=hashes,
                standard_matches_cached_online_u8=hashes['standard'] == record.get('online_rgb_sha256'),
                outside_pixels=int((safe == 0).sum()), ring_pixels=int(outer_ring.sum())), features


def score_swap(args, vae, model, first, second):
    decoded, hashes = [], []
    for pair in (first, second):
        latent, sketch, record = load_case(args, vae, pair)
        gate = gate_for(sketch, args.device)
        rgb = {arm: pixels(frame) for arm, frame in frames_for(vae, model, latent, gate).items()}
        decoded.append(rgb)
        hashes.append(record['noise_sha256'])
    assert first['mask_sha256'] == second['mask_sha256'] and first['caption'] == second['caption']
    assert first['seed'] == second['seed'] and hashes[0] == hashes[1]
    ring = sketch & (distance_transform_edt(np.pad(sketch, 1))[1:-1, 1:-1] <= 6)
    r0, r1 = (np.asarray(first[key])[1:] for key in ('source_swatch_lab', 'other_swatch_lab'))
    scores = {}
    for arm in ARMS:
        a, b = palette_preferences(decoded[0][arm], sketch, r0, r1), palette_preferences(decoded[1][arm], sketch, r1, r0)
        ring_mae = average(np.stack([np.abs(x[arm].astype(np.int16) - x['standard'])[ring] for x in decoded]))
        scores[arm] = dict(original=a, swapped=b, delta_p=(a + b) / 2, both=a > 0 and b > 0,
                           ring_rgb_mae_u8=ring_mae)
    return dict(case_id=first['source_case'], category=first['category'], donor_case=first['donor_case'],
                lab_gap=first['swatch_lab_gap'], noise_sha256=hashes[0], scores=scores)


@torch.inference_mode()
def benchmark(args, vae, model, pair):
    latent, sketch, _ = load_case(args, vae, pair)
    gate = gate_for(sketch, args.device)
    expected = frames_for(vae, model, latent, gate)
    del gate, expected
    cuda = args.device == 'cuda'
    results = {}

    def render(arm):
        if arm == 'standard':
            return standard_decode(vae, latent)
        gate = gate_for(sketch, args.device)
        if arm == 'raw':
            return model.candidate(vae, latent, gate)
        return model(vae, latent, gate)[0]

    for arm in ARMS:
        model.to('cpu' if arm == 'standard' else args.device)
        for _ in range(5):
            render(arm)
        resident = peak = None
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            resident = torch.cuda.memory_allocated()
        times = []
        for _ in range(20):
            started = perf_counter()
            render(arm)
            if cuda:
                torch.cuda.synchronize()
            times.append(1000 * (perf_counter() - started))
        if cuda:
            peak = torch.cuda.max_memory_allocated()
        results[arm] = dict(median_ms=float(np.median(times)), mean_ms=float(np.mean(times)),
                            p95_ms=float(np.quantile(times, .95)), samples_ms=times,
                            resident_bytes=resident, peak_allocated_bytes=peak,
                            vae_decodes=2 if arm == 'locked' else 1, unet_forwards=0)
    binding = dict(manifest_sha256=MANIFEST_SHA, refiner_sha256=REFINER_SHA, checkpoint_step=CHECKPOINT_STEP,
                   case_id=pair['case_id'], seed=pair['seed'], resolution=list(data.SIZE), warmup=5, repeats=20,
                   device=torch.cuda.get_device_name() if cuda else 'cpu', cpu_threads=torch.get_num_threads(),
                   scope='prepared sketch mask and latent to RGB', torch_version=torch.__version__,
                   precision='fp16 VAE / bf16 residual blocks' if cuda else 'float32')
    write(args.out / f'latency_{args.device}.json', dict(binding, arms=results))
    print('VAE_LOCK_TIMED', {a: round(v['median_ms'], 3) for a, v in results.items()}, flush=True)


@torch.inference_mode()
def score(args, vae, model, pairs, swaps):
    protocol = dict(manifest_sha256=MANIFEST_SHA, refiner_sha256=REFINER_SHA, checkpoint_step=CHECKPOINT_STEP,
                    evaluator_sha256=sha(Path(__file__)), e20_sha256=data.E20_SHA, vae_sha256=data.VAE_WEIGHTS,
                    inception_sha256=INCEPTION_SHA, torch_version=torch.__version__, device='cpu', precision='float32',
                    quality_pairs=len(pairs), palette_pairs=len(swaps), cached_s0_steps=50,
                    s0_replays=0, train_steps=0, prediction_arms=list(ARMS), raw_reused_for_locked=True,
                    feather_distance_px=[6, 14], f1_tolerance_px=3)
    binding = args.out / 'protocol.json'
    if binding.is_file():
        assert read(binding) == protocol, 'Existing results belong to another scoring configuration.'
    else:
        write(binding, protocol)
    lpips, inception = load_lpips(args.alexnet, args.device), load_inception(args.inception, args.device)
    rows, vectors, palettes = [], [], []
    for index, pair in enumerate(pairs, 1):
        path = args.out / 'parts' / f"{pair['case_id']}.json"
        if path.is_file():
            saved = read(path)
            row, values = saved['row'], np.asarray(saved['features'], dtype=np.float32)
        else:
            row, values = score_case(args, vae, model, pair, lpips, inception)
            write(path, dict(row=row, features=values.tolist()))
        rows.append(row)
        vectors.append(values)
        if index == 1 or index % 10 == 0 or index == len(pairs):
            print('VAE_LOCK_DEV', index, len(pairs), flush=True)
    for index, (first, second) in enumerate(swaps, 1):
        path = args.out / 'parts' / f"{first['source_case']}__palette.json"
        if not path.is_file():
            write(path, score_swap(args, vae, model, first, second))
        palettes.append(read(path))
        if index == 1 or index % 8 == 0:
            print('VAE_LOCK_PALETTE', index, len(swaps), flush=True)
    groups = summarize(rows, COMPARISONS)
    categories = np.asarray([p['category'] for p in pairs])
    data_pool = np.stack(vectors)
    assert data_pool.shape == (246, 4, 2048) and np.isfinite(data_pool).all()
    pool = dict(zip(('gt', *ARMS), data_pool.transpose(1, 0, 2)))
    palette_groups = {}
    for category in ('all', *data.CATEGORIES):
        sel = np.ones(len(rows), dtype=bool) if category == 'all' else (categories == category)
        fids = _fids(pool['gt'][sel], {arm: pool[arm][sel] for arm in ARMS})
        for arm in ARMS:
            groups[category][arm]['fid'] = fids[arm]
        for a, b in COMPARISONS:
            groups[category][f'{a}_minus_{b}']['fid'] = {
                key: fids[a][key] - fids[b][key] for key in ('fid', 'mean_term', 'covariance_term')
            }
        subset = [r for r in palettes if category == 'all' or r['category'] == category]
        palette_groups[category] = palette_stats(subset, ARMS)
        for arm in ARMS:
            palette_groups[category][arm]['ring_rgb_mae_u8'] = average(np.asarray([
                r['scores'][arm]['ring_rgb_mae_u8'] for r in subset]))
    palette = dict(pairs=len(palettes), groups=palette_groups, per_pair=palettes, delta_p_space='CIELAB a*b*')
    palette['comparisons'] = palette_intervals(palette, COMPARISONS)
    assert all(r['scores']['locked']['outside_float_changed_pixels'] == 0 for r in rows)
    assert all(r['scores']['locked']['leak'] == r['scores']['standard']['leak'] for r in rows)
    assert all(r['scores']['locked']['ring_rgb_mae_u8'] == 0 for r in palettes)
    write(args.out / 'per_pair.json', rows)
    write(args.out / 'palette.json', palette)
    np.savez_compressed(args.out / 'pool3.npz', case_ids=[p['case_id'] for p in pairs], categories=categories, **pool)
    write(args.out / 'scores.json', dict(groups=groups, online_u8_matches=sum(
        r['standard_matches_cached_online_u8'] for r in rows)))
    print('VAE_LOCK_SCORED', len(rows), len(palettes), args.out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('pack', 'score', 'benchmark'))
    for name in ('cache', 'trained', 'out', 'vae', 'alexnet', 'inception'):
        parser.add_argument('--' + name, type=Path, required=name in ('cache', 'trained', 'out'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data.check_rgb_source(args.cache / 'manifest.json', MANIFEST_SHA)
    data.check_rgb_source(args.trained / CHECKPOINT, REFINER_SHA)
    pairs, swaps, timing = cohorts(args)
    if args.action == 'pack':
        pack(args, pairs, swaps, timing)
        return
    if args.vae is None or (args.action == 'score' and (args.device != 'cpu' or args.alexnet is None or args.inception is None)):
        parser.error('Use --vae with decoding. Scoring requires CPU, --alexnet, and --inception.')
    cv2.setNumThreads(1)
    torch.set_num_interop_threads(1)
    dtype = torch.float16 if args.device == 'cuda' else torch.float32
    vae = data.load_vae(args.vae, args.device, dtype)
    model, _ = load_final_refiner(args, MANIFEST_SHA)
    if args.action == 'benchmark':
        benchmark(args, vae, model, timing)
    else:
        score(args, vae, model, pairs, swaps)


if __name__ == '__main__':
    main()
