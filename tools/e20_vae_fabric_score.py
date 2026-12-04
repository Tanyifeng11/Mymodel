"""Score v2.0 against the verified 246-pair E20 controls and the 12 palette switches."""

import re
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch

from eval.eval_utils import derive_region_masks, estimate_foreground_mask
from models.e20_vae_fabric import FabricModulator
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_score import DEEP_KERNEL, average, band, image_sha_rgb, show_tiles, summarize
from tools.e20_vae_fabric_run import ARMS, load_example, prediction
from tools.e2_a_evaluation import boundary_f1
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write


INCEPTION_SHA = '6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2'
ARMS_ALL = ('standard', *ARMS)
CONTRASTS = [('blind', 'standard'), ('fabric', 'standard'), ('fabric', 'blind')]


def load_controls(args, digest):
    models, checkpoints = {}, {}
    for arm in ARMS:
        folder = args.out / 'training' / arm
        selected = read(folder / 'selection.json')
        step = selected['selected']['step']
        path = folder / f'step{step:04}.pt'
        payload = torch.load(path, map_location='cpu', weights_only=True)
        contract = payload['contract']
        assert contract['arm'] == arm and contract['manifest_sha256'] == digest
        assert contract['use_middle'] == (not args.high_only) and contract == selected['contract']
        model = FabricModulator()
        model.load_state_dict(payload['weights'], strict=True)
        models[arm] = model.to(args.device).eval().requires_grad_(False)
        checkpoints[arm] = dict(step=step, trained_updates=selected['updates'], sha256=sha(path))
    return models, checkpoints


def load_inception(path, device):
    from pytorch_fid import inception

    data.check_rgb_source(path, INCEPTION_SHA)
    state = torch.load(path, map_location='cpu', weights_only=True)
    with patch.object(inception, 'load_state_dict_from_url', return_value=state):
        model = inception.InceptionV3([inception.InceptionV3.BLOCK_INDEX_BY_DIM[2048]])
    return model.to(device).eval().requires_grad_(False)


def pixels(x):
    return (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def decode(args, vae, models, example):
    images = {'standard': pixels(example.standard)}
    support = example.safe[0, 0].cpu().numpy() > 0
    for arm, module in models.items():
        result, _ = prediction(vae, module, example, example.swatch, arm, use_middle=not args.high_only)
        images[arm] = pixels(result)
        assert np.array_equal(images[arm][~support], images['standard'][~support])
    return images


def transition_probe(pixel, base, safe):
    """Additional local RGB jump in the 6–14 px feather, relative to standard."""
    image = pixel.astype(np.float32) / 255
    original = base.astype(np.float32) / 255
    jumps, peaks = [], []
    for axis, region in ((0, np.s_[:-1, :]), (1, np.s_[:, :-1])):
        near = ((safe[region] > 0) | (np.diff(safe, axis=axis) > 0)) & (np.abs(np.diff(safe, axis=axis)) > 0.05)
        excess = np.maximum(0, np.abs(np.diff(image, axis=axis)).mean(2)
                            - np.abs(np.diff(original, axis=axis)).mean(2))
        jumps.extend(excess[near])
        if near.any():
            pos = np.unravel_index(np.argmax(np.where(near, excess, -1)), near.shape)
            peaks.append((float(excess[pos]), int(pos[0]), int(pos[1])))
    return (float(np.quantile(jumps, 0.95)) if jumps else None, list(max(peaks)[1:]) if peaks else None)


def metrics(images, truth, mask, safe, reference, lpips, device, *, standard=None):
    gt = np.asarray(truth)
    if standard is None:
        standard = images['standard']
    photo = estimate_foreground_mask(truth, data.SIZE)
    photo_skin = photo & ~binary_erosion(photo, structure=np.ones((3, 3), bool))
    photo_boundary = distance_transform_edt(~photo_skin) <= 3
    deep = cv2.erode(mask.astype(np.uint8), DEEP_KERNEL).astype(bool)
    safe_core = safe >= 1
    far, _ = derive_region_masks(mask, kernel_size=9)
    target_band = band(gt)
    rgb_ref = reference[0].permute(1, 2, 0).cpu().numpy()
    lab_ref = rgb2lab(rgb_ref).mean(axis=(0, 1))
    y = data.rgb_tensor(truth)[None].to(device) * 2 - 1
    scores = {}
    for arm, pixel in images.items():
        as_image = Image.fromarray(pixel)
        prediction_mask = estimate_foreground_mask(as_image, data.SIZE)
        difference = (pixel.astype(np.float32) - gt.astype(np.float32)) / 255
        colored = (np.asarray(as_image.convert('HSV'))[..., 1] > 0.16 * 255) | (
            np.linalg.norm(difference, axis=2) > 0.08 * np.sqrt(3))
        abs_band = np.abs(band(pixel) - target_band)
        tcf = float(np.linalg.norm(rgb2lab(pixel.astype(np.float32) / 255)[mask].mean(0) - lab_ref)) if mask.any() else None
        changed = (pixel != standard).any(axis=2)
        seam, location = transition_probe(pixel, standard, safe)
        scores[arm] = dict(
            lpips=float(lpips(data.rgb_tensor(as_image)[None].to(device) * 2 - 1, y).mean()),
            ssim=float(structural_similarity(pixel, gt, data_range=255, channel_axis=2)),
            psnr=None if np.array_equal(pixel, gt) else float(peak_signal_noise_ratio(gt, pixel, data_range=255)),
            contour_f1=boundary_f1(prediction_mask, mask, 3),
            contour_f1_photo=boundary_f1(prediction_mask, photo, 3) if photo.any() else None,
            iou=float((prediction_mask & mask).sum() / (prediction_mask | mask).sum()) if mask.any() else None,
            iou_photo=float((prediction_mask & photo).sum() / (prediction_mask | photo).sum()) if photo.any() else None,
            leak=average(colored[far]), tcf_lab=tcf,
            band_mae=average(abs_band[deep]) if deep.sum() >= 256 else None,
            safe_band_mae=average(abs_band[safe_core]) if safe_core.sum() >= 256 else None,
            outside_changed=int((changed & (safe == 0)).sum()),
            photo_edge_changed=int((changed & photo_boundary).sum()),
            transition_excess_p95=seam, seam_center_yx=location,
        )
    return scores


def save_inspection(folder, pair, views, score, safe):
    case = pair['case_id']
    core = safe == 1
    width, height = data.SIZE
    if core.any():
        local_band = cv2.blur(np.abs(band(views['real'])) * core, (89, 81))
        y, x = np.unravel_index(np.argmax(np.where(core, local_band, -1)), core.shape)
        x, y = min(max(x, 44), width - 44), min(max(y, 40), height - 40)
        show_tiles(folder / 'texture' / f'{case}.png', views, (x - 44, y - 40, x + 44, y + 40), 3)
    point = score['seam_center_yx']
    if point is not None:
        y, x = point
        x, y = min(max(x, 40), width - 40), min(max(y, 32), height - 32)
        show_tiles(folder / 'transition' / f'{case}.png', views, (x - 40, y - 32, x + 40, y + 32), 4)


def palette_preferences(image, mask, original, swapped):
    mean = rgb2lab(image.astype(np.float32) / 255)[mask].mean(0)[1:]
    return float(np.linalg.norm(mean - swapped) - np.linalg.norm(mean - original))


def evaluate_palette(args, vae, models, pairs, digest, out):
    result = {}
    switches = {p['source_case']: p for p in pairs if p['endpoint'] == 'swap'}
    for pair in (p for p in pairs if p['endpoint'] == 'original'):
        case = pair['source_case']
        other = switches[case]
        base = load_example(args, vae, pair, 'gen', digest)
        swap = load_example(args, vae, other, 'gen', digest)
        original = np.asarray(pair['source_swatch_lab'])[1:]
        swapped = np.asarray(pair['other_swatch_lab'])[1:]
        mask = data.get_mask(args.cache, pair)
        source_set, swap_set = decode(args, vae, models, base), decode(args, vae, models, swap)
        for item, frames in ((pair, source_set), (other, swap_set)):
            historical = np.asarray(data.rgb(args.cache / 'evaluation/dev/images/standard' / f'{item["case_id"]}.png'))
            assert np.array_equal(frames['standard'], historical)
        preference = {}
        for arm in ARMS_ALL:
            initial = palette_preferences(source_set[arm], mask, original, swapped)
            switched = -palette_preferences(swap_set[arm], mask, original, swapped)
            preference[arm] = dict(original=initial, swap=switched, margin=(initial + switched) / 2,
                                   both=initial > 0 and switched > 0)
        # A separate counterfactual changes only the decoder reference, leaving E20's original latent fixed.
        swapped_ref, _ = prediction(vae, models['fabric'], base, swap.swatch, 'fabric', use_middle=not args.high_only)
        fixed_frame = pixels(swapped_ref)
        assert np.array_equal(fixed_frame[base.safe[0, 0].cpu().numpy() == 0],
                              source_set['standard'][base.safe[0, 0].cpu().numpy() == 0])
        fixed_change = preference['fabric']['original'] - palette_preferences(fixed_frame, mask, original, swapped)
        show_tiles(out / 'visuals/palette' / f'{case}.png',
                   {'standard original': source_set['standard'], 'standard swap': swap_set['standard'],
                    'fabric original': source_set['fabric'], 'fabric swap': swap_set['fabric'],
                    'fabric swap / same latent': fixed_frame}, (0, 0, *data.SIZE), 1)
        result[case] = dict(pair=pair['case_id'], swap=other['case_id'], scores=preference,
                            fixed_latent_new_swatch_preference_gain=fixed_change)
    assert len(result) == 12
    groups = {a: dict(success=sum(r['scores'][a]['both'] for r in result.values()),
                      delta_p=float(np.mean([r['scores'][a]['margin'] for r in result.values()]))) for a in ARMS_ALL}
    summary = dict(pairs=len(result), definition='half sum of correct-vs-other a*b* distance advantages',
                   groups=groups, per_pair=result, fixed_latent_reference_swap_mean_gain=float(np.mean(
                       [r['fixed_latent_new_swatch_preference_gain'] for r in result.values()])))
    write(out / 'palette.json', summary)
    return summary


def acceptance(groups, palette):
    all_scores = groups['all']
    fabric, standard, blind = (all_scores[a] for a in ('fabric', 'standard', 'blind'))
    swatch = palette['groups']['fabric']
    band_target = 4.373 * 0.95
    # The specified whole-image reference is rounded to three decimals.
    guards = dict(lpips=fabric['lpips']['mean'] <= 0.1924, fid=round(fabric['fid']['fid'], 3) <= 50.075,
                  pants_fid=groups['pants']['fabric']['fid']['fid'] <= 57.5,
                  contour_f1_photo=fabric['contour_f1_photo']['mean'] >= 0.920, leak=fabric['leak']['mean'] <= 0.0209,
                  palette_success=swatch['success'] >= 11, palette_delta_p=swatch['delta_p'] >= palette['groups']['standard']['delta_p'],
                  exact_outside=fabric['outside_changed']['mean'] == 0)
    improvements = dict(lpips=fabric['lpips']['mean'] < standard['lpips']['mean'],
                        fid=fabric['fid']['fid'] < standard['fid']['fid'],
                        ssim=fabric['ssim']['mean'] > standard['ssim']['mean'])
    band_effect = all_scores['fabric_minus_blind']['band_mae']['ci95'][1] < 0
    appearance_effect = (fabric['lpips']['mean'] < blind['lpips']['mean'] or fabric['fid']['fid'] < blind['fid']['fid']
                         or fabric['ssim']['mean'] > blind['ssim']['mean'])
    gains = dict(band_mae=fabric['band_mae']['mean'] <= band_target, appearance=sum(improvements.values()) >= 2,
                 better_than_blind=band_effect and appearance_effect,
                 lpips_and_fid=improvements['lpips'] and improvements['fid'])
    return dict(guards=guards, gains=gains, band_mae_target=band_target, baseline_band_mae=standard['band_mae']['mean'],
                appearance_improvements=improvements, numeric_go=all(guards.values()) and all(gains.values()),
                visual_review_required=True)


@torch.inference_mode()
def evaluate(args, vae, lpips, manifest, digest, baseline):
    out = args.out / 'evaluation'
    models, checkpoints = load_controls(args, digest)
    inception = load_inception(args.inception, args.device)
    cohort = [p for p in manifest['pairs'] if p['split'] == 'dev']
    prior = {r['case_id']: r for r in read(args.cache / 'vae_edge_v11_580_full_per_pair.json')}
    with np.load(args.cache / 'vae_edge_v11_580_pool3.npz') as feature_file:
        ids = feature_file['case_id'].tolist()
        frozen = {key: feature_file[key] for key in ('gt', 'standard')}
    assert ids == [p['case_id'] for p in cohort] and len(ids) == len(prior) == 246
    stripes = []
    for category in data.CATEGORIES:
        matches = [p['case_id'] for p in cohort if p['category'] == category
                   and re.search(r'\b(?:stripe[sd]?|pinstripe[sd]?)\b', p['caption'].lower())]
        stripes.extend(matches[:2])
    pants = [p['case_id'] for p in cohort if p['category'] == 'pants' and p['case_id'] not in stripes][:4]
    review = set(stripes + pants)
    assert len(stripes) == 8 and len(review) == 12
    rows, buffers, extracted = [], {a: [] for a in ARMS}, {a: [] for a in ARMS}
    for index, pair in enumerate(cohort, 1):
        case = pair['case_id']
        example = load_example(args, vae, pair, 'gen', digest)
        images = decode(args, vae, models, example)
        assert image_sha_rgb(images['standard']) == prior[case]['rgb_sha256']['standard'], case
        safe = example.safe[0, 0].cpu().numpy()
        target = data.rgb(args.cache / 'bf_inputs' / pair['gt'])
        scores = metrics(images, target, data.get_mask(args.cache, pair), safe, example.swatch, lpips, args.device)
        for arm in ARMS:
            path = out / 'images' / arm / f'{case}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(images[arm]).save(path)
            buffers[arm].append(images[arm])
        hashes = {a: image_sha_rgb(image) for a, image in images.items()}
        rows.append(dict(case_id=case, category=pair['category'], scores=scores, rgb_sha256=hashes,
                         latent_sha256=prior[case]['latent_sha256']))
        if case in review:
            save_inspection(out / 'visuals', pair, {'real': np.asarray(target), **images}, scores['fabric'], safe)
        if index % 8 == 0 or index == len(cohort):
            for arm, frames in buffers.items():
                tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous().to(args.device).float() / 255
                extracted[arm].append(inception(tensor)[0].flatten(1).cpu().numpy())
                frames.clear()
        if index % 32 == 0:
            print('VAE_FABRIC_SCORED', index, len(cohort), flush=True)
    features = {**frozen, **{a: np.concatenate(f) for a, f in extracted.items()}}
    assert all(f.shape == (246, 2048) and np.isfinite(f).all() for f in features.values())
    groups = summarize(rows, CONTRASTS)
    labels = np.array([p['category'] for p in cohort])
    for label, group in groups.items():
        keep = np.ones(len(labels), bool) if label == 'all' else labels == label
        fids = _fids(features['gt'][keep], {a: features[a][keep] for a in ARMS_ALL})
        for a, fid in fids.items():
            group[a]['fid'] = fid
        for a, b in CONTRASTS:
            group[f'{a}_minus_{b}']['fid'] = {k: fids[a][k] - fids[b][k] for k in ('fid', 'mean_term', 'covariance_term')}
    for key in ('lpips', 'ssim', 'psnr', 'contour_f1', 'contour_f1_photo', 'iou', 'iou_photo', 'leak', 'band_mae'):
        assert abs(groups['all']['standard'][key]['mean'] - baseline['groups']['all']['standard'][key]['mean']) < 1e-8, key
    assert abs(groups['all']['standard']['fid']['fid'] - baseline['groups']['all']['standard']['fid']['fid']) < 1e-8
    palette = evaluate_palette(args, vae, models, [p for p in manifest['pairs'] if p['split'] == 'palette'], digest, out)
    decision = acceptance(groups, palette)
    write(out / 'per_pair.json', rows)
    np.savez_compressed(out / 'pool3.npz', case_id=np.array(ids), **features)
    write(out / 'scores.json', dict(pairs=len(rows), groups=groups, checkpoints=checkpoints, acceptance=decision,
                                    manifest_sha256=digest, inception_sha256=INCEPTION_SHA, baseline_exact_pairs=len(rows),
                                    unet_forwards=0, striped_review=stripes, pants_review=pants))
    print('VAE_FABRIC_EVAL_COMPLETE', len(rows), decision, flush=True)
