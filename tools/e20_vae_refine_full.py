"""Evaluate the final E20 residual VAE checkpoint on the registered BF-Fashion test set."""

import argparse
import gc
from collections import Counter, defaultdict
from hashlib import sha256
import io
import os
from pathlib import Path
import tarfile
import time
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from eval.eval_utils import sketch_to_garment_mask
from models.e20_vae_edge import to_rgb
from models.e20_vae_fabric import safe_interior
from models.e20_vae_refine import ResidualRefiner
from tools import e20_vae_edge_data as data
from tools.e20_vae_edge_capture import E20_CHECKPOINT, load_generator
from tools.e20_vae_edge_score import DEEP_KERNEL, LPIPS_ALEX_SHA, band, image_sha_rgb, load_lpips
from tools.e20_vae_fabric_run import load_example, swatch_tensor
from tools.e20_vae_fabric_score import INCEPTION_SHA, load_inception, metrics, pixels
from tools.e20_vae_fabric_v21_score import extraction
from tools.e20_vae_paper_split import OFFICIAL
from tools.e20_vae_refine_run import decode_frame
from tools import e20_vae_refine_paper_metrics as paper
from tools.e2_b_127791_full_metrics import _fids
from tools.e2_fft_experiment import read, sha, write


INPUT_SHA = 'f855015e1e6d847eeb75b2a00315b43ce3c49462db699748695436cdc09c7150'
TARGET_SHA = 'af66207caedb9152e84758ee362a1c80e951bc7fd8b19c93a7cefe7c9a0bba8d'
EXCLUDED = {'3028226', '8003188'}
BLOCK = 8
CHECKPOINT_STEP = 4000
REFINER_SHA = '13fe8e0a4607711cbeb1d15fbe89815b54ecd44d7be2daf0789cb50bdc9a0b28'


def identity(row):
    return f"{row['category']}/{row['case_id']}"


def official_cases(args):
    manifest = args.inputs / 'manifest.json'
    data.check_rgb_source(manifest, INPUT_SHA)
    rows = [row for row in read(manifest) if row['case_id'] not in EXCLUDED]
    identities = sorted(map(identity, rows))
    assert len(rows) == len(set(identities)) == 13201
    assert sha256(('\n'.join(identities) + '\n').encode()).hexdigest() == OFFICIAL
    targets = {case: args.data / f"test/{case.rsplit('/', 1)[0]}/gt/{case.rsplit('/', 1)[1]}.jpg"
               for case in identities}
    hashes = ''.join(f'{case}\t{sha(path)}\n' for case, path in targets.items())
    assert sha256(hashes.encode()).hexdigest() == TARGET_SHA
    shards = defaultdict(list)
    for row in rows:
        shards[row['shard']].append(row)
    assert all((args.inputs / 'shards' / f'shard_{index:05}.tar').is_file() for index in shards)
    return shards, targets


def load_final_refiner(args, manifest_sha):
    folder = args.trained / 'training/refined'
    report = read(folder / 'result.json')
    contract = report['contract']
    assert (contract['variant'], contract['model_base'], contract['mask']) == ('refined', 'dtrs', 'safe')
    assert contract['manifest_sha256'] == manifest_sha
    assert report['updates'] == report['history'][-1]['step'] == CHECKPOINT_STEP
    checkpoint = folder / f'step{CHECKPOINT_STEP:04}.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert state['step'] == CHECKPOINT_STEP and state['contract'] == contract
    weights = state['weights']
    resume = folder / 'resume.pt'
    if resume.is_file():
        final_state = torch.load(resume, map_location='cpu', weights_only=True)
        assert final_state['step'] == CHECKPOINT_STEP and final_state['contract'] == contract
        assert final_state['history'] == report['history']
        assert weights.keys() == final_state['weights'].keys()
        assert all(torch.equal(value, final_state['weights'][key]) for key, value in weights.items())
    model = ResidualRefiner(tuple(contract['scales']))
    model.load_state_dict(weights, strict=True)
    return model.to(args.device).eval().requires_grad_(False), sha(checkpoint)


def paper_inputs(args, targets, checkpoint_sha):
    assert checkpoint_sha == REFINER_SHA
    parent = read(args.locked_reference / 'protocol.json')
    expected = dict(output='refined', inputs_sha256=INPUT_SHA, targets_sha256=TARGET_SHA,
                    official_sha256=OFFICIAL, generator_sha256=data.E20_SHA,
                    refiner_sha256=checkpoint_sha, checkpoint_step=CHECKPOINT_STEP,
                    vae_decodes_per_case=2, b_enabled=False)
    assert all(parent[k] == v for k, v in expected.items()), 'Locked reference is from another run.'
    records = read(args.locked_reference / 'per_pair.json')
    args.locked_rows = {r['case_id']: r for r in records}
    assert len(records) == len(args.locked_rows) == len(targets)
    assert args.locked_rows.keys() == targets.keys()
    assert all(r['scores']['outside_changed'] == 0 for r in records)
    assert all((args.locked_reference / 'images' / f'{case}.png').is_file() for case in targets)
    data.check_rgb_source(args.band_panel, paper.BAND_PANEL_SHA)
    args.band_ids = set(args.band_panel.read_text(encoding='utf-8').splitlines())
    assert len(args.band_ids) == 12777 and args.band_ids <= targets.keys()
    masks = Path(__file__).resolve().parents[1] / 'garment_mask_utils.py'
    assert sha256(masks.read_bytes().replace(b'\r\n', b'\n')).hexdigest() == paper.MASK_SOURCE_LF_SHA
    data.check_rgb_source(args.clip_weights, paper.CLIP_SHA)
    import clip
    assert callable(clip.load) and callable(clip.tokenize)
    return dict(paper_metrics_sha256=sha(paper.__file__), locked_protocol_sha256=sha(args.locked_reference / 'protocol.json'),
                locked_pairs_sha256=sha(args.locked_reference / 'per_pair.json'),
                masks_lf_sha256=paper.MASK_SOURCE_LF_SHA, band_panel_sha256=paper.BAND_PANEL_SHA,
                band_valid_panel_sha256=paper.BAND_VALID_PANEL_SHA, clip_sha256=paper.CLIP_SHA,
                clip_category_prompts=paper.CLASS_PROMPTS)


def verify_assets(args):
    vae = args.project / 'models/stable-diffusion-v1-5/vae'
    data.check_rgb_source(vae / 'config.json', data.VAE_CONFIG)
    data.check_rgb_source(vae / 'diffusion_pytorch_model.safetensors', data.VAE_WEIGHTS)
    data.check_rgb_source(args.project / E20_CHECKPOINT, data.E20_SHA)
    data.check_rgb_source(args.assets / 'alexnet-owt-4df8aa71.pth', LPIPS_ALEX_SHA)
    data.check_rgb_source(args.assets / 'pt_inception-2015-12-05-6726825d.pth', INCEPTION_SHA)
    assert args.runtime_loader.is_file() and args.runtime_source.is_dir()


def archived_input(source, row, key):
    value = source.extractfile(row[key]).read()
    assert sha256(value).hexdigest() == row[key + '_sha256'], (identity(row), key)
    return io.BytesIO(value)


@torch.inference_mode()
def render(args, core, pipe, net, model, source, row):
    sketch = archived_input(source, row, 'sketch')
    reference = archived_input(source, row, 'reference')
    guide = core.tensor(sketch).to(device=args.device, dtype=torch.float16)
    fabric = core.tensor(reference).to(guide)
    sketch.seek(0)
    reference.seek(0)
    with Image.open(sketch) as image:
        mask = sketch_to_garment_mask(image.convert('RGB'), data.SIZE)
    assert mask is not None
    safe = safe_interior(mask)
    gate = torch.from_numpy(safe)[None, None].to(args.device)
    seed = row['seed']
    if 'latent' in row:
        noise = np.load(io.BytesIO(source.extractfile(row['latent']).read()), allow_pickle=False)
        assert noise.shape == data.LATENT_SHAPE and noise.dtype == np.float16
        latent = torch.from_numpy(noise).to(guide)
    else:
        latent = torch.randn(data.LATENT_SHAPE, device=args.device, dtype=torch.float16,
                             generator=torch.Generator(device=args.device).manual_seed(seed))
    noise_sha = sha256(latent.cpu().numpy().tobytes()).hexdigest()
    if 'initial_latent_sha256' in row:
        assert noise_sha == row['initial_latent_sha256'], identity(row)
    captured = []
    decode = pipe.vae.decode

    def capture(z, *values, **options):
        if args.output == 'raw':
            with model.feature_hooks(pipe.vae, gate):
                result = decode(z, *values, **options)
        else:
            result = decode(z, *values, **options)
        captured.append((z, to_rgb(result[0])))
        return result

    try:
        net.adapter.condition(guide, fabric)
        with patch.object(pipe.vae, 'decode', side_effect=capture):
            stock = pipe(ref_image=guide, prompt=row['prompt'], null_prompt='',
                         negative_prompt=' worst quality, low quality', texture_clip_image=None,
                         texture_embeds=None, width=384, height=512, num_images_per_prompt=1,
                         guidance_scale=7., sketch_scale=.6, ipa_scale=0., eta=0.,
                         num_inference_steps=50, latents=latent.clone(),
                         generator=torch.Generator(device=args.device).manual_seed(seed))[0]
    finally:
        net.adapter.clear()
    assert len(captured) == 1 and len(pipe.scheduler.timesteps) == 50
    native, decoded = captured[0]
    observed = pixels(decoded)
    assert np.array_equal(observed, np.asarray(stock)), identity(row)
    if args.output == 'raw':
        case = identity(row)
        paired = args.locked_rows[case]
        previous = args.locked_reference / 'images' / f'{case}.png'
        assert paired['seed'] == seed and paired['noise_sha256'] == noise_sha, case
        data.check_rgb_source(previous, paired['png_sha256'])
        # The archived locked image equals the standard decode at safe == 0.
        baseline = np.asarray(data.rgb(previous))
        swatch = data.rgb(reference, Image.Resampling.BICUBIC)
        return observed, baseline, mask, safe, swatch, noise_sha
    frame, _ = model(pipe.vae, native, gate, standard=decoded)
    refined = pixels(frame)
    assert np.array_equal(refined[safe == 0], observed[safe == 0]), identity(row)
    return refined, observed, mask, safe, swatch_tensor(reference), noise_sha


@torch.inference_mode()
def qualify(args, vae, model, manifest, digest):
    expected = {r['case_id']: r['rgb_sha256'] for r in read(args.trained / 'evaluation/per_pair.json')}
    qualified = []
    for category in data.CATEGORIES:
        pair = next(p for p in manifest['pairs'] if p['split'] == 'dev' and p['category'] == category)
        example = load_example(args, vae, pair, 'gen', digest)
        standard = pixels(example.standard)
        standard_sha = image_sha_rgb(standard)
        assert standard_sha == expected[pair['case_id']]['standard'], (category, pair['case_id'], standard_sha)
        if args.output == 'raw':
            frame = pixels(model.candidate(vae, example.latent, example.safe))
        else:
            frame = decode_frame(vae, model, example, 'refined', data.get_mask(args.cache, pair))
        changed = (frame != standard).any(axis=2)
        record = dict(case_id=pair['case_id'], standard_rgb_sha256=standard_sha, changed_pixels=int(changed.sum()))
        record[f'{args.output}_rgb_sha256'] = image_sha_rgb(frame)
        record['changed_outside'] = int(changed[example.safe[0, 0].cpu().numpy() == 0].sum())
        qualified.append(record)
    assert any(row['changed_pixels'] for row in qualified)
    write(args.out / 'qualification.json', dict(probes=qualified, standard_replay_exact=True,
                                                outside_lock_exact=all(r['changed_outside'] == 0 for r in qualified),
                                                output=args.output, checkpoint_step=CHECKPOINT_STEP))
    print('REFINED_FULL_QUALIFIED', [row['case_id'] for row in qualified], CHECKPOINT_STEP, flush=True)


def score_block(args, core, pipe, net, model, source, rows, targets, lpips, inception):
    reports, predictions, truths = [], [], []
    for row in rows:
        case = identity(row)
        frame, baseline, mask, safe, reference, noise_sha = render(args, core, pipe, net, model, source, row)
        truth = data.rgb(targets[case])
        target = np.asarray(truth)
        swatch = data.rgb_tensor(reference)[None] if args.output == 'raw' else reference
        result = metrics({args.output: frame}, truth, mask, safe, swatch, lpips, args.device,
                         standard=baseline)[args.output]
        if args.output == 'raw':
            result.update(paper.spatial_metrics(frame, target, mask, reference))
            outside = safe == 0
            result['outside_changed_fraction'] = result['outside_changed'] / max(1, int(outside.sum()))
            result['outside_rgb_mae_u8'] = float(np.abs(frame[outside].astype(np.int16) - baseline[outside]).mean())
            # Only the masked-out region has a standard-decode proxy in the archive.
            for field in ('transition_excess_p95', 'seam_center_yx', 'photo_edge_changed'):
                result.pop(field)
            interior = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) > 20
        else:
            interior = cv2.erode(mask.astype(np.uint8), DEEP_KERNEL).astype(bool)
        result['band_rms'] = float(np.sqrt(np.square(band(frame)[interior]).mean())) if interior.sum() >= 256 else None
        target_rms = float(np.sqrt(np.square(band(target)[interior]).mean())) if interior.sum() >= 256 else None
        path = args.out / 'images' / (case + '.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        Image.fromarray(frame).save(temporary, format='PNG')
        temporary.replace(path)
        reports.append(dict(case_id=case, category=row['category'], seed=row['seed'], noise_sha256=noise_sha,
                            scores=result, true_band_rms=target_rms, png_sha256=sha(path)))
        predictions.append(frame)
        truths.append(target)
    features = {key: extraction(inception, images, args.device)
                for key, images in [(args.output, predictions), ('gt', truths)]}
    assert all(value.shape == (len(rows), 2048) and np.isfinite(value).all() for value in features.values())
    return reports, features


def finish(args, tables, binding, manifest):
    rows, features = [], {args.output: [], 'gt': []}
    for table in tables:
        receipt = read(table)
        archive = table.with_suffix('.npz')
        assert receipt['protocol_sha256'] == binding and receipt['features_sha256'] == sha(archive)
        rows.extend(receipt['rows'])
        with np.load(archive, allow_pickle=False) as values:
            for key in features:
                features[key].append(values[key])
    features = {key: np.concatenate(parts) for key, parts in features.items()}
    assert len(rows) == len({r['case_id'] for r in rows}) == 13201
    extra = {}
    if args.output == 'raw':
        paper.clip_scores(args.clip_weights, args.out / 'images', rows, args.device)
        print('REFINED_FULL_KID', len(rows), flush=True)
        extra['kid_unscaled'] = paper.paired_kid(features['raw'], features['gt'])
        common = [r for r in rows if r['case_id'] in args.band_ids]
        valid = sorted((r for r in common if r['scores']['band_mae'] is not None), key=lambda r: r['case_id'])
        valid_sha = sha256(''.join(r['case_id'] + '\n' for r in valid).encode()).hexdigest()
        assert len(common) == 12777 and len(valid) == 11107 and valid_sha == paper.BAND_VALID_PANEL_SHA
        extra['table_common_band_panel'] = dict(
            coverage_n=len(common), valid_n=len(valid), population_sha256=paper.BAND_PANEL_SHA,
            valid_population_sha256=valid_sha, mean=float(np.mean([r['scores']['band_mae'] for r in valid])))
        extra['cs_x100'] = float(np.mean([r['scores']['cs_x100'] for r in rows]))
    categories = np.array([r['category'] for r in rows])
    used = {str(p['product']) for p in manifest['pairs'] if p['split'] in ('train', 'select')}
    clean = np.array([r['case_id'].split('/')[-1].split('_')[0] not in used for r in rows])
    subsets = {'all': np.ones(len(rows), bool), **{key: categories == key for key in data.CATEGORIES}}
    if not clean.all():
        subsets['excluding_refiner_fit_and_selection'] = clean
    groups = {}
    for name, keep in subsets.items():
        scores = [r['scores'] for r, take in zip(rows, keep) if take]
        group = {'n': len(scores)}
        for key in scores[0]:
            if key == 'seam_center_yx':
                continue
            values = [r[key] for r in scores if r[key] is not None]
            group[key] = dict(n=len(values), mean=float(np.mean(values)) if values else None)
        group['fid'] = _fids(features['gt'][keep], {args.output: features[args.output][keep]})[args.output]
        groups[name] = group
    write(args.out / 'per_pair.json', rows)
    write(args.out / 'scores.json', dict(protocol_sha256=binding, pairs=len(rows), groups=groups,
                                       known_refiner_fit_or_selection_products=int((~clean).sum()), **extra))
    print('REFINED_FULL_DONE', len(rows), groups['all'], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('project', 'cache', 'trained', 'inputs', 'data', 'out', 'runtime_source', 'runtime_loader', 'assets'):
        cli.add_argument('--' + key.replace('_', '-'), required=True, type=Path)
    cli.add_argument('--device', default='cuda:0')
    cli.add_argument('--output', choices=('refined', 'raw'), default='refined')
    cli.add_argument('--locked-reference', type=Path)
    cli.add_argument('--band-panel', type=Path)
    cli.add_argument('--clip-weights', type=Path)
    cli.add_argument('--prepare-only', action='store_true')
    args = cli.parse_args()
    if args.output == 'raw' and not all((args.locked_reference, args.band_panel, args.clip_weights)):
        cli.error('raw output requires --locked-reference, --band-panel and --clip-weights')
    if args.prepare_only:
        args.device = 'cpu'
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    shards, targets = official_cases(args)
    manifest_path = args.cache / 'manifest.json'
    manifest, digest = read(manifest_path), sha(manifest_path)
    model, checkpoint_sha = load_final_refiner(args, digest)
    values = dict(pairs=len(targets), official_sha256=OFFICIAL, inputs_sha256=INPUT_SHA, targets_sha256=TARGET_SHA,
                  generator_sha256=data.E20_SHA, vae_sha256=data.VAE_WEIGHTS, checkpoint_step=CHECKPOINT_STEP,
                  refiner_sha256=checkpoint_sha, s0_steps=50, cfg=7., sketch_scale=.6, b_enabled=False,
                  output=args.output, generator_passes_per_case=1,
                  vae_decodes_per_case=1 if args.output == 'raw' else 2, block_size=BLOCK,
                  evaluator_sha256=sha(__file__), metrics_sha256=sha(Path(__file__).with_name('e20_vae_fabric_score.py')))
    if args.output == 'raw':
        values.update(paper_inputs(args, targets, checkpoint_sha))
    if args.prepare_only:
        verify_assets(args)
        write(args.out / 'preflight.json', dict(values, device='cpu', generated=0))
        print('REFINED_FULL_PREFLIGHT_OK', len(targets), args.output, checkpoint_sha, flush=True)
        return
    protocol = args.out / 'protocol.json'
    if protocol.is_file():
        assert read(protocol) == values
    else:
        write(protocol, values)
    binding = sha(protocol)
    print('REFINED_FULL_READY', len(targets), dict(Counter(row['category'] for rows in shards.values() for row in rows)),
          CHECKPOINT_STEP, checkpoint_sha, flush=True)
    core, pipe, net = load_generator(args)
    qualify(args, pipe.vae, model, manifest, digest)
    lpips = load_lpips(args.assets / 'alexnet-owt-4df8aa71.pth', args.device)
    inception = load_inception(args.assets / 'pt_inception-2015-12-05-6726825d.pth', args.device)
    tables, done = [], 0
    started = time.monotonic()
    for index, rows in sorted(shards.items()):
        with tarfile.open(args.inputs / 'shards' / f'shard_{index:05}.tar') as source:
            for start in range(0, len(rows), BLOCK):
                block = rows[start:start + BLOCK]
                table = args.out / 'features' / f'{index:05}_{start:02}.json'
                archive = table.with_suffix('.npz')
                tables.append(table)
                if table.is_file():
                    receipt = read(table)
                    assert receipt['protocol_sha256'] == binding and receipt['features_sha256'] == sha(archive)
                    assert [r['case_id'] for r in receipt['rows']] == list(map(identity, block))
                else:
                    result, features = score_block(args, core, pipe, net, model, source, block, targets, lpips, inception)
                    table.parent.mkdir(parents=True, exist_ok=True)
                    temporary = archive.with_suffix('.tmp')
                    with temporary.open('wb') as handle:
                        np.savez(handle, **features)
                    temporary.replace(archive)
                    write(table, dict(protocol_sha256=binding, features_sha256=sha(archive), rows=result))
                    print('REFINED_FULL_SCORED', done + len(block), len(targets), round(time.monotonic() - started, 1),
                          flush=True)
                done += len(block)
    if args.output == 'raw':
        del core, pipe, net, model, lpips, inception
        gc.collect()
        torch.cuda.empty_cache()
    finish(args, tables, binding, manifest)


if __name__ == '__main__':
    main()
