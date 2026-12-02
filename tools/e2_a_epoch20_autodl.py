"""在 AutoDL 上从 f68 复训 E2 第20轮的单次 S0 A 分支。"""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1]
REVIEW_SHA = '03f4772e313b244cfc95b7f92430071660eeb19872033982bca570176aeffd4d'
INPUT_PROTOCOL_SHA = 'ae2fbbfd1a8fd26ca7a1a879a8416377648262447d2e39cf29e088f6bcc11ea3'
ARMS = ('off', 'A128', 'fusion', 'A_E20')
SNAPSHOTS = (0, 64, 128)


def prepare(args, tail, init, masks):
    inputs = args.run / 'inputs'
    source = inputs / 'cohort.json'
    assert tail.sha(source) == INPUT_PROTOCOL_SHA
    assert tail.sha(inputs / 'f68.pt') == tail.CHECKPOINT_SHA
    args.protocol = tail.read(source)
    pairs = args.protocol['pairs']
    assert Counter(p['split'] for p in pairs) == {'train': 128, 'val': 32, 'test': 64}
    assert len({p['case_id'] for p in pairs}) == 224 and {p['seed'] for p in pairs} == {42}
    assert args.protocol['base_sha256'] == init.BASE_SHA
    args.gt_hashes = args.protocol['gt_sha256']
    good = Counter()
    mismatches = []
    print('CHECKING_BF', args.data, len(pairs), flush=True)
    for p in pairs:
        for key in ('sketch', 'texture', 'gt'):
            path = args.data / p[key]
            expected = args.gt_hashes[p['case_id']] if key == 'gt' else p['input_sha256'][key]
            status = 'missing' if not path.is_file() else 'exact' if tail.sha(path) == expected else 'different'
            good[p['split'], key, status] += 1
            if status != 'exact':
                mismatches.append(str(path))
    print('BF_FILE_CHECK', dict(good), 'examples', mismatches[:8], flush=True)
    if mismatches:
        raise ValueError(f'{len(mismatches)} 个 BF 原始输入未通过原协议的摘要校验')

    matches = Counter()
    for p in pairs:
        case = p['case_id']
        folder = args.out / 'cases' / case
        folder.mkdir(parents=True, exist_ok=True)
        reference = folder / 'original_ref.png'
        if not reference.is_file():
            tail.rgb(args.data / p['texture']).resize(tail.SIZE, Image.Resampling.BICUBIC).save(reference)
        mask_path = folder / 'mask.png'
        if not mask_path.is_file():
            bundle = masks(tail.SIZE, sketch_path=str(args.data / p['sketch']), mask_policy='sketch_only')
            mask = bundle['garment']
            if mask is None:
                mask = np.zeros(tail.SIZE[::-1], dtype=bool)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_path)
        for path, recorded in ((reference, p['reference_hashes']['original']), (mask_path, p['mask_sha256'])):
            matches[p['split'], path.name] += tail.sha(path) == recorded
        p['reference_hashes']['original'] = tail.sha(reference)
        p['mask_sha256'] = tail.sha(mask_path)
    print('BF_DERIVED_BYTE_MATCHES', dict(matches), flush=True)
    for split, count in Counter(p['split'] for p in pairs).items():
        assert matches[split, 'mask.png'] == matches[split, 'original_ref.png'] == count, split
    assert tail.sha(inputs / 'baseline64.zip') == REVIEW_SHA
    with zipfile.ZipFile(inputs / 'baseline64.zip') as archive:
        import json
        baseline = json.loads(archive.read('per_pair.json'))
    test = [p for p in pairs if p['split'] == 'test']
    for pair, row in zip(test, baseline, strict=True):
        actual = int(tail.roi.regions(tail.case_mask(args, pair), 20)[0].sum())
        assert pair['case_id'] == row['case_id'] and actual == row['interior_px'], pair['case_id']
    args.assets = {name: dict(path=str(args.assets_dir / Path(item['path']).name), sha256=item['sha256'])
                   for name, item in args.protocol['metric_assets'].items()}
    assert all(tail.sha(Path(i['path'])) == i['sha256'] for i in args.assets.values())
    args.protocol['metric_assets'] = args.assets
    args.contract = dict(
        cohort_sha256=INPUT_PROTOCOL_SHA, baseline_review_sha256=REVIEW_SHA,
        base_sha256=init.BASE_SHA, f68_sha256=tail.CHECKPOINT_SHA, seed=42, steps=tail.STEPS,
        loss='equal-zone RGB L1 + 0.10 whole-image AlexNet LPIPS', lr=tail.LEARNING_RATE,
        trainable_parameters=tail.PARAMETERS, sampler=args.protocol['sampler'],
        code_sha256=tail.sha(Path(__file__)), gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), cv2=cv2.__version__,
        derived_archive_byte_matches={'/'.join(k): v for k, v in matches.items()},
    )
    tail.write(args.run / 'protocol.json', args.contract)
    return pairs


def load_models(args, tail):
    from e2_gam_block_generate import load_frozen

    core_source = args.project / 'output_eval/e1_cfg_validate_20261123/source'
    runtime, pipe, net = load_frozen(args.project, core_source)
    for model in (net, pipe.reference_unet, pipe.text_encoder, pipe.vae):
        model.to(device=args.device, dtype=torch.float16).eval().requires_grad_(False)
    pipe.set_progress_bar_config(disable=True)
    assert type(pipe.scheduler).__name__ == 'DDIMScheduler'
    original = tail.StateTextureB(color_channels=2, reference_channels=192).to(args.device)
    original.load_state_dict(torch.load(args.run/'inputs/f68.pt', map_location='cpu', weights_only=True)['b'])
    original.eval().requires_grad_(False)
    frozen = dict(B=original, network=net, vae=pipe.vae, sketch_unet=pipe.reference_unet, text=pipe.text_encoder)
    return runtime.core, pipe, net, original, frozen


def cache(args, tail, models, pair):
    path = args.run / 'prefix' / (pair['case_id'] + '.pt')
    if path.is_file():
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert state['case'] == pair['case_id'] and state['protocol'] == args.contract
        return state
    state = tail.cache_prefix(args, *models[:4], pair)
    tail.save_torch(path, dict(state, case=pair['case_id'], protocol=args.contract))
    return state


def prediction(args, tail, models, head, pair):
    state = cache(args, tail, models, pair)
    mask = tail.case_mask(args, pair)
    latent = tail.trajectory(args, models, head, pair, state, mask)
    target = tail.rgb(args.data / pair['gt']).resize(tail.SIZE, Image.Resampling.BILINEAR)
    return tail.decode(models[1], latent), np.asarray(target), mask


def pixels(tensor):
    return np.rint(tensor.detach()[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')


def qualify(args, tail, models, head, parameters, pair, loss):
    mask = tail.case_mask(args, pair)
    state, native, picture = tail.cache_prefix(args, *models[:4], pair, qualify=True)
    with torch.no_grad():
        original = tail.trajectory(args, models, head, pair, state, mask)
        decoded = pixels(tail.decode(models[1], original))
    assert torch.equal(original.cpu(), native)
    assert np.array_equal(decoded, np.asarray(picture))
    tail.save_torch(args.run/'prefix'/(pair['case_id']+'.pt'),
                    dict(state, case=pair['case_id'], protocol=args.contract))
    image, gt, mask = prediction(args, tail, models, head, pair)
    objective, _ = loss(image, tail.roi.tensors([gt]).to(args.device), mask)
    norm = tail.backward(objective, parameters)
    assert norm > 0
    tail.write(args.run/'qualification.json', dict(exact_latent=True, exact_rgb=True, grad_norm=norm, updates=0))
    print('A_E20_QUALIFIED', pair['case_id'], norm, flush=True)


def train(args, tail, models, pairs, loss):
    head, params = tail.candidates(models[3])
    optimizer = torch.optim.AdamW(params.values(), lr=tail.LEARNING_RATE)
    resume = args.run / 'resume.pt'
    started = 0
    trace, valid = [], {}
    if resume.is_file():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        assert state['protocol'] == args.contract
        head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])
        started, trace, valid = state['step'], state['trace'], state['validation']
    training = [p for p in pairs if p['split'] == 'train']
    validation = [p for p in pairs if p['split'] == 'val']
    assert len(training) == tail.STEPS
    before = tail.tensor_set(models[-1])
    order = np.random.default_rng(42).permutation(len(training))

    @torch.no_grad()
    def measure(step):
        case_values = []
        for p in validation:
            image, gt, mask = prediction(args, tail, models, head, p)
            _, terms = loss(image, tail.roi.tensors([gt]).to(args.device), mask, measure_band=True)
            case_values.append([float(t) for t in terms])
            models[2].adapter.clear()
        valid[str(step)] = dict(zip(('rgb_l1', 'lpips', 'band'), np.mean(case_values, axis=0).tolist()))
        print('A_E20_VALIDATION', step, valid[str(step)], flush=True)

    if started == 0:
        qualify(args, tail, models, head, params, validation[0], loss)
        measure(0)
    for i in range(started, len(order)):
        p = training[order[i]]
        optimizer.zero_grad(set_to_none=True)
        image, gt, mask = prediction(args, tail, models, head, p)
        objective, terms = loss(image, tail.roi.tensors([gt]).to(args.device), mask)
        grad = tail.backward(objective, params)
        optimizer.step()
        models[2].adapter.clear()
        trace.append(dict(step=i+1, case_id=p['case_id'], objective=float(objective.detach()),
                          lpips=float(terms[1].detach()), grad_norm=grad))
        print('A_E20_STEP', i+1, p['case_id'], trace[-1]['objective'], grad, flush=True)
        del image, objective, terms
        if i+1 in SNAPSHOTS:
            measure(i+1)
            tail.save_torch(args.run/f'step{i+1}.pt', {k:p.detach().cpu() for k,p in params.items()})
        if (i+1) % 4 == 0:
            tail.save_torch(resume, dict(protocol=args.contract, step=i+1, trace=trace, validation=valid,
                                         head=head.state_dict(), optimizer=optimizer.state_dict()))
    assert before == tail.tensor_set(models[-1])
    assert all(torch.equal(value, models[3].state_dict()[name])
               for name, value in head.state_dict().items() if name not in params)
    tail.write(args.run/'training.json', dict(steps=trace, validation=valid, updates=len(trace),
               frozen_unchanged=True, trainable_parameters=tail.PARAMETERS, weights_sha256=tail.sha(args.run/'step128.pt')))
    print('A_E20_TRAINED', len(trace), flush=True)
    return head.eval().requires_grad_(False)


@torch.no_grad()
def generate(args, tail, models, head, pairs):
    folder = args.run / 'A_E20'
    folder.mkdir(exist_ok=True)
    for i, pair in enumerate(pairs, 1):
        dest = folder / (pair['case_id'] + '.png')
        if not dest.is_file():
            mask = tail.case_mask(args, pair)
            module = tail.TailResidual(models[3], head, tail.latent_gate(mask, args.device))
            picture, noise, _ = tail.joint.sample(args, *models[:3], pair, 'original', module)
            assert module.index == tail.LAST
            temp = dest.with_suffix('.tmp.png')
            picture.convert('RGB').save(temp)
            temp.replace(dest)
            tail.write(dest.with_suffix('.json'), dict(case_id=pair['case_id'], seed=pair['seed'],
                       noise_sha256=noise, png_sha256=tail.sha(dest), checkpoint_sha256=args.weights_sha))
        else:
            record = dest.with_suffix('.json')
            if not record.is_file():
                dest.unlink()
                raise RuntimeError('请重新执行该对的生成，图片缺少已核验的元数据')
            metadata = tail.read(record)
            assert metadata['png_sha256'] == tail.sha(dest) and metadata['checkpoint_sha256'] == args.weights_sha
        print('A_E20_IMAGE', i, pair['case_id'], flush=True)


@torch.no_grad()
def score(args, tail, init, fusion, pairs):
    import io
    import json
    from pytorch_fid import inception as fid_head

    with zipfile.ZipFile(args.run/'inputs/baseline64.zip') as archived:
        controls = json.loads(archived.read('metrics.json'))
        rows = json.loads(archived.read('per_pair.json'))
        with np.load(io.BytesIO(archived.read('pool3.npz')), allow_pickle=False) as vectors:
            features = {name: vectors[name] for name in (*ARMS[:-1], 'gt')}
    assert [p['case_id'] for p in pairs] == [r['case_id'] for r in rows]
    weights = torch.load(args.assets['inception']['path'], map_location='cpu', weights_only=True)
    with patch.object(fid_head, 'load_state_dict_from_url', return_value=weights):
        lpips, inception = tail.metric_models('cpu', args.assets)
    new, real = [], []
    for start in range(0, len(pairs), 4):
        pictures, targets = [], []
        for pair, row in zip(pairs[start:start+4], rows[start:start+4]):
            dest = args.run / 'A_E20' / (pair['case_id'] + '.png')
            target_path = args.out / 'cases' / pair['case_id'] / 'gt_libjpeg9.png'
            image = tail.rgb(dest)
            target = tail.rgb(target_path).resize(tail.SIZE, Image.Resampling.BILINEAR)
            mask = tail.case_mask(args, pair)
            core = tail.roi.regions(mask, 20)[0]
            assert row['interior_px'] == int(core.sum())
            pred, gt = np.asarray(image), np.asarray(target)
            pictures.append(pred)
            targets.append(gt)
            row['pngs']['A_E20'] = tail.sha(dest)
            row['scores']['A_E20'] = tail.image_scores(image, target, dest, target_path, mask)
            row['texture']['A_E20'] = tail.appearance(pred, tail.roi.lab(gt), core)
        pred, gt = tail.roi.tensors(pictures), tail.roi.tensors(targets)
        new.append(inception(pred)[0].flatten(1).numpy())
        real.append(inception(gt)[0].flatten(1).numpy())
        distances = lpips(pred*2-1, gt*2-1).flatten().tolist()
        for row, distance in zip(rows[start:start+4], distances):
            row['scores']['A_E20']['lpips'] = distance
    features['A_E20'] = np.concatenate(new)
    result = fusion.summarize(rows, features, ARMS)
    result.update(
        pairs=len(rows), trained=128, baseline_sha256=REVIEW_SHA,
        gt_feature_replay=tail.roi.fid_terms(np.concatenate(real), features['gt']),
        historical_acceptance_limits=controls['acceptance'],
    )
    tail.write(args.run/'metrics.json', result)
    tail.write(args.run/'per_pair.json', rows)
    np.savez_compressed(args.run/'pool3.npz', **features)
    init.fid.pack(args.run, ['protocol.json', 'qualification.json', 'training.json', 'step128.pt',
                             'metrics.json', 'per_pair.json', 'pool3.npz'])
    print('A_E20_COMPLETE', tail.sha(args.run/'review.zip'), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--project', type=Path, required=True)
    cli.add_argument('--run', type=Path, required=True)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--assets-dir', type=Path, required=True)
    cli.add_argument('--check-inputs', action='store_true')
    args = cli.parse_args()
    args.device = 'cuda:0'
    args.out = args.run
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # 冻结构造器从 AutoDL 的部署包加载。训练损失与评分从原 A 的代码树加载。
    frozen = args.project / 'output_eval/e1_cfg_validate_20261123/source'
    import tools, models
    for package in (tools, models):
        package.__path__ = [str(frozen/package.__name__), str(SOURCE/package.__name__), *package.__path__]
    from eval.eval_utils import prepare_evaluation_masks
    from tools import e2_f68_tail6_real_ab as tail, e2_b_init_epoch20_ab as init
    from tools import e2_b_epoch20_expanded_long as fusion
    pairs = prepare(args, tail, init, prepare_evaluation_masks)
    if args.check_inputs:
        return
    (args.run/'prefix').mkdir(exist_ok=True)
    models = load_models(args, tail)
    head = train(args, tail, models, pairs, tail.RealPairLoss(args, False))
    args.weights_sha = tail.sha(args.run/'step128.pt')
    test = [p for p in pairs if p['split'] == 'test']
    generate(args, tail, models, head, test)
    del models, head
    torch.cuda.empty_cache()
    score(args, tail, init, fusion, test)


if __name__ == '__main__':
    main()
