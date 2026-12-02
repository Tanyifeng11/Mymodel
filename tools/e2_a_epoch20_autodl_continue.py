"""从 E20 A 第128步续训64步，复用原训练缓存和测试基线。"""
import argparse
from collections import Counter
from copy import copy
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch

from tools import e2_a_epoch20_autodl as original


START_SHA = 'ed764eeb5022934cd139b493dcb42acc839744059732f55df83ca6f2cecb1961'
REVIEW_SHA = '241c5a2eb92ace3e4a35ec6c1d5455fd1c3fce5038d65a379f6377ed7530bace'
LR, F1_TOLERANCE = 1e-5, 0.005
STEPS = (0, 32, 64)


def load_inputs(args, tail, init):
    prior = copy(args)
    prior.run = prior.out = args.prior
    prior.contract = tail.read(args.prior / 'protocol.json')
    cohort = args.prior / 'inputs/cohort.json'
    assert tail.sha(cohort) == original.INPUT_PROTOCOL_SHA
    assert tail.sha(args.prior / 'inputs/f68.pt') == tail.CHECKPOINT_SHA
    assert tail.sha(args.prior / 'step128.pt') == START_SHA
    assert tail.sha(args.prior / 'review.zip') == REVIEW_SHA
    base = args.project / 'output_eval/e1_bfm_continue20_20261121/epochs/epoch_20/training/E1-BFM-T3-epoch20/final.pt'
    assert tail.sha(base) == init.BASE_SHA == prior.contract['base_sha256']
    prior.protocol = tail.read(cohort)
    prior.assets = {name: dict(path=str(args.assets_dir / Path(item['path']).name), sha256=item['sha256'])
                    for name, item in prior.protocol['metric_assets'].items()}
    assert all(tail.sha(Path(i['path'])) == i['sha256'] for i in prior.assets.values())
    prior.protocol['metric_assets'] = prior.assets
    pairs = prior.protocol['pairs']
    assert Counter(p['split'] for p in pairs) == {'train': 128, 'val': 32, 'test': 64}
    assert len({p['case_id'] for p in pairs}) == 224 and {p['seed'] for p in pairs} == {42}
    for pair in pairs:
        case = pair['case_id']
        tail.case_mask(prior, pair)
        assert tail.sha(args.data / pair['gt']) == prior.protocol['gt_sha256'][case]
        if pair['split'] == 'test':
            assert (args.prior / 'cases' / case / 'gt_libjpeg9.png').is_file()
        else:
            assert (args.prior / 'prefix' / f'{case}.pt').is_file()
    args.contract = dict(parent_review_sha256=REVIEW_SHA, parent_checkpoint_sha256=START_SHA,
                         parent_resume_sha256=tail.sha(args.prior / 'resume.pt'),
                         source=prior.contract, added_updates=STEPS[-1], lr=LR,
                         optimizer='restore AdamW moments', checkpoint_steps=STEPS,
                         contour_f1_relative_tolerance=F1_TOLERANCE, gpu=torch.cuda.get_device_name(),
                         code_sha256=tail.sha(Path(__file__)))
    path = args.run / 'protocol.json'
    if path.is_file():
        assert json.loads(json.dumps(args.contract)) == tail.read(path)
    tail.write(path, args.contract)
    print('CONTINUE_INPUTS_OK', len(pairs), flush=True)
    return prior, pairs


def train(args, prior, tail, models, training, val):
    head, parameters = tail.candidates(models[3])
    optimizer = torch.optim.AdamW(parameters.values(), lr=LR)
    parent = torch.load(args.prior / 'resume.pt', map_location='cpu', weights_only=True)
    assert parent['step'] == 128 and parent['protocol'] == prior.contract
    order = np.random.default_rng(42).permutation(len(training))
    assert [training[i]['case_id'] for i in order] == [r['case_id'] for r in parent['trace']]
    origin = torch.load(args.prior / 'step128.pt', map_location='cpu', weights_only=True)
    assert origin.keys() == parameters.keys()
    assert all(torch.equal(value, parent['head'][name]) for name, value in origin.items())
    loss = tail.RealPairLoss(prior, False)
    before = tail.tensor_set(models[-1])
    resume = args.run / 'resume.pt'
    state = torch.load(resume, map_location='cpu', weights_only=True) if resume.is_file() else parent
    if resume.is_file():
        assert state['protocol'] == args.contract
        trace = state['trace']
    else:
        trace = []
    head.load_state_dict(state['head'])
    optimizer.load_state_dict(state['optimizer'])
    for group in optimizer.param_groups:
        group['lr'] = LR

    if not trace:
        pair = val[0]
        with torch.no_grad():
            replay, _, mask = original.prediction(prior, tail, models, head, pair)
            module = tail.TailResidual(models[3], head, tail.latent_gate(mask, prior.device))
            native, _, _ = tail.joint.sample(prior, *models[:3], pair, 'original', module)
        assert np.array_equal(original.pixels(replay), np.asarray(native))
        image, gt, mask = original.prediction(prior, tail, models, head, pair)
        objective, _ = loss(image, tail.roi.tensors([gt]).to(prior.device), mask)
        norm = tail.backward(objective, parameters)
        assert norm > 0
        tail.write(args.run / 'qualification.json', dict(case_id=pair['case_id'], exact_rgb=True,
                                                        grad_norm=norm, updates=0))
        print('CONTINUE_QUALIFIED', pair['case_id'], norm, flush=True)
        del image, objective
    for index in range(len(trace), STEPS[-1]):
        pair = training[order[index]]
        optimizer.zero_grad(set_to_none=True)
        image, gt, mask = original.prediction(prior, tail, models, head, pair)
        objective, terms = loss(image, tail.roi.tensors([gt]).to(prior.device), mask)
        norm = tail.backward(objective, parameters)
        optimizer.step()
        models[2].adapter.clear()
        step = index + 1
        trace.append(dict(step=step, case_id=pair['case_id'], loss=float(objective.detach()),
                          lpips=float(terms[1].detach()), grad_norm=norm))
        print('CONTINUE_STEP', step, pair['case_id'], trace[-1]['loss'], norm, flush=True)
        del image, objective, terms
        if step in STEPS:
            tail.save_torch(args.run / f'plus{step}.pt', {k:p.detach().cpu() for k,p in parameters.items()})
        if step % 4 == 0:
            tail.save_torch(resume, dict(protocol=args.contract, trace=trace, head=head.state_dict(),
                                         optimizer=optimizer.state_dict()))
    assert before == tail.tensor_set(models[-1])
    assert all(torch.equal(value, models[3].state_dict()[name])
               for name, value in head.state_dict().items() if name not in parameters)
    tail.write(args.run / 'training.json', dict(updates=len(trace), steps=trace, frozen_unchanged=True,
                 trainable_parameters=tail.PARAMETERS, snapshots={str(s): tail.sha(weight_path(args, s)) for s in STEPS}))
    return head.eval().requires_grad_(False)


def weight_path(args, step):
    return args.run / f'plus{step}.pt' if step else args.prior / 'step128.pt'


def load_step(args, head, step):
    updated = torch.load(weight_path(args, step), map_location='cpu', weights_only=True)
    head.load_state_dict({**head.state_dict(), **updated})


@torch.no_grad()
def validation_images(args, prior, tail, models, head, pairs):
    folders = {f'plus{step}': args.run / 'val32' / f'plus{step}' for step in STEPS}
    for step, folder in zip(STEPS, folders.values(), strict=True):
        folder.mkdir(exist_ok=True, parents=True)
        load_step(args, head, step)
        for i, pair in enumerate(pairs, 1):
            dest = folder / f"{pair['case_id']}.png"
            if not dest.is_file():
                image, _, _ = original.prediction(prior, tail, models, head, pair)
                temp = dest.with_suffix('.tmp.png')
                Image.fromarray(original.pixels(image)).save(temp)
                temp.replace(dest)
                models[2].adapter.clear()
            if i % 8 == 0:
                print('CONTINUE_VAL_IMAGE', step, i, flush=True)
    return folders


@torch.no_grad()
def score(prior, tail, metric_models, pairs, folders, rows=None):
    lpips, inception = metric_models
    archived = rows is not None
    if rows is None:
        rows = [dict(case_id=p['case_id'], category=p['category'], scores={}, texture={}, pngs={}) for p in pairs]
    assert [r['case_id'] for r in rows] == [p['case_id'] for p in pairs]
    vectors = {name: [] for name in (*folders, 'gt')}
    for start in range(0, len(pairs), 4):
        batch = rows[start:start+4]
        views = {name: [] for name in vectors}
        for pair, row in zip(pairs[start:start+4], batch, strict=True):
            case = pair['case_id']
            truth_path = prior.out / 'cases' / case / 'gt_libjpeg9.png' if archived else prior.data / pair['gt']
            target = tail.rgb(truth_path).resize(tail.SIZE, Image.Resampling.BILINEAR)
            target_lab = tail.roi.lab(np.asarray(target))
            mask = tail.case_mask(prior, pair)
            core = tail.roi.regions(mask, 20)[0]
            if archived:
                assert row['interior_px'] == int(core.sum())
            else:
                row['interior_px'] = int(core.sum())
                row['texture']['gt'] = tail.appearance(np.asarray(target), target_lab, core)
            views['gt'].append(np.asarray(target))
            for name, folder in folders.items():
                path = folder / f'{case}.png'
                image = tail.rgb(path)
                views[name].append(np.asarray(image))
                row['scores'][name] = tail.image_scores(image, target, path, truth_path, mask)
                row['texture'][name] = tail.appearance(np.asarray(image), target_lab, core)
                row['pngs'][name] = tail.sha(path)
        truth = tail.roi.tensors(views['gt'])
        vectors['gt'].append(inception(truth)[0].flatten(1).numpy())
        for name in folders:
            images = tail.roi.tensors(views[name])
            vectors[name].append(inception(images)[0].flatten(1).numpy())
            for row, value in zip(batch, lpips(images*2-1, truth*2-1).flatten().tolist(), strict=True):
                row['scores'][name]['lpips'] = value
        if (start+4) % 8 == 0:
            print('CONTINUE_SCORED', 'test' if archived else 'val', start+4, len(pairs), flush=True)
    return rows, {name: np.concatenate(chunks) for name, chunks in vectors.items()}


def gate(result, init, name, base, edge_anchor):
    group = result['groups']['all']
    point = init.metrics_from_group(group, name)
    control = init.metrics_from_group(group, base)
    minimum = init.metrics_from_group(group, edge_anchor)['contour_f1'] * (1 - F1_TOLERANCE)
    check = dict(lpips=point['lpips'] < control['lpips'], fid=point['fid'] <= control['fid'],
                 band_mae=point['band_mae'] <= control['band_mae'], contour_f1=point['contour_f1'] >= minimum)
    return dict(checks=check, passed=all(check.values()), contour_f1_min=minimum,
                values=point, baseline=control)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('project', 'prior', 'run', 'data', 'assets-dir'):
        cli.add_argument('--' + name, type=Path, required=True)
    args = cli.parse_args()
    args.device = 'cuda:0'
    args.run.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    import tools, models
    from pytorch_fid import inception as fid_head
    frozen = args.project / 'output_eval/e1_cfg_validate_20261123/source'
    for package in (tools, models):
        package.__path__ = [str(frozen/package.__name__), str(original.SOURCE/package.__name__), *package.__path__]
    from tools import e2_f68_tail6_real_ab as tail, e2_b_init_epoch20_ab as init
    from tools import e2_b_epoch20_expanded_long as fusion
    prior, pairs = load_inputs(args, tail, init)
    training, val, test = ([p for p in pairs if p['split'] == s] for s in ('train', 'val', 'test'))
    pipe = original.load_models(prior, tail)
    head = train(args, prior, tail, pipe, training, val)
    weight = torch.load(prior.assets['inception']['path'], map_location='cpu', weights_only=True)
    with patch.object(fid_head, 'load_state_dict_from_url', return_value=weight):
        metric_models = tail.metric_models('cpu', prior.assets)
    folders = validation_images(args, prior, tail, pipe, head, val)
    v_rows, v_features = score(prior, tail, metric_models, val, folders)
    validation = fusion.summarize(v_rows, v_features, tuple(folders))
    checks = {s: gate(validation, init, f'plus{s}', 'plus0', 'plus0') for s in STEPS[1:]}
    eligible = [s for s, result in checks.items() if result['passed']]
    selected = min(eligible, key=lambda s: (checks[s]['values']['lpips'], checks[s]['values']['fid'], s)) if eligible else 0
    tested = selected or STEPS[-1]
    validation.update(checks=checks, selected_update=selected, tested_update=tested)
    tail.write(args.run / 'validation.json', validation)
    tail.write(args.run / 'validation_per_pair.json', v_rows)
    np.savez_compressed(args.run / 'validation_pool3.npz', **v_features)
    print('CONTINUE_SELECTION', selected, tested, flush=True)

    load_step(args, head, tested)
    holdout = copy(prior)
    holdout.run = args.run
    holdout.weights_sha = tail.sha(weight_path(args, tested))
    original.generate(holdout, tail, pipe, head, test)
    del pipe, head
    torch.cuda.empty_cache()
    with zipfile.ZipFile(args.prior / 'review.zip') as archive:
        rows = json.loads(archive.read('per_pair.json'))
        with np.load(BytesIO(archive.read('pool3.npz')), allow_pickle=False) as data:
            features = {key: data[key] for key in data.files}
    name = 'continued'
    rows, new_vectors = score(prior, tail, metric_models, test, {name: args.run / 'A_E20'}, rows)
    assert np.array_equal(new_vectors['gt'], features['gt'])
    features[name] = new_vectors[name]
    metrics = fusion.summarize(rows, features, (*original.ARMS, name))
    acceptance = gate(metrics, init, name, 'A_E20', 'A128')
    metrics.update(pairs=len(rows), parent_review_sha256=REVIEW_SHA, validation_selected_update=selected,
                   tested_update=tested, candidate_sha256=holdout.weights_sha,
                   gt_feature_exact=True, acceptance=acceptance, adopt=selected > 0 and acceptance['passed'])
    tail.write(args.run / 'metrics.json', metrics)
    tail.write(args.run / 'per_pair.json', rows)
    np.savez_compressed(args.run / 'pool3.npz', **features)
    init.fid.pack(args.run, ['protocol.json', 'qualification.json', 'training.json', 'plus32.pt', 'plus64.pt',
                             'validation.json', 'validation_per_pair.json', 'validation_pool3.npz',
                             'metrics.json', 'per_pair.json', 'pool3.npz'])
    print('CONTINUE_COMPLETE', tail.sha(args.run / 'review.zip'), acceptance, flush=True)


if __name__ == '__main__':
    main()
