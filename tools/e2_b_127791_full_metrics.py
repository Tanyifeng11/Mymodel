"""127791 B 全量开关评测：沿用历史逐图指标，按全量特征计算 FID。"""
import numpy as np
from PIL import Image
import torch


ARMS = ('off', 'on')
METRICS = ('lpips', 'ssim', 'psnr', 'contour_f1', 'iou', 'leak')
TEXTURE = ('band_mae', 'band_rms', 'band_rms_error', 'l_bias', 'low_ab_error')
GARMENTS = ('dress', 'outwear', 'pants', 'top')


@torch.no_grad()
def score_batch(args, pairs, masks, paths, metrics):
    from tools import e2_f68_tail6_real_ab as tail
    roi = tail.roi
    lpips, inception = metrics
    assert len(pairs) == len(masks) == len(paths) > 0
    masks = [np.asarray(mask, dtype=bool) for mask in masks]
    cores = [roi.regions(mask, 20)[0] for mask in masks]
    targets = [np.asarray(tail.rgb(args.data / pair['gt']).resize(tail.SIZE, Image.Resampling.BILINEAR))
               for pair in pairs]
    target = roi.tensors(targets).to(args.device)
    labels = [roi.lab(image) for image in targets]
    rows = [dict(case_id=pair['case_id'], category=pair['category'], interior_px=int(core.sum()),
                 pngs={}, scores={}, texture={'gt': tail.appearance(image, lab, core)})
            for pair, core, image, lab in zip(pairs, cores, targets, labels)]
    features = {'gt': inception(target)[0].flatten(1).cpu().numpy()}
    for arm in ARMS:
        pixels = [np.asarray(tail.rgb(item[arm])) for item in paths]
        assert all(image.shape == targets[i].shape for i, image in enumerate(pixels))
        tensor = roi.tensors(pixels).to(args.device)
        features[arm] = inception(tensor)[0].flatten(1).cpu().numpy()
        distances = lpips(tensor * 2 - 1, target * 2 - 1).flatten().cpu().tolist()
        for i, (row, image, distance) in enumerate(zip(rows, pixels, distances)):
            path = paths[i][arm]
            scores = tail.image_scores(Image.fromarray(image), Image.fromarray(targets[i]),
                                       path, args.data / pairs[i]['gt'], masks[i])
            row['pngs'][arm] = tail.sha(path)
            row['scores'][arm] = dict(scores, lpips=float(distance))
            row['texture'][arm] = tail.appearance(image, labels[i], cores[i])
    assert all(value.shape == (len(pairs), 2048) and np.isfinite(value).all()
               for value in features.values())
    return rows, features


def _stats(features):
    mean = features.mean(axis=0, dtype=np.float64)
    covariance = np.zeros((len(mean), len(mean)), dtype=np.float64)
    # 不保留全量 N×2048 的 float64 副本。
    for start in range(0, len(features), 1024):
        centered = features[start:start + 1024] - mean
        covariance += centered.T @ centered
    return mean, covariance / (len(features) - 1)


def _fids(truth, generated):
    n, width = truth.shape
    if n < 2:
        return {arm: dict(n=n, fid=None, mean_term=None, covariance_term=None) for arm in generated}
    result = {}
    if n <= width:
        # 小样本沿用历史样本空间 SVD，避免奇异协方差开方的不稳定性。
        mean = truth.mean(axis=0, dtype=np.float64)
        centered = (truth - mean) / np.sqrt(n - 1)
        for arm, values in generated.items():
            other_mean = values.mean(axis=0, dtype=np.float64)
            other = (values - other_mean) / np.sqrt(n - 1)
            cross = np.linalg.svd(other @ centered.T, compute_uv=False).sum()
            covariance = float(np.square(other).sum() + np.square(centered).sum() - 2 * cross)
            distance = float(np.square(other_mean - mean).sum())
            result[arm] = dict(n=n, fid=max(0., distance + covariance), mean_term=distance,
                               covariance_term=covariance)
        return result
    mean, covariance = _stats(truth)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # 两臂共用 GT 分解；R.T @ C @ R 与 sqrt(GT) @ C @ sqrt(GT) 同谱。
    root = eigenvectors * np.sqrt(eigenvalues.clip(0))
    for arm, values in generated.items():
        other_mean, other_covariance = _stats(values)
        middle = root.T @ other_covariance @ root
        cross = np.sqrt(np.linalg.eigvalsh((middle + middle.T) * .5).clip(0)).sum()
        component = float(np.trace(covariance) + np.trace(other_covariance) - 2 * cross)
        distance = float(np.square(other_mean - mean).sum())
        result[arm] = dict(n=n, fid=max(0., distance + component), mean_term=distance,
                           covariance_term=component)
    return result


def _mean(values):
    values = np.asarray(values, dtype=np.float64)
    valid = values[np.isfinite(values)]
    return dict(n=len(valid), mean=float(valid.mean()) if len(valid) else None)


def _paired(before, after):
    before, after = np.asarray(before, dtype=np.float64), np.asarray(after, dtype=np.float64)
    keep = np.isfinite(before) & np.isfinite(after)
    a, b = before[keep], after[keep]
    return dict(n=len(a), off=float(a.mean()) if len(a) else None,
                on=float(b.mean()) if len(b) else None,
                delta=float((b - a).mean()) if len(a) else None)


def aggregate(rows, features):
    """汇总全体、原四服装类及实际类别；差值均为 on − off，不平均分片 FID。"""
    assert len({row['case_id'] for row in rows}) == len(rows)
    assert all(features[name].shape == (len(rows), 2048) and np.isfinite(features[name]).all()
               for name in (*ARMS, 'gt'))
    labels = np.asarray([row['category'] for row in rows])
    selections = {'all': np.ones(len(rows), dtype=bool), 'garments': np.isin(labels, GARMENTS)}
    selections.update({name: labels == name for name in sorted(set(labels.tolist()))})
    groups = {}
    for name, keep in selections.items():
        chosen = [row for row, take in zip(rows, keep) if take]
        fids = _fids(features['gt'][keep], {arm: features[arm][keep] for arm in ARMS})
        arms = {arm: {key: _mean([row['scores'][arm][key] for row in chosen]) for key in METRICS}
                for arm in ARMS}
        for arm in ARMS:
            arms[arm]['fid'] = fids[arm]
        valid = [row for row in chosen if row['interior_px'] >= 256]
        texture = {arm: {key: _mean([row['texture'][arm][key] for row in valid])['mean']
                         for key in TEXTURE} for arm in (*ARMS, 'gt')}
        delta = {key: _paired([row['scores']['off'][key] for row in chosen],
                             [row['scores']['on'][key] for row in chosen]) for key in METRICS}
        off, on = (fids[arm]['fid'] for arm in ARMS)
        delta['fid'] = dict(n=len(chosen), off=off, on=on, delta=on - off if off is not None else None)
        delta_texture = {key: _paired([row['texture']['off'][key] for row in valid],
                                     [row['texture']['on'][key] for row in valid]) for key in TEXTURE}
        groups[name] = dict(n=len(chosen), arms=arms, texture_count=len(valid), texture=texture,
                            delta_off_on=delta, texture_delta_off_on=delta_texture)
    return dict(pairs=len(rows), groups=groups, delta_definition='on minus off',
                fid_backend='float64 unbiased covariance; sample SVD for N<=2048, covariance eigensystem otherwise')
