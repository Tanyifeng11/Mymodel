"""Calibrate the sketch-mask contour sensitivity using validation inputs only."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from eval.eval_utils import estimate_foreground_mask
from tools import e20_vae_edge_data as data
from tools.e2_a_evaluation import boundary_f1
from tools.e2_fft_experiment import read, sha, write


RADII = tuple(range(9))
TOLERANCE = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'assets', 'data', 'out'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    args = parser.parse_args()
    rows = [row for row in read(args.manifest)['pairs'] if row['split'] == 'dev']
    assert len(rows) == 246
    observed = []
    for row in rows:
        mask_path = args.assets / 'masks' / f'{row["mask_case"]}.png'
        photo_path = args.data / row['gt']
        data.check_rgb_source(mask_path, row['mask_sha256'])
        data.check_rgb_source(photo_path, row['input_sha256']['gt'])
        mask = data.get_mask(args.assets, row)
        photo, info = estimate_foreground_mask(data.rgb(photo_path), data.SIZE, return_info=True)
        if not photo.any():
            raise ValueError(f'Empty photograph foreground for {row["case_id"]}.')
        distance = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        scores = [boundary_f1(distance > radius, photo, TOLERANCE) for radius in RADII]
        std_path = args.assets / 'archived_off' / f'{row["case_id"]}.png'
        data.check_rgb_source(std_path, row['archived_off_sha256'])
        standard = estimate_foreground_mask(data.rgb(std_path), data.SIZE)
        observed.append(dict(case_id=row['case_id'], category=row['category'], gt_photo_vs_sketch_f1=scores,
                             std_vs_photo_f1=boundary_f1(standard, photo, TOLERANCE),
                             std_vs_sketch_f1=[boundary_f1(standard, distance > r, TOLERANCE) for r in RADII],
                             sketch_area=float(mask.mean()), photo_area=float(photo.mean()),
                             photo_diagnostics=info))
    means = np.mean([row['gt_photo_vs_sketch_f1'] for row in observed], axis=0)
    radius = int(np.argmax(means))
    categories = {}
    for label in data.CATEGORIES:
        subset = [row for row in observed if row['category'] == label]
        categories[label] = dict(count=len(subset), mean_by_radius=np.mean(
            [row['gt_photo_vs_sketch_f1'] for row in subset], axis=0).tolist())
    protocol = dict(primary='photo_anchored_f1', secondary='inset_sketch_f1',
                    target_mask='estimate_foreground_mask on paired photograph',
                    prediction_mask='estimate_foreground_mask on generated RGB',
                    audit_split='Val-Dev', manifest_sha256=sha(args.manifest), n=len(observed),
                    canvas=list(data.SIZE), tolerance_pixels=TOLERANCE, search_radii_pixels=RADII,
                    selected_inset_pixels=radius, selection='maximum Val-Dev mean photo-to-sketch F1',
                    mean_by_radius=means.tolist(), per_category=categories, per_sample=observed,
                    std_vs_photo_f1=float(np.mean([r['std_vs_photo_f1'] for r in observed])),
                    std_vs_sketch_f1=np.mean([r['std_vs_sketch_f1'] for r in observed], axis=0).tolist())
    write(args.out, protocol)
    print('E20_REFINER_CONTOUR', len(observed), radius, means[0], means[radius], flush=True)


if __name__ == '__main__':
    main()
