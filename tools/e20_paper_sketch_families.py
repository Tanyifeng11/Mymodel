"""Find near-identical sketches across the official test and development inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tools.e20_vae_paper_split import jsonlines
from tools.e2_fft_experiment import sha


SECTIONS = ((0, 13), (13, 13), (26, 13), (39, 12), (51, 12))


def hash_sketch(path):
    # Use the same DCT signature as the photo audit, with Lanczos on sketch lines.
    with Image.open(path) as image:
        reduced = np.asarray(image.convert('L').resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    frequencies = cv2.dct(reduced)[:8, :8].ravel()[1:]
    return sum(int(bit) << index for index, bit in enumerate(frequencies > np.median(frequencies)))


def pairs(groups):
    buckets = [defaultdict(list) for _ in SECTIONS]
    for code, group in groups.items():
        key_parts = [(code >> shift) & ((1 << width) - 1) for shift, width in SECTIONS]
        prior = set(value for bucket, key in zip(buckets, key_parts) for value in bucket[key])
        for other in sorted(prior):
            distance = (code ^ other).bit_count()
            if distance <= 4:
                yield dict(left=groups[other], right=group, distance=distance)
        if len(group) > 1:
            yield dict(left=group[:1], right=group[1:], distance=0)
        for bucket, key in zip(buckets, key_parts):
            bucket[key].append(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('audit', 'official', 'data', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    args = parser.parse_args()
    official = {f'test/{row["category"]}/{row["id"]}' for row in jsonlines(args.official)}
    groups = defaultdict(list)
    relevant, checked, missing = set(), 0, []
    with args.audit.open(encoding='utf-8') as rows:
        for line in rows:
            row = json.loads(line)
            uid = row['sample_id']
            if row['split'] == 'test' and uid not in official:
                continue
            sketch = row['paths'].get('sketch')
            if not sketch or not (args.data / sketch).is_file():
                missing.append(uid)
                continue
            groups[hash_sketch(args.data / sketch)].append(uid)
            checked += 1
            if uid in official:
                relevant.add(uid)
            if checked % 10000 == 0:
                print('SKETCH_FAMILIES_HASHED', checked, flush=True)
    assert relevant == official, sorted(official - relevant)[:10]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    stage = args.out.with_suffix('.tmp')
    count = 0
    with stage.open('w', encoding='utf-8', newline='\n') as handle:
        for row in pairs(groups):
            if not official.intersection((*row['left'], *row['right'])):
                continue
            handle.write(json.dumps(row) + '\n')
            count += 1
    stage.replace(args.out)
    print('SKETCH_FAMILIES', checked, 'missing_non_test', len(missing), 'links', count, sha(args.out), flush=True)


if __name__ == '__main__':
    main()
