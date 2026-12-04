"""Match the archived MAGDiff crop protocol to the exact DTRS training records."""

import argparse
import json
from pathlib import Path

from tools.e20_vae_paper_split import jsonlines
from tools.e2_fft_experiment import read, sha, write


TRAIN_SHA = 'bbbdc97a52b6dd2e4b793cd720e5db0c9641efef2a2633b0d527b54c586b7d12'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('train-gen', 'magdiff-prepared', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    args = parser.parse_args()
    assert sha(args.train_gen) == TRAIN_SHA
    training = read(args.train_gen)
    archived = {Path(row['target']).stem: row for row in jsonlines(args.magdiff_prepared)}
    assert len(training) == 45384
    missing = [Path(row['cloth']).stem for row in training if Path(row['cloth']).stem not in archived]
    if missing:
        raise ValueError(f'{len(missing)} Train-Gen crops need preparation. First missing IDs: {missing[:10]}')
    rows = []
    for original in training:
        uid = Path(original['cloth']).stem
        row = archived[uid]
        for original_key, key in (('cloth', 'target'), ('sketch', 'sketch'), ('texture', 'texture')):
            assert row[key] == 'training/' + original[original_key], (uid, key)
        assert row['texture_from_target'] and len(row['crop_bbox']) == 4
        copied = dict(row, prompt=original['caption'])
        copied.pop('prompt_db', None)
        rows.append(copied)
    assert len({row['id'] for row in rows}) == len(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_suffix('.tmp')
    with part.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    part.replace(args.out)
    write(args.out.with_suffix('.json'), dict(records=len(rows), train_gen_sha256=TRAIN_SHA,
          prior_crop_manifest_sha256=sha(args.magdiff_prepared), manifest_sha256=sha(args.out),
          updates=113460, effective_batch=8, seed=42, training_style='target_crop', test_style='supplied_swatch'))
    print('MAGDIFF_TRAIN_GEN_MATCHED', len(rows), flush=True)


if __name__ == '__main__':
    main()
