"""Prepare the Base-generator cache on the frozen v2.1 product assignment."""

import argparse
from pathlib import Path

import torch

from tools import e20_vae_edge_data as data
from tools.e20_vae_fabric_v21_data import materialize
from tools.e2_fft_experiment import read, sha, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'previous', 'data', 'assets', 'dtrs_manifest', 'base_receipt', 'base_protocol'):
        parser.add_argument(f'--{name.replace("_", "-")}', type=Path, required=True)
    parser.add_argument('--reuse-real', type=Path)
    args = parser.parse_args()
    receipt, training = read(args.base_receipt), read(args.base_protocol)
    assert receipt['arm'] == 'base' and receipt['updates'] == 113460 and not receipt['smoke']
    assert receipt['protocol_sha256'] == sha(args.base_protocol) and training['arms']['base'] == {'body': 0, 'rest': 0}
    checkpoint = args.base_receipt.parent / 'final.pt'
    generator_sha = receipt['checkpoint_sha256']
    data.check_rgb_source(checkpoint, generator_sha)
    source = read(args.dtrs_manifest)
    source_sha = sha(args.dtrs_manifest)
    assert source['e20_sha256'] == data.E20_SHA and source['vae_weights_sha256'] == data.VAE_WEIGHTS
    manifest = dict(source, generator='base', generator_sha256=generator_sha, dtrs_manifest_sha256=source_sha)
    output = args.run / 'manifest.json'
    if output.is_file():
        assert read(output) == manifest
    else:
        write(output, manifest)
    digest = sha(output)
    previous = {r['case_id']: r for r in read(args.previous / 'manifest.json')['pairs']}
    originals = [r for r in source['pairs'] if r['split'] in ('train', 'select', 'dev')]
    for row in originals:
        materialize(args, row, previous.get(row['case_id']))
        data.check_rgb_source(args.run / 'masks' / f'{row["mask_case"]}.png', row['mask_sha256'])
        data.check_rgb_source(args.run / 'references' / f'{row["reference_case"]}.png', row['reference_hashes']['original'])
    reused = 0
    if args.reuse_real is not None:
        for row in originals:
            if row['split'] in ('train', 'select'):
                latent = data.cached_latent(args.reuse_real, row, 'real', source_sha)
                if not data.latent_path(args.run, 'real', row).is_file():
                    data.save_latent(args.run, row, 'real', digest, latent)
                else:
                    assert torch.equal(data.cached_latent(args.run, row, 'real', digest), latent)
                reused += 1
    write(args.run / 'base_preparation.json', dict(generator_checkpoint=str(checkpoint),
          generator_sha256=generator_sha, dtrs_manifest_sha256=source_sha, manifest_sha256=digest,
          splits=source['splits'], reused_real=reused, reused_generated=0))
    print('E20_BASE_PREPARED', source['splits'], 'reused real', reused, flush=True)


if __name__ == '__main__':
    main()
