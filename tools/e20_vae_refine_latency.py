"""Measure the selected decoder without LPIPS or FID models resident on the GPU."""

import argparse
from pathlib import Path

import torch

from models.e20_vae_refine import ResidualRefiner
from tools import e20_vae_edge_data as data
from tools.e20_vae_refine_run import benchmark
from tools.e2_fft_experiment import read, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'trained', 'out', 'vae'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    args.cache = args.run
    manifest = args.run / 'manifest.json'
    digest = sha(manifest)
    result = read(args.trained / 'result.json')
    checkpoint = args.trained / f'step{result["selected"]["step"]:04}.pt'
    assert digest == result['contract']['manifest_sha256'] and sha(checkpoint) == result['checkpoint_sha256']
    vae = data.load_vae(args.vae, args.device, torch.float16)
    model = ResidualRefiner().to(args.device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['weights'])
    case = next(row for row in read(manifest)['pairs'] if row['split'] == 'select' and row['category'] == 'pants')
    benchmark(args, vae, model, case, digest)


if __name__ == '__main__':
    main()
