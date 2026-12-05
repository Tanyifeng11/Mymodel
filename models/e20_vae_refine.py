"""Unconditional multiscale residual refinement of a frozen SD 1.5 VAE."""

from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from models.e20_vae_edge import to_rgb
from models.e20_vae_fabric import lock_rgb, zero_projection


SCALES = ('mid', 'high', 'last')
CHANNELS = dict(mid=512, high=256, last=128)


class RefinementBlock(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.input = nn.Conv2d(channels, width, 1)
        self.detail = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
        )
        self.output = zero_projection(width, channels)

    def forward(self, features):
        projected = self.input(features)
        return self.output(projected + self.detail(projected))


class ResidualRefiner(nn.Module):
    def __init__(self, scales=SCALES):
        super().__init__()
        self.blocks = nn.ModuleDict()
        for index, name in enumerate(SCALES):
            if name in scales:
                # Shared levels start from identical parameters in the scale ablations.
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(42 + index)
                    self.blocks[name] = RefinementBlock(CHANNELS[name], 64 if name == 'mid' else 128)

    @contextmanager
    def feature_hooks(self, vae, gate, *, shapes=None):
        decoder = vae.decoder
        sites = dict(mid=decoder.mid_block, high=decoder.up_blocks[2].resnets[-1],
                     last=decoder.up_blocks[3].resnets[-1])

        def inject(block):
            def hook(_module, _inputs, features):
                if shapes is not None:
                    shapes.append(list(features.shape[1:]))
                scaled_gate = F.adaptive_avg_pool2d(gate, features.shape[-2:])
                with torch.autocast(features.device.type, dtype=torch.bfloat16, enabled=features.is_cuda):
                    delta = block(features if features.is_cuda else features.float())
                return features + (delta.float() * scaled_gate).to(features.dtype)
            return hook

        with ExitStack() as hooks:
            for name, block in self.blocks.items():
                hooks.enter_context(sites[name].register_forward_hook(inject(block)))
            yield

    def candidate(self, vae, latent, gate, *, shapes=None):
        with self.feature_hooks(vae, gate, shapes=shapes):
            return to_rgb(vae.decode(latent, return_dict=False)[0])

    def forward(self, vae, latent, gate, *, standard=None, shapes=None):
        if standard is None:
            with torch.no_grad():
                standard = to_rgb(vae.decode(latent, return_dict=False)[0])
        candidate = self.candidate(vae, latent, gate, shapes=shapes)
        return lock_rgb(candidate, standard, gate), candidate
