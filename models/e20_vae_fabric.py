"""Coordinate-free fabric modulation of the frozen SD 1.5 decoder."""

from contextlib import ExitStack

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F

from models.e2_lab_anchor import rgb_to_lab
from models.e20_vae_edge import to_rgb


def safe_interior(mask):
    distance = distance_transform_edt(np.pad(np.asarray(mask, dtype=bool), 1))[1:-1, 1:-1]
    return np.clip((distance - 6) / 8, 0, 1).astype(np.float32)


def normalized_lab(rgb):
    return rgb_to_lab(rgb.float()) / rgb.new_tensor((100., 128., 128.))[None, :, None, None]


def moments(feature, mask=None):
    if mask is None:
        mean = feature.mean(dim=(2, 3), keepdim=True)
        variance = (feature - mean).square().mean(dim=(2, 3), keepdim=True)
    else:
        count = mask.sum(dim=(2, 3), keepdim=True).clamp_min(1)
        mean = (feature * mask).sum(dim=(2, 3), keepdim=True) / count
        variance = ((feature - mean).square() * mask).sum(dim=(2, 3), keepdim=True) / count
    return torch.cat((mean, (variance + 1e-8).sqrt()), dim=1).flatten(1)


def zero_projection(width, channels):
    layer = nn.Conv2d(width, channels, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class FabricEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        channels = (3, 32, 64, 96, 128)
        self.layers = nn.ModuleList(nn.Conv2d(a, b, 3, stride=2, padding=1)
                                    for a, b in zip(channels, channels[1:]))
        self.style = nn.Linear(6 + 2 * sum(channels[1:]), 128)

    def forward(self, swatch):
        features = swatch
        statistics = [moments(normalized_lab(swatch))]
        for layer in self.layers:
            features = F.silu(layer(features))
            statistics.append(moments(features.float()))
        tokens = F.adaptive_avg_pool2d(features, (4, 4)).flatten(2).transpose(1, 2)
        return self.style(torch.cat(statistics, dim=1)), tokens


class FabricAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Conv2d(512, 128, 1)
        self.key_value = nn.Linear(128, 256)
        self.output = zero_projection(128, 512)

    def forward(self, feature, tokens):
        batch, _, height, width = feature.shape
        query = self.query(feature).reshape(batch, 4, 32, height * width).transpose(2, 3)
        key, value = (x.reshape(batch, 16, 4, 32).transpose(1, 2)
                      for x in self.key_value(tokens).chunk(2, dim=-1))
        response = F.scaled_dot_product_attention(query, key, value)
        return self.output(response.transpose(2, 3).reshape(batch, 128, height, width))


class FabricFiLM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.input = nn.Conv2d(channels, 128, 1)
        self.style = nn.Linear(128, 256)
        self.detail = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(128, 128, 3, padding=1), nn.SiLU())
        self.output = zero_projection(128, channels)

    def forward(self, feature, style):
        scale, shift = self.style(style)[..., None, None].chunk(2, dim=1)
        base = self.input(feature) * (1 + scale) + shift
        return self.output(base + self.detail(base))


class FabricModulator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = FabricEncoder()
        self.middle = FabricAttention()
        self.high = nn.ModuleList((FabricFiLM(256), FabricFiLM(128)))

    def candidate(self, vae, latent, swatch, safe, *, use_middle=True, shapes=None):
        decoder = vae.decoder
        mixed = dict(device_type=latent.device.type, dtype=torch.bfloat16, enabled=latent.is_cuda)
        with torch.autocast(**mixed):
            style, tokens = self.encoder(swatch)

        def inject(head, conditioning):
            def hook(_module, _inputs, value):
                if shapes is not None:
                    shapes.append(list(value.shape[1:]))
                gate = F.adaptive_avg_pool2d(safe, value.shape[-2:])
                with torch.autocast(**mixed):
                    delta = head(value if latent.is_cuda else value.float(), conditioning)
                return value + (delta.float() * gate).to(value.dtype)
            return hook

        with ExitStack() as hooks:
            if use_middle:
                hooks.enter_context(decoder.mid_block.register_forward_hook(inject(self.middle, tokens)))
            # up_blocks.2 ends after its upsampler. Its last resnet works at half resolution.
            hooks.enter_context(decoder.up_blocks[2].resnets[-1].register_forward_hook(inject(self.high[0], style)))
            hooks.enter_context(decoder.up_blocks[3].register_forward_hook(inject(self.high[1], style)))
            return to_rgb(vae.decode(latent, return_dict=False)[0])


def lock_rgb(candidate, standard, safe):
    return torch.where(safe > 0, standard + (candidate - standard) * safe, standard)
