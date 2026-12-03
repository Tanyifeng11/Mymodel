"""Last-stage edge residual for the frozen SD 1.5 VAE."""

from contextvars import ContextVar

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch import nn


EDGE_RADIUS = 5
OUTPUT_RADIUS = 6
FEATHER = 2
_DECODE_SCOPE = ContextVar("e20_edge_decode_scope", default=None)


def edge_geometry(mask):
    """Return signed Euclidean distance, soft feature gate, and allowed RGB support."""
    mask = np.asarray(mask, dtype=bool)
    footprint = np.ones((3, 3), dtype=bool)
    boundary = mask & ~binary_erosion(mask, structure=footprint, border_value=0)
    if not boundary.any():
        empty = np.zeros(mask.shape, dtype=bool)
        return np.full(mask.shape, -8, dtype=np.float32), empty.astype(np.float32), empty

    distance = distance_transform_edt(~boundary).astype(np.float32)
    distance[~mask] *= -1
    magnitude = np.abs(distance)
    support = magnitude <= OUTPUT_RADIUS
    # A 3x3 RGB kernel also sees diagonal neighbours. Clip its effective support
    # explicitly because Euclidean distance can increase by sqrt(2) in one pixel.
    centers = binary_erosion(support, structure=footprint, border_value=1)
    taper = np.clip((EDGE_RADIUS - magnitude) / FEATHER, 0, 1)
    gate = ((1 - np.cos(np.pi * taper)) * 0.5 * centers).astype(np.float32)
    return distance, gate, support


class EdgeResidual(nn.Module):
    """Predict a spatially gated residual immediately before decoder.conv_out."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(130, 32, 1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(32, 128, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, sketch, signed_distance, gate, guided=True):
        if not guided:
            sketch, signed_distance = torch.zeros_like(sketch), torch.zeros_like(signed_distance)
        side = torch.cat((sketch, signed_distance), dim=1)
        inputs = torch.cat((features.float(), side.float()), dim=1)
        residual = self.output(self.features(inputs)) * gate
        return features + residual.to(features.dtype)


def _decode_at_output(vae, latent, transform):
    """Call the regular VAE decoder with a transform scoped to this invocation."""
    scope = object()
    token = _DECODE_SCOPE.set(scope)

    def apply(_layer, inputs):
        if _DECODE_SCOPE.get() is scope:
            return (transform(inputs[0]),)

    handle = vae.decoder.conv_out.register_forward_pre_hook(apply)
    try:
        return vae.decode(latent, return_dict=False)[0]
    finally:
        handle.remove()
        _DECODE_SCOPE.reset(token)


def decode_with_edge(vae, latent, branch, sketch, signed_distance, gate, *, guided=True):
    """Decode a native (VAE-scale) latent in one pass with a trained edge branch."""
    return _decode_at_output(
        vae, latent, lambda feature: branch(feature, sketch, signed_distance, gate, guided),
    )


@torch.no_grad()
def frozen_decode_features(vae, latent):
    """Get the original image and its last feature map without building a VAE graph."""
    features = []

    def capture(feature):
        features.append(feature)
        return feature

    image = _decode_at_output(vae, latent, capture)
    if len(features) != 1:
        raise ValueError("Edge training requires one untiled, unsliced VAE decode per batch.")
    return image, features[0]


def to_rgb(image):
    # Match IMAGGarmentPipeline's scaling before it converts decoded RGB to float32.
    return (image * 0.5 + 0.5).clamp(0, 1).float()


def masked_mean(value, mask):
    weight = mask.expand_as(value)
    return (value * weight).sum(dim=(1, 2, 3)) / weight.sum(dim=(1, 2, 3)).clamp_min(1e-8)


def luminance_gradients(image):
    coefficients = image.new_tensor((0.2126, 0.7152, 0.0722))[None, :, None, None]
    light = (image * coefficients).sum(dim=1, keepdim=True)
    dx = torch.nn.functional.pad(light[..., 1:] - light[..., :-1], (0, 1))
    dy = torch.nn.functional.pad(light[..., 1:, :] - light[..., :-1, :], (0, 0, 0, 1))
    return torch.cat((dx, dy), dim=1)


def edge_losses(pred, standard, target, garment, gate, *, generated):
    """Per-example objectives for real and generation latents (all RGB in [0, 1])."""
    diff = (pred - target).abs()
    grad = (luminance_gradients(pred) - luminance_gradients(target)).abs()
    if not generated:
        pixel = masked_mean(diff, gate)
        edge = masked_mean(grad, gate)
        return pixel + 0.10 * edge, {"rgb": pixel, "gradient": edge}

    inside = gate * garment
    outside = gate * ~garment
    ref = garment & (gate == 0)
    ref = torch.where(ref.any(dim=(2, 3), keepdim=True), ref, garment)
    ref_weight = ref.sum(dim=(2, 3), keepdim=True).clamp_min(1)
    color_offset = ((standard.detach() - target) * ref).sum(dim=(2, 3), keepdim=True) / ref_weight
    aligned_target = (target + color_offset).clamp(0, 1)
    out_pixel = masked_mean(diff, outside)
    in_pixel = masked_mean((pred - aligned_target).abs(), inside)
    out_grad = masked_mean(grad, outside)
    in_grad = masked_mean(grad, inside)
    loss = out_pixel + 0.10 * out_grad + 0.50 * in_pixel + 0.10 * in_grad
    return loss, {"outside_rgb": out_pixel, "outside_gradient": out_grad,
                  "inside_aligned_rgb": in_pixel, "inside_gradient": in_grad}
