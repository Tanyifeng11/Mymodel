"""Metrics aligned to the BF-Fashion external-model comparison table."""

import cv2
import numpy as np
from PIL import Image
from skimage.color import rgb2lab
import torch
from torch.nn.functional import normalize

from eval.eval_utils import estimate_foreground_mask
from tools.e20_vae_edge_data import SIZE
from tools.e20_vae_edge_score import band
from tools.e2_fft_experiment import sha


CLIP_SHA = '40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'
BAND_PANEL_SHA = '1b817a9bf27506755537111c28452380638d659da606bed5d6b60e2340363f1e'
BAND_VALID_PANEL_SHA = '8f0f9106da984e0f350ba726701e80d3c0909f69afb3516c8f1be53658348b5a'
MASK_SOURCE_LF_SHA = '8c0a70013a1e15fd8a8bdd535f9946db07dd60843aaa253d90639f3dd7f342b9'
CLASS_PROMPTS = {
    'top': 'A product photo of a top.',
    'outwear': 'A product photo of an outer garment.',
    'pants': 'A product photo of a pair of trousers.',
    'dress': 'A product photo of a dress.',
}


def spatial_metrics(pixels, target, mask, reference):
    # Keep the B-off evaluator's square-window contour matching.
    pred = estimate_foreground_mask(Image.fromarray(pixels), SIZE)
    inner = np.ones((3, 3), np.uint8)
    match = np.ones((7, 7), np.uint8)

    def boundary(region):
        return region & ~cv2.erode(region.astype(np.uint8), inner).astype(bool)

    def hits(source, destination):
        window = cv2.dilate(destination.astype(np.uint8), match).astype(bool)
        return float((source & window).sum()) / max(1, int(source.sum()))

    target_edge, pred_edge = boundary(mask), boundary(pred)
    precision, recall = hits(pred_edge, target_edge), hits(target_edge, pred_edge)
    contour = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    tcf = None
    if mask.sum() >= 50:
        swatch = np.asarray(reference, dtype=np.float32) / 255
        garment = pixels[mask].astype(np.float32) / 255
        color_a = rgb2lab(swatch, illuminant='D65').mean(axis=(0, 1), dtype=np.float64)
        color_b = rgb2lab(garment, illuminant='D65').mean(axis=0, dtype=np.float64)
        tcf = float(np.linalg.norm(color_a - color_b))
    deep = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) > 20
    error = float(np.abs(band(pixels)[deep] - band(target)[deep]).mean()) if deep.sum() >= 256 else None
    return dict(contour_f1=contour if mask.any() else None, tcf_lab=tcf, band_mae=error)


def paired_kid(generated, target):
    """Exact unscaled cubic-kernel KID with same-product terms excluded."""
    generated = torch.from_numpy(generated).double()
    target = torch.from_numpy(target).double()
    n, width = generated.shape
    total = torch.zeros((), dtype=torch.float64)
    for start in range(0, n, 256):
        stop = min(start + 256, n)
        for left, right, factor in ((generated, generated, 1), (target, target, 1), (generated, target, -2)):
            kernel = left[start:stop] @ right.T
            kernel.div_(width).add_(1).pow_(3)
            kernel[:, start:stop].diagonal().zero_()
            total.add_(kernel.sum(), alpha=factor)
    return total.item() / (n * (n - 1))


@torch.inference_mode()
def clip_scores(weights, folder, rows, device):
    import clip

    model, preprocess = clip.load(str(weights), device='cpu', jit=False)
    model = model.float().eval().to(device)
    text = normalize(model.encode_text(clip.tokenize(list(CLASS_PROMPTS.values())).to(device)).float(), dim=-1)
    labels = {name: index for index, name in enumerate(CLASS_PROMPTS)}
    for start in range(0, len(rows), 16):
        block = rows[start:start + 16]
        images = []
        for row in block:
            path = folder / (row['case_id'] + '.png')
            assert sha(path) == row['png_sha256'], row['case_id']
            with Image.open(path) as image:
                images.append(preprocess(image))
        embedding = normalize(model.encode_image(torch.stack(images).to(device)).float(), dim=-1)
        values = (embedding * text[[labels[row['category']] for row in block]]).sum(dim=-1).cpu().tolist()
        for row, value in zip(block, values):
            row['scores']['cs_x100'] = value * 100
        if (start + len(block)) % 1024 == 0 or start + len(block) == len(rows):
            print('REFINED_FULL_CS', start + len(block), len(rows), flush=True)
