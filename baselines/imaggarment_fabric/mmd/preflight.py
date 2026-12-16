"""在正式训练前实际加载九项指标的公共权重并验证评分路径。"""
from pathlib import Path
from types import SimpleNamespace

import clip
import torch
from PIL import Image

from ..common import ROOT, read, sha
from . import score_existing as shared
from .evaluate import CLIP_SHA, HERE
from .manifest import ROOT as DATA
from .score_band_mae import score_product
from pytorch_fid.fid_score import calculate_frechet_distance


def check(manifests=ROOT/"manifests", data=DATA, *, expected_gpus=2):
    visible = torch.cuda.device_count()
    if expected_gpus not in (1, 2) or visible != expected_gpus:
        raise RuntimeError(f"Expected {expected_gpus} visible GPU(s), found {visible}")
    device = "cuda:0"
    row = read(manifests / "test.json")[0]
    sample = data / row["cloth"]
    key = ("MMDGarment", row["id"])
    pair = dict(photo_path=str(sample), sketch_path=str(data / row["sketch"]),
                gen_path=str(sample), swatch_path=str(data / row["texture"]), category=key[0], product_id=key[1])
    maskfile = HERE / "garment_mask_utils.py"
    masks = shared.load_masks(maskfile)
    _, image, gt = shared.ArchivedPairs([pair], maskfile)[0]
    score_product(shared, masks, {"self":{key:(sample,sha(sample))}}, key, pair)
    inc, lpips, _ = shared.offline_models(SimpleNamespace(torch_home=Path.home()/"MAGDiff/models/torch", device=device))
    path = Path.home()/".cache/clip/ViT-B-32.pt"
    if sha(path) != CLIP_SHA:
        raise ValueError("Unexpected CLIP weights")
    net, preprocess = clip.load(str(path), device=device, jit=False)
    with torch.inference_mode(), Image.open(sample) as im:
        x, y = (v[None].float().to(device)/255 for v in (image, gt))
        assert inc(x)[0].shape == (1,2048,1,1)
        assert abs(float(lpips(2*x-1,2*y-1).item())) < 1e-6
        assert net.encode_image(preprocess(im.convert("RGB"))[None].to(device)).shape[-1] == 512
        assert net.encode_text(clip.tokenize([row["caption"]], truncate=True).to(device)).shape[-1] == 512
    print("MMD metric preflight passed", torch.cuda.get_device_name(0), flush=True)


if __name__ == "__main__":
    check()
