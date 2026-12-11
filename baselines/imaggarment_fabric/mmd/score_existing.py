"""与外部模型共用的配对指标、特征模型与 KID 算法。"""
import hashlib
import importlib.util
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from skimage.color import rgb2lab

SIZE = (384, 512)
RESAMPLE = getattr(Image, "Resampling", Image)

def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_masks(path):
    spec = importlib.util.spec_from_file_location("bf_score_masks", path)
    masks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(masks)
    if getattr(masks, "cv2", None) is None:
        raise RuntimeError("The manuscript requires the OpenCV mask implementation")
    return masks


def read_rgb(path, interpolation=RESAMPLE.BILINEAR):
    with Image.open(path) as im:
        return im.convert("RGB").resize(SIZE, interpolation)


def inner_boundary(mask):
    numeric = mask.astype(np.uint8)
    return (numeric - cv2.erode(numeric, np.ones((3, 3), np.uint8))).astype(bool)


def matched_boundary_fraction(source, target):
    # Three pixels on either side of the target along both image axes.
    window = cv2.dilate(target.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return float((source & window).sum()) / max(1, int(source.sum()))


def paired_metrics(row, generated, photo, masks):
    with Image.open(row["sketch_path"]) as sketch:
        mask_image, info = masks.build_sketch_garment_mask(sketch, *SIZE)
    estimated, _ = masks.estimate_cloth_foreground_mask(generated, *SIZE)
    mask = np.asarray(mask_image) > 127
    pred = np.asarray(estimated) > 127
    metrics = {"mask_pixels": int(mask.sum()), "output_mask_pixels": int(pred.sum()),
               "mask_source": info["mask_source"], "contour_f1": None,
               "silhouette_iou": None, "leak": None, "tcf_lab": None}
    if not mask.any():
        return metrics
    target_boundary, output_boundary = inner_boundary(mask), inner_boundary(pred)
    precision = matched_boundary_fraction(output_boundary, target_boundary)
    recall = matched_boundary_fraction(target_boundary, output_boundary)
    metrics["contour_f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics["silhouette_iou"] = float((mask & pred).sum() / (mask | pred).sum())
    rgb = np.asarray(generated, dtype=np.float32)
    if metrics["mask_pixels"] >= 50:
        swatch = np.asarray(read_rgb(row["swatch_path"], RESAMPLE.BICUBIC), dtype=np.float32)
        ref_lab = rgb2lab(swatch / 255, illuminant="D65").mean(axis=(0, 1), dtype=np.float64)
        out_lab = rgb2lab(rgb[mask] / 255, illuminant="D65").mean(axis=0, dtype=np.float64)
        metrics["tcf_lab"] = float(np.linalg.norm(ref_lab - out_lab))
    exterior = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    if exterior.sum() >= 50:
        sat = np.asarray(generated.convert("HSV"))[:, :, 1].astype(np.float32) / 255
        distance = np.linalg.norm(rgb - np.asarray(photo, dtype=np.float32), axis=2) / (255 * np.sqrt(3))
        metrics["leak"] = float(((sat > 0.16) | (distance > 0.08))[exterior].mean())
    return metrics


class ArchivedPairs(torch.utils.data.Dataset):
    def __init__(self, records, mask_path):
        self.records = records
        self.mask_path = mask_path
        self.masks = None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        if self.masks is None:
            self.masks = load_masks(self.mask_path)
            cv2.setNumThreads(1)
        row = self.records[index]
        try:
            gen = read_rgb(row["gen_path"])
            photo = read_rgb(row["photo_path"])
            metrics = paired_metrics(row, gen, photo, self.masks)
            return (metrics, torch.from_numpy(np.array(gen)).permute(2, 0, 1),
                    torch.from_numpy(np.array(photo)).permute(2, 0, 1))
        except Exception as exc:
            raise RuntimeError(f"Cannot score {row['category']}/{row['product_id']}") from exc


def collate(batch):
    metrics, generated, photos = zip(*batch)
    return metrics, torch.stack(generated), torch.stack(photos)


def offline_models(args):
    import lpips
    from pytorch_fid.inception import InceptionV3

    roots = [args.torch_home] if args.torch_home else [
        Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")),
        Path.home() / "MAGDiff/models/torch"]
    files = ("alexnet-owt-7be5be79.pth", "pt_inception-2015-12-05-6726825d.pth")
    for root in roots:
        hub = root / "hub"
        if all((hub / "checkpoints" / name).is_file() for name in files):
            break
    else:
        raise FileNotFoundError("Provide --torch-home containing hub/checkpoints/" + ", ".join(files))
    torch.hub.set_dir(str(hub))

    def offline_only(*unused, **kwargs):
        raise RuntimeError("Network weight downloads are disabled for this evaluation")

    torch.hub.download_url_to_file = offline_only
    weight_hashes = {f: file_hash(hub / "checkpoints" / f) for f in files}
    for name, digest in weight_hashes.items():
        if not digest.startswith(name.rsplit("-", 1)[-1].split(".")[0]):
            raise ValueError("Unrecognized model weights: " + name)
    feature_model = InceptionV3([3], resize_input=True, normalize_input=True).eval().to(args.device)
    perceptual = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().to(args.device)
    return feature_model, perceptual, weight_hashes


def coverage_kid(generated, real, device, block_size):
    """Exact off-ID cubic-kernel sum with at most block_size by N entries at once."""
    f = torch.from_numpy(generated).to(device=device, dtype=torch.float64)
    g = torch.from_numpy(real).to(device=device, dtype=torch.float64)
    n, dim = f.shape
    total = torch.zeros((), device=device, dtype=torch.float64)
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        for left, right, sign in ((f, f, 1), (g, g, 1), (f, g, -2)):
            kernel = torch.mm(left[start:stop], right.T)
            kernel.div_(dim).add_(1).pow_(3)
            kernel[:, start:stop].diagonal().zero_()
            total.add_(kernel.sum(), alpha=sign)
            del kernel
    return total.item() / (n * (n - 1))
