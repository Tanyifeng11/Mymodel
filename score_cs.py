"""Add BF-Fashion image/text cosine similarity to completed formal runs."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import socket
import subprocess

import clip
from PIL import Image
import torch
import torch.nn.functional as F

from archive_results import COUNTS, MODELS, PRODUCTS, read_json, sha
from score import atomic, json_out


RUN = "run-20261129"
CLIP_MODEL = "OpenAI CLIP ViT-B/32"
WEIGHTS_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def manifest_rows(manifest):
    import json
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    keys = [(r["category"], str(r["id"])) for r in rows]
    population = hashlib.sha256(("\n".join(sorted("/".join(k) for k in keys)) + "\n").encode()).hexdigest()
    registration = read_json(manifest.parent / "registration_four.json")
    prompts = registration["class_prompts"]
    if (population != PRODUCTS or Counter(k[0] for k in keys) != COUNTS or
            len(keys) != len(set(keys)) or sha(manifest) != registration["sha256"]["test_four"] or
            any(r["text"] != prompts[k[0]] for r, k in zip(rows, keys))):
        raise ValueError("Manifest or category prompts differ from the registered four-garment test set")
    return keys, prompts


def formal_records(run, label, manifest, keys):
    score = run / "scores"
    summary = read_json(score / "summary.json")
    protocol = read_json(score / "protocol.json")
    panel = summary["panels"]["four_garment_categories"]
    source = score / "per_image.csv"
    if (summary["model"] != label or summary["scope"] != "official_four_garment_categories" or
            panel["n"] != len(keys) or protocol["manifest_sha256"] != sha(manifest) or
            summary["protocol_sha256"] != sha(score / "protocol.json") or summary["per_image_sha256"] != sha(source)):
        raise ValueError(f"Formal score files or manifest do not agree for {label}")
    with source.open(newline="", encoding="utf-8-sig") as stream:
        digests = {(r["category"], r["product_id"]): r["generated_sha256"] for r in csv.DictReader(stream)}
    if set(digests) != set(keys):
        raise ValueError(f"Formal score set differs for {label}")
    return digests


class ScoredImages(torch.utils.data.Dataset):
    def __init__(self, root, keys, digests, prompts, preprocess):
        self.root, self.keys, self.digests, self.preprocess = root, keys, digests, preprocess
        self.prompt_indices = {category: i for i, category in enumerate(prompts)}

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        category, product = key = self.keys[index]
        path = self.root / category / (product + ".png")
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != self.digests[key]:
            raise ValueError(f"PNG differs from the original formal score input: {path}")
        with Image.open(io.BytesIO(contents)) as image:
            return self.preprocess(image), self.prompt_indices[category]


@torch.inference_mode()
def score_model(args, key, model, preprocess, keys, prompts, text, revision):
    folder, label, _, _ = MODELS[key]
    run = args.home / folder / RUN
    output = run / "clipscore-20261201"
    digests = formal_records(run, label, args.manifest, keys)
    loader = torch.utils.data.DataLoader(
        ScoredImages(run / "images", keys, digests, prompts, preprocess),
        batch_size=args.batch_size, num_workers=args.workers, shuffle=False,
        multiprocessing_context="spawn" if args.workers else None, pin_memory=True,
    )
    values = []
    for batch_index, (images, categories) in enumerate(loader):
        embeddings = F.normalize(model.encode_image(images.to("cuda", non_blocking=True)).float(), dim=-1)
        per_image = 100 * (embeddings * text[categories.to("cuda")]).sum(dim=-1)
        values.extend(per_image.cpu().tolist())
        if batch_index % 50 == 0 or len(values) == len(keys):
            print(f"{key}: CS {len(values)}/{len(keys)}", flush=True)
    if len(values) != len(keys) or not all(math.isfinite(v) and -100 <= v <= 100 for v in values):
        raise ValueError(f"Invalid CS values for {label}")

    output.mkdir(parents=True, exist_ok=True)
    per_image_path = output / "cs_per_image.csv"

    def write_csv(path):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["category", "product_id", "generated_sha256", "cs_x100"])
            writer.writerows((*k, digests[k], v) for k, v in zip(keys, values))

    atomic(per_image_path, write_csv)
    summary = dict(
        model=label, evaluation="official_four_garment_categories", n=len(values),
        counts_by_category=COUNTS, cs_x100=math.fsum(values)/len(values),
        metric="Mean of 100 × image/text cosine, without clipping or learned logit scaling",
        reference_text=prompts, implementation=CLIP_MODEL, weights_sha256=WEIGHTS_SHA,
        preprocessing="OpenAI CLIP ViT-B/32 standard 224px bicubic resize, center crop and RGB normalization",
        precision="FP32; TF32 disabled", torch_version=str(torch.__version__),
        gpu=torch.cuda.get_device_name(0), node=socket.gethostname(), job_id=os.environ.get("SLURM_JOB_ID"),
        batch_size=args.batch_size, revision=revision,
        manifest_sha256=sha(args.manifest), population_sha256=PRODUCTS,
        formal_summary_sha256=sha(run / "scores/summary.json"), per_image_sha256=sha(per_image_path),
    )
    dest = output / "cs_summary.json"
    json_out(dest, summary)
    print(f"{key} CS={summary['cs_x100']:.9f} n={len(values)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path.home())
    parser.add_argument("--manifest", type=Path, default=Path.home() / "BF-ControlNet-Sketch/manifests/test_four.jsonl")
    parser.add_argument("--weights", type=Path, default=Path.home() / ".cache/clip/ViT-B-32.pt")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use one allocated CUDA GPU, a positive batch size, and nonnegative workers")
    if sha(args.weights) != WEIGHTS_SHA:
        raise ValueError("OpenAI CLIP ViT-B/32 checkpoint SHA-256 does not match")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    keys, prompts = manifest_rows(args.manifest)
    revision = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip()
    model, preprocess = clip.load(str(args.weights), device="cuda", jit=False)
    model = model.float().eval()
    with torch.inference_mode():
        text = F.normalize(model.encode_text(clip.tokenize(list(prompts.values())).to("cuda")).float(), dim=-1)
    for key in args.models:
        score_model(args, key, model, preprocess, keys, prompts, text, revision)


if __name__ == "__main__":
    main()
