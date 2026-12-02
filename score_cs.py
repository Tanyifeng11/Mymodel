"""Add BF-Fashion image/text cosine similarity to completed formal runs."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import socket
import subprocess

import clip
from PIL import Image
import torch
import torch.nn.functional as F

from archive_results import COUNTS, MODELS, PRODUCTS, read_image_index, read_json, sha
from score import MASKS, OFFLINE_WEIGHTS, SCORER, atomic, json_out


RUN = "run-20261129"
CLIP_MODEL = "OpenAI CLIP ViT-B/32"
WEIGHTS_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"


def manifest_rows(manifest):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    keys = [(r["category"], str(r["id"])) for r in rows]
    population = hashlib.sha256(("\n".join(sorted("/".join(k) for k in keys)) + "\n").encode()).hexdigest()
    registration = read_json(manifest.parent / "registration_four.json")
    prompts = registration["class_prompts"]
    if (population != PRODUCTS or Counter(k[0] for k in keys) != COUNTS or
            len(keys) != len(set(keys)) or sha(manifest) != registration["sha256"]["test_four"] or
            any(r["text"] != prompts[k[0]] for r, k in zip(rows, keys))):
        raise ValueError("Manifest or category prompts differ from the registered four-garment test set")
    return dict(zip(keys, rows)), prompts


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
    return {k: (run / "images" / k[0] / (k[1] + ".png"), digests[k]) for k in keys}


def cnipa_epoch5_records(run, manifest, registered, prompts):
    evaluation = run / "evaluation"
    summary_path = evaluation / "scores/summary.json"
    summary = read_json(summary_path)
    result = read_json(run / "epoch5_results.json")
    checkpoint = result["checkpoint"]
    render_file = evaluation / "render_protocol.json"
    render = read_json(render_file)
    render_hash = sha(render_file)
    pairs = evaluation / "pairs.csv"
    official = read_json(manifest.parent / "registration_four.json")["source_four"]
    label = "ControlNet + IP-Adapter (joint training)"
    if (summary["model"] != label or checkpoint["epochs"] != 5 or checkpoint["step"] != 28365 or
            checkpoint != read_json(run / "epoch5_checkpoint.json") or
            summary["fid_scope"] != "full_official_test" or summary["n_paired"] != len(registered) or
            summary["counts_by_category"] != COUNTS or summary["official_manifest_sha256"] != official or
            summary["scorer_sha256"] != SCORER or summary["mask_module_sha256"] != MASKS or
            summary["weights_sha256"] != OFFLINE_WEIGHTS or summary["input_csv_sha256"] != sha(pairs) or
            summary["render_protocol_sha256"] != render_hash or render["official_sha256"] != official or
            render["prompts"] != prompts or result["summary_sha256"] != sha(summary_path) or
            result["per_image_sha256"] != sha(evaluation / "scores/per_image.csv")):
        raise ValueError("Original epoch-5 results or evaluation protocol do not match the formal BF test")
    images = {}
    with pairs.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            category, product = k = row["category"], row["product_id"]
            source = registered[k]
            image = evaluation / "generated" / category / product / "image.png"
            receipt = read_json(image.with_suffix(".json"))
            if (k in images or Path(row["gen_path"]) != image or
                    any(row[f"{column}_path"] != source[field] for column, field in
                        (("photo", "target"), ("sketch", "sketch"), ("swatch", "swatch"))) or
                    (receipt["category"], str(receipt["id"])) != k or receipt["seed"] != source["seed"] or
                    receipt["prompt"] != prompts[category] or receipt["registration_sha256"] != render_hash):
                raise ValueError(f"Original epoch-5 render pairing, seed or receipt differs: {image}")
            images[k] = (image, receipt["png_sha256"])
    if images.keys() != registered.keys():
        raise ValueError("Original epoch-5 images do not cover the registered four-garment ID set")
    return label, summary_path, images


class ScoredImages(torch.utils.data.Dataset):
    def __init__(self, images, keys, prompts, preprocess):
        indices = {category: i for i, category in enumerate(prompts)}
        self.samples = [(*images[key], indices[key[0]]) for key in keys]
        self.preprocess = preprocess

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, digest, prompt_index = self.samples[index]
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != digest:
            raise ValueError(f"PNG differs from the original formal score input: {path}")
        with Image.open(io.BytesIO(contents)) as image:
            return self.preprocess(image), prompt_index


@torch.inference_mode()
def score_model(args, key, model, preprocess, registered, prompts, text, revision):
    keys = list(registered)
    if args.image_index is not None:
        label, index_path, output_path = args.image_index
        index_path, output = Path(index_path), Path(output_path)
        images = read_image_index(index_path, registered)
        if any(digest is None for _, digest in images.values()):
            raise ValueError("Indexed CS requires a SHA-256 receipt for every image")
        keys = [k for k in keys if k in images]
        source_binding = {"image_index_sha256": sha(index_path), "image_index": str(index_path)}
    elif args.scored_run is not None:
        run = args.scored_run.resolve(strict=True)
        formal_summary = run / "scores/summary.json"
        label = read_json(formal_summary)["model"]
        images = formal_records(run, label, args.manifest, keys)
    elif key == "cnipa_epoch5":
        run = args.cnipa_epoch5_run.resolve(strict=True)
        label, formal_summary, images = cnipa_epoch5_records(run, args.manifest, registered, prompts)
    else:
        folder, label, _, _ = MODELS[key]
        run = args.home / folder / RUN
        formal_summary = run / "scores/summary.json"
        images = formal_records(run, label, args.manifest, keys)
    if args.image_index is None:
        output = run / ("clipscore" if args.scored_run is not None else "clipscore-20261201")
        source_binding = {"formal_summary_sha256": sha(formal_summary)}
    counts = dict(Counter(k[0] for k in keys))
    population = hashlib.sha256(("\n".join(sorted("/".join(k) for k in keys)) + "\n").encode()).hexdigest()
    evaluation = "official_four_garment_categories" if population == PRODUCTS else "available_registered_pairs"
    loader = torch.utils.data.DataLoader(
        ScoredImages(images, keys, prompts, preprocess),
        batch_size=args.batch_size, num_workers=args.workers, shuffle=False,
        multiprocessing_context="spawn" if args.workers else None, pin_memory=args.device == "cuda",
    )
    values = []
    for batch_index, (image_batch, categories) in enumerate(loader):
        embeddings = F.normalize(model.encode_image(image_batch.to(args.device, non_blocking=True)).float(), dim=-1)
        per_image = 100 * (embeddings * text[categories.to(args.device)]).sum(dim=-1)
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
            writer.writerows((*k, images[k][1], v) for k, v in zip(keys, values))

    atomic(per_image_path, write_csv)
    summary = dict(
        model=label, evaluation=evaluation, n=len(values),
        counts_by_category=counts, cs_x100=math.fsum(values)/len(values),
        metric="Mean of 100 × image/text cosine, without clipping or learned logit scaling",
        reference_text=prompts, implementation=CLIP_MODEL, weights_sha256=WEIGHTS_SHA,
        preprocessing="OpenAI CLIP ViT-B/32 standard 224px bicubic resize, center crop and RGB normalization",
        precision="FP32; TF32 disabled", torch_version=str(torch.__version__),
        device=args.device, gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        node=socket.gethostname(), job_id=os.environ.get("SLURM_JOB_ID"),
        batch_size=args.batch_size, revision=revision,
        manifest_sha256=sha(args.manifest), population_sha256=population,
        per_image_sha256=sha(per_image_path), **source_binding,
    )
    dest = output / "cs_summary.json"
    json_out(dest, summary)
    print(f"{key} CS={summary['cs_x100']:.9f} n={len(values)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=Path.home())
    parser.add_argument("--manifest", type=Path, default=Path.home() / "BF-ControlNet-Sketch/manifests/test_four.jsonl")
    parser.add_argument("--weights", type=Path, default=Path.home() / ".cache/clip/ViT-B-32.pt")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--models", choices=MODELS, nargs="+")
    scope.add_argument("--cnipa-epoch5-run", type=Path, help="Original ControlNet + IP-Adapter job output")
    scope.add_argument("--scored-run", type=Path, help="Run with bound images and a completed score.py summary")
    scope.add_argument("--image-index", nargs=3, metavar=("MODEL", "CSV", "OUTPUT"),
                       help="Score hashed archive images within the registered four-category IDs")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (args.device == "cuda" and torch.cuda.device_count() != 1) or args.batch_size < 1 or args.workers < 0:
        parser.error("Use one allocated CUDA GPU or CPU, a positive batch size, and nonnegative workers")
    if sha(args.weights) != WEIGHTS_SHA:
        raise ValueError("OpenAI CLIP ViT-B/32 checkpoint SHA-256 does not match")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    registered, prompts = manifest_rows(args.manifest)
    revision = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip()
    model, preprocess = clip.load(str(args.weights), device=args.device, jit=False)
    model = model.float().eval()
    with torch.inference_mode():
        text = F.normalize(model.encode_text(clip.tokenize(list(prompts.values())).to(args.device)).float(), dim=-1)
    if args.image_index is not None:
        models = ["indexed_archive"]
    elif args.scored_run is not None:
        models = ["scored_archive"]
    else:
        models = ["cnipa_epoch5"] if args.cnipa_epoch5_run else args.models or list(MODELS)
    for key in models:
        score_model(args, key, model, preprocess, registered, prompts, text, revision)


if __name__ == "__main__":
    main()
