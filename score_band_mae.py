"""Measure paired garment-interior L* band-pass MAE on registered archived renders."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
from math import fsum, isfinite
import os
from pathlib import Path
import socket
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, __version__ as pillow_version

from archive_results import read_image_index, read_json
from score import MASKS, SCORER, atomic, import_scorer, json_out, read_records, sha


SIZE = (384, 512)
INTERIOR_DISTANCE = 20
MIN_PIXELS = 256
SIGMAS = (1.0, 4.0)


def lstar_band(shared, contents):
    pixels = np.asarray(shared.read_rgb(BytesIO(contents)), dtype=np.float32) / 255.0
    light = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB)[..., 0]
    return cv2.GaussianBlur(light, (0, 0), SIGMAS[0]) - cv2.GaussianBlur(light, (0, 0), SIGMAS[1])


def score_product(shared, masks, archives, key, row):
    sketch = Path(row["sketch_path"]).read_bytes()
    truth = Path(row["photo_path"]).read_bytes()
    with Image.open(BytesIO(sketch)) as image:
        mask = np.asarray(masks.build_sketch_garment_mask(image, *SIZE)[0]) > 127
    core = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5) > INTERIOR_DISTANCE
    pixels = int(core.sum())
    target = lstar_band(shared, truth)[core] if pixels >= MIN_PIXELS else None
    results = []
    for model, images in archives.items():
        if key not in images:
            continue
        image, expected = images[key]
        contents = image.read_bytes()
        digest = sha256(contents).hexdigest()
        if expected and digest != expected:
            raise ValueError(f"Archived render changed: {model} {key} {image}")
        value = float(np.abs(lstar_band(shared, contents)[core] - target).mean()) if target is not None else None
        if value is not None and (not isfinite(value) or value < 0):
            raise ValueError(f"Invalid band-pass MAE: {model} {key}")
        results.append((model, *key, digest, value))
    return (*key, pixels, sha256(sketch).hexdigest(), sha256(truth).hexdigest()), results


def paired_archives(args, registered):
    archives, sources = {}, {}
    for key, raw_path, count in args.index:
        path = Path(raw_path)
        images = read_image_index(path, registered)
        if len(images) != int(count):
            raise ValueError(f"Unexpected image coverage for {key}: {len(images)} vs {count}")
        archives[key] = images
        sources[key] = {"image_index": str(path), "image_index_sha256": sha(path)}

    if args.formal or args.cnipa:
        from score_cs import cnipa_epoch5_records, formal_records, manifest_rows

        frozen, prompts = manifest_rows(args.manifest)
        for key, raw_path in args.formal:
            run = Path(raw_path)
            summary = run / "scores/summary.json"
            label = read_json(summary)["model"]
            archives[key] = formal_records(run, label, args.manifest, registered)
            sources[key] = {"formal_summary": str(summary), "formal_summary_sha256": sha(summary)}

        if args.cnipa:
            _, summary, images = cnipa_epoch5_records(args.cnipa, args.manifest, frozen, prompts)
            archives["cnipa"] = images
            sources["cnipa"] = {"formal_summary": str(summary), "formal_summary_sha256": sha(summary)}

    if not archives or len(archives) != len(args.index) + len(args.formal) + bool(args.cnipa):
        raise ValueError("Select distinct archive labels")
    return archives, sources


def write_table(path, header, rows):
    def write(destination):
        with destination.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    atomic(path, write)


def run(args):
    records, population = read_records(SimpleNamespace(
        manifest=args.manifest, images=Path("."), smoke=False))
    registered = {(row["category"], row["product_id"]): row for row in records}
    archives, sources = paired_archives(args, registered)
    shared = import_scorer(args.scorer_dir)
    masks = shared.load_masks(args.scorer_dir / "garment_mask_utils.py")
    cv2.setNumThreads(1)

    def process(key):
        return score_product(shared, masks, archives, key, registered[key])

    keys = list(registered)[:args.smoke] if args.smoke else list(registered)
    references, scores = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for count, (reference, metrics) in enumerate(pool.map(process, keys), 1):
            references.append(reference)
            scores.extend(metrics)
            if count % 1000 == 0 or count == len(keys):
                print(f"Band pass: {count}/{len(keys)} products", flush=True)

    summary_rows = defaultdict(list)
    for model, category, uid, _, value in scores:
        summary_rows[model].append((category, uid, value))
    if not args.smoke and any(len(summary_rows[k]) != len(v) for k, v in archives.items()):
        raise ValueError("Incomplete per-model coverage")
    models = {}
    for model, rows in summary_rows.items():
        valid = [v for _, _, v in rows if v is not None]
        models[model] = {
            "n": len(rows), "counts_by_category": dict(Counter(c for c, _, _ in rows)),
            "valid_n": len(valid), "band_mae": fsum(valid) / len(valid) if valid else None,
            **sources[model],
        }

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "reference.csv",
                ("category", "product_id", "interior_px", "sketch_sha256", "target_sha256"), references)
    write_table(out / "band_per_image.csv",
                ("model", "category", "product_id", "generated_sha256", "band_mae"), scores)
    revision = subprocess.check_output(
        ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip()
    summary = {
        "scope": "smoke" if args.smoke else "registered_four_garment_archive",
        "manifest_sha256": sha(args.manifest), "population_sha256": population,
        "image_size": list(SIZE), "min_distance_exclusive": INTERIOR_DISTANCE,
        "min_interior_px_inclusive": MIN_PIXELS, "gaussian_sigmas": list(SIGMAS),
        "channel": "CIELAB L* (0-100)", "aggregation": "equal product weight after per-product pixel MAE",
        "mask_sha256": MASKS, "scorer_sha256": SCORER, "implementation_sha256": sha(__file__),
        "environment": {"opencv": cv2.__version__, "pillow": pillow_version, "numpy": np.__version__},
        "revision": revision, "node": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
        "reference_sha256": sha(out / "reference.csv"), "per_image_sha256": sha(out / "band_per_image.csv"),
        "models": models,
    }
    json_out(out / "summary.json", summary)
    for model, result in models.items():
        print(model, result["n"], result["valid_n"], result["band_mae"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--scorer-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--index", nargs=3, action="append", default=[], metavar=("MODEL", "CSV", "N"))
    parser.add_argument("--formal", nargs=2, action="append", default=[], metavar=("MODEL", "RUN"))
    parser.add_argument("--cnipa", type=Path)
    args = parser.parse_args()
    if args.workers < 1 or args.smoke < 0:
        parser.error("Use a positive worker count and a nonnegative smoke sample count")
    run(args)


if __name__ == "__main__":
    main()
