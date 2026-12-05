"""Verify an epoch-20 arm and collect the nine BF-Fashion workbook metrics."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from math import fsum, isclose, isfinite
import os
from pathlib import Path
from types import SimpleNamespace

from archive_results import read_image_index, read_json
from score import COUNTS, MASKS, OFFLINE_WEIGHTS, SCORER, json_out, read_records, sha


N = 13201
MANIFEST_SHA = "6633e034f746ab49a02da289b6cf501fdd96d3e46db24f9bb3cb4af997bebfbd"
RENDER_REVISION = "7318da264cccf0f552fc5033967de0251d1abf9e"
BF_SUBSET_SHA = "5ed5c7d83efd31b01d7fb6b4b66c9d8671922a5a4d18f7625acca428293d84ee"
CLIP_SHA = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
PAIRED = ("tcf_lab", "contour_f1", "silhouette_iou", "lpips", "leak")


def read_scores(path, digest, keys):
    if sha(path) != digest:
        raise ValueError(f"Invalid score file checksum: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(r["category"], r["product_id"]): r for r in rows}
    if len(indexed) != len(rows) or indexed.keys() != keys:
        raise ValueError(f"Invalid test products in {path}")
    return indexed


def metric(value, n):
    if not 0 < n <= N or not isfinite(value):
        raise ValueError(f"Invalid measured value or count: {value}, {n}")
    return {"mean": value, "n": n}


def mean(values):
    return fsum(values) / len(values)


def paired_metric(rows, field, summary):
    values = [float(row[field]) for row in rows.values() if row[field] != ""]
    result = metric(summary["mean"], summary["n"])
    if len(values) != result["n"] or not isclose(mean(values), result["mean"], rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Per-product {field} values differ from the summary")
    return result


def fingerprint(items):
    return sha256(("\n".join(items) + "\n").encode()).hexdigest()


def collect(args):
    root, arm = args.root, args.arm
    run = root / "evaluation" / arm
    receipt_path = root / "training" / arm / "complete.json"
    receipt = read_json(receipt_path)
    checkpoint = receipt["checkpoint_sha256"]
    if (receipt["arm"], receipt["epochs"], receipt["updates"], receipt["world"], receipt["smoke"]) != (
            arm, 20, 113460, 2, False) or receipt["protocol_sha256"] != sha(root / "protocol.json"):
        raise ValueError("Expected a completed epoch-20 run with the registered training protocol")
    records, population = read_records(SimpleNamespace(manifest=args.manifest, images=run / "images", smoke=False))
    keys = [(r["category"], r["product_id"]) for r in records]
    if sha(args.manifest) != MANIFEST_SHA:
        raise ValueError("Incorrect official test manifest")
    with args.manifest.open(encoding="utf-8-sig") as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        official = {(row["category"], str(row["id"])): row for row in rows}

    formal_path = run / "scores/summary.json"
    formal, protocol = read_json(formal_path), read_json(run / "scores/protocol.json")
    panel = formal["panels"]["four_garment_categories"]
    workers = formal["scoring_ranks"]
    if (formal["scope"] != "official_four_garment_categories" or panel["n"] != N or
            panel["n"] != panel["fid_n"] or panel["n"] != panel["kid_n"] or panel["counts_by_category"] != COUNTS or
            protocol["manifest_sha256"] != MANIFEST_SHA or protocol["population_sha256"] != population or
            protocol["scorer_sha256"] != SCORER or protocol["mask_sha256"] != MASKS or
            protocol["weights_sha256"] != OFFLINE_WEIGHTS or protocol["tf32"] or
            protocol["feature_workers"] != 2 or len({w["visible_id"] for w in workers}) != 2 or
            len(workers) != 2 or sum(w["n"] for w in workers) != N or
            formal["protocol_sha256"] != sha(run / "scores/protocol.json")):
        raise ValueError("Incomplete or mismatched two-GPU formal scores")
    paired = read_scores(run / "scores/per_image.csv", formal["per_image_sha256"], set(keys))

    render = [read_json(run / f"shard-{i}/render.json") for i in (0, 1)]
    for i, part in enumerate(render):
        if (part["shard"], part["n"], part["revision"], part["manifest_sha256"], part["checkpoint_sha256"]) != (
                i, len(keys[i::2]), RENDER_REVISION, MANIFEST_SHA, checkpoint):
            raise ValueError(f"Mismatched render shard {i}")
    match_fields = ("width", "height", "sampler", "steps", "eta", "cfg", "sketch_scale", "negative_prompt", "inputs")
    if any(render[0][name] != render[1][name] for name in match_fields):
        raise ValueError("The two render shards used different conditions")
    latents = []
    for k, record in zip(keys, records):
        marker = read_json(Path(record["gen_path"]).with_suffix(".json"))
        inputs = official[k]
        if (marker["category"], str(marker["id"]), marker["seed"], marker["prompt"], marker["checkpoint_sha256"],
                marker["manifest_sha256"], marker["png_sha256"]) != (
                *k, inputs["seed"], inputs["text"], checkpoint, MANIFEST_SHA, paired[k]["generated_sha256"]):
            raise ValueError(f"Rendered image does not match its original receipt: {k}")
        latents.append(marker["initial_latent_sha256"])

    cs = read_json(run / "clipscore/cs_summary.json")
    prompts = read_json(args.manifest.parent / "registration_four.json")["class_prompts"]
    if (cs["formal_summary_sha256"] != sha(formal_path) or cs["n"] != N or
            cs["population_sha256"] != population or cs["reference_text"] != prompts or
            cs["weights_sha256"] != CLIP_SHA):
        raise ValueError("CS must use the same renders, official category captions and CLIP weights")
    clip = read_scores(run / "clipscore/cs_per_image.csv", cs["per_image_sha256"], set(keys))

    band = read_json(run / "band/summary.json")
    band_result = band["models"][arm]
    if (band["manifest_sha256"] != MANIFEST_SHA or band["population_sha256"] != population or
            band["mask_sha256"] != MASKS or band["min_distance_exclusive"] != 20 or
            band["min_interior_px_inclusive"] != 256 or band["gaussian_sigmas"] != [1.0, 4.0] or
            band_result["n"] != N or band_result["formal_summary_sha256"] != sha(formal_path)):
        raise ValueError("Band-pass MAE must match the workbook protocol")
    textures = read_scores(run / "band/band_per_image.csv", band["per_image_sha256"], set(keys))
    for k in keys:
        if paired[k]["generated_sha256"] != clip[k]["generated_sha256"] or clip[k]["generated_sha256"] != textures[k]["generated_sha256"]:
            raise ValueError(f"Different generated images across metrics: {k}")

    result = {name: paired_metric(paired, name, panel["per_product_metrics"][name]) for name in PAIRED}
    result["fid"] = metric(panel["fid"], panel["fid_n"])
    result["kid_unscaled"] = metric(panel["kid_unscaled"], panel["kid_n"])
    result["cs_x100"] = paired_metric(clip, "cs_x100", {"mean": cs["cs_x100"], "n": cs["n"]})
    result["band_mae"] = paired_metric(textures, "band_mae", {"mean": band_result["band_mae"], "n": band_result["valid_n"]})

    if sha(args.common_pairs) != BF_SUBSET_SHA:
        raise ValueError("Unexpected BF-Fashion shared cohort")
    common = read_image_index(args.common_pairs, set(keys))
    valid_common = [k for k in common if textures[k]["band_mae"] != ""]
    if len(common) != 12777 or len(valid_common) != 11107 or band_result["valid_n"] != 11505:
        raise ValueError("Unexpected common-band or official-band coverage")
    common_metric = metric(mean([float(textures[k]["band_mae"]) for k in valid_common]), len(valid_common))
    summary = {
        "arm": arm, "epochs": 20, "n": len(keys), "counts_by_category": dict(Counter(k[0] for k in keys)),
        "job_id": os.getenv("SLURM_JOB_ID"), "train_job_id": receipt["job_id"],
        "training_receipt_sha256": sha(receipt_path), "checkpoint_sha256": checkpoint,
        "manifest_sha256": MANIFEST_SHA, "population_sha256": population,
        "initial_latents_sha256": fingerprint(latents), "render_shards": render,
        "metrics": result, "common_band_mae": dict(common_metric, coverage_n=len(common),
            valid_population_sha256=fingerprint(sorted("/".join(k) for k in valid_common))),
        "score_sources": {path: sha(run / path) for path in ("scores/summary.json", "clipscore/cs_summary.json", "band/summary.json")},
    }
    json_out(run / "benchmark-summary.json", summary)
    print(f"{arm}: verified {len(keys)} products and {len(result)} metrics", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=("base", "outside", "inside"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--common-pairs", type=Path, required=True)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
