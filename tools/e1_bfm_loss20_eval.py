"""Render and score the six requested endpoints on the registered four-garment panel."""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import socket
import sys

from tools.e1_bfm_loss20_train import ARMS, PROJECT, ROOT, TOTAL_STEPS, joint, read, revision, sha, write


HOME = PROJECT.parent
MANIFEST = HOME / "BF-ControlNet-Sketch/manifests/test_four.jsonl"
MANIFEST_SHA = "6633e034f746ab49a02da289b6cf501fdd96d3e46db24f9bb3cb4af997bebfbd"
PRODUCTS = "aef964c447574f7bb3cc040933f78a824a3c71d8d979ebc49b82a55cd4c5fd0f"
COUNTS = {"top": 5307, "outwear": 2832, "pants": 2531, "dress": 2531}
SCORER = HOME / "BF-Fashion-/eval_output/existing_metrics_20261127_y8OWMr"
CLIP_WEIGHTS = HOME / ".cache/clip/ViT-B-32.pt"
SCORE_CS_SOURCE = HOME / "BF-ControlNet-Sketch/revisions/157d0361ebcc2cb3efe187af05d6f2ca759b7ace"
TORCH_HUB = HOME / "MAGDiff/models/torch/hub"
ALEXNET = TORCH_HUB / "checkpoints/alexnet-owt-7be5be79.pth"
ASSETS = {
    SCORER / "score_existing.py": "8ea08cab42b8de56fbbf11cc398561992cd3b8971b63a79f84ed1ef1edbb4b53",
    SCORER / "garment_mask_utils.py": "ee3896f75b25e485ee36ed4c0c9bcbb858bf8c6fe4211270c8e4ef45ae9b9c50",
    ALEXNET: "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    CLIP_WEIGHTS: "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
}
METRICS = ("tcf_lab", "contour_f1", "silhouette_iou", "leak", "lpips", "cs_x100")
SHARDS = 2


def registered():
    if sha(MANIFEST) != MANIFEST_SHA:
        raise ValueError("Official four-category test manifest differs")
    prompts = read(MANIFEST.parent / "registration_four.json")["class_prompts"]
    rows = [json.loads(line) for line in MANIFEST.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    for row in rows:
        row["id"] = str(row["id"])
    keys = sorted(f"{row['category']}/{row['id']}" for row in rows)
    population = hashlib.sha256(("\n".join(keys) + "\n").encode()).hexdigest()
    if (population != PRODUCTS or Counter(row["category"] for row in rows) != COUNTS or
            len({row["id"] for row in rows}) != len(rows) or
            any(row["text"] != prompts[row["category"]] for row in rows)):
        raise ValueError("Official categories, unique products or prompts differ")
    return rows, prompts


def precheck():
    rows, _ = registered()
    for asset, expected in ASSETS.items():
        if sha(asset) != expected:
            raise ValueError(f"Registered scoring asset differs: {asset}")
    for row in rows:
        for field in ("sketch", "swatch", "target"):
            if not Path(row[field]).is_file():
                raise FileNotFoundError(row[field])
    if not (SCORE_CS_SOURCE / "score_cs.py").is_file():
        raise FileNotFoundError(SCORE_CS_SOURCE / "score_cs.py")
    print(f"CHECKED {len(rows)} official rows, five paired metrics and CLIP ViT-B/32", flush=True)


def paths(folder, row):
    png = folder / "images" / row["category"] / (row["id"] + ".png")
    return png, png.with_suffix(".json")


def expected_image(row, checkpoint):
    return dict(id=row["id"], category=row["category"], seed=row["seed"], prompt=row["text"],
                sketch_sha256=sha(row["sketch"]), swatch_sha256=sha(row["swatch"]),
                checkpoint_sha256=checkpoint, manifest_sha256=MANIFEST_SHA)


def checked_checkpoint(root, arm, smoke):
    training = root / ("smoke" if smoke else "training") / arm
    receipt = read(training / "complete.json")
    model = training / "final.pt"
    if (receipt["updates"] != (3 if smoke else TOTAL_STEPS) or receipt["arm"] != arm or
            receipt["smoke"] != smoke or receipt["protocol_sha256"] != sha(root / "protocol.json") or
            sha(model) != receipt["checkpoint_sha256"]):
        raise ValueError(f"Checkpoint receipt differs for {arm}")
    return model, receipt


def render(images_folder, folder, model, receipt, rows, shard):
    import torch
    from tools.e1_bfm_reference_region import load_network

    checkpoint = receipt["checkpoint_sha256"]
    render_record = folder / "render.json"
    if render_record.exists():
        existing = read(render_record)
        if (existing["checkpoint_sha256"], existing["manifest_sha256"], existing["n"], existing["shard"]) != (
                checkpoint, MANIFEST_SHA, len(rows), shard):
            raise ValueError("Existing rendering receipt differs")
        return
    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe, network = load_network("cuda", model)
    network.eval().requires_grad_(False)
    pipe.unet.half()
    pipe.vae.half()
    network.adapter.half()
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            png, meta = paths(images_folder, row)
            expected = expected_image(row, checkpoint)
            if meta.exists():
                existing = read(meta)
                if any(value != existing[key] for key, value in expected.items()) or sha(png) != existing["png_sha256"]:
                    raise ValueError(f"Stored rendering differs: {png}")
                continue
            sketch = joint.core.tensor(row["sketch"]).cuda().half()
            swatch = joint.core.tensor(row["swatch"]).cuda().half()
            network.adapter.condition(sketch, swatch)
            noise = torch.Generator(device="cuda").manual_seed(row["seed"])
            latent = torch.randn((1, 4, 64, 48), device="cuda", dtype=torch.float16, generator=noise)
            prediction = pipe(
                ref_image=sketch, prompt=row["text"], texture_clip_image=None, texture_embeds=None,
                null_prompt="", negative_prompt=" worst quality, low quality", width=384, height=512,
                num_images_per_prompt=1, guidance_scale=7.0, sketch_scale=0.6, ipa_scale=0.0,
                generator=torch.Generator(device="cuda").manual_seed(row["seed"]), latents=latent,
                num_inference_steps=50, eta=0.0,
            )[0]
            png.parent.mkdir(parents=True, exist_ok=True)
            temporary = png.with_suffix(".pending")
            prediction.save(temporary, format="PNG")
            temporary.replace(png)
            write(meta, dict(expected, initial_latent_sha256=joint.digest(latent), png_sha256=sha(png)))
            network.adapter.clear()
            if index <= 4 or index % 100 == 0 or index == len(rows):
                print("RENDER", receipt["arm"], index, len(rows), flush=True)
    write(render_record, dict(
        checkpoint_sha256=checkpoint, manifest_sha256=MANIFEST_SHA, n=len(rows), width=384, height=512,
        sampler="DDIM", steps=50, eta=0.0, cfg=7.0, sketch_scale=0.6, negative_prompt=" worst quality, low quality",
        branch="generator only", inputs="sketch, original swatch, category text",
        revision=revision(), job_id=os.environ.get("SLURM_JOB_ID"), shard=shard,
    ))


def paired_scores(records):
    import lpips
    import torch
    import score_existing

    def offline_only(*args, **kwargs):
        raise RuntimeError("The registered LPIPS model must use offline weights")

    torch.hub.set_dir(str(TORCH_HUB))
    torch.hub.download_url_to_file = offline_only
    model = lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().cuda()
    dataset = score_existing.ArchivedPairs(records, SCORER / "garment_mask_utils.py")
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, num_workers=4,
                                        collate_fn=score_existing.collate, multiprocessing_context="spawn")
    results = []
    with torch.inference_mode():
        for geometry, generated, photos in loader:
            generated = 2 * generated.to(device="cuda", dtype=torch.float32).div_(255) - 1
            photos = 2 * photos.to(device="cuda", dtype=torch.float32).div_(255) - 1
            lpips_values = model(generated, photos).flatten().cpu().tolist()
            results.extend(dict(item, lpips=value) for item, value in zip(geometry, lpips_values))
    assert len(results) == len(records)
    return results


def clip_scores(images, prompts):
    import clip
    import torch
    import torch.nn.functional as F
    from score_cs import ScoredImages

    model, preprocess = clip.load(str(CLIP_WEIGHTS), device="cuda", jit=False)
    model = model.float().eval()
    loader = torch.utils.data.DataLoader(
        ScoredImages(images, list(images), prompts, preprocess),
        batch_size=32, num_workers=4, pin_memory=True, multiprocessing_context="spawn",
    )
    values = []
    with torch.inference_mode():
        text = F.normalize(model.encode_text(clip.tokenize(list(prompts.values())).cuda()).float(), dim=-1)
        for batch, classes in loader:
            features = F.normalize(model.encode_image(batch.cuda(non_blocking=True)).float(), dim=-1)
            values.extend((100 * (features * text[classes.cuda()]).sum(dim=-1)).cpu().tolist())
    assert len(values) == len(images)
    return values


def means(records):
    summary = {}
    for metric in METRICS:
        values = [row[metric] for row in records if row[metric] is not None]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Nonfinite {metric}")
        summary[metric] = dict(n=len(values), mean=math.fsum(values) / len(values) if values else None)
    return summary


def write_scores(path, records):
    temporary = path.with_suffix(".pending")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def score(images_folder, folder, receipt, rows, prompts, smoke, shard):
    import torch

    csv_path = folder / "per_image.csv"
    summary_path = folder / "summary.json"
    if summary_path.exists():
        existing = read(summary_path)
        if (existing["checkpoint_sha256"] != receipt["checkpoint_sha256"] or existing["n"] != len(rows) or
                existing["manifest_sha256"] != MANIFEST_SHA or existing["shard"] != shard or
                existing["per_image_sha256"] != sha(csv_path) or
                existing["render_sha256"] != sha(folder / "render.json")):
            raise ValueError("Existing scoring receipt differs")
        return
    assert torch.cuda.device_count() == 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    for asset, expected in ASSETS.items():
        if sha(asset) != expected:
            raise ValueError(f"Scoring asset differs: {asset}")
    sys.path[:0] = [str(SCORE_CS_SOURCE), str(SCORER)]
    render_record = folder / "render.json"
    checkpoint = receipt["checkpoint_sha256"]
    render_facts = read(render_record)
    assert render_facts["n"] == len(rows) and render_facts["checkpoint_sha256"] == checkpoint
    images, latents, pairs = {}, {}, []
    for row in rows:
        png, meta = paths(images_folder, row)
        source = read(meta)
        expected = expected_image(row, checkpoint)
        if any(value != source[key] for key, value in expected.items()) or sha(png) != source["png_sha256"]:
            raise ValueError(f"Scoring PNG or registration differs: {png}")
        key = (row["category"], row["id"])
        images[key] = (png, source["png_sha256"])
        latents[key] = source["initial_latent_sha256"]
        pairs.append(dict(category=row["category"], product_id=row["id"], gen_path=str(png),
                          photo_path=row["target"], sketch_path=row["sketch"], swatch_path=row["swatch"]))
    paired = paired_scores(pairs)
    scores = clip_scores(images, prompts)
    records = []
    for (category, uid), geometry, cs in zip(images, paired, scores):
        if not -100 <= cs <= 100:
            raise ValueError(f"Invalid CS for {category}/{uid}: {cs}")
        records.append(dict(category=category, product_id=uid, generated_sha256=images[category, uid][1],
                            initial_latent_sha256=latents[category, uid], **geometry, cs_x100=cs))
    summary = means(records)
    counts = Counter(row["category"] for row in records)
    assert len(records) == len(rows) and counts == Counter(row["category"] for row in rows)
    write_scores(csv_path, records)
    write(summary_path, dict(
        arm=receipt["arm"], smoke=smoke, epochs=receipt["epochs"], checkpoint_sha256=checkpoint,
        evaluation="smoke" if smoke else "official_four_garment_categories_shard",
        shard=shard, n=len(records), counts_by_category=dict(counts),
        per_product_metrics=summary,
        per_category={category: means([row for row in records if row["category"] == category]) for category in counts},
        manifest_sha256=MANIFEST_SHA, population_sha256=PRODUCTS, per_image_sha256=sha(csv_path),
        render_sha256=sha(render_record), score_assets={path.name: digest for path, digest in ASSETS.items()},
        cs_protocol=dict(model="OpenAI CLIP ViT-B/32", function="100 * cosine", prompts=prompts),
        precision="FP32; TF32 disabled", gpu=torch.cuda.get_device_name(0), node=socket.gethostname(),
        versions={name: version(name) for name in ("torch", "torchvision", "Pillow", "scikit-image", "lpips")},
        revision=revision(), job_id=os.environ.get("SLURM_JOB_ID"),
    ))
    print("SCORED", receipt["arm"], len(records), json.dumps(summary), flush=True)


def merge(folder, receipt, rows, prompts):
    records, stages, render_parts = {}, [], []
    for shard in range(SHARDS):
        part = folder / f"shard-{shard}"
        summary = read(part / "summary.json")
        render_info = read(part / "render.json")
        csv_path = part / "per_image.csv"
        expected = [(row["category"], row["id"]) for row in rows[shard::SHARDS]]
        with csv_path.open(newline="", encoding="utf-8") as stream:
            data = list(csv.DictReader(stream))
        if (summary["arm"] != receipt["arm"] or summary["smoke"] or summary["shard"] != shard or
                summary["cs_protocol"]["prompts"] != prompts or
                summary["checkpoint_sha256"] != receipt["checkpoint_sha256"] or summary["n"] != len(expected) or
                render_info["checkpoint_sha256"] != receipt["checkpoint_sha256"] or render_info["shard"] != shard or
                summary["manifest_sha256"] != MANIFEST_SHA or summary["per_image_sha256"] != sha(csv_path) or
                summary["render_sha256"] != sha(part / "render.json") or
                [(row["category"], row["product_id"]) for row in data] != expected):
            raise ValueError(f"Invalid evaluation shard: {part}")
        for key, row in zip(expected, data):
            records[key] = dict(row, **{name: float(row[name]) if row[name] else None for name in METRICS})
        stages.append(summary)
        render_parts.append(render_info)
    records = [records[row["category"], row["id"]] for row in rows]
    assert Counter(row["category"] for row in records) == COUNTS
    assert all(row["cs_x100"] is not None and row["lpips"] is not None for row in records)

    csv_path, render_path = folder / "per_image.csv", folder / "render.json"
    write_scores(csv_path, records)
    job = os.environ.get("SLURM_JOB_ID")
    settings = {key: value for key, value in render_parts[0].items() if key not in ("shard", "n", "job_id")}
    write(render_path, dict(settings, n=len(records), job_id=job, shards=render_parts))
    result = {key: value for key, value in stages[0].items() if key not in ("shard", "gpu")}
    metrics = means(records)
    write(folder / "summary.json", dict(
        result, evaluation="official_four_garment_categories", n=len(records), counts_by_category=COUNTS,
        per_product_metrics=metrics,
        per_category={category: means([row for row in records if row["category"] == category]) for category in COUNTS},
        gpu_count=SHARDS, shard_gpus=[stage["gpu"] for stage in stages],
        per_image_sha256=sha(csv_path), render_sha256=sha(render_path), job_id=job,
        initial_latents_sha256=hashlib.sha256("".join(row["initial_latent_sha256"] for row in records).encode()).hexdigest(),
    ))
    print("FULL SCORES", receipt["arm"], len(records), json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "render", "score", "merge"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--shard", type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.stage == "check":
        precheck()
        return
    if not args.arm:
        parser.error("--arm is required")
    if args.smoke and (args.stage == "merge" or args.shard is not None):
        parser.error("The smoke test uses one unsharded GPU")
    if not args.smoke and args.stage != "merge" and args.shard is None:
        parser.error("Formal rendering and scoring require a shard index")
    rows, prompts = registered()
    if args.smoke:
        rows = [next(row for row in rows if row["category"] == category) for category in prompts]
    model, receipt = checked_checkpoint(args.root, args.arm, args.smoke)
    folder = args.root / ("smoke_eval" if args.smoke else "evaluation") / args.arm
    if args.stage == "merge":
        merge(folder, receipt, rows, prompts)
        return
    part = folder
    if args.shard is not None:
        part = folder / f"shard-{args.shard}"
        rows = rows[args.shard::SHARDS]
    if args.stage == "render":
        render(folder, part, model, receipt, rows, args.shard)
    else:
        score(folder, part, receipt, rows, prompts, args.smoke, args.shard)


if __name__ == "__main__":
    main()
