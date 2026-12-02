"""Bind the original E2 B outputs to the same official garment panel as the external baselines."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import tarfile
from types import SimpleNamespace

from score import as_json, json_out, read_records, sha


EXTRA = {("outwear", "3028226"), ("outwear", "8003188")}
BASE = "292ade058ed8db056ce4d1f01b36e05b07c60935f73783586ca84398d729692a"
SINGLE_HEAD = "8888cc9ceed928cc1e268cf81ac2b3948a8858275e1d1e7d6531592805fed241"
SINGLE_MANIFEST = "f855015e1e6d847eeb75b2a00315b43ce3c49462db699748695436cdc09c7150"
SINGLE_TRUTH = "8870eab572a19a62f1fcab172451dcb0062dcb66b3fbdf4fee27fd492afeb546"
QUAD_PROTOCOL = "fa41cb156a20aec62c49e67f7621fb7a2953c73c875bce7900eff3478764f6f1"
QUAD_ROWS = "e3173a77743471a7a6d915a463bf2e23188447119b55e15890f42b7fbac82ebb"
FOLDERS = {"dress": "连衣裙", "outwear": "外套", "pants": "裤装", "top": "上衣"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def checked_json(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Original evaluation receipt changed: {path}")
    return read(path)


def single_source(source, inputs):
    manifest = checked_json(inputs / "manifest.json", SINGLE_MANIFEST)
    truth = checked_json(inputs / "gt_manifest.json", SINGLE_TRUTH)
    targets = {(r["category"], r["case_id"]): r["gt_sha256"] for r in truth}
    index = {(r["category"], r["case_id"]): r for r in manifest}
    if len(index) != len(manifest) or set(index) != set(targets):
        raise ValueError("Inconsistent single-head input or truth registration")
    outputs = {}
    prompt_variants = {}
    for shard in sorted((source / "shards").glob("shard_*.tar")):
        with tarfile.open(shard) as archive:
            result = json.load(archive.extractfile("manifest.json"))
        if (result["base_sha256"] != BASE or result["checkpoint_sha256"] != SINGLE_HEAD or
                result["manifest_sha256"] != SINGLE_MANIFEST or result["arm"] != "on" or
                result["total"] != len(index) or result["GT_used_in_inference"]):
            raise ValueError(f"Different generator or archive manifest: {shard}")
        for item in result["rows"]:
            k = item["category"], item["case_id"]
            initial = index[k]
            if k in outputs or any(item[name] != initial[name] for name in
                                  ("category", "case_id", "prompt", "seed", "sketch_sha256", "reference_sha256")):
                raise ValueError(f"Changed original single-head conditions: {k}")
            path = source / "本地结果/生成图像" / FOLDERS[k[0]] / (k[1] + ".png")
            outputs[k] = (path, item["on_sha256"], dict(
                sketch=initial["sketch_source_sha256"], swatch=initial["reference_source_sha256"], target=targets[k]))
            prompt_variants[k] = initial["prompt"]
    if set(outputs) != set(index):
        raise ValueError("Single-head output archive is incomplete")
    facts = dict(base_sha256=BASE, single_head_sha256=SINGLE_HEAD, training_updates_for_head=960,
                 source_manifest_sha256=SINGLE_MANIFEST, ground_truth_manifest_sha256=SINGLE_TRUTH,
                 source_evaluation=str(source / "scoring/quality.json"), render_job="AutoDL RTX 5090, 2026-11-28")
    return outputs, facts, prompt_variants


def quad_source(source, arm):
    protocol = checked_json(source / "protocol.json", QUAD_PROTOCOL)
    rows = checked_json(source / "per_pair.json", QUAD_ROWS)
    result = read(source / "result.json")
    if protocol["base_sha256"] != BASE or str(result["job_id"]) != "128443" or result["pairs"] != len(rows):
        raise ValueError("The B-off/four-image records do not correspond to job 128443")
    image_dir, field = ("off", "off") if arm == "off" else ("four_image_sketch_kv", "on")
    outputs = {}
    for row in rows:
        split, category, uid = row["sample_id"].split("/")
        k = category, uid
        if split != "test" or k in outputs or row["case_id"] != f"{category}_{uid}":
            raise ValueError(f"Invalid 128443 product: {row['sample_id']}")
        receipt = read(source / "rendered" / (row["case_id"] + ".json"))
        if (receipt["case_id"] != row["case_id"] or receipt["protocol_sha256"] != QUAD_PROTOCOL or
                receipt["pngs"][field] != row["pngs"][field]):
            raise ValueError(f"128443 rendering receipt differs: {k}")
        input_sha = receipt["input_sha256"]
        path = source / "images" / image_dir / (row["case_id"] + ".png")
        outputs[k] = (path, row["pngs"][field],
                      dict(sketch=input_sha["sketch"], swatch=input_sha["texture"], target=input_sha["gt"]))
    facts = dict(base_sha256=BASE, render_job="128443", source_protocol_sha256=QUAD_PROTOCOL,
                 source_per_pair_sha256=QUAD_ROWS, source_evaluation=str(source / "result.json"))
    if arm == "four":
        facts.update(heads=protocol["heads"], retention=protocol["retention"])
    return outputs, facts, None


def prepare(args):
    records, population = read_records(SimpleNamespace(manifest=args.manifest, images=args.output / "images", smoke=False))
    canonical = {(r["category"], r["product_id"]) for r in records}
    if args.arm == "single":
        outputs, facts, captions = single_source(args.source, args.single_inputs)
    else:
        outputs, facts, captions = quad_source(args.source, args.arm)
    if set(outputs) != canonical | EXTRA:
        raise ValueError("Archive must contain exactly the registered garment list plus the two historical outerwear IDs")
    official_prompts = read(args.manifest.parent / "registration_four.json")["class_prompts"]
    changed_inputs = defaultdict(list)
    image_digests = []
    for count, row in enumerate(records, 1):
        category, uid = k = row["category"], row["product_id"]
        origin, expected, inputs = outputs[k]
        if sha(origin) != expected:
            raise ValueError(f"Existing PNG does not match the original rendering receipt: {k}")
        for kind, canonical_field in (("target", "photo"), ("swatch", "swatch"), ("sketch", "sketch")):
            if sha(row[canonical_field + "_path"]) == inputs[kind]:
                continue
            if kind in ("sketch", "swatch"):
                changed_inputs[kind].append(k)
            else:
                raise ValueError(f"Archived render has a different paired {kind}: {k}")
        target = Path(row["gen_path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            if os.name == "nt":
                os.link(origin, target)
            else:
                target.symlink_to(origin.resolve())
        if not target.samefile(origin) and sha(target) != expected:
            raise ValueError(f"Unexpected staged PNG: {target}")
        image_digests.append(expected)
        if count % 1000 == 0 or count == len(records):
            print(f"{args.arm}: verified {count}/{len(records)} archived PNGs and paired inputs", flush=True)
    audit = dict(facts, arm=args.arm, n=len(records), prior_n=len(outputs),
                 excluded=[list(key) for key in sorted(EXTRA)], population_sha256=population,
                 manifest_sha256=sha(args.manifest), paired_truth_matches=len(records),
                 different_render_inputs={kind: dict(n=len(changed_inputs[kind]), examples=changed_inputs[kind][:10])
                                          for kind in ("sketch", "swatch")},
                 rendered_prompt_matches_category_n=(sum(captions[k] == official_prompts[k[0]] for k in canonical)
                                                    if captions is not None else None),
                 generated_sha256=hashlib.sha256("".join(image_digests).encode()).hexdigest())
    json_out(args.output / "archive_alignment.json", audit)
    print(as_json(audit), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("single", "off", "four"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-inputs", type=Path)
    args = parser.parse_args()
    if args.arm == "single" and args.single_inputs is None:
        parser.error("--single-inputs is required for the single-head archive")
    prepare(args)


if __name__ == "__main__":
    main()
