"""Build paired BF manifests from the registered training and official test lists."""
import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath


FOUR = {"top": 5307, "outwear": 2832, "pants": 2531, "dress": 2531}
FIVE = dict(FOUR, bag=4801)
PROMPT = {
    "top": "A product photo of a top.",
    "outwear": "A product photo of an outer garment.",
    "pants": "A product photo of a pair of trousers.",
    "dress": "A product photo of a dress.",
    "bag": "A product photo of a bag.",
}
TRAIN_HASH = "bbbdc97a52b6dd2e4b793cd720e5db0c9641efef2a2633b0d527b54c586b7d12"
FOUR_HASH = "e08bbb272f77f351973320e4cde5bbee5828f9c37cacfb381835398ff66edb3c"
ROLES = {"sketch": "sketch", "swatch": "texture", "target": "cloth"}


def stable_write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing manifest differs: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    try:
        os.link(f.name, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise
    finally:
        Path(f.name).unlink()


def checked_read(path, digest=None):
    data = path.read_bytes()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected registered manifest: {path}")
    return data.decode("utf-8-sig")


def seed_for(uid):
    return int(hashlib.sha256(("garment_test32_seed/" + uid).encode()).hexdigest()[:8], 16) % 2**31


def encode(records):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()


def resolved_file(root, relative, parent, uid):
    rel = PurePosixPath(relative)
    if rel.parent != PurePosixPath(parent) or rel.stem != uid:
        raise ValueError(f"Image does not match {uid} in {parent}: {relative}")
    p = root.joinpath(*rel.parts)
    if not p.is_file():
        raise FileNotFoundError(p)
    return str(p)


def run(a):
    train = json.loads(checked_read(a.train, TRAIN_HASH))
    official = [json.loads(line) for line in checked_read(a.four, FOUR_HASH).splitlines()]
    five = json.loads(checked_read(a.five))
    registered = {r["sample_id"]: r for r in official}
    if len(registered) != sum(FOUR.values()) or len(train) != 45384:
        raise ValueError("Training or four-category manifest length changed")
    training = []
    for row in train:
        uid = PurePosixPath(row["cloth"]).stem
        item = dict(id=uid, category="UNKNOWN", text=row["caption"], seed=seed_for(uid))
        for key, role in ROLES.items():
            item[key] = resolved_file(a.train_root.resolve(), row[role], role, uid)
        training.append(item)
    testing = []
    seen = set()
    for row in five:
        split, cat, uid = PurePosixPath(row["sample_id"]).parts
        if split != "test" or cat not in FIVE or uid in seen:
            raise ValueError(f"Invalid test item: {row['sample_id']}")
        seen.add(uid)
        if cat in FOUR:
            other = registered.pop(row["sample_id"])
            if any(other[k] != row[k] for k in ROLES.values()):
                raise ValueError(f"Four/five-category condition mismatch: {uid}")
        root = a.bag_root if cat == "bag" else a.four_root
        item = dict(id=uid, category=cat, text=PROMPT[cat], seed=seed_for(uid))
        for key, role in ROLES.items():
            folder = "gt" if role == "cloth" else role
            item[key] = resolved_file(root.resolve(), row[role], f"test/{cat}/{folder}", uid)
        testing.append(item)
    counts = Counter(i["category"] for i in testing)
    if registered or counts != FIVE:
        raise ValueError(f"Test coverage differs: {counts}")
    a.output.mkdir(parents=True, exist_ok=True)
    examples = [next(r for r in testing if r["category"] == cat) for cat in FIVE]
    signatures = {}
    for name, rows in (("train", training), ("test", testing), ("smoke_train", training[:16]),
                       ("smoke_test", examples)):
        payload = encode(rows)
        stable_write(a.output / (name + ".jsonl"), payload)
        signatures[name] = hashlib.sha256(payload).hexdigest()
    facts = dict(training=len(training), five=dict(counts), four=FOUR, sha256=signatures,
                 source_train=TRAIN_HASH, source_four=FOUR_HASH,
                 source_five=hashlib.sha256(a.five.read_bytes()).hexdigest(),
                 class_prompts=PROMPT)
    stable_write(a.output / "registration.json", (json.dumps(facts, indent=2) + "\n").encode())
    print(json.dumps(facts))


if __name__ == "__main__":
    home = Path.home()
    parser = argparse.ArgumentParser(description=__doc__)
    default = {
        "train": home / "Mymodel/output_eval/e1_bfm_continue20_20261121/training_manifest.json",
        "four": home / "BF-Fashion-/eval_output/existing_metrics_20261127_y8OWMr/official_inputs.jsonl",
        "five": home / "Mymodel/data/processed/bf_full_audit_v1/test_clean.json",
        "train-root": home / "datasets/BF/training", "four-root": home / "datasets/BF",
        "bag-root": home / "datasets/old/BF",
        "output": home / "BF-ControlNet-Sketch/manifests",
    }
    for key, value in default.items():
        parser.add_argument("--" + key, type=Path, default=value)
    run(parser.parse_args())
