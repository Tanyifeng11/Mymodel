"""Pack one finished BF run or verify its transfer volumes on Linux and Windows."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import struct
import tarfile
import tempfile
from collections import Counter
from pathlib import Path, PurePosixPath


MIB = 1024**2
LIMIT = 512 * MIB
PRODUCTS = "aef964c447574f7bb3cc040933f78a824a3c71d8d979ebc49b82a55cd4c5fd0f"
COUNTS = {"dress": 2531, "outwear": 2832, "pants": 2531, "top": 5307}
METRICS = ("tcf_lab", "contour_f1", "silhouette_iou", "lpips", "leak")
MODELS = {
    "controlnet": ("BF-ControlNet-Sketch", "ControlNet (Sketch)",
                   ["single/final/config.json", "single/final/diffusion_pytorch_model.safetensors",
                    "single/final/state.json"], ["single/protocol.json"]),
    "unicontrolnet": ("BF-Uni-ControlNet", "Uni-ControlNet",
                      ["local/adapter.pt", "global/adapter.pt"], ["local/protocol.json", "global/protocol.json"]),
    "t2iadapter": ("BF-T2I-Adapter", "T2I-Adapter (Sketch + Style)",
                   ["sketch/adapter-final.pt", "style/adapter-final.pt"],
                   ["sketch/training.json", "sketch/progress.json", "style/training.json", "style/progress.json"]),
}
GROUPS = ("weights", "training", "images-and-scores")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_image_index(path, registered):
    """Read archive image paths and optional SHA-256 receipts keyed by official garment ID."""
    images = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = row["category"], row["product_id"]
            image = Path(row["gen_path"])
            digest = row.get("generated_sha256") or row.get("gen_sha256") or None
            if (key not in registered or key in images or not image.is_absolute() or
                    (digest and (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)))):
                raise ValueError(f"Unexpected archive image index row: {path} {key}")
            images[key] = image, digest
    if not images:
        raise ValueError(f"Empty image index: {path}")
    return images


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")


def hash_stream(stream, sink=None):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(MIB), b""):
        h.update(block)
        if sink is not None:
            sink.write(block)
    return h.hexdigest()


def sha(path):
    with path.open("rb") as stream:
        return hash_stream(stream)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def public_rel(name):
    # Accept portable regular-file paths only, including on Windows.
    p = PurePosixPath(name)
    require(bool(p.parts) and not p.is_absolute() and p.as_posix() == name and
            ".." not in p.parts and not any(c in name for c in '\\:\0'), f"Unsafe archive path {name!r}")
    return p


def require_file(run, relative):
    path = run.joinpath(*public_rel(relative).parts)
    require(path.is_file() and path.resolve() == path and path.stat().st_size > 0,
            f"Missing, empty, or linked run artifact: {path}")
    return path


def image_shape(path):
    with path.open("rb") as stream:
        head = stream.read(29)
    require(head[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" and
            head[16:26] == struct.pack(">IIBB", 384, 512, 8, 2),
            f"Expected an 8-bit RGB 384x512 PNG: {path}")


def gather(run, model):
    _, label, weights, configs = MODELS[model]
    result = {}
    for group, names in (("weights", weights), ("training", configs)):
        result[group] = ["train/" + n for n in names]
        for name in result[group]:
            require_file(run, name)
    if model == "controlnet":
        require(read_json(run / "train/single/final/state.json")["step"] == 28365,
                "ControlNet final training update differs")
    for name in configs:
        state = read_json(run / "train" / name)
        expected = 28365 if model == "controlnet" else (14183 if name.split("/")[0] in ("sketch", "local") else 14182)
        require(state["updates"] == expected and ("update" not in state or state["update"] == expected),
                f"Unexpected training budget in {name}")
    # Only regular text logs from this run. Training manifests, source photos,
    # intermediate optimizers, global caches and model repositories are outside the allowlist.
    logs = sorted(p.relative_to(run).as_posix() for p in (run / "logs").rglob("*")
                  if p.is_file() and p.suffix.lower() in (".out", ".err", ".log", ".txt", ".jsonl")
                  and p.stat().st_size)
    result["training"].extend(logs)
    base = "scores/"
    files = [base + k for k in ("features.npz", "per_image.csv", "protocol.json", "summary.json", "registration_four.json")]
    for name in files:
        require_file(run, name)
    summary = read_json(run / "scores/summary.json")
    protocol = read_json(run / "scores/protocol.json")
    registered = read_json(run / "scores/registration_four.json")
    require(registered["population_sha256"] == PRODUCTS and registered["four"] == COUNTS and
            registered["source_four"] == "e08bbb272f77f351973320e4cde5bbee5828f9c37cacfb381835398ff66edb3c" and
            registered["sha256"]["test_four"] == protocol["manifest_sha256"],
            "Score manifest differs from the registered four-category conditions")
    require(summary["model"] == protocol["model"] == label and
            summary["scope"] == "official_four_garment_categories" and protocol["smoke"] is False and
            set(summary["panels"]) == {"four_garment_categories"} and
            protocol["population_sha256"] == PRODUCTS, "Score result is not the registered formal experiment")
    hashed = {base + "registration_four.json": protocol["registration_four_sha256"]}
    for name, key in (("features.npz", "features_sha256"), ("per_image.csv", "per_image_sha256"),
                      ("protocol.json", "protocol_sha256")):
        hashed[base + name] = summary[key]
    image_root = run / "images"
    csv_path = run / "scores/per_image.csv"
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keys = [r["category"] + "/" + r["product_id"] for r in rows]
    population = hashlib.sha256(("\n".join(sorted(keys)) + "\n").encode()).hexdigest()
    require(population == PRODUCTS, "Per-image score IDs differ from the registered four-category test")
    scores = summary["panels"]["four_garment_categories"]
    ranks = summary["scoring_ranks"]
    workers = protocol["feature_workers"]
    require(workers in (1, 4) and summary["distribution_rank"] == 0 and
            sorted((r["rank"], r["device"]) for r in ranks) == [(i, f"cuda:{i}") for i in range(workers)] and
            all(r["n"] > 0 and r["freshly_extracted"] + r["reused"] == r["n"] for r in ranks) and
            sum(r["n"] for r in ranks) == len(rows), "Scoring worker receipts differ from registered products")
    require(len(rows) == sum(COUNTS.values()) == scores["n"] == scores["fid_n"] == scores["kid_n"]
            and scores["counts_by_category"] == COUNTS and math.isfinite(scores["fid"]) and
            math.isfinite(scores["kid_unscaled"]), "Incomplete distribution metrics")
    for metric in METRICS:
        valid = [float(r[metric]) for r in rows if r[metric] != ""]
        reported = scores["per_product_metrics"][metric]
        require(all(map(math.isfinite, valid)) and len(valid) == reported["n"] and
                (math.isclose(math.fsum(valid)/len(valid), reported["mean"], rel_tol=1e-10, abs_tol=1e-12)
                 if valid else reported["mean"] is None), f"Metric mismatch: {metric}")
    for key, row in zip(keys, rows):
        digest = row["generated_sha256"]
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
                f"Missing scored PNG checksum: {key}")
        hashed["images/" + key + ".png"] = digest
    actual = {p.relative_to(image_root).as_posix() for p in image_root.rglob("*.png")}
    require(actual == {key + ".png" for key in keys}, "Generated image set differs from the 13,201 registered IDs")
    if model in ("controlnet", "unicontrolnet"):
        name = "images/" + ("inference_protocol.json" if model == "controlnet" else "protocol.json")
        gen_protocol = read_json(require_file(run, name))
        require(gen_protocol["manifest_sha256"] == protocol["manifest_sha256"],
                "Rendering and scoring used different test manifests")
        files.append(name)
        if model == "controlnet":
            hashed["train/single/final/diffusion_pytorch_model.safetensors"] = gen_protocol["control_sha256"]
        else:
            for branch in ("local", "global"):
                hashed[f"train/{branch}/adapter.pt"] = gen_protocol[branch + "_sha256"]
    for key in sorted(keys):
        name = "images/" + key + ".png"
        image_shape(require_file(run, name))
        files.append(name)
        if model in ("controlnet", "t2iadapter"):
            receipt = name[:-4] + ".json"
            meta = read_json(require_file(run, receipt))
            fields = meta if model == "controlnet" else meta["inputs"]
            require(fields["category"] + "/" + str(fields["id"]) == key, f"Wrong render receipt: {key}")
            require(hashed[name] == meta["image_sha256" if model == "controlnet" else "sha256"],
                    f"Generated image receipt differs from scored image: {key}")
            if model == "t2iadapter":
                require(fields["manifest"] == protocol["manifest_sha256"],
                        f"Rendering and scoring used different test manifests: {key}")
                for branch in ("sketch", "style"):
                    weight = f"train/{branch}/adapter-final.pt"
                    digest = fields[branch + "_checkpoint"]
                    require(hashed.setdefault(weight, digest) == digest, f"Inconsistent checkpoints: {key}")
            files.append(receipt)
    result["images-and-scores"] = files
    return result, hashed


class SplitWriter:
    def __init__(self, output, name, limit):
        self.output, self.name, self.limit = output, name, limit
        self.stream, self.parts = None, []

    def write(self, data):
        view = memoryview(data)
        while view:
            if self.stream is None:
                name = f"{self.name}.tar.gz.part{len(self.parts)+1:04d}"
                self.stream = (self.output / name).open("xb")
                self.parts.append(name)
            room = self.limit - self.stream.tell()
            n = self.stream.write(view[:room])
            view = view[n:]
            if self.stream.tell() == self.limit:
                self.close()
        return len(data)

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def pack(args):
    default = Path.home() / MODELS[args.model][0] / "run-20261129"
    run = (args.run or default).resolve(strict=True)
    dest = (args.output or (run.parent / ("transfer-" + run.name))).resolve()
    require(not dest.exists(), "Output exists; use verify or choose a new directory")
    require(1 <= args.part_mib <= 512, "Part size must be between 1 and 512 MiB")
    names, known = gather(run, args.model)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".packing-", dir=dest.parent))
    try:
        index = {"version": 1, "model": args.model, "run": run.name, "parts_limit_bytes": args.part_mib*MIB,
                 "groups": {}, "local_verify": "python archive_results.py verify <transfer-directory>"}
        for group in GROUPS:
            split = SplitWriter(tmp, group, args.part_mib*MIB)
            members = []
            try:
                with gzip.GzipFile(filename="", mode="wb", fileobj=split, compresslevel=1, mtime=0) as zipped:
                    with tarfile.open(mode="w|", fileobj=zipped) as archive:
                        for name in names[group]:
                            path = require_file(run, name)
                            info = tarfile.TarInfo(name)
                            info.size = path.stat().st_size
                            info.mode = 0o644
                            with path.open("rb") as stream:
                                reader = HashReader(stream)
                                archive.addfile(info, reader)
                                digest = reader.digest.hexdigest()
                            require(name not in known or digest == known[name], f"Source hash mismatch: {name}")
                            members.append({"path": name, "bytes": info.size, "sha256": digest})
            finally:
                split.close()
            index["groups"][group] = {"members": members, "parts": [
                {"path": name, "bytes": (tmp/name).stat().st_size, "sha256": sha(tmp/name)} for name in split.parts]}
            print(f"{group}: {len(members)} files, {len(split.parts)} volumes", flush=True)
        write_json(tmp / "transfer.json", index)
        (tmp / "transfer.sha256").write_text(sha(tmp/"transfer.json") + "  transfer.json\n", encoding="ascii")
        tmp.rename(dest)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    print(f'Local verification: python archive_results.py verify "{dest.name}"', flush=True)


class SplitReader:
    def __init__(self, files):
        self.files = iter(files)
        self.stream = None

    def read(self, size):
        chunks = []
        while size:
            if self.stream is None:
                path = next(self.files, None)
                if path is None:
                    break
                self.stream = path.open("rb")
            data = self.stream.read(size)
            if data:
                chunks.append(data)
                size -= len(data)
            else:
                self.close()
        return b"".join(chunks)

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


def verify(args):
    root = args.directory.resolve(strict=True)
    index = root / "transfer.json"
    require(sha(index) == (root/"transfer.sha256").read_text(encoding="ascii").split()[0],
            "Transfer manifest SHA-256 mismatch")
    manifest = read_json(index)
    require(manifest["version"] == 1 and set(manifest["groups"]) == set(GROUPS) and
            manifest["model"] in MODELS and 0 < manifest["parts_limit_bytes"] <= LIMIT, "Unknown transfer format")
    output = args.extract.resolve() if args.extract else None
    stage = None
    if output:
        require(not output.exists(), "Extraction destination must be new")
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".extracting-", dir=output.parent))
    seen = set()
    expected_volumes = set()
    try:
        for group in GROUPS:
            volumes, members = manifest["groups"][group]["parts"], manifest["groups"][group]["members"]
            require(bool(volumes) and bool(members), "Empty group")
            paths = []
            for n, part in enumerate(volumes, start=1):
                name = f"{group}.tar.gz.part{n:04d}"
                path = root / name
                require(part["path"] == name and path.is_file() and
                        0 < path.stat().st_size == part["bytes"] <= manifest["parts_limit_bytes"] and
                        sha(path) == part["sha256"], f"Volume verification failed: {name}")
                paths.append(path)
                expected_volumes.add(name)
            split = SplitReader(paths)
            try:
                with gzip.GzipFile(fileobj=split, mode="rb") as gz:
                    with tarfile.open(fileobj=gz, mode="r|") as archive:
                        count = 0
                        for item in archive:
                            require(count < len(members) and item.isfile(), "Unexpected archive entry")
                            spec = members[count]
                            rel = public_rel(item.name)
                            require(item.name not in seen and item.name == spec["path"] and
                                    item.size == spec["bytes"], f"Unexpected member: {item.name}")
                            seen.add(item.name)
                            with archive.extractfile(item) as source:
                                if stage:
                                    target = stage.joinpath(*rel.parts)
                                    target.parent.mkdir(parents=True, exist_ok=True)
                                    with target.open("xb") as sink:
                                        value = hash_stream(source, sink)
                                else:
                                    value = hash_stream(source)
                            require(value == spec["sha256"], f"Member SHA-256 mismatch: {item.name}")
                            count += 1
                    while gz.read(MIB):
                        pass  # Verify gzip end marker and CRC.
                require(count == len(members), "Missing archive entries")
            finally:
                split.close()
            print(f"Verified {group}: {count} files", flush=True)
        require({p.name for p in root.glob("*.tar.gz.part*")} == expected_volumes, "Unregistered archive volumes")
        if stage:
            stage.rename(output)
    finally:
        if stage and stage.exists():
            shutil.rmtree(stage)
    print(f"Verified {manifest['model']}: {len(seen)} artifacts", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_subparsers(dest="action", required=True)
    p = modes.add_parser("pack")
    p.add_argument("model", choices=sorted(MODELS))
    p.add_argument("--run", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--part-mib", type=int, default=512)
    v = modes.add_parser("verify")
    v.add_argument("directory", type=Path)
    v.add_argument("--extract", type=Path, help="Extract verified member files into a new directory")
    args = ap.parse_args()
    if args.action == "pack":
        pack(args)
    else:
        verify(args)


if __name__ == "__main__":
    main()
