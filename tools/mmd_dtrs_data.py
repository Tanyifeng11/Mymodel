"""Adapt the audited MMDGarment split to the MyModel training dataset."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from eval.eval_utils import sketch_to_garment_mask
from garment_mask_utils import mask_backend_info
from tools.e2_fft_experiment import read, sha, write


SIZE = (384, 512)
SPLITS = {"train": ("train.json", "train", 5099, 4415),
          "select": ("select.json", "train", 567, 482),
          "heldout": ("test_heldout.json", "test", 1059, 1018)}


def frozen_write(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing run manifest differs: {path}")
    else:
        write(path, value)


def audit_splits(audit):
    by_split, seen_ids, seen_groups = {}, set(), set()
    for name, (filename, source, size, group_count) in SPLITS.items():
        rows = read(audit / filename)
        ids = {row["id"] for row in rows}
        groups = {row["group"] for row in rows}
        if len(rows) != size or len(ids) != size or len(groups) != group_count:
            raise ValueError(f"Unexpected audited split size: {name}")
        if ids & seen_ids or groups & seen_groups:
            raise ValueError(f"Product overlap in audited split: {name}")
        if any(row["source_split"] != source or not row["id"].isdecimal() for row in rows):
            raise ValueError(f"Unexpected source split: {name}")
        seen_ids.update(ids)
        seen_groups.update(groups)
        by_split[name] = rows
    return by_split


def convert(data, out, rows, name):
    converted, masks = [], []
    for index, row in enumerate(rows, 1):
        key = row["id"]
        if not row["caption"].strip():
            raise ValueError(f"Empty caption: {name}/{key}")
        paths = {role: Path(row["paths"][role]) for role in ("cloth", "sketch", "texture", "text")}
        for role, relative in paths.items():
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != row["source_split"]:
                raise ValueError(f"Invalid {role} path: {name}/{key}")
            if sha(data / relative) != row["file_sha256"][role]:
                raise ValueError(f"Changed {role}: {name}/{key}")
        with Image.open(data / paths["sketch"]) as sketch:
            mask, info = sketch_to_garment_mask(sketch.convert("RGB"), SIZE, return_info=True)
        if mask is None or not mask.any():
            raise ValueError(f"Empty sketch mask: {name}/{key}")
        path = out / "masks" / name / f"{key}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        Image.fromarray(mask.astype(np.uint8) * 255).save(temporary, format="PNG")
        temporary.replace(path)
        converted.append(dict(id=key, group=row["group"], cloth=paths["cloth"].as_posix(),
                              sketch=paths["sketch"].as_posix(), texture=paths["texture"].as_posix(),
                              caption=row["caption"], mask=str(path), file_sha256=row["file_sha256"]))
        masks.append(dict(id=key, area=float(mask.mean()), source=info["mask_source"],
                          low_confidence=bool(info["mask_low_confidence"]), sha256=sha(path)))
        if index % 500 == 0:
            print("MMD_PREPARE", name, index, len(rows), flush=True)
    frozen_write(out / f"{name}.json", converted)
    frozen_write(out / f"{name}_masks.json", masks)
    return dict(samples=len(rows), sources=Counter(r["source"] for r in masks),
                low_confidence=sum(r["low_confidence"] for r in masks))


def prepare(data, audit, out):
    by_split = audit_splits(audit)
    contract = dict(
        data=str(data), mask=mask_backend_info(), resolution=list(SIZE),
        manifests={name: sha(audit / config[0]) for name, config in SPLITS.items()},
        splits={name: len(rows) for name, rows in by_split.items()}, generator="DTRS",
        seed=42,
    )
    frozen_write(out / "data_protocol.json", contract)
    if (out / "ready.json").exists():
        for name in ("train", "select"):
            if sha(out / f"{name}.json") != read(out / "ready.json")[name]["sha256"]:
                raise ValueError(f"Prepared manifest changed: {name}")
        return
    summaries = {}
    for name in ("train", "select"):
        summaries[name] = convert(data, out, by_split[name], name)
        summaries[name]["sha256"] = sha(out / f"{name}.json")
    frozen_write(out / "ready.json", summaries)
    print("MMD_DATA_READY", summaries, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "audit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.data.resolve(), args.audit.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
