"""Validate Uni-ControlNet release and one BF conditioning sample on a CPU node."""
import argparse
import json
import os
from pathlib import Path

import torch

from model import (RELEASE_SHA, REVISION, SwatchEncoder, file_hash, load_generator,
                   records, save, sketch_tensor)


@torch.no_grad()
def validate(args):
    torch.set_num_threads(args.threads)
    if file_hash(args.weights) != RELEASE_SHA:
        raise ValueError("Wrong Uni-ControlNet release SHA-256")
    rows = records(args.manifest, training=False)
    row = rows[0]
    model = load_generator(args, "uni", device="cpu")
    encoder = SwatchEncoder(args, device="cpu")
    embedding = encoder([row["swatch"]])
    if embedding.shape != (1, 768) or not embedding.isfinite().all() or embedding.norm() == 0:
        raise ValueError("Swatch produced invalid CLIP features")
    style = model.global_adapter(embedding)
    text = model.get_learned_conditioning([row["text"]])
    sketch = sketch_tensor(row["sketch"], args.sketch_polarity == "dark-on-light")
    if text.shape != (1, 77, 768) or not text.isfinite().all():
        raise ValueError("Invalid SD1.5 text encoding")
    if style.ndim != 3 or style.size(0) != 1 or style.size(-1) != 768 or not style.isfinite().all():
        raise ValueError("Invalid output from the Uni global adapter")
    if sketch.shape != (21, 512, 384) or torch.any(sketch[:9]) or torch.any(sketch[12:]):
        raise ValueError("Invalid local-condition slots")
    if sketch[9].amax() <= sketch[9].amin():
        raise ValueError("The first product has no measurable sketch contrast")
    result = dict(
        status="passed", device="cpu", training_updates=0, upstream_commit=REVISION,
        uni_release_sha256=RELEASE_SHA, manifest_sha256=file_hash(args.manifest),
        category=row["category"], product_id=row["id"], records=len(rows),
        swatch_sha256=file_hash(row["swatch"]), sketch_sha256=file_hash(row["sketch"]),
        swatch_embedding_shape=list(embedding.shape), swatch_embedding_norm=float(embedding.norm()),
        style_tokens_shape=list(style.shape), text_shape=list(text.shape),
        sketch_shape_chw=list(sketch.shape), torch_version=str(torch.__version__),
        local_adapter_parameters=sum(p.numel() for p in model.local_adapter.parameters()),
        global_adapter_parameters=sum(p.numel() for p in model.global_adapter.parameters()),
    )
    report = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        save(args.output, lambda tmp: tmp.write_text(report + "\n", encoding="utf-8"))
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("upstream", "weights", "clip", "manifest"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--processor", type=Path)
    parser.add_argument("--output", type=Path, help="Write the verification JSON here")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    parser.add_argument("--sketch-polarity", choices=["dark-on-light", "light-on-dark"],
                        default="dark-on-light")
    validate(parser.parse_args())
