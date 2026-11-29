"""Validate Uni-ControlNet release and one BF conditioning sample on a CPU node."""
import argparse
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import ImageOps

from model import (RELEASE_SHA, RESIZE, REVISION, SIZE, SKETCH_SLOT_POLARITY, SwatchEncoder,
                   file_hash, load_generator, records, rgb, save, sketch_tensor)


def check_sketch(path, source_polarity):
    original = rgb(path).convert("L").resize(SIZE, RESIZE)
    raw = torch.from_numpy(np.array(original)).float().div_(255)
    expected = raw if source_polarity == "dark-on-light" else 1 - raw
    sketch = sketch_tensor(path, source_polarity)
    if (tuple(sketch.shape) != (21, SIZE[1], SIZE[0]) or torch.any(sketch[:9]) or torch.any(sketch[12:])
            or not torch.allclose(sketch[9:12], expected.expand(3, -1, -1), atol=1e-6, rtol=0)):
        raise ValueError("Sketch must occupy only channels 9:12, with dark lines on a light background")
    ink, paper = expected < 0.25, expected > 0.75
    if not ink.any() or not paper.any():
        raise ValueError("The preflight sample must contain measurable dark ink and light paper")
    # Encode the exact same outline using the other file convention without touching the source image.
    other_polarity = "light-on-dark" if source_polarity == "dark-on-light" else "dark-on-light"
    with io.BytesIO() as buf:
        ImageOps.invert(original).save(buf, format="PNG")
        buf.seek(0)
        alternate = sketch_tensor(buf, other_polarity)
    error = float((alternate - sketch).abs().max())
    if error > 1e-6:
        raise ValueError("Opposite source polarities do not produce the same registered sketch")
    return dict(sketch_shape_chw=list(sketch.shape), sketch_input_polarity=source_polarity,
                sketch_adapter_polarity=SKETCH_SLOT_POLARITY, ink_pixels=int(ink.sum()), paper_pixels=int(paper.sum()),
                raw_mean=float(raw.mean()), adapter_mean=float(sketch[9].mean()), inverted_mean=float(1-sketch[9].mean()),
                adapter_ink_mean=float(sketch[9][ink].mean()), adapter_paper_mean=float(sketch[9][paper].mean()),
                equivalent_input_max_abs_difference=error)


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
    sketch_check = check_sketch(row["sketch"], args.sketch_polarity)
    if text.shape != (1, 77, 768) or not text.isfinite().all():
        raise ValueError("Invalid SD1.5 text encoding")
    if style.shape != (1, 4, 768) or not style.isfinite().all():
        raise ValueError("Invalid output from the Uni global adapter")
    result = dict(
        status="passed", device="cpu", training_updates=0, upstream_commit=REVISION,
        uni_release_sha256=RELEASE_SHA, manifest_sha256=file_hash(args.manifest),
        category=row["category"], product_id=row["id"], records=len(rows),
        swatch_sha256=file_hash(row["swatch"]), sketch_sha256=file_hash(row["sketch"]),
        swatch_embedding_shape=list(embedding.shape), swatch_embedding_norm=float(embedding.norm()),
        style_tokens_shape=list(style.shape), text_shape=list(text.shape),
        **sketch_check, torch_version=str(torch.__version__),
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
