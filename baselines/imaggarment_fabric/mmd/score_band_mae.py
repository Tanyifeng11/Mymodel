from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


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
