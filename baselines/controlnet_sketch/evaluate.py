"""校验 100 轮权重和全量生成记录，复用 MMD 的九项指标。"""
import json

from ..imaggarment_fabric.mmd import manifest
from .model import (
    EFFECTIVE_BATCH, EPOCHS, LINEART_WEIGHTS, MODEL, TOTAL_UPDATES, WEIGHT_NAME,
    file_hash, seed_for,
)
from .prepare import MANIFESTS, RUN


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_generation():
    train_path = RUN / "train/protocol.json"
    final = RUN / "train/final"
    protocol = RUN / "images/inference_protocol.json"
    test_path = MANIFESTS / "test.json"
    train, state, render = map(read, (train_path, final/"state.json", protocol))
    expected = {
        "model": MODEL, "dataset": "MMDGarment", "epochs": EPOCHS, "updates": TOTAL_UPDATES,
        "world": 2, "effective_batch": EFFECTIVE_BATCH, "samples": manifest.EXPECTED["train"],
        "manifest_sha256": manifest.REFERENCE["train"]["manifest_sha256"],
    }
    if (any(train[k] != v for k, v in expected.items())
            or train["initialization"]["weights_sha256"] != LINEART_WEIGHTS
            or state["step"] != TOTAL_UPDATES
            or render["training_protocol_sha256"] != state["protocol"]
            or state["protocol"] != file_hash(train_path)
            or render["swatch_condition"]
            or render["control_sha256"] != file_hash(final/WEIGHT_NAME)
            or render["control_config_sha256"] != file_hash(final/"config.json")
            or render["manifest_sha256"] != file_hash(test_path)
            or render["manifest_sha256"] != manifest.REFERENCE["test"]["manifest_sha256"]):
        raise ValueError("测试必须使用本次 MMD 双卡训练 100 轮的最终权重")
    register = read(MANIFESTS/"splits.json")
    manifest.verify_register(register)
    overlap = set(register["test_targets_also_in_train"])
    source = read(test_path)
    render_id = file_hash(protocol)
    inputs = []
    for row in source:
        sid = row["id"]
        path = RUN/"images/MMDGarment"/(sid+".png")
        receipt = read(path.with_suffix(".json"))
        sketch = manifest.ROOT/row["sketch"]
        digest = file_hash(path)
        if (receipt["id"] != sid or receipt["protocol"] != render_id or receipt["text"] != row["caption"]
                or receipt["seed"] != seed_for(sid) or receipt["image_sha256"] != digest
                or receipt["sketch_sha256"] != file_hash(sketch)):
            raise ValueError("生成记录不符: " + sid)
        inputs.append(dict(product_id=sid, category="MMDGarment", gen_path=str(path),
                           photo_path=str(manifest.ROOT/row["cloth"]), sketch_path=str(sketch),
                           swatch_path=str(manifest.ROOT/row["texture"]), digest=digest))
    return source, inputs, overlap, protocol


def main():
    from ..imaggarment_fabric.mmd.evaluate import score_records

    source, inputs, overlap, protocol = verified_generation()
    score_records(source, inputs, overlap, output=RUN, model=MODEL, render_protocol=protocol,
                  training={"updates": TOTAL_UPDATES, "training_world": 2})


if __name__ == "__main__":
    main()
