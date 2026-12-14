"""核对两组 MMD 权重和出图，用共享评分程序计算九项指标。"""
import json

from ..imaggarment_fabric.mmd import manifest
from .model import BATCH, EPOCHS_PER_BRANCH, MODEL, RELEASE_SHA, STEPS, TRAINING_WORLDS, file_hash
from .prepare import MANIFESTS, RUN


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_adapters(root, render, check_weights=False):
    train_hash = manifest.REFERENCE["train"]["manifest_sha256"]
    test_hash = manifest.REFERENCE["test"]["manifest_sha256"]
    if (render["dataset"] != "MMDGarment" or render["model"] != MODEL
            or render["manifest_sha256"] != test_hash or render["release_sha256"] != RELEASE_SHA):
        raise ValueError("出图协议与 MMD Uni-ControlNet 实验不符")
    worlds = {}
    for branch, updates in STEPS.items():
        folder = root/"train"/branch
        done, train = read(folder/"complete.json"), read(folder/"protocol.json")
        if (train["branch"] != branch or done["branch"] != branch
                or train["n"] != manifest.EXPECTED["train"] or train["manifest_sha256"] != train_hash
                or train["world"] not in TRAINING_WORLDS or train["effective_batch"] != BATCH
                or train["release_sha256"] != RELEASE_SHA
                or train["updates"] != updates or done["updates"] != updates
                or train["epochs"] != EPOCHS_PER_BRANCH or done["epochs"] != EPOCHS_PER_BRANCH
                or done["protocol_sha256"] != file_hash(folder/"protocol.json")
                or done["adapter_sha256"] != render[branch+"_sha256"]):
            raise ValueError("该分支的训练记录或权重与出图不符: " + branch)
        if check_weights and done["adapter_sha256"] != file_hash(folder/"adapter.pt"):
            raise ValueError("最终权重校验失败: " + branch)
        worlds[branch] = train["world"]
    return worlds["local"] if worlds["local"] == worlds["global"] else worlds


def verified_generation():
    protocol = RUN/"images/protocol.json"
    training_world = verify_adapters(RUN, read(protocol), check_weights=True)
    registration = file_hash(protocol)
    test = MANIFESTS/"test.json"
    if file_hash(test) != manifest.REFERENCE["test"]["manifest_sha256"]:
        raise ValueError("测试清单与登记不符")
    source = read(test)
    splits = read(MANIFESTS/"splits.json")
    manifest.verify_register(splits)
    inputs = []
    for row in source:
        sid = row["id"]
        image = RUN/"images/MMDGarment"/(sid+".png")
        sketch = manifest.ROOT/row["sketch"]
        swatch = manifest.ROOT/row["texture"]
        digest = file_hash(image)
        expected = dict(protocol=registration, id=sid, seed=manifest.seed_for(sid), text=row["caption"],
                        sketch_sha256=file_hash(sketch), swatch_sha256=file_hash(swatch), image_sha256=digest)
        if read(image.with_suffix(".json")) != expected:
            raise ValueError("逐图生成记录校验失败: " + sid)
        inputs.append(dict(product_id=sid, category="MMDGarment", gen_path=str(image),
                           photo_path=str(manifest.ROOT/row["cloth"]), sketch_path=str(sketch),
                           swatch_path=str(swatch), digest=digest))
    return source, inputs, set(splits["test_targets_also_in_train"]), protocol, training_world


def main():
    from ..imaggarment_fabric.mmd.evaluate import score_records

    source, inputs, overlap, protocol, training_world = verified_generation()
    training = dict(local_epochs=EPOCHS_PER_BRANCH, global_epochs=EPOCHS_PER_BRANCH,
                    branch_updates=STEPS, training_world=training_world)
    score_records(source, inputs, overlap, output=RUN, model=MODEL, render_protocol=protocol, training=training)


if __name__ == "__main__":
    main()
