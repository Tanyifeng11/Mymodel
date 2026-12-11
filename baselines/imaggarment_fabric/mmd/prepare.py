"""登记两个独立训练分支使用的 MMD 条件，并核对公共初始权重。"""
from hashlib import sha256
from pathlib import Path

from ..common import CONFIG, ROOT, read, sha, training_row, write
from ..prepare import verify_public_weights
from . import manifest


def prepare():
    if CONFIG.get("dataset") != "MMDGarment":
        raise ValueError("请通过 MMD 作业入口运行")
    manifest.prepare()
    splits = read(manifest.OUTPUT / "splits.json")
    expected = {
        "train": ("4fb4a2b8dd865804dbd0563dd86b7c51aad00757d88aa9b1bc9ddba79a94dbdd",
                  "1c6db5828d3c0c7cd537c63c766dd55872e0c610ac5d4218f81c5e0d914355dd"),
        "test": ("335bc87d5be82b262f127b6d954183d9f39d994a0c9bfbb10da6c4c6cd896cb5",
                 "e7d35392635f3e4a8cf83eb38b3d778f47dd460fb29b1f9082006298a318a0e9"),
    }
    for split, hashes in expected.items():
        if (splits[split]["manifest_sha256"], splits[split]["source_files_sha256"]) != hashes:
            raise ValueError("与 MMD 对比实验登记的文件不一致: " + split)
    if len(set(splits["test_targets_also_in_train"])) != 239:
        raise ValueError("官方测试集的训练目标图重合数量发生变化")
    public = Path(CONFIG["project"]) / "output_eval/imaggarment_fabric_gam_20261106/initialization"
    init = ROOT / "initialization"
    init.mkdir(parents=True, exist_ok=True)
    for name in ("sd15", "image_encoder", "ip-adapter_sd15.bin"):
        target = init / name
        if not target.exists():
            target.symlink_to(public / name, target_is_directory=(public / name).is_dir())
        if target.resolve(strict=True) != (public / name).resolve(strict=True):
            raise ValueError("公共初始化路径不符: " + name)
    verify_public_weights()
    train = [training_row(r, manifest.ROOT, "train") for r in read(manifest.OUTPUT / "train.json")]
    generation = []
    for r in read(manifest.OUTPUT / "test.json"):
        sketch, swatch = (manifest.ROOT / r[k] for k in ("sketch", "texture"))
        seed = int(sha256(("garment_test32_seed/" + r["id"]).encode()).hexdigest()[:8], 16) % 2**31
        generation.append(dict(id=r["id"], category="MMDGarment", condition="original", split="test",
                               seed=seed, caption=r["caption"], sketch=str(sketch), reference=str(swatch),
                               sketch_sha256=sha(sketch), reference_sha256=sha(swatch)))
    protocol = dict(CONFIG, splits={k:splits[k] for k in ("train", "test")}, overlap=239,
                    training="independent color and GAM; combined only at inference",
                    public_weights=read(ROOT / "audit/public_pretrain_verified.json")["actual"],
                    generation_text="MMD official per-item caption", stage_updates=37500)
    if (ROOT / "protocol.json").exists() and read(ROOT / "protocol.json") != protocol:
        raise ValueError("训练配置或官方数据发生变化")
    write(ROOT / "protocol.json", protocol)
    write(ROOT / "datasets/train.json", train)
    write(ROOT / "datasets/generation.json", generation)
    print("MMD split", splits["train"], splits["test"], "target-disjoint", len(generation)-239, flush=True)


if __name__ == "__main__":
    prepare()
