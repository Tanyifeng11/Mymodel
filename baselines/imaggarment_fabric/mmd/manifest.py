"""构建 MMDGarment 官方划分的配对清单，并固定本次训练和测试的输入。"""
import hashlib
import json
from pathlib import Path

ROOT = Path.home() / "datasets/MMDGarment"
OUTPUT = Path.home() / "IMAGGarment-Fabric-GAM-MMD/run_50_50/manifests"
EXPECTED = {"train": 6000, "test": 1059}
REFERENCE = {
    "train": {
        "count": 6000,
        "manifest_sha256": "4fb4a2b8dd865804dbd0563dd86b7c51aad00757d88aa9b1bc9ddba79a94dbdd",
        "source_files_sha256": "1c6db5828d3c0c7cd537c63c766dd55872e0c610ac5d4218f81c5e0d914355dd",
    },
    "test": {
        "count": 1059,
        "manifest_sha256": "335bc87d5be82b262f127b6d954183d9f39d994a0c9bfbb10da6c4c6cd896cb5",
        "source_files_sha256": "e7d35392635f3e4a8cf83eb38b3d778f47dd460fb29b1f9082006298a318a0e9",
    },
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SUFFIXES = {"cloth": IMAGE_SUFFIXES, "sketch": IMAGE_SUFFIXES, "texture": IMAGE_SUFFIXES, "text": {".txt"}}


def seed_for(sample_id):
    digest = hashlib.sha256(("garment_test32_seed/" + sample_id).encode()).hexdigest()
    return int(digest[:8], 16) % (2**31)


def publish(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"已登记的清单与当前数据不同: {path}")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def prepare(root=ROOT, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    content_hashes = {}
    train_targets = set()
    overlapping_tests = []
    for split, expected in EXPECTED.items():
        directory = root / split
        columns = {}
        for name, suffixes in SUFFIXES.items():
            paths = sorted(p for p in (directory / name).iterdir() if p.is_file() and p.suffix.lower() in suffixes)
            columns[name] = {path.stem: path for path in paths}
            if len(columns[name]) != expected or len(paths) != expected:
                raise ValueError(f"{split}/{name}: {len(paths)} files, expected {expected}")
        ids = sorted(columns["cloth"], key=int)
        if any(set(column) != set(ids) for column in columns.values()):
            raise ValueError(f"{split}: 样本 ID 配对不一致")
        rows = []
        digest = hashlib.sha256()
        for sid in ids:
            row = {"id": sid}
            for name, column in columns.items():
                path = column[sid]
                content = path.read_bytes()
                file_hash = hashlib.sha256(content).hexdigest()
                digest.update(f"{split}/{name}/{path.name} {file_hash}\n".encode())
                if name == "text":
                    row["caption"] = content.decode("utf-8-sig").strip()
                    if not row["caption"]:
                        raise ValueError(f"空描述: {path}")
                else:
                    row[name] = path.relative_to(root).as_posix()
                if name == "cloth":
                    if split == "train":
                        train_targets.add(file_hash)
                    elif file_hash in train_targets:
                        overlapping_tests.append(sid)
            rows.append(row)
        raw = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
        publish(output / f"{split}.json", raw)
        content_hashes[split] = {"count":len(rows), "manifest_sha256":hashlib.sha256(raw).hexdigest(), "source_files_sha256":digest.hexdigest()}
    content_hashes["test_targets_also_in_train"] = overlapping_tests
    publish(output/"splits.json", json.dumps(content_hashes, indent=2, sort_keys=True).encode())
    print(json.dumps(content_hashes), flush=True)
    return content_hashes


def verify_register(register):
    for split, expected in REFERENCE.items():
        if register[split] != expected:
            raise ValueError("数据与 MMD 对比实验登记不符: " + split)
    overlap = register["test_targets_also_in_train"]
    if len(overlap) != 239 or len(set(overlap)) != 239:
        raise ValueError("官方测试集的重复目标图数量应为 239")


if __name__ == "__main__":
    prepare()
