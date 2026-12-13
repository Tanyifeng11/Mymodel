"""在本地核验学校门户下载的结果包，保存两组汇总与逐图记录。"""
import argparse
import csv
import math
import shutil
import tarfile
import tempfile
from pathlib import Path

from ..imaggarment_fabric.mmd import manifest
from .evaluate import read
from .model import EPOCHS, MODEL, TOTAL_UPDATES, file_hash


SCORE_MEMBERS = (
    "scores/summary.json", "scores/summary.csv", "scores/per_image.csv",
    "manifests/splits.json", "manifests/test.json",
)
MEMBERS = (*SCORE_MEMBERS, "train/protocol.json", "train/final/state.json", "images/inference_protocol.json")
PAIRED = (
    "tcf_lab", "contour_f1", "silhouette_iou", "leak", "lpips", "cs_mmd_caption_x100",
    "deep_interior_lstar_band_mae",
)
METRICS = {"fid", "kid_unscaled", *PAIRED}
COHORTS = {"all_official": 1059, "no_identical_train_target": 820}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify(root):
    train_path = root/"train/protocol.json"
    state = read(root/"train/final/state.json")
    render = root/"images/inference_protocol.json"
    train = read(train_path)
    if (train["epochs"] != EPOCHS or train["world"] != 2 or state["step"] != TOTAL_UPDATES
            or state["protocol"] != file_hash(train_path)
            or state["protocol"] != read(render)["training_protocol_sha256"]):
        raise ValueError("汇总与训练、生成记录未指向同一实验")
    return verify_metrics(root, MODEL, EPOCHS, render)


def verify_metrics(root, model, epochs, render):
    register = read(root/"manifests/splits.json")
    manifest.verify_register(register)
    test = root/"manifests/test.json"
    if file_hash(test) != manifest.REFERENCE["test"]["manifest_sha256"]:
        raise ValueError("本地测试清单与登记不符")
    rows = read_csv(root/"scores/per_image.csv")
    if len(rows) != 1059 or len({r["id"] for r in rows}) != 1059:
        raise ValueError("本地逐图记录缺失或含重复 ID")
    official = {r["id"]: r["caption"] for r in read(test)}
    overlap = set(register["test_targets_also_in_train"])
    if {r["id"]: r["caption"] for r in rows} != official or any(
        r["target_also_in_training_split"] != str(r["id"] in overlap) for r in rows
    ):
        raise ValueError("逐图记录与测试描述或分组登记不符")
    summary = read(root/"scores/summary.json")
    if (summary["model"] != model or summary["epochs"] != epochs
            or summary["render_protocol_sha256"] != file_hash(render)):
        raise ValueError("汇总与训练、生成记录未指向同一实验")
    for name in ("summary.csv", "per_image.csv"):
        if file_hash(root/"scores"/name) != summary["files_sha256"][name]:
            raise ValueError("评分文件校验失败: " + name)
    subset = [r for r in rows if r["id"] not in overlap]
    table = read_csv(root/"scores/summary.csv")
    if len(table) != 2 or {r["cohort"] for r in table} != COHORTS.keys():
        raise ValueError("汇总必须包含全量与排除相同目标图两组")
    for record in table:
        cohort = record["cohort"]
        panel = summary["cohorts"][cohort]
        population = rows if cohort == "all_official" else subset
        if len(population) != COHORTS[cohort] or panel["n"] != len(population) or int(record["n"]) != len(population):
            raise ValueError("汇总样本数不符: " + cohort)
        if set(panel["metrics"]) != METRICS:
            raise ValueError("九项指标列缺失")
        if cohort == "all_official" and panel["metrics"] != summary["metrics"]:
            raise ValueError("全量汇总与分组结果不一致")
        for key, value in panel["metrics"].items():
            if value is None or not math.isfinite(value) or float(record[key]) != value:
                raise ValueError("汇总指标缺失或数值不符: " + key)
        for key in PAIRED:
            values = [float(r[key]) for r in population if r[key] != ""]
            if not values or len(values) != panel["valid_counts"][key] or not math.isclose(
                math.fsum(values)/len(values), panel["metrics"][key], rel_tol=0., abs_tol=1e-8
            ):
                raise ValueError("逐图均值与汇总不符: " + key)
    return subset


def collect(bundle, checksum, destination, *, members=MEMBERS, verification=verify):
    if file_hash(bundle) != checksum.read_text(encoding="utf-8").split()[0].lower():
        raise ValueError("结果包 SHA-256 不匹配")
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination, prefix=".import-") as temporary:
        staged = Path(temporary)/"results"
        with tarfile.open(bundle, "r:gz") as archive:
            for member in members:
                entry = archive.getmember(member)
                if not entry.isfile():
                    raise ValueError("结果条目格式错误: " + member)
                path = staged/member
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(entry) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
        subset = verification(staged)
        subset_path = "scores/per_image_820.csv"
        with (staged/subset_path).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(subset[0]))
            writer.writeheader()
            writer.writerows(subset)
        final = destination/"results"
        if final.exists():
            if any(file_hash(staged/name) != file_hash(final/name) for name in (*members, subset_path)):
                raise ValueError("本地已有不同结果: " + str(final))
        else:
            staged.rename(final)
    print("两组汇总与 1,059/820 件逐图记录已保存并通过校验", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("bundle", "checksum", "destination"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    collect(args.bundle, args.checksum, args.destination)
