"""从下载的结果包核对两分支权重记录、两组汇总和逐图指标。"""
import argparse
from pathlib import Path

from ..controlnet_sketch.collect import SCORE_MEMBERS, collect, verify_metrics
from .evaluate import read, verify_adapters
from .model import EPOCHS_PER_BRANCH, MODEL, STEPS


MEMBERS = (*SCORE_MEMBERS, "images/protocol.json",
           *(f"train/{branch}/{name}" for branch in STEPS for name in ("protocol.json", "complete.json")))


def verify(root):
    render = root/"images/protocol.json"
    training_world = verify_adapters(root, read(render))
    summary = read(root/"scores/summary.json")
    if (summary["local_epochs"] != EPOCHS_PER_BRANCH or summary["global_epochs"] != EPOCHS_PER_BRANCH
            or summary["branch_updates"] != STEPS or summary["training_world"] != training_world):
        raise ValueError("汇总所记录的两分支训练进度不符")
    return verify_metrics(root, MODEL, 2*EPOCHS_PER_BRANCH, render)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("bundle", "checksum", "destination"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    collect(args.bundle, args.checksum, args.destination, members=MEMBERS, verification=verify)
