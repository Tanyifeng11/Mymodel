"""登记 MMD 官方划分并检查 BF 版 Uni-ControlNet 复用的公开资产。"""
import os
from pathlib import Path

from ..imaggarment_fabric.mmd import manifest
from .model import verify_upstream


RUN = Path.home() / "Uni-ControlNet-MMD/run_50_50"
MANIFESTS = RUN / "manifests"


def main():
    verify_upstream(Path(os.environ["BF_UNI_UPSTREAM"]))
    for name in ("BF_UNI_WEIGHTS", "BF_UNI_CLIP", "BF_UNI_BASE"):
        if not Path(os.environ[name]).exists():
            raise FileNotFoundError(os.environ[name])
    manifest.verify_register(manifest.prepare(output=MANIFESTS))


if __name__ == "__main__":
    main()
