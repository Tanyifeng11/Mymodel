"""生成本次实验的官方数据登记，验证 BF 训练所用的公共初始化。"""
import json
from pathlib import Path

from ..imaggarment_fabric.mmd import manifest
from .model import DEFAULT_BASE, DEFAULT_CONTROL, base_identity, fixed_init

RUN = Path.home() / "ControlNet-Sketch-MMD/run_100ep"
MANIFESTS = RUN / "manifests"


def main():
    root = Path(__file__).resolve().parents[1]
    assets = json.loads((root / "imaggarment_fabric/public_weights.json").read_text(encoding="utf-8"))
    active = base_identity(DEFAULT_BASE)
    public = assets["sha256"]
    for path in active.keys():
        if f"sd15/{path}" in public and active[path] != public[f"sd15/{path}"]:
            raise ValueError("Unexpected SD 1.5 weights: " + path)
    fixed_init(DEFAULT_CONTROL)
    register = manifest.prepare(output=MANIFESTS)
    manifest.verify_register(register)


if __name__ == "__main__":
    main()
