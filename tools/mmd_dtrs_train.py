"""Train one MMDGarment generator with DTRS supervision."""
import argparse
from pathlib import Path

from tools import bf_t3_frozen_core as core
from tools.e2_fft_experiment import read, sha
from tools.mmd_dtrs_data import frozen_write


ARM = "BF-SD-T3"
EPOCHS = 20
EFFECTIVE_BATCH = 8


def configure(project, out, data):
    core.PROJECT = project
    core.ROOT = out / "dtrs"
    core.E1 = out / "e1/checkpoint-final/joint_model.pt"
    receipt = out / "e1.sha256"
    if not receipt.is_file() or not core.E1.is_file():
        raise ValueError("The MMD E1 stage has not finished.")
    weights = sha(core.E1)
    if weights not in receipt.read_text(encoding="utf-8"):
        raise ValueError("MMD E1 checkpoint does not match its training receipt.")
    manifest = out / "data/train.json"
    checked = read(out / "data/ready.json")
    if sha(manifest) != checked["train"]["sha256"]:
        raise ValueError("MMD training manifest changed.")
    rows = read(manifest)
    if len(rows) != 5099:
        raise ValueError("Expected 5,099 audited MMD training rows.")
    frozen_write(core.ROOT / "training_manifest.json", rows)
    updates_per_epoch = (len(rows) + EFFECTIVE_BATCH - 1) // EFFECTIVE_BATCH
    config = dict(arm=ARM, dataset="MMDGarment", data=str(data), effective_batch=EFFECTIVE_BATCH,
                  seed=42, epochs=EPOCHS, updates_per_epoch=updates_per_epoch,
                  updates=EPOCHS * updates_per_epoch, training_sha256=sha(manifest),
                  e1_sha256=weights, fusion_initialization="random", projections_initialization="zero",
                  interior_weight=0.10, rest_weight=0.03816244801608925)
    frozen_write(core.ROOT / "protocol.json", config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "qualify", "train"))
    for name in ("project", "out", "data"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    config = configure(args.project, args.out, args.data)
    if args.stage == "prepare":
        print("MMD_DTRS_READY", config, flush=True)
        return
    qualification = core.ROOT / "audit/preflight.json"
    complete = core.ROOT / "training" / ARM / "complete.json"
    if args.stage == "qualify" and qualification.is_file():
        return
    if args.stage == "train" and complete.is_file():
        details = read(complete)
        result = complete.parent / f"step{config['updates']:05d}.pt"
        if details["updates"] != config["updates"] or sha(result) != details["checkpoint_sha256"]:
            raise ValueError("Recorded MMD DTRS run has an invalid final checkpoint.")
        return
    core.train(ARM, preflight=args.stage == "qualify", mmd_data=args.data)


if __name__ == "__main__":
    main()
