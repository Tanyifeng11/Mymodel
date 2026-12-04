#!/usr/bin/env bash
set -euo pipefail

root="${1:?Run directory required}"
source="${2:?Pinned Git checkout required}"
arm="${3:?Use smoke, doubled_foreground, or replacement}"
cd "$source"
python="$HOME/.conda/envs/Mymodel/bin/python"
deps="$HOME/Mymodel/output_eval/sd_bfm_fresh_20261113/dependencies"
export PYTHONPATH="$deps:$source:$source/tools"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$root/logs"
exec 9>"$root/$arm.lock"
flock -n 9
"$python" -m tools.e1_bfm_loss20_train prepare --root "$root" --paper-extra

train() {
    local gpus="$1"
    shift
    "$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$gpus" \
        -m tools.e1_bfm_loss20_train train --root "$root" "$@"
}

if [[ "$arm" == smoke ]]; then
    for control in doubled_foreground replacement; do
        train 1 --arm "$control" --smoke-steps 3
    done
    "$python" - "$root" <<'PY'
import sys
from pathlib import Path
from tools.e1_bfm_loss20_train import PAPER_ARMS, read, revision, write
root = Path(sys.argv[1])
receipts = {arm: read(root / 'smoke' / arm / 'complete.json') for arm in PAPER_ARMS}
assert all(r['smoke'] and r['updates'] == 3 and r['revision'] == revision() for r in receipts.values())
write(root / 'smoke_passed.json', dict(passed=True, arms=receipts, revision=revision()))
PY
else
    test -s "$root/smoke_passed.json"
    train 2 --arm "$arm"
fi
