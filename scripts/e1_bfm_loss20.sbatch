#!/bin/bash
set -euo pipefail

root="${1:?Run directory required}"
source="${2:?Pinned Git checkout required}"
stage="${3:?Stage required}"
arm="${4:-}"
cd "$source"
py="$HOME/.conda/envs/Mymodel/bin/python"
deps="$HOME/Mymodel/output_eval/sd_bfm_fresh_20261113/dependencies"
export PATH="$(dirname "$py"):$PATH"
export PYTHONPATH="$deps:$source:$source/tools"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
train=( "$py" -m tools.e1_bfm_loss20_train )
evaluation=( "$py" -m tools.e1_bfm_loss20_eval )
distributed=( "$py" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2
              -m tools.e1_bfm_loss20_train train --root "$root" )
echo "STAGE $stage $arm, job=$SLURM_JOB_ID, commit=$(git rev-parse HEAD)"

case "$stage" in
    smoke)
        exec 9>"$root/smoke.lock"
        flock -n 9
        "${train[@]}" prepare --root "$root"
        "${evaluation[@]}" check
        if [[ ! -s "$root/smoke/base/complete.json" ]]; then
            "${distributed[@]}" --arm base --smoke-steps 1
        fi
        "${distributed[@]}" --arm base --smoke-steps 3
        export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
        "${evaluation[@]}" render --root "$root" --arm base --smoke
        "${evaluation[@]}" score --root "$root" --arm base --smoke
        "$py" - "$root" <<'PY'
import sys
from pathlib import Path
from tools.e1_bfm_loss20_train import read, write, revision
from tools.e1_bfm_loss20_eval import METRICS
root = Path(sys.argv[1])
starts = [read(path) for path in (root / "smoke/base").glob("start-*-1.json")]
result = read(root / "smoke_eval/base/summary.json")
assert any(item["step"] == 1 and item["optimizer_entries"] > 0 for item in starts)
assert result["smoke"] and result["n"] == 4 and result["revision"] == revision()
assert all(result["per_product_metrics"][name]["n"] == 4 for name in METRICS)
write(root / "smoke_passed.json", dict(revision=revision(), resumed_from=1, train_steps=3, scored=4,
                                         job_id=result["job_id"]))
print("SMOKE PASSED, resumed update 1 and measured six endpoints for four categories", flush=True)
PY
        ;;
    train)
        test -s "$root/smoke_passed.json"
        exec 9>"$root/train-$arm.lock"
        flock -n 9
        "${distributed[@]}" --arm "$arm"
        # Schedule the requested single-card evaluation after the last training receipt validates.
        if [[ -s "$root/training/base/complete.json" && -s "$root/training/outside/complete.json" &&
              -s "$root/training/inside/complete.json" ]]; then
            bash "$source/scripts/e1_bfm_loss20_submit.sh" "$root" "$source" evaluate "${SLURM_JOB_ID}"
        fi
        ;;
    evaluate)
        exec 9>"$root/evaluate.lock"
        flock -n 9
        "$py" - "$root" <<'PY'
import sys
from pathlib import Path
from tools.e1_bfm_loss20_train import ARMS, TOTAL_STEPS, read, sha
root = Path(sys.argv[1])
protocol = sha(root / "protocol.json")
receipts = {arm: read(root / "training" / arm / "complete.json") for arm in ARMS}
for name, receipt in receipts.items():
    assert receipt["arm"] == name and not receipt["smoke"] and receipt["updates"] == TOTAL_STEPS
    assert receipt["epochs"] == 20 and receipt["protocol_sha256"] == protocol
assert len({tuple(receipt["streams"]) for receipt in receipts.values()}) == 1
print("VERIFIED 3 checkpoints at epoch 20 with matching training streams", flush=True)
PY
        for arm in base outside inside; do
            "${evaluation[@]}" render --root "$root" --arm "$arm"
            "${evaluation[@]}" score --root "$root" --arm "$arm"
        done
        files=( protocol.json smoke_passed.json jobs.train.tsv )
        for arm in base outside inside; do
            files+=( "training/$arm/complete.json" "training/$arm/progress.json"
                     "evaluation/$arm/summary.json" "evaluation/$arm/per_image.csv" "evaluation/$arm/render.json" )
        done
        package="$root/epoch20_six_metrics_${SLURM_JOB_ID}.tar.gz"
        tar -czf "$package.part" -C "$root" "${files[@]}"
        mv "$package.part" "$package"
        sha256sum "$package"
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
