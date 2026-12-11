#!/usr/bin/env bash
#SBATCH --job-name=mmd_dtrs_e50
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=72G
#SBATCH --time=1-00:00:00

set -euo pipefail
source_root="$1"
project="$2"
data="$3"
audit="$4"
run="$5"
epoch="${6:-50}"
resume_epoch="${7:-20}"
mode="${8:-compare}"
python="$HOME/.conda/envs/Mymodel/bin/python"
cd "$source_root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies:$source_root/vendor/pytorch_fid-0.3.0-py3-none-any.whl"

mkdir -p "$run/epoch$epoch"
exec 9>"$run/epoch$epoch/running.lock"
flock -n 9
[[ "$SLURM_GPUS_ON_NODE" == 2 ]]
args=(--project "$project" --run "$run" --data "$data" --audit "$audit" --epoch "$epoch"
      --resume-epoch "$resume_epoch")
launch_dual() {
    "$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
        -m -- tools.mmd_dtrs_e50 "$@" "${args[@]}"
}
"$python" -m tools.mmd_dtrs_e50 prepare "${args[@]}"
launch_dual qualify-decode
launch_dual train
"$python" -m tools.mmd_dtrs_e50 setup-evaluation "${args[@]}"
if [[ "$mode" == retrain-refiner ]]; then
    launch_dual capture-fit
    launch_dual score-select
    launch_dual train-refiner
    launch_dual capture-test
    launch_dual score-heldout
    launch_dual test-refiner
    "$python" -m tools.mmd_dtrs_e50 summarize-refiner "${args[@]}"
else
    launch_dual capture
    launch_dual score
fi
