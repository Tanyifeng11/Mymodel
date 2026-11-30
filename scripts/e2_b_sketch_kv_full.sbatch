#!/bin/bash
#SBATCH --job-name=b_s0_kv_full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:2
#SBATCH --time=2-00:00:00
#SBATCH --requeue
set -euo pipefail
prior=$(cd -- "${1:?需要原 B 目录}" && pwd)
shift
cd "$prior/source"
export PATH=/share/home/u2515283058/.conda/envs/Mymodel/bin:$PATH
export PYTHONPATH="$PWD/vendor/pytorch_fid-0.3.0-py3-none-any.whl:$PWD:$PWD/tools:$PWD/utils"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCH_CUDNN_V8_API_DISABLED=1

evaluate() { python -m tools.e2_b_sketch_kv_full "$prior" "$@"; }
if [[ ${1:-} == --check ]]; then
    evaluate --action check
    exit
fi

IFS=',' read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:?Slurm 未提供可见 GPU}"
workers=${#devices[@]}
CUDA_VISIBLE_DEVICES="${devices[0]}" evaluate --action qualify
pids=()
for ((rank=0; rank<workers; rank++)); do
    CUDA_VISIBLE_DEVICES="${devices[rank]}" evaluate --action generate --rank "$rank" --workers "$workers" &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
(( status == 0 ))
CUDA_VISIBLE_DEVICES="" evaluate --action aggregate --workers "$workers"
