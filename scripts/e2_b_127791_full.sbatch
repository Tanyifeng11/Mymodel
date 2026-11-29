#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
set -euo pipefail
prior=$(cd -- "${1:?需要原 B 目录}" && pwd)
workers=${2:-1}
cd "$prior/source"
export PATH=/share/home/u2515283058/.conda/envs/Mymodel/bin:$PATH
export PYTHONPATH="$PWD/vendor/pytorch_fid-0.3.0-py3-none-any.whl:$PWD:$PWD/tools:$PWD/utils"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCH_CUDNN_V8_API_DISABLED=1

# 沿用批作业的 Slurm 设备映射，每个进程只可见其分配的一张卡。
IFS=',' read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:?Slurm 未提供可见 GPU}"
if [[ ! $workers =~ ^[1-9][0-9]*$ ]] || (( workers > ${#devices[@]} )); then
    echo "workers 必须在 1 至 ${#devices[@]} 之间" >&2
    exit 2
fi
evaluate() { python -m tools.e2_b_127791_full "$prior" "$@"; }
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
CUDA_VISIBLE_DEVICES="${devices[0]}" evaluate --action aggregate
