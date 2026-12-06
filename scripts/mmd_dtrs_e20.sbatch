#!/usr/bin/env bash
#SBATCH --job-name=mmd_dtrs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=10
#SBATCH --mem=72G
#SBATCH --time=5-00:00:00

set -euo pipefail
source_root="$1"
project="$2"
data="$3"
audit="$4"
out="$5"
python="$HOME/.conda/envs/Mymodel/bin/python"
cd "$source_root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies:$source_root/vendor/pytorch_fid-0.3.0-py3-none-any.whl"

sha256sum -c "$out/e1.sha256"
"$python" -m tools.mmd_dtrs_train prepare --project "$project" --data "$data" --out "$out"
"$python" -m tools.mmd_dtrs_train qualify --project "$project" --data "$data" --out "$out"
"$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$SLURM_GPUS_ON_NODE" \
    -m tools.mmd_dtrs_train train --project "$project" --data "$data" --out "$out"
"$python" -m tools.mmd_dtrs_evaluate --project "$project" --data "$data" --audit "$audit" --out "$out"
