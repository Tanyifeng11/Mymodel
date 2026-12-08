#!/usr/bin/env bash
#SBATCH --job-name=mmd_vae_single
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=72G
#SBATCH --time=2-00:00:00

set -euo pipefail
source_root="$1"
project="$2"
run="$3"
data="$4"
audit="$5"
out="$run/vae_single"
python="$HOME/.conda/envs/Mymodel/bin/python"
cd "$source_root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies:$source_root/vendor/pytorch_fid-0.3.0-py3-none-any.whl"

args=(--project "$project" --run "$run" --data "$data" --audit "$audit" --out "$out")
"$python" -m tools.mmd_vae_single prepare "${args[@]}"
for stage in cache-fit train cache-test test; do
    "$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
        -m -- tools.mmd_vae_single "$stage" "${args[@]}"
done
