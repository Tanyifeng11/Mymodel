#!/bin/bash
#SBATCH --job-name=e20_vae_rgb_lock
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH --time=02:00:00
set -euo pipefail

source_root="$1"
project="$2"
run="$3"
alexnet="$4"
inception="$5"
vae="${6:-$project/models/stable-diffusion-v1-5/vae}"
cd "$source_root"
export PATH="/share/home/u2515283058/.conda/envs/Mymodel/bin:$PATH"
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$source_root/vendor/pytorch_fid-0.3.0-py3-none-any.whl:$project/output_eval/sd_bfm_fresh_20261113/dependencies"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

args=(--cache "$run/cache" --trained "$run/trained" --out "$run/results" --vae "$vae")
python -m tools.e20_vae_refine_lock_ablation score "${args[@]}" --alexnet "$alexnet" --inception "$inception"
if [[ ! -s "$run/results/latency_cpu.json" ]]; then
    python -m tools.e20_vae_refine_lock_ablation benchmark "${args[@]}"
fi
tar -czf "$run/review.tar.gz.tmp" -C "$run/results" protocol.json scores.json per_pair.json \
    palette.json pool3.npz latency_cpu.json inspection
mv "$run/review.tar.gz.tmp" "$run/review.tar.gz"
sha256sum "$run/review.tar.gz" > "$run/review.sha256"
echo VAE_LOCK_CPU_COMPLETE
