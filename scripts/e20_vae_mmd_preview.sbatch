#!/usr/bin/env bash
#SBATCH --job-name=mmd_e20_raw64
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00

set -euo pipefail
source_root="$1"
project="$2"
dataset="$3"
heldout="$4"
refiner="$5"
out="$6"
cd "$source_root"
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$HOME/.conda/envs/Mymodel/bin/python" -m tools.e20_vae_mmd_preview \
    --project "$project" --data "$dataset" --heldout "$heldout" --refiner "$refiner" --out "$out"
archive="$out/mmd_bf_e20_raw64_20261206.tar.gz"
tar -czf "$archive.tmp" -C "$out" protocol.json selection.json images.json images
mv "$archive.tmp" "$archive"
(cd "$out" && sha256sum "$(basename "$archive")" > review.sha256)
echo MMD_PREVIEW_ARCHIVED
