#!/bin/bash
#SBATCH --job-name=e20_vae_edge_cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=22G
#SBATCH --time=01:20:00
set -euo pipefail

source_root="$1"
project="$2"
run="$3"
dataset="$4"
vae="${5:-$project/models/stable-diffusion-v1-5/vae}"
base="$project/output_eval/e2_state_b_pair_finetune_20261116/real_paired_B_on_off_20261118"
cd "$source_root"
export PATH="/share/home/u2515283058/.conda/envs/Mymodel/bin:$PATH"
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

python -m tools.e20_vae_edge_run cpu --run "$run" --data "$dataset" --vae "$vae" \
    --cohort "$base/b_f68_e2_epoch20_expanded_long_20261124/protocol.json" \
    --step0 "$base/b_single_s0_e2_epoch20_real_ab/validation/step0"
tar -cf "$run/cpu_handoff.tar.tmp" -C "$run" manifest.json qualification.json cpu_latents.json \
    archived_edge_scores.json archived_edge_per_pair.json masks references archived_off latents/real
mv "$run/cpu_handoff.tar.tmp" "$run/cpu_handoff.tar"
sha256sum "$run/cpu_handoff.tar" > "$run/cpu_handoff.sha256"
echo VAE_EDGE_CPU_COMPLETE
