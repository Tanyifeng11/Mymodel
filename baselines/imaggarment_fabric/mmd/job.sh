#!/usr/bin/env bash
#SBATCH --job-name=mmd_imag_50x2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=7-00:00:00
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?}"
run="$HOME/IMAGGarment-Fabric-GAM-MMD/run_50_50"
export PATH="$HOME/.conda/envs/Mymodel/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/vendor/pytorch_fid-0.3.0-py3-none-any.whl"
export IMAG_DATASET=MMDGarment PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$run"
exec 9>"$run/workflow.lock"
flock -n 9 || { echo "Another MMD Fabric-GAM job is active"; exit 1; }
status() {
    echo "$(date -Is) $SLURM_JOB_ID $*" | tee "$run/status.tmp"
    mv "$run/status.tmp" "$run/status"
}
trap 'status failed-line-$LINENO' ERR
base=baselines.imaggarment_fabric
dual=(python -m torch.distributed.run --standalone --nproc_per_node=2 -m "$base.run")
status preparing
python -m "$base.mmd.prepare"
python -m "$base.mmd.preflight"
status checking-both-branches
"${dual[@]}" cache --short
for stage in color gam; do "${dual[@]}" train --short --stage "$stage"; done
status caching-MMD
"${dual[@]}" cache
for stage in color gam; do
    status "training-$stage"
    "${dual[@]}" train --stage "$stage"
done
status generating-1059
"${dual[@]}" generate
status scoring-1059-and-820
python -m "$base.mmd.evaluate"
cd "$run"
tar -czf result_bundle.tmp scores protocol.json render_protocol.json manifests/splits.json \
    generation/complete.json training/color/complete.json training/gam/complete.json
mv result_bundle.tmp MMD_Fabric_GAM_50_50_results.tar.gz
sha256sum MMD_Fabric_GAM_50_50_results.tar.gz > results.sha256
status complete
