#!/usr/bin/env bash
#SBATCH --job-name=mmd_cn_sketch_e100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --requeue
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
run="$HOME/ControlNet-Sketch-MMD/run_100ep"
export PATH="$HOME/.conda/envs/Mymodel/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/vendor/pytorch_fid-0.3.0-py3-none-any.whl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$run"
exec 9>"$run/workflow.lock"
flock -n 9
status() {
    printf '%s %s %s\n' "$(date -Is)" "$SLURM_JOB_ID" "$*" | tee "$run/status.tmp"
    mv "$run/status.tmp" "$run/status"
}
trap 'status "failed at line $LINENO (exit $?)"' ERR
base=baselines.controlnet_sketch
dual=(python -m torch.distributed.run --standalone --nproc_per_node=2 -m "$base.model")
echo "source $(git rev-parse HEAD) on $(hostname)"
status preparing
python -m "$base.prepare"
python -c 'from baselines.imaggarment_fabric.mmd.preflight import check; from baselines.controlnet_sketch.prepare import MANIFESTS; check(MANIFESTS)'
status training-100-epochs
"${dual[@]}" train --manifest "$run/manifests/train.json" --output "$run/train"
status generating-1059
"${dual[@]}" infer --manifest "$run/manifests/test.json" --output "$run/images" --checkpoint "$run/train/final"
status scoring-1059-and-820
python -m "$base.evaluate"
python -c 'from baselines.controlnet_sketch.collect import verify; from baselines.controlnet_sketch.prepare import RUN; verify(RUN)'
cd "$run"
bundle=MMD_ControlNet_Sketch_e100_results.tar.gz
tar -czf "$bundle.tmp" scores/summary.json scores/summary.csv scores/per_image.csv \
    manifests/splits.json manifests/test.json train/protocol.json train/final/state.json images/inference_protocol.json
mv "$bundle.tmp" "$bundle"
sha256sum "$bundle" > results.sha256.tmp
mv results.sha256.tmp results.sha256
status complete
