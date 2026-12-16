#!/usr/bin/env bash
#SBATCH --job-name=mmd_uni_local_global_e100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=7-00:00:00
#SBATCH --requeue
set -Eeuo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
run="$HOME/Uni-ControlNet-MMD/run_50_50"
assets="$HOME/BF-Uni-ControlNet"
export BF_UNI_UPSTREAM="$assets/upstream" BF_UNI_WEIGHTS="$assets/weights/uni.ckpt"
export BF_UNI_CLIP="$HOME/Mymodel/models/clip/models/image_encoder"
export BF_UNI_BASE="$HOME/Mymodel/models/stable-diffusion-v1-5"
export PATH="$HOME/.conda/envs/Mymodel/bin:$PATH"
export PYTHONPATH="$PWD:$PWD/vendor/pytorch_fid-0.3.0-py3-none-any.whl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$run"
exec 9>"$run/workflow.lock"
flock -n 9
status() {
    printf '%s %s %s\n' "$(date -Is)" "$SLURM_JOB_ID" "$*" | tee "$run/status.tmp"
    mv "$run/status.tmp" "$run/status"
}
trap 'status "failed at line $LINENO (exit $?)"' ERR
base=baselines.uni_controlnet
gpu_count="${1:-${SLURM_GPUS_ON_NODE:-1}}"
worker=(python)
case "$gpu_count" in
    1) ;;
    2) worker+=(-m torch.distributed.run --standalone --nproc_per_node=2) ;;
    *) printf 'Expected 1 or 2 GPUs, received %s\n' "$gpu_count" >&2; exit 2 ;;
esac
worker+=(-m "$base.model")
accumulation=$((8 / gpu_count))
echo "source $(git rev-parse HEAD) on $(hostname)"
status preparing
python -m "$base.prepare"
python -c 'import sys
from baselines.imaggarment_fabric.mmd.preflight import check
from baselines.uni_controlnet.prepare import MANIFESTS
check(MANIFESTS, expected_gpus=int(sys.argv[1]))' "$gpu_count"
for branch in local global; do
    status "training-$branch-50-epochs"
    "${worker[@]}" train --branch "$branch" --grad-accum "$accumulation" \
        --manifest "$run/manifests/train.json" --output "$run/train/$branch"
done
status generating-1059
"${worker[@]}" infer --manifest "$run/manifests/test.json" --output "$run/images" \
    --local-checkpoint "$run/train/local/adapter.pt" --global-checkpoint "$run/train/global/adapter.pt"
status scoring-1059-and-820
python -m "$base.evaluate"
python -c 'from baselines.uni_controlnet.collect import verify; from baselines.uni_controlnet.prepare import RUN; verify(RUN)'
cd "$run"
bundle=MMD_Uni_ControlNet_50_50_results.tar.gz
tar -czf "$bundle.tmp" scores/summary.json scores/summary.csv scores/per_image.csv \
    manifests/splits.json manifests/test.json images/protocol.json \
    train/local/{protocol,complete}.json train/global/{protocol,complete}.json
mv "$bundle.tmp" "$bundle"
sha256sum "$bundle" > results.sha256.tmp
mv results.sha256.tmp results.sha256
status complete
