#!/usr/bin/env bash
#SBATCH --job-name=mmd_dtrs_vae_refit
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00

set -euo pipefail
source_root="$1"
project="$2"
generator="$3"
previous="$4"
data="$5"
audit="$6"
fabric="$7"
out="$8"
reuse_refit="${9:-}"
python="$HOME/.conda/envs/Mymodel/bin/python"
cd "$source_root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies:$source_root/vendor/pytorch_fid-0.3.0-py3-none-any.whl:$fabric/source"

mkdir -p "$out"
exec 9>"$out/running.lock"
flock -n 9
status() {
    printf '%s %s %s\n' "$(date -Is)" "$SLURM_JOB_ID" "$1" > "$out/status.tmp"
    mv "$out/status.tmp" "$out/status"
}
trap 'rc=$?; status "failed-exit-$rc"; exit "$rc"' ERR
args=(--project "$project" --generator "$generator" --previous "$previous" --data "$data"
      --audit "$audit" --fabric "$fabric" --out "$out")
archive_base=MMD_DTRS_Joint_VAE_Refit
baselines=(baseline_4000_summary.json)
if [[ -n "$reuse_refit" ]]; then
    args+=(--reuse-refit "$reuse_refit")
    archive_base=MMD_DTRS_Joint_VAE_RGBLock
    baselines+=(baseline_3500_summary.json)
fi
run() {
    "$python" -m tools.mmd_dtrs_joint_vae "$1" "${args[@]}"
}
dual() {
    "$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
        -m -- tools.mmd_dtrs_joint_vae "$1" "${args[@]}"
}

status verifying-inputs
[[ "$SLURM_GPUS_ON_NODE" == 2 ]]
run prepare
if [[ -z "$reuse_refit" ]]; then
    status capturing-train-and-validation-latents
    dual cache-fit
fi
status training-refiner-and-selecting-on-validation
dual train
run prepare-test
if [[ -z "$reuse_refit" ]]; then
    status capturing-official-test-latents
    dual cache-test
fi
status generating-official-1059
dual render-test
status scoring-1059-and-820
visible_gpus="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES="${visible_gpus%%,*}"
run score
status packaging
(
    cd "$out"
    results="${archive_base}_results.tar.gz"
    images="${archive_base}_images.tar"
    tar -czf "$results.tmp" scores comparison.csv "${baselines[@]}" \
        protocol.json render_protocol.json splits.json selected.json training/validation.json \
        qualification.rank0.json qualification.rank1.json generated/receipts
    tar -cf "$images.tmp" generated/refit
    mv "$results.tmp" "$results"
    mv "$images.tmp" "$images"
    sha256sum "$results" "$images" > results.sha256.tmp
    mv results.sha256.tmp results.sha256
    sha256sum -c results.sha256
)
status complete
