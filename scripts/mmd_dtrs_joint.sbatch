#!/usr/bin/env bash
#SBATCH --job-name=mmd_dtrs_joint_e100
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:A30:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00

set -euo pipefail
mode="$1"
source_root="$2"
project="$3"
previous="$4"
data="$5"
audit="$6"
out="$7"
fabric="$8"
python="$HOME/.conda/envs/Mymodel/bin/python"
cd "$source_root"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies:$source_root/vendor/pytorch_fid-0.3.0-py3-none-any.whl:$fabric/source"

mkdir -p "$out"
exec 9>"$out/running.lock"
flock -n 9
status() {
    printf '%s %s %s\n' "$(date -Is)" "$SLURM_JOB_ID" "$1" > "$out/status.tmp"
    mv "$out/status.tmp" "$out/status"
}
trap 'rc=$?; status "failed-$mode-exit-$rc" ; exit "$rc"' ERR
args=(--project "$project" --previous "$previous" --data "$data" --audit "$audit" --out "$out" --fabric "$fabric")
run() {
    "$python" -m tools.mmd_dtrs_joint "$1" "${args[@]}"
}
dual() {
    "$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
        -m -- tools.mmd_dtrs_joint "$1" "${args[@]}"
}

train_and_render() {
    [[ "$SLURM_GPUS_ON_NODE" == 2 ]]
    status validating-inputs
    run prepare
    status checking-joint-parameter-updates
    dual qualify
    status training-100-epochs
    dual train
    run prepare-renders
    status generating-official-1059
    dual render
}

score_and_package() {
    status scoring-1059-and-820
    run score
    status packaging-results
    local archive=MMD_DTRS_Joint_e100_results.tar.gz
    (
        cd "$out"
        tar -czf "$archive.tmp" scores protocol.json render_protocol.json splits.json \
            audit/preflight.json training/BF-SD-T3/complete.json
        mv "$archive.tmp" "$archive"
        sha256sum "$archive" > results.sha256.tmp
        mv results.sha256.tmp results.sha256
        sha256sum -c results.sha256
    )
    status complete
}

case "$mode" in
    all)
        train_and_render
        visible_gpus="${CUDA_VISIBLE_DEVICES:-0}"
        export CUDA_VISIBLE_DEVICES="${visible_gpus%%,*}"
        score_and_package
        ;;
    train)
        train_and_render
        status generated-waiting-for-score
        ;;
    score)
        [[ "$SLURM_GPUS_ON_NODE" == 1 ]]
        score_and_package
        ;;
    *)
        printf 'Unknown MMD DTRS stage: %s\n' "$mode" >&2
        exit 2
        ;;
esac
