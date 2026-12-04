#!/usr/bin/env bash
set -euo pipefail

project=/root/autodl-tmp/Mymodel
family="$project/output_eval/e20_vae_edge_v11_20261203"
run="$family/v21_fabric_20261204"
out="$family/v21_refined_paper_20261204"
assets=/root/autodl-tmp/dyn32-stage/runtime/assets
py=/root/autodl-tmp/dyn32-env/bin/python

mkdir -p "$out"
exec 9>"$out/pipeline.lock"
flock -n 9 || exit 75
trap 'status=$?; printf "%s\n" "$status" > "$out/pipeline.exit"; date -Is; exit "$status"' EXIT
printf 'running\n' > "$out/pipeline.exit"
date -Is
git rev-parse HEAD
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCH_CUDNN_V8_API_DISABLED=1
export PYTHONPATH="$PWD:$PWD/tools:$PWD/utils:$project/output_eval/e2_a_from_f68_epoch20_autodl/scoring_deps:$project/output_eval/sd_bfm_fresh_20261113/dependencies"

for stage in canonical mechanisms; do
    "$py" -m tools.e20_vae_refine_run "$stage" --run "$run" --out "$out" \
        --vae "$project/models/stable-diffusion-v1-5/vae" \
        --alexnet "$assets/alexnet-owt-4df8aa71.pth" \
        --inception "$assets/pt_inception-2015-12-05-6726825d.pth"
    picks=()
    for result in "$out"/training/*/result.json; do
        arm="$(basename "$(dirname "$result")")"
        step="$($py -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected"]["step"])' "$result")"
        printf -v weight 'training/%s/step%04d.pt' "$arm" "$step"
        picks+=("training/$arm/result.json" "$weight")
    done
    files=(qualification.json selection_baseline.json decoder_timing.json evaluation)
    if [[ "$stage" == mechanisms ]]; then files+=(mechanisms); fi
    archive="$family/e20_vae_refined_453_${stage}_review.tar.gz"
    tar -czf "$archive.tmp" -C "$out" "${files[@]}" "${picks[@]}"
    mv "$archive.tmp" "$archive"
    printf 'E20_REFINER_REVIEW %s\n' "$archive"
done
