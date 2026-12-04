#!/usr/bin/env bash
set -euo pipefail

project=/root/autodl-tmp/Mymodel
family="$project/output_eval/e20_vae_edge_v11_20261203"
trained="$family/v21_refined_paper_20261204"
out="$trained/full_test_13201_step4000_20261205"
assets=/root/autodl-tmp/dyn32-stage/runtime/assets
python=/root/autodl-tmp/dyn32-env/bin/python

mkdir -p "$out"
exec 9>"$trained/pipeline.lock"
flock -n 9 || exit 75
trap 'code=$?; printf "%s\n" "$code" > "$out/job.exit"; exit "$code"' EXIT
printf 'running\n' > "$out/job.exit"
date -Is
git rev-parse HEAD
test "$(cat "$trained/pipeline.exit")" = 0
test -s "$trained/mechanisms/scores.json"
test -s "$trained/isolated_latency/decoder_timing.json"

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD:$PWD/tools:$PWD/utils:$project/output_eval/e2_a_from_f68_epoch20_autodl/scoring_deps:$project/output_eval/sd_bfm_fresh_20261113/dependencies"
unset CUBLAS_WORKSPACE_CONFIG TORCH_CUDNN_V8_API_DISABLED
printf 'REFINED_FULL_RUNTIME default_cublas default_cudnn native_refinement_blocks\n'

"$python" -c '
import torch
from models.e20_vae_refine import RefinementBlock
from tools.e20_vae_refine_full import main

# Keep native residual-block convolution under the faster frozen S0 runtime.
RefinementBlock.forward = torch.backends.cudnn.flags(enabled=False)(RefinementBlock.forward)
main()
' --project "$project" --trained "$trained" --out "$out" \
    --cache "$family/v21_fabric_20261204" --assets "$assets" --data /root/autodl-tmp/datasets/BF \
    --inputs "$project/output_eval/e2_single_b_full_test_on_20261128/inputs" \
    --runtime-source "$project/output_eval/e1_cfg_validate_20261123/source" \
    --runtime-loader "$project/output_eval/e2_gam_block_20261128/tools/e2_gam_block_generate.py"
tar -czf "$out/review.tar.gz.tmp" -C "$out" protocol.json qualification.json scores.json per_pair.json
mv "$out/review.tar.gz.tmp" "$out/review.tar.gz"
date -Is
