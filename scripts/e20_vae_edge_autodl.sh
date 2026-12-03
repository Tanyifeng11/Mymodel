#!/bin/bash
set -euo pipefail

project="$1"
run="$2"
dataset="$3"
alexnet="$4"
shift 4
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/tools:$PWD/utils${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCH_CUDNN_V8_API_DISABLED=1

vae="$project/models/stable-diffusion-v1-5/vae"
common=(--run "$run" --data "$dataset" --vae "$vae" --device cuda:0)
capture=(--run "$run" --project "$project" --data "$dataset" "$@")

python -m tools.e20_vae_edge_capture "${capture[@]}" --splits train select
python -m tools.e20_vae_edge_run qualify "${common[@]}"
python -m tools.e20_vae_edge_run train "${common[@]}" --arm data
python -m tools.e20_vae_edge_run train "${common[@]}" --arm guided
python -m tools.e20_vae_edge_capture "${capture[@]}" --splits dev palette
python -m tools.e20_vae_edge_run score "${common[@]}" --alexnet "$alexnet"
