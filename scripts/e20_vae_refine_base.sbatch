#!/usr/bin/env bash
set -euo pipefail

# All paths and the common selected step come from the frozen experiment receipts.
project="${1:?Mymodel directory}"
run="${2:?Base latent cache directory}"
checkpoint="${3:?Verified epoch-20 Base checkpoint}"
selected="${4:?Frozen DTRS checkpoint update}"
runtime="${5:?Frozen inference source directory}"
loader="${6:?Frozen inference loader}"
alexnet="${7:?Archived AlexNet weights}"
inception="${8:?Archived FID Inception weights}"
python="$HOME/.conda/envs/Mymodel/bin/python"
export PYTHONPATH="$PWD:$PWD/tools:$PWD/utils:$PWD/vendor/pytorch_fid-0.3.0-py3-none-any.whl:$project/output_eval/sd_bfm_fresh_20261113/dependencies"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TORCH_CUDNN_V8_API_DISABLED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
vae="$project/models/stable-diffusion-v1-5/vae"
test -s "$run/base_preparation.json"
exec 9>"$run/gpu.lock"
flock -n 9

if [[ ! -s "$run/cpu_latents.json" ]]; then
    "$python" -m tools.e20_vae_fabric_v21_data encode_real --run "$run" --vae "$vae"
fi
if [[ ! -s "$run/cache_qualification.json" ]]; then
    "$python" -m tools.e20_vae_edge_capture --run "$run" --project "$project" --data "$run/bf_inputs" \
        --runtime-source "$runtime" --runtime-loader "$loader" --generator-checkpoint "$checkpoint" \
        --splits train select dev select_palette dev_palette
    "$python" -m tools.e20_vae_fabric_v21_data qualify --run "$run" --vae "$vae"
fi
"$python" -m tools.e20_vae_refine_run canonical --base base --matched-selection-step "$selected" \
    --run "$run" --out "$run/refiner" --vae "$vae" --alexnet "$alexnet" --inception "$inception"
