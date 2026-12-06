#!/usr/bin/env bash
#SBATCH --job-name=mmd_e1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:A30:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00

set -euo pipefail
source_root="$1"
project="$2"
data="$3"
audit="$4"
out="$5"
python="$HOME/.conda/envs/Mymodel/bin/python"
sd="$project/models/stable-diffusion-v1-5"
clip="$project/models/clip"
cd "$source_root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies"

"$python" -m tools.mmd_dtrs_data --data "$data" --audit "$audit" --out "$out/data"

train_texture() {
    local directory="$1"
    shift
    "$python" train_texture_adapter.py \
        --pretrained_model_name_or_path "$sd" --image_encoder_path "$clip" \
        --data_json_file "$out/data/train.json" --data_root_path "$data" \
        --validation_data_json_file "$out/data/select.json" \
        --output_dir "$directory" --width 384 --height 512 \
        --num_train_epochs 3 --train_batch_size 1 --gradient_accumulation_steps 8 \
        --dataloader_num_workers 2 --learning_rate 2e-5 --lr_warmup_steps 300 \
        --bf_num_tokens 16 --texture_preprocess_mode plain_resize --i_drop_rate 0.02 \
        --t_drop_rate 0.02 --ti_drop_rate 0.02 --mixed_precision fp16 \
        --validation_steps 638 --save_steps 638 --report_to none --fixed_seed 42 --seed 42 "$@"
}

train_gam() {
    local directory="$1"
    local texture="$2"
    shift 2
    "$python" train_GAM_texture_joint.py \
        --pretrained_model_name_or_path "$sd" --pretrained_vae_model_path "$sd/vae" \
        --image_encoder_path "$clip" --dataset_json_path "$out/data/train.json" \
        --data_root_path "$data" --texture_adapter_ckpt "$texture" --output_dir "$directory" \
        --width 384 --height 512 --layer_group_enabled 1 --texture_condition_mode token \
        --texture_preprocess_mode plain_resize --texture_mode patch_resampled --bf_num_tokens 16 \
        --train_batch_size 1 --gradient_accumulation_steps 8 --num_train_epochs 5 \
        --checkpointing_epochs 1 --dataloader_num_workers 2 --learning_rate 5e-5 \
        --num_warmup_steps 500 --mixed_precision fp16 --lambda_style 1.0 --lambda_edge 0.05 \
        --lambda_texture_color 0.1 --style_loss_type gram --joint_t_drop_rate 0.2 \
        --joint_i_drop_rate 0.05 --joint_ti_drop_rate 0.05 --report_to none \
        --val_vis_steps 0 --vis_every_n_steps 0 --seed 42 "$@"
}

texture="$out/texture/checkpoint-final/texture_adapter.bin"
e1="$out/e1/checkpoint-final/joint_model.pt"
if [[ ! -s "$out/e1_smoke.ok" ]]; then
    train_texture "$out/smoke/texture" --max_train_steps 3
    train_gam "$out/smoke/e1" "$out/smoke/texture/checkpoint-final/texture_adapter.bin" --max_train_steps 3
    printf '%s\n' MMD_E1_SMOKE_PASSED > "$out/e1_smoke.ok"
fi
if [[ ! -s "$texture" ]]; then
    resume=()
    if compgen -G "$out/texture/checkpoint-[0-9]*" > /dev/null; then
        resume=(--resume_from_checkpoint latest)
    fi
    train_texture "$out/texture" "${resume[@]}"
fi
if [[ ! -s "$e1" ]]; then
    resume=()
    mkdir -p "$out/e1"
    latest="$(find "$out/e1" -mindepth 2 -maxdepth 2 -path '*/checkpoint-[0-9]*/joint_model.pt' \
        -print 2>/dev/null | sort -V | tail -1)"
    if [[ -n "$latest" ]]; then resume=(--resume_from_checkpoint "$latest"); fi
    train_gam "$out/e1" "$texture" "${resume[@]}"
fi
sha256sum "$texture" "$e1" > "$out/e1.sha256.tmp"
mv "$out/e1.sha256.tmp" "$out/e1.sha256"
echo MMD_E1_READY
