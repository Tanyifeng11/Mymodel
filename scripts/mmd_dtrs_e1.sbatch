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
previous_job="${6:-}"
dtrs_job="${7:-}"
python="$HOME/.conda/envs/Mymodel/bin/python"
sd="$project/models/stable-diffusion-v1-5"
clip="$project/models/clip"
cd "$source_root"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$source_root:$source_root/tools:$source_root/utils:$project/output_eval/sd_bfm_fresh_20261113/dependencies"

"$python" -m tools.mmd_dtrs_data --data "$data" --audit "$audit" --out "$out/data"

world="${SLURM_GPUS_ON_NODE:-1}"
case "$world" in 1|2|4|8) ;; *) exit 2 ;; esac
accumulation=$((8 / world))
launch=("$python")
if ((world > 1)); then
    launch+=(-m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$world")
fi
echo "MMD_E1_WORLD_SIZE $world accumulation $accumulation"

train_texture() {
    local directory="$1"
    shift
    "${launch[@]}" train_texture_adapter.py \
        --pretrained_model_name_or_path "$sd" --image_encoder_path "$clip" \
        --data_json_file "$out/data/train.json" --data_root_path "$data" \
        --validation_data_json_file "$out/data/select.json" \
        --output_dir "$directory" --width 384 --height 512 \
        --num_train_epochs 3 --train_batch_size 1 --gradient_accumulation_steps "$accumulation" \
        --dataloader_num_workers 2 --learning_rate 2e-5 --lr_warmup_steps 300 \
        --bf_num_tokens 16 --texture_preprocess_mode plain_resize --i_drop_rate 0.02 \
        --t_drop_rate 0.02 --ti_drop_rate 0.02 --mixed_precision fp16 \
        --validation_steps 638 --save_steps 638 --report_to none --fixed_seed 42 --seed 42 "$@"
}

train_gam() {
    local directory="$1"
    local texture="$2"
    shift 2
    "${launch[@]}" train_GAM_texture_joint.py \
        --pretrained_model_name_or_path "$sd" --pretrained_vae_model_path "$sd/vae" \
        --image_encoder_path "$clip" --dataset_json_path "$out/data/train.json" \
        --data_root_path "$data" --texture_adapter_ckpt "$texture" --output_dir "$directory" \
        --width 384 --height 512 --layer_group_enabled 1 --texture_condition_mode token \
        --texture_preprocess_mode plain_resize --texture_mode patch_resampled --bf_num_tokens 16 \
        --train_batch_size 1 --gradient_accumulation_steps "$accumulation" --num_train_epochs 5 \
        --checkpointing_epochs 1 --dataloader_num_workers 2 --learning_rate 5e-5 \
        --num_warmup_steps 500 --mixed_precision fp16 --lambda_style 1.0 --lambda_edge 0.05 \
        --lambda_texture_color 0.1 --style_loss_type gram --joint_t_drop_rate 0.2 \
        --joint_i_drop_rate 0.05 --joint_ti_drop_rate 0.05 --report_to none \
        --val_vis_steps 0 --vis_every_n_steps 0 --seed 42 --schedule_per_update "$@"
}


ready_texture_checkpoint() {
    local path="$1" step="$2"
    local file
    for file in pytorch_model.bin optimizer.bin scheduler.bin scaler.pt random_states_0.pkl texture_adapter.bin; do
        [[ -s "$path/$file" ]] || return 1
    done
    # The original job emits the epoch copy only after the numbered checkpoint is complete.
    [[ -s "$out/texture/checkpoint-epoch-$((step / 638))/texture_adapter.bin" ]]
}

resume_checkpoint=""
switch_from_single_gpu() {
    local prior="$1" dtrs="$2" step checkpoint="" state current_dependency
    while [[ ! -s "$out/e1.sha256" && ! -s "$out/texture/checkpoint-final/texture_adapter.bin" ]]; do
        checkpoint=""
        for step in 1914 1276 638; do
            if ready_texture_checkpoint "$out/texture/checkpoint-$step" "$step"; then
                checkpoint="$out/texture/checkpoint-$step"
                break
            fi
        done
        if [[ -n "$checkpoint" ]]; then break; fi
        state="$(squeue -h -j "$prior" -o '%T')"
        if [[ -z "$state" ]]; then
            echo "Original E1 job stopped before writing a complete texture checkpoint." >&2
            exit 1
        fi
        echo MMD_WAITING_FOR_TEXTURE_CHECKPOINT
        sleep 20
    done
    if [[ -s "$out/e1.sha256" ]]; then
        echo MMD_E1_ALREADY_COMPLETE
        return
    fi

    if [[ -n "$checkpoint" && "$step" -lt 1914 ]]; then
        train_texture "$out/smoke-ddp-$world/resume-$step" --resume_from_checkpoint "$checkpoint" \
            --resume_epoch_boundary_only --max_train_steps "$((step + 1))" --validation_steps 0
        resume_checkpoint="$checkpoint"
        echo MMD_MULTIGPU_RESUME_CHECK_PASSED "$step"
    fi

    state="$(squeue -h -j "$dtrs" -o '%T')"
    current_dependency="$(scontrol show job "$dtrs" -o | tr ' ' '\n' | sed -n 's/^Dependency=//p')"
    [[ "$state" == PENDING && "$current_dependency" == "afterok:$prior("* ]]
    scontrol update JobId="$dtrs" Dependency="afterok:$SLURM_JOB_ID"
    scontrol show job "$dtrs" -o | grep -q "Dependency=afterok:$SLURM_JOB_ID("
    printf 'previous_job=%s\nreplacement_job=%s\ndtrs_job=%s\ncheckpoint=%s\nworld_size=%s\n' \
        "$prior" "$SLURM_JOB_ID" "$dtrs" "$checkpoint" "$world" > "$out/gpu_migration.$SLURM_JOB_ID.txt"
    echo MMD_MULTIGPU_TAKEOVER "$prior" "$SLURM_JOB_ID" "$checkpoint"
    if ! scancel "$prior"; then
        scontrol update JobId="$dtrs" Dependency="afterok:$prior"
        exit 1
    fi
    while [[ -n "$(squeue -h -j "$prior" -o '%T')" ]]; do sleep 3; done
}


texture="$out/texture/checkpoint-final/texture_adapter.bin"
e1="$out/e1/checkpoint-final/joint_model.pt"
smoke="$out/smoke"
if ((world > 1)); then smoke="$out/smoke-ddp-$world"; fi
if [[ ! -s "$smoke/passed" && ( "$world" != 1 || ! -s "$out/e1_smoke.ok" ) ]]; then
    train_texture "$smoke/texture" --max_train_steps 3 --validation_steps 0
    train_gam "$smoke/e1" "$smoke/texture/checkpoint-final/texture_adapter.bin" --max_train_steps 3
    printf '%s\n' MMD_E1_SMOKE_PASSED > "$smoke/passed"
fi
if [[ -n "$previous_job" ]]; then
    switch_from_single_gpu "$previous_job" "$dtrs_job"
fi
if [[ ! -s "$texture" ]]; then
    resume=()
    if [[ -n "$resume_checkpoint" ]]; then
        resume=(--resume_from_checkpoint "$resume_checkpoint" --resume_epoch_boundary_only)
    elif compgen -G "$out/texture/checkpoint-[0-9]*" > /dev/null; then
        resume=(--resume_from_checkpoint latest --resume_epoch_boundary_only)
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
