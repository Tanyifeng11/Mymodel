#!/bin/bash
# Slurm worker. Submit from an experiment's code checkout with run.sh MODEL STAGE [BRANCH] [END].
set -euo pipefail
suite="${BF_SUITE:-$HOME/BF-ControlNet-Sketch/suite}"
py="${BF_PYTHON:-$HOME/.conda/envs/Mymodel/bin/python}"
manifests="$HOME/BF-ControlNet-Sketch/manifests"
bf="$HOME/BF-Fashion-/eval_output/existing_metrics_20261127_y8OWMr"
export PYTHONPATH="$bf/fidlib${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
model="${1:?model}"; stage="${2:?stage}"; branch="${3:-single}"; end="${4:-0}"
case "$model" in
    controlnet) root="$HOME/BF-ControlNet-Sketch"; label="ControlNet (Sketch)" ;;
    unicontrolnet) root="$HOME/BF-Uni-ControlNet"; label="Uni-ControlNet" ;;
    t2iadapter) root="$HOME/BF-T2I-Adapter"; label="T2I-Adapter (Sketch + Style)" ;;
    *) echo "Unknown model $model" >&2; exit 2 ;;
esac
base="$HOME/Mymodel/models/stable-diffusion-v1-5"
clip="${BF_CLIP:-$HOME/Mymodel/models/clip/models/image_encoder}"
entry="$suite/$model/model.py"
out="$root/run-20261129"
mkdir -p "$out/logs"
printf 'runtime job=%s node=%s revision=%s model=%s stage=%s branch=%s\n' \
    "${SLURM_JOB_ID:-local}" "$(hostname)" "$(git -C "$suite" rev-parse HEAD)" "$model" "$stage" "$branch"
"$py" - <<'PY'
import json, platform, subprocess, torch
try:
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0]
except (OSError, subprocess.SubprocessError, IndexError):
    driver = None
print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                      cuda_runtime=torch.version.cuda, driver=driver,
                      visible_gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])))
PY
if [[ "$stage" == prepare ]]; then exec "$py" "$suite/prepare.py"; fi
test -s "$manifests/registration_four.json"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?No Slurm GPUs exported}"
visible=${#devices[@]}
common=(); train_args=(); infer_args=(); train_stop=--stop-after
case "$model" in
    controlnet)
        common=(--base "$base")
        train_args=(--control-init "$HOME/cn_ipa_repro_20261022/pretrained/controlnet")
        train_stop=--until
        budget=28365 ;;
    unicontrolnet)
        common=(--upstream "$root/upstream" --weights "$root/weights/uni.ckpt" --clip "$clip" --base "$base")
        train_args=(--branch "$branch")
        if [[ "$branch" == local ]]; then budget=14183; else budget=14182; fi ;;
    t2iadapter)
        common=(--base "$base" --clip "$clip")
        train_args=(--branch "$branch" --weights "$root/weights")
        if [[ "$branch" == sketch ]]; then budget=14183; else budget=14182; fi ;;
esac
case "$stage" in
    smoke-train|smoke-render|smoke-score) out="${BF_SMOKE_ROOT:-$out/smoke}"; prefix=smoke_; small=true ;;
    train|render|score) prefix=""; small=false ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
if [[ "$stage" == *train ]]; then
    if [[ "$model" == controlnet ]]; then worker_count=4; else worker_count=2; fi
    if (( visible != worker_count )) || [[ "${BF_TRAIN_GPUS:-$worker_count}" != "$worker_count" ]]; then
        echo "Training $model/$branch requires $worker_count visible GPUs for this branch" >&2
        exit 2
    fi
    printf '{"event":"training_layout","stage":"%s","job_id":"%s","branch":"%s","world":%d,"microbatch":1,"accumulation":%d,"effective_batch":8}\n' \
        "$stage" "${SLURM_JOB_ID:-local}" "$branch" "$worker_count" "$((8/worker_count))"
    if $small; then budget=2; save_every=1; else save_every=250; fi
    if [[ "$model" == controlnet ]] && $small; then train_args+=(--smoke); fi
    if (( end > 0 )); then train_args+=("$train_stop" "$end"); fi
    exec "$py" -m torch.distributed.run --standalone --nproc_per_node="$worker_count" \
        "$entry" train "${common[@]}" "${train_args[@]}" \
        --manifest "$manifests/${prefix}train.jsonl" --output "$out/train/$branch" \
        --updates "$budget" --batch-size 1 --grad-accum "$((8/worker_count))" \
        --save-every "$save_every" --seed 42 --lr 0.00001
fi
if [[ "$stage" == *render ]]; then
    shards="${BF_RENDER_SHARDS:-4}"
    if [[ "$shards" != 4 && ( "$stage" != render || "$shards" != 2 ) ]]; then
        echo 'Only formal rendering supports an explicit two-GPU allocation' >&2
        exit 2
    fi
    "$py" - "$manifests" "${prefix}test_four" <<'PY'
import hashlib, json, sys
from pathlib import Path
folder, key = Path(sys.argv[1]), sys.argv[2]
registered = json.loads((folder / "registration_four.json").read_text())["sha256"][key]
if hashlib.sha256((folder / (key + ".jsonl")).read_bytes()).hexdigest() != registered:
    sys.exit("Four-category inference manifest differs from its registration")
PY
    case "$model" in
        controlnet)
            infer_args=(--checkpoint "$out/train/single/final")
            if $small; then infer_args+=(--smoke); fi ;;
        unicontrolnet)
            infer_args=(--local-checkpoint "$out/train/local/adapter.pt"
                        --global-checkpoint "$out/train/global/adapter.pt") ;;
        t2iadapter)
            infer_args=(--sketch-checkpoint "$out/train/sketch/adapter-final.pt"
                        --style-checkpoint "$out/train/style/adapter-final.pt") ;;
    esac
    render=("$py" "$entry" infer "${common[@]}" "${infer_args[@]}"
        --manifest "$manifests/${prefix}test_four.jsonl" --output "$out/images" --steps 50 --cfg 7 --num-shards "$shards")
    # The controller may already have assigned this process a single rank-strided slice.
    if (( visible == 1 )); then
        index="${BF_RENDER_INDEX:-${SLURM_ARRAY_TASK_ID:-}}"
        if [[ ! "$index" =~ ^[0-3]$ ]] || (( index >= shards )); then
            echo "A single-device render worker requires a shard index below $shards" >&2
            exit 2
        fi
        exec "${render[@]}" --shard-index "$index"
    fi
    if (( visible != shards )) || [[ -n "${BF_RENDER_INDEX:-}" ]]; then
        echo "Render requires $shards visible GPUs or an explicitly assigned one-GPU shard" >&2
        exit 2
    fi
    pids=()
    for i in "${!devices[@]}"; do
        CUDA_VISIBLE_DEVICES="${devices[$i]}" "${render[@]}" --shard-index "$i" &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
    exit "$status"
fi
score_args=()
score_runner=()
score_gpus=1
if $small; then
    score_args+=(--smoke)
    score_runner=(-m torch.distributed.run --standalone --nproc_per_node=4)
    score_gpus=4
fi
if (( visible != score_gpus )); then echo "$stage requires $score_gpus visible GPU(s)" >&2; exit 2; fi
exec "$py" "${score_runner[@]}" \
    "$suite/score.py" --manifest "$manifests/${prefix}test_four.jsonl" \
    --images "$out/images" --output "$out/scores" --model "$label" \
    --device cuda "${score_args[@]}"
