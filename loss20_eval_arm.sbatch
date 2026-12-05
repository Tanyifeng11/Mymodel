#!/bin/bash
set -euo pipefail

suite=$1
root=$2
arm=$3
case "$arm" in
    base|outside|inside) ;;
    *) exit 2 ;;
esac

renderer="$root/source-pinned"
run="$root/evaluation/$arm"
manifest="$HOME/BF-ControlNet-Sketch/manifests/test_four.jsonl"
scorer="$HOME/BF-Fashion-/eval_output/existing_metrics_20261127_y8OWMr"
py="$HOME/.conda/envs/Mymodel/bin/python"
deps="$HOME/Mymodel/output_eval/sd_bfm_fresh_20261113/dependencies"
label="E1 BFM epoch 20 ($arm)"
mkdir -p "$run"
exec 9>"$run/benchmark.lock"
flock -n 9
test "$(git -C "$renderer" rev-parse HEAD)" = 7318da264cccf0f552fc5033967de0251d1abf9e
jq -e --arg arm "$arm" '.arm==$arm and .epochs==20 and .updates==113460 and .world==2 and .smoke==false' \
    "$root/training/$arm/complete.json" >/dev/null

export PATH="$(dirname "$py"):$PATH"
export PYTHONPATH="$deps:$renderer:$renderer/tools"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
cd "$renderer"
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?Two allocated A30 GPUs are required}"
[[ "${#gpus[@]}" -eq 2 && "${gpus[0]}" != "${gpus[1]}" ]]
echo "RENDER $arm on two A30 GPUs. Job $SLURM_JOB_ID. Scoring revision $(git -C "$suite" rev-parse HEAD)."

pids=()
for shard in 0 1; do
    (
        export CUDA_VISIBLE_DEVICES="${gpus[$shard]}"
        "$py" -m tools.e1_bfm_loss20_eval render --root "$root" --arm "$arm" --shard "$shard"
    ) &
    pids+=( "$!" )
done
failed=0
for worker in "${pids[@]}"; do wait "$worker" || failed=1; done
[[ "$failed" -eq 0 ]]

cd "$suite"
"$py" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 \
    "$suite/score.py" --manifest "$manifest" --images "$run/images" \
    --output "$run/scores" --model "$label" --device cuda --workers 3
(
    export CUDA_VISIBLE_DEVICES="${gpus[0]}"
    "$py" "$suite/score_cs.py" --manifest "$manifest" --scored-run "$run" --device cuda --workers 3
) &
cs_pid=$!
"$py" "$suite/score_band_mae.py" --manifest "$manifest" --scorer-dir "$scorer" \
    --formal "$arm" "$run" --output "$run/band" --workers 6 &
band_pid=$!
failed=0
wait "$cs_pid" || failed=1
wait "$band_pid" || failed=1
[[ "$failed" -eq 0 ]]

"$py" "$suite/loss20_metrics.py" --root "$root" --arm "$arm" --manifest "$manifest" \
    --common-pairs "$scorer/manifest/pairs.csv"
package="$root/evaluation/epoch20-$arm-metrics-$SLURM_JOB_ID.tar.gz"
tar -czf "$package.part" -C "$root" protocol.json "training/$arm/complete.json" \
    -C "$run" benchmark-summary.json shard-0/render.json shard-1/render.json \
    scores/summary.json scores/protocol.json scores/per_image.csv \
    clipscore/cs_summary.json clipscore/cs_per_image.csv band/summary.json band/band_per_image.csv band/reference.csv
mv "$package.part" "$package"
sha256sum "$package"
