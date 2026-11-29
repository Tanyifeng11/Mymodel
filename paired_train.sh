#!/bin/bash
# Split the allocation evenly between the two independently trained branches.
set -euo pipefail
suite="${BF_SUITE:-$HOME/BF-ControlNet-Sketch/suite}"
model="${1:?model}"; phase="${2:?smoke or formal}"; end="${3:-0}"
case "$model" in
    unicontrolnet) branches=(local global) ;;
    t2iadapter) branches=(sketch style) ;;
    *) echo "Expected a two-branch model" >&2; exit 2 ;;
esac
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?No Slurm GPUs exported}"
case "${#devices[@]}" in
    2|4) per_branch=$((${#devices[@]} / 2)) ;;
    *) echo 'Expected two or four allocated GPUs' >&2; exit 2 ;;
esac
run_branch() {
    local i="$1"
    local start=$((i * per_branch))
    local slice=("${devices[@]:start:per_branch}")
    local IFS=,
    export CUDA_VISIBLE_DEVICES="${slice[*]}" BF_TRAIN_GPUS="$per_branch"
    if [[ "$phase" == smoke ]]; then
        bash "$suite/run.sh" "$model" smoke-train "${branches[$i]}" 1 &&
        bash "$suite/run.sh" "$model" smoke-train "${branches[$i]}" 2
    else
        bash "$suite/run.sh" "$model" train "${branches[$i]}" "$end"
    fi
}
run_branch 0 & left=$!
run_branch 1 & right=$!
status=0
wait "$left" || status=$?
wait "$right" || status=$?
(( status == 0 )) || exit "$status"
if [[ "$phase" == smoke ]]; then
    bash "$suite/run.sh" "$model" smoke-render
    bash "$suite/run.sh" "$model" smoke-score
fi
