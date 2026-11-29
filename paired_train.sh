#!/bin/bash
# Run independently trained branches concurrently on the two devices allocated to this job.
set -euo pipefail
suite="${BF_SUITE:-$HOME/BF-ControlNet-Sketch/suite}"
model="${1:?model}"; phase="${2:?smoke or formal}"; end="${3:-0}"
case "$model" in
    unicontrolnet) branches=(local global) ;;
    t2iadapter) branches=(sketch style) ;;
    *) echo "Expected a two-branch model" >&2; exit 2 ;;
esac
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:?No Slurm GPUs exported}"
[[ "${#devices[@]}" -eq 2 ]] || { echo 'Expected two allocated GPUs' >&2; exit 2; }
run_branch() {
    local i="$1"
    export CUDA_VISIBLE_DEVICES="${devices[$i]}" BF_TRAIN_GPUS=1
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
