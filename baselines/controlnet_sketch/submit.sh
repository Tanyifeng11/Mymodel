#!/usr/bin/env bash
# 在 GitHub 拉到本次提交后运行，给该实验保留唯一作业号。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
experiment="$HOME/ControlNet-Sketch-MMD"
mkdir -p "$experiment/logs"
exec 9>"$experiment/submit.lock"
flock 9
if [[ ! -s "$experiment/job.id" ]]; then
    id="$(sbatch --parsable --output="$experiment/logs/%x-%j.log" baselines/controlnet_sketch/job.sh)"
    printf '%s\n' "${id%%;*}" > "$experiment/job.id.tmp"
    mv "$experiment/job.id.tmp" "$experiment/job.id"
fi
cat "$experiment/job.id"
