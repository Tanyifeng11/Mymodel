#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
experiment="$HOME/Uni-ControlNet-MMD"
mkdir -p "$experiment/logs"
exec 9>"$experiment/submit.lock"
flock 9
if [[ ! -s "$experiment/job.id" ]]; then
    id="$(sbatch --parsable --output="$experiment/logs/%x-%j.log" baselines/uni_controlnet/job.sh)"
    printf '%s\n' "${id%%;*}" > "$experiment/job.id.tmp"
    mv "$experiment/job.id.tmp" "$experiment/job.id"
fi
cat "$experiment/job.id"
