#!/bin/bash
set -euo pipefail

suite=$1
root=$2
shift 2
mkdir -p "$root/evaluation" "$root/logs"
jobs="$root/evaluation/jobs.metrics.tsv"
exec 8>"$root/submit.lock"
flock 8
touch "$jobs"

for arm in "$@"; do
    case "$arm" in
        base|outside|inside) ;;
        *) exit 2 ;;
    esac
    if awk -v arm="$arm" '$1==arm {found=1} END{exit !found}' "$jobs"; then
        continue
    fi
    train_id=$(awk -v arm="$arm" '$1==arm {print $2}' "$root/jobs.train.tsv")
    [[ "$train_id" =~ ^[0-9]+$ ]]
    after=()
    if [[ ! -s "$root/training/$arm/complete.json" ]]; then
        after=( "--dependency=afterok:$train_id" --kill-on-invalid-dep=yes )
    fi
    job=$(sbatch --parsable --partition=gpu --nodes=1 --ntasks=1 --cpus-per-task=16 \
        --gres=gpu:A30:2 --mem=96G --time=18:00:00 "${after[@]}" \
        --job-name="loss20-$arm-eval" --output="$root/logs/evaluate-$arm-%j.log" \
        "$suite/loss20_eval_arm.sbatch" "$suite" "$root" "$arm")
    printf '%s\t%s\n' "$arm" "${job%%;*}" >> "$jobs"
done
cat "$jobs"
