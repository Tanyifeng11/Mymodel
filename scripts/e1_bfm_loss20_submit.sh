#!/bin/bash
set -euo pipefail

root="${1:?Run directory required}"
source="${2:?Pinned Git checkout required}"
stage="${3:?Use smoke, train, or evaluate}"
dependency="${4:-}"
worker="$source/scripts/e1_bfm_loss20.sbatch"
mkdir -p "$root/logs"
common=( --parsable --partition=gpu --nodes=1 --ntasks=1 )
exec 8>"$root/submit.lock"
flock 8

case "$stage" in
    smoke)
        if [[ ! -s "$root/job.smoke" ]]; then
            sbatch "${common[@]}" --cpus-per-task=8 --gres=gpu:A30:1 --mem=64G --time=00:12:00 \
                --job-name=loss20-smoke --output="$root/logs/smoke-%j.log" \
                "$worker" "$root" "$source" smoke > "$root/job.smoke.pending"
            mv "$root/job.smoke.pending" "$root/job.smoke"
        fi
        cat "$root/job.smoke"
        ;;
    train)
        test -s "$root/smoke_passed.json"
        touch "$root/jobs.train.tsv"
        for arm in base outside inside; do
            if ! grep -q "^$arm[[:space:]]" "$root/jobs.train.tsv"; then
                job=$(sbatch "${common[@]}" --cpus-per-task=8 --gres=gpu:A30:2 --mem=128G --time=4-00:00:00 \
                    --job-name="loss20-$arm" --output="$root/logs/$arm-train-%j.log" \
                    "$worker" "$root" "$source" train "$arm")
                printf '%s\t%s\n' "$arm" "${job%%;*}" >> "$root/jobs.train.tsv"
            fi
        done
        cat "$root/jobs.train.tsv"
        ;;
    evaluate)
        if [[ ! -s "$root/job.evaluate" ]]; then
            after=()
            if [[ -n "$dependency" ]]; then
                after=( "--dependency=afterok:$dependency" --kill-on-invalid-dep=yes )
            fi
            sbatch "${common[@]}" "${after[@]}" --cpus-per-task=16 --gres=gpu:A30:2 --mem=96G --time=2-00:00:00 \
                --job-name=loss20-full --output="$root/logs/evaluate-%j.log" \
                "$worker" "$root" "$source" evaluate > "$root/job.evaluate.pending"
            mv "$root/job.evaluate.pending" "$root/job.evaluate"
        fi
        cat "$root/job.evaluate"
        ;;
    *)
        echo "Unknown stage: $stage" >&2
        exit 2
        ;;
esac
