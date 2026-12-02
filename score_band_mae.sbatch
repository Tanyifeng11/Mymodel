#!/bin/bash
set -euo pipefail

suite=$1
result=$2
home_dir="$HOME"
scorer="$home_dir/BF-Fashion-/eval_output/existing_metrics_20261127_y8OWMr"
imag="$home_dir/Mymodel/output_eval/imaggarment_fullfid_20261128_VDW7uP"
manifest="$home_dir/BF-ControlNet-Sketch/manifests/test_four.jsonl"
py="$home_dir/.conda/envs/Mymodel/bin/python"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

printf '5ed5c7d83efd31b01d7fb6b4b66c9d8671922a5a4d18f7625acca428293d84ee  %s\n' "$scorer/manifest/pairs.csv" | sha256sum -c -
printf '5ab11ee340c439b5919cc38170bf867e05c65b8e09cf7b84b98611a70bf0bea9  %s\n' "$imag/scores/pairs.csv" | sha256sum -c -

args=(--manifest "$manifest" --scorer-dir "$scorer" --workers "$SLURM_CPUS_PER_TASK"
      --index bf "$scorer/manifest/pairs.csv" 12777
      --index imag "$imag/scores/pairs.csv" 13201
      --cnipa "$home_dir/cnipa_epoch5_eval_20261128_nlfN6u"
      --formal uni "$home_dir/BF-Uni-ControlNet/run-20261129"
      --formal controlnet "$home_dir/BF-ControlNet-Sketch/run-20261129"
      --formal t2i "$home_dir/BF-T2I-Adapter/run-20261129"
      --formal off "$home_dir/b_archive_align_20261202/off"
      --formal four "$home_dir/b_archive_align_20261202/four")
"$py" "$suite/score_band_mae.py" --output "$result/smoke" --smoke 16 "${args[@]}"
"$py" "$suite/score_band_mae.py" --output "$result/server" "${args[@]}"
archive="$result/band-mae-$SLURM_JOB_ID.tar.gz"
tar -C "$result/server" -czf "$archive.part" summary.json band_per_image.csv reference.csv
mv "$archive.part" "$archive"
sha256sum "$archive"
