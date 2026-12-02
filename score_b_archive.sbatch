#!/bin/bash
set -euo pipefail
suite="${1:?Pinned scorer checkout}"
source="${2:?128443 archive}"
root="${3:?New result directory}"
arm="${4:?off or four}"
case "$arm" in
    off) model="E2 epoch20 (B off)" ;;
    four) model="E2 epoch20 + B (four images)" ;;
    *) exit 2 ;;
esac
py="$HOME/.conda/envs/Mymodel/bin/python"
mf="$HOME/BF-ControlNet-Sketch/manifests/test_four.jsonl"
run="$root/$arm"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
"$py" "$suite/prepare_b_archive.py" --source "$source" --arm "$arm" --manifest "$mf" --output "$run"
"$py" "$suite/score.py" --device cpu --workers 6 --batch-size 8 \
    --manifest "$mf" --images "$run/images" --output "$run/scores" --model "$model"
"$py" "$suite/score_cs.py" --device cpu --workers 4 --batch-size 32 --manifest "$mf" --scored-run "$run"
target="$root/b-aligned-$arm-$SLURM_JOB_ID.tar.gz"
tar -C "$run" -czf "$target.part" archive_alignment.json scores/{summary.json,protocol.json,per_image.csv} \
    clipscore/{cs_summary.json,cs_per_image.csv}
mv "$target.part" "$target"
sha256sum "$target"
