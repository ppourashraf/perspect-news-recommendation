#!/usr/bin/env bash
# Synthetic Syracuse experiment with the settings in the original notes.
set -euo pipefail
cd "$(dirname "$0")/.."

python paper_scripts/perspect_exact_csc_cspc.py \
  --dataset synthetic --n-train-days 10 --n-test-days 3 \
  --epochs 5 --specialist-epochs 5 --batch-size 128 --temperature 0.2 \
  --lambda-cl 0.10 --lambda-csc 0.10 --lambda-cspc 0.05 --seeds 42 \
  --output-dir outputs/synthetic --out-prefix synthetic "$@"
