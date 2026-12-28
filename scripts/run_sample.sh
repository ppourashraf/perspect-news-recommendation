#!/usr/bin/env bash
# Run the full pipeline on the made-up sample. Takes about two minutes on a CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

perspect-train \
  --dataset csv --csv-path sample_data/sample_clicks.csv \
  --n-train-days 10 --n-test-days 3 \
  --train-case-mode prefix --eval-case-mode prefix \
  --epochs 3 --specialist-epochs 3 --batch-size 32 --meta-max-cases 500 \
  --target-mode last-item \
  --output-dir outputs/sample --out-prefix sample "$@"
