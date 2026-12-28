#!/usr/bin/env bash
# EB-NeRD experiment with the paper's settings. Usage: run_ebnerd.sh clicks.csv [extra options]
set -euo pipefail
csv="$(realpath "${1:?Usage: run_ebnerd.sh path/to/clicks.csv}")"
shift
cd "$(dirname "$0")/.."

perspect-train \
  --dataset csv --csv-path "$csv" \
  --n-train-days 21 --n-test-days 15 --top-categories 10 \
  --train-case-mode prefix --eval-case-mode prefix \
  --epochs 5 --specialist-epochs 5 --batch-size 128 --temperature 0.2 \
  --lambda-cl 0.10 --lambda-csc 0.10 --lambda-cspc 0.05 --seeds 42 \
  --output-dir outputs/ebnerd --out-prefix ebnerd "$@"
