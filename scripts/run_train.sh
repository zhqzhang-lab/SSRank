#!/usr/bin/env bash
# Stage C: train the geometry ranker on a processed dataset.
#
# Required env vars:
#   DATASET   processed dataset directory
#   RUN_DIR   output directory for this training run (must not exist)
# Optional: PYTHON, DEVICE (default cuda:0), WORKERS (default 8), EPOCHS (default 50),
#           MODEL_FLAGS (e.g. "--model-variant graph_only_v1" for ablations).
set -euo pipefail

CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/../code"
PYTHON="${PYTHON:-python3}"
DEVICE="${DEVICE:-cuda:0}"
WORKERS="${WORKERS:-8}"
EPOCHS="${EPOCHS:-50}"
MODEL_FLAGS="${MODEL_FLAGS:-}"
for v in DATASET RUN_DIR; do : "${!v:?Missing required environment variable $v}"; done

# shellcheck disable=SC2086
"$PYTHON" -u "$CODE/train_geometry.py" \
  --dataset "$DATASET" --run-dir "$RUN_DIR" --device "$DEVICE" \
  --epochs "$EPOCHS" --workers "$WORKERS" --cpu-threads 4 \
  --batch-groups 256 --eval-batch-pairs 1024 --hidden 64 --layers 2 \
  --lr 1e-3 --weight-decay 1e-4 --negative-ratio 5 --bce-weight 0.25 \
  --seed 42 --full-eval-every 5 --monitor-proteins 64 --patience 10 \
  --log-every 50 $MODEL_FLAGS

echo "Training finished; see $RUN_DIR/status.json (best_model.pth selected by full development MAP)."
