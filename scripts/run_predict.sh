#!/usr/bin/env bash
# Single-PDB inference using the bundled two-branch checkpoint.
#
# Required env vars:
#   PDB          input .pdb file path
# Optional:
#   PYTHON       Python executable (default: python3)
#   CHECKPOINT   model weights (default: <repo>/weights/best_model.pth)
#   DEVICE       cuda:0 or cpu (default: auto-detect)
#   TOP_K        number of top-ranked pairs to return, 0=all (default: 20)
#   OUTPUT_JSON  optional JSON output file
#   OUTPUT_CSV   optional CSV output file
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/.."
PYTHON="${PYTHON:-python3}"
CHECKPOINT="${CHECKPOINT:-$ROOT/weights/best_model.pth}"
TOP_K="${TOP_K:-20}"
: "${PDB:?Missing required environment variable PDB}"

ARGS=(--pdb "$PDB" --checkpoint "$CHECKPOINT" --top-k "$TOP_K")
if [[ -n "${DEVICE:-}" ]]; then ARGS+=(--device "$DEVICE"); fi
if [[ -n "${OUTPUT_JSON:-}" ]]; then ARGS+=(--output-json "$OUTPUT_JSON"); fi
if [[ -n "${OUTPUT_CSV:-}" ]]; then ARGS+=(--output-csv "$OUTPUT_CSV"); fi

"$PYTHON" -u "$ROOT/code/predict_pdb.py" "${ARGS[@]}"
