#!/usr/bin/env bash
# Stage A: rebuild the backbone-geometry graph dataset from mmCIF files.
#
# Required env vars:
#   CIF_DIR                   directory of *.cif / *.cif.gz files
#   IDS                       file of PDB IDs to rebuild (one per line, already
#                             homology-screened when PRE_SCREENED=1)
#   ORIGINAL_TRAIN_IDS        established training IDs
#   DEVELOPMENT_IDS           fixed development IDs
#   ADDITION_CANDIDATE_IDS    audited additional training candidate IDs
#   WORK_DIR                  output workspace (needs several hundred GB free)
# Optional: PYTHON (default python3), WORKERS (default 8), MMSEQS (default mmseqs),
#           PRE_SCREENED (default 1; set 0 to run the mmseqs development screen).
set -euo pipefail

CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/../code"
PYTHON="${PYTHON:-python3}"
WORKERS="${WORKERS:-8}"
MMSEQS="${MMSEQS:-mmseqs}"
SEQUENCE_CACHE="${SEQUENCE_CACHE:-}"
PRE_SCREENED="${PRE_SCREENED:-1}"
for v in CIF_DIR IDS ORIGINAL_TRAIN_IDS DEVELOPMENT_IDS ADDITION_CANDIDATE_IDS WORK_DIR; do
  : "${!v:?Missing required environment variable $v}"
done

PDB_DIR="$WORK_DIR/pdb_all_training"
BUILD_DIR="$WORK_DIR/build_all"
DATASET="$WORK_DIR/processed_train"
mkdir -p "$WORK_DIR"

"$PYTHON" -u "$CODE/convert_mmcif_to_pdb.py" \
  --input-dir "$CIF_DIR" --output-dir "$PDB_DIR" \
  --ids-file "$IDS" --workers "$WORKERS"

if [[ "$PRE_SCREENED" == "1" ]]; then
  EMPTY="$WORK_DIR/.empty_ids.txt"; : > "$EMPTY"
  "$PYTHON" -u "$CODE/build_nos_train_expansion.py" \
    --input-pdb-dir "$PDB_DIR" --retained-ids "$IDS" \
    --existing-ids "$EMPTY" --development-ids "$EMPTY" \
    --pre-screened --output-dir "$BUILD_DIR" --workers "$WORKERS"
  rm -f "$EMPTY"
else
  EXTRA_SCREEN_ARGS=()
  if [[ -n "$SEQUENCE_CACHE" ]]; then EXTRA_SCREEN_ARGS+=(--sequence-cache "$SEQUENCE_CACHE"); fi
  "$PYTHON" -u "$CODE/build_nos_train_expansion.py" \
    --input-pdb-dir "$PDB_DIR" --retained-ids "$IDS" \
    --existing-ids "$ORIGINAL_TRAIN_IDS" --development-ids "$DEVELOPMENT_IDS" \
    --output-dir "$BUILD_DIR" --workers "$WORKERS" --mmseqs "$MMSEQS" "${EXTRA_SCREEN_ARGS[@]}"
fi

"$PYTHON" -u "$CODE/assemble_full_rebuild_noS.py" \
  --build-dir "$BUILD_DIR" \
  --original-train-ids "$ORIGINAL_TRAIN_IDS" \
  --development-ids "$DEVELOPMENT_IDS" \
  --addition-candidate-ids "$ADDITION_CANDIDATE_IDS" \
  --output "$DATASET"

echo "Dataset assembled at: $DATASET"
