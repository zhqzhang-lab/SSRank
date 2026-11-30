# DiSRank: Two-Branch Disulfide Bond Predictor

Identity-free two-branch geometry ranker for protein disulfide bond prediction from backbone structure:
- **Branch 1 (Local Atom + Line Graph)**: rotation/translation-invariant 5-atom-per-residue graph (`N, CA, C, O` + backbone-reconstructed idealized `CB`) with 2-layer `GeometryLayer` and angular line-graph message passing.
- **Branch 2 (Pair Geometry)**: symmetric 32-dim residue-pair geometry descriptor (5×5 inter-residue atom distance matrix, chain/sequence separation context, and relative orientation).
- **Candidate rule**: `CA–CA <= 8.0 Å` and `CB–CB <= 6.0 Å`.

This repository contains the complete pipeline from mmCIF/PDB preprocessing to model training, evaluation, bundled pretrained weights, and single-PDB inference.

## Repository Structure

```text
.
├── weights/
│   ├── best_model.pth      # Trained two_branch_v1 checkpoint (epoch 50, dev MAP=0.536047, Recall@20=0.732496)
│   ├── run_config.json     # Training & model configuration
│   └── history.csv         # 50-epoch training & development evaluation log
├── code/
│   ├── predict_pdb.py      # Single-PDB inference script (returns ranked candidate pairs)
│   ├── train_geometry.py   # Model training entry point
│   ├── evaluate_geometry.py# Full development-set evaluation
│   ├── model_geometry.py   # GeometryRanker (two_branch_v1 / graph_only_v1 / geometry_only_v1)
│   ├── build_graph_dataset.py / build_nos_train_expansion.py / assemble_full_rebuild_noS.py
│   ├── convert_mmcif_to_pdb.py / split_train_development.py / audit_graph_dataset.py
│   └── geometry.py / local_graph.py / sampling.py / training_data.py / training_engine.py / pt_cache.py
├── scripts/
│   ├── run_predict.sh      # Single-PDB inference wrapper
│   ├── run_preprocess.sh   # Stage A: mmCIF -> PDB -> backbone-geometry graph dataset
│   └── run_train.sh        # Stage B: training on processed dataset
└── requirements.txt
```

## Requirements

Python 3.9+ and packages in `requirements.txt` (`torch`, `numpy`, `scipy`, `biopython`, `numba`).
`mmseqs2` is only needed if running the homology screen in Stage A preprocessing.

## Quick Start: Single-PDB Inference

Run inference on a `.pdb` file using the bundled `weights/best_model.pth`:

```bash
python code/predict_pdb.py --pdb /path/to/protein.pdb --top-k 20
```

Save results to JSON and/or CSV:

```bash
python code/predict_pdb.py \
  --pdb /path/to/protein.pdb \
  --top-k 20 \
  --output-json result.json \
  --output-csv result.csv
```

Or via the wrapper script:

```bash
PDB=/path/to/protein.pdb OUTPUT_JSON=result.json bash scripts/run_predict.sh
```

> Note: Output `score` values are model ranking logits (higher means more likely to form a disulfide bond), not calibrated probabilities.

## Full Pipeline: Preprocessing & Training

### Stage A — Preprocessing (mmCIF to backbone-geometry graph dataset)

```bash
CIF_DIR=/data/rcsb_mmcif_gz \
IDS=/data/ids.txt \
ORIGINAL_TRAIN_IDS=/data/train_ids.txt \
DEVELOPMENT_IDS=/data/dev_ids.txt \
ADDITION_CANDIDATE_IDS=/data/addition_ids.txt \
WORK_DIR=/data/work \
bash scripts/run_preprocess.sh
```

### Stage B — Training

```bash
DATASET=/data/work/processed_train \
RUN_DIR=/data/work/runs/two_branch_exp1 \
bash scripts/run_train.sh
```
