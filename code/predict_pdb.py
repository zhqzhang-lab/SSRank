#!/usr/bin/env python3
"""Predict and rank disulfide bond candidates from a single PDB file."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from build_graph_dataset import Config, graph_data, parse_input
from geometry import angle, candidate_pairs, torsion
from local_graph import prepare
from model_geometry import GeometryRanker, ModelConfig
from training_data import device_inputs, one_patch, pack

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = REPO_ROOT / 'weights' / 'best_model.pth'


def build_pair_inputs(xyz, info, tree, pairs, cfg):
    """Build 32-dim pair features and local atom neighborhoods."""
    features = []
    locals_flat = []
    ptr = [0]
    neighborhoods = tree.query_ball_point(xyz[:, 1], cfg.local_radius)
    for i, j in pairs:
        i, j = int(i), int(j)
        dist = np.linalg.norm(xyz[i, :, None, :] - xyz[j, None, :, :], axis=-1).ravel()
        same = info[i]['chain_index'] == info[j]['chain_index']
        sep = min(abs(info[i]['chain_position'] - info[j]['chain_position']), 128) if same else 0
        phi, valid = torsion(xyz[i, 1], xyz[i, 4], xyz[j, 4], xyz[j, 1])
        ai = angle(xyz[i, 1], xyz[i, 4], xyz[j, 4])
        aj = angle(xyz[i, 4], xyz[j, 4], xyz[j, 1])
        features.append([
            *dist,
            float(same),
            np.log1p(sep) / np.log(129),
            np.sin(phi) if valid else 0.0,
            np.cos(phi) if valid else 0.0,
            float(valid),
            np.cos(ai),
            np.cos(aj),
        ])
        local = sorted(
            set(neighborhoods[i])
            | set(neighborhoods[j])
            | set(range(5 * i, 5 * i + 5))
            | set(range(5 * j, 5 * j + 5))
        )
        locals_flat.extend(local)
        ptr.append(len(locals_flat))
    count = len(pairs)
    return dict(
        pair_index=torch.as_tensor(pairs.T, dtype=torch.long),
        pair_features=torch.as_tensor(np.array(features).reshape(count, 32), dtype=torch.float32),
        local_atom_indices=torch.as_tensor(locals_flat, dtype=torch.long),
        local_atom_ptr=torch.as_tensor(ptr, dtype=torch.long),
    )


def choose_device(requested):
    if requested is None:
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dev = torch.device(requested)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available; pass --device cpu')
    return dev


def predict_pdb(
    pdb_path,
    checkpoint_path=DEFAULT_CHECKPOINT,
    device=None,
    batch_pairs=256,
    top_k=20,
    ca_cutoff=8.0,
    cb_cutoff=6.0,
):
    """Run two-branch disulfide bond prediction on a single PDB file."""
    pdb_path = Path(pdb_path)
    checkpoint_path = Path(checkpoint_path)
    if not pdb_path.is_file():
        raise FileNotFoundError(f'PDB file not found: {pdb_path}')
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    dev = choose_device(device)
    cfg = Config(ca_cutoff=ca_cutoff, cb_cutoff=cb_cutoff)
    cfg.validate()

    xyz, info, raw, problems = parse_input(pdb_path)
    graph, tree = graph_data(xyz, info, cfg, compact=True)
    pairs = candidate_pairs(xyz, cfg.ca_cutoff, cfg.cb_cutoff)

    if len(pairs) == 0:
        return {
            'pdb': str(pdb_path),
            'checkpoint': str(checkpoint_path),
            'device': str(dev),
            'residues': len(info),
            'skipped_residues': len(problems),
            'candidate_count': 0,
            'predictions': [],
        }

    candidates = build_pair_inputs(xyz, info, tree, pairs, cfg)
    prep = prepare(graph)

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model_cfg = ModelConfig(**ckpt['model_config'])
    model = GeometryRanker(model_cfg).to(dev)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    scores = []
    zeros = np.zeros(len(pairs), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(pairs), batch_pairs):
            qids = list(range(start, min(len(pairs), start + batch_pairs)))
            items = [one_patch(graph, candidates, prep, q) for q in qids]
            batch = pack(items, zeros[qids], [])
            inputs = device_inputs(batch, dev)
            with torch.amp.autocast('cuda', enabled=(dev.type == 'cuda')):
                logits = model(inputs)
            scores.append(logits.float().cpu().numpy())
    all_scores = np.concatenate(scores, axis=0)
    order = np.argsort(-all_scores, kind='mergesort')
    if top_k > 0:
        order = order[:top_k]

    predictions = []
    for rank, idx in enumerate(order, start=1):
        i, j = int(pairs[idx, 0]), int(pairs[idx, 1])
        ri, rj = info[i], info[j]
        ki = (ri['chain'], ri['residue_number'], ri['insertion_code'])
        kj = (rj['chain'], rj['residue_number'], rj['insertion_code'])
        ca_dist = float(np.linalg.norm(xyz[i, 1] - xyz[j, 1]))
        cb_dist = float(np.linalg.norm(xyz[i, 4] - xyz[j, 4]))
        logit = float(all_scores[idx])
        predictions.append({
            'rank': rank,
            'chain_i': ri['chain'],
            'resnum_i': ri['residue_number'],
            'icode_i': ri['insertion_code'].strip(),
            'resname_i': raw[ki].get_resname().strip(),
            'chain_j': rj['chain'],
            'resnum_j': rj['residue_number'],
            'icode_j': rj['insertion_code'].strip(),
            'resname_j': raw[kj].get_resname().strip(),
            'ca_distance_A': round(ca_dist, 4),
            'cb_distance_A': round(cb_dist, 4),
            'score': round(logit, 6),
        })

    return {
        'pdb': str(pdb_path),
        'checkpoint': str(checkpoint_path),
        'device': str(dev),
        'residues': len(info),
        'skipped_residues': len(problems),
        'candidate_count': int(len(pairs)),
        'predictions': predictions,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pdb', type=Path, required=True, help='Input PDB file path')
    ap.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT, help='Model checkpoint path')
    ap.add_argument('--device', default=None, help='Device (default: cuda:0 if available else cpu)')
    ap.add_argument('--batch-pairs', type=int, default=256, help='Batch size of candidate pairs')
    ap.add_argument('--top-k', type=int, default=20, help='Number of top candidates to output (0 = all)')
    ap.add_argument('--ca-cutoff', type=float, default=8.0, help='CA-CA candidate cutoff in Angstrom')
    ap.add_argument('--cb-cutoff', type=float, default=6.0, help='CB-CB candidate cutoff in Angstrom')
    ap.add_argument('--output-json', type=Path, default=None, help='Optional output JSON path')
    ap.add_argument('--output-csv', type=Path, default=None, help='Optional output CSV path')
    args = ap.parse_args()

    result = predict_pdb(
        pdb_path=args.pdb,
        checkpoint_path=args.checkpoint,
        device=args.device,
        batch_pairs=args.batch_pairs,
        top_k=args.top_k,
        ca_cutoff=args.ca_cutoff,
        cb_cutoff=args.cb_cutoff,
    )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + '\n')

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            'rank', 'chain_i', 'resnum_i', 'icode_i', 'resname_i',
            'chain_j', 'resnum_j', 'icode_j', 'resname_j',
            'ca_distance_A', 'cb_distance_A', 'score',
        ]
        with args.output_csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(result['predictions'])

    print(
        f"PDB: {result['pdb']} | residues={result['residues']} | "
        f"candidates={result['candidate_count']} | device={result['device']}"
    )
    if not result['predictions']:
        print('No candidate residue pairs found within cutoffs.')
        return
    print(f"{'Rank':>4}  {'Res i':<14} {'Res j':<14} {'CA(A)':>7} {'CB(A)':>7} {'Score':>10}")
    for p in result['predictions']:
        ri = f"{p['chain_i']}:{p['resnum_i']}{p['icode_i']}({p['resname_i']})"
        rj = f"{p['chain_j']}:{p['resnum_j']}{p['icode_j']}({p['resname_j']})"
        print(
            f"{p['rank']:>4}  {ri:<14} {rj:<14} "
            f"{p['ca_distance_A']:>7.3f} {p['cb_distance_A']:>7.3f} {p['score']:>10.4f}"
        )


if __name__ == '__main__':
    main()
