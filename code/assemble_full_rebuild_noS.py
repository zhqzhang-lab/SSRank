#!/usr/bin/env python3
"""Assemble the original fixed split plus audited additions from one geometry build."""
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path


def read_ids(path):
    return [line.strip().upper() for line in Path(path).read_text().splitlines() if line.strip()]


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build-dir', type=Path, required=True)
    ap.add_argument('--original-train-ids', type=Path, required=True)
    ap.add_argument('--development-ids', type=Path, required=True)
    ap.add_argument('--addition-candidate-ids', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--verify-established-counts', action='store_true', help='Enforce exact paper split counts')
    args = ap.parse_args()
    out = args.output
    if out.exists():
        raise FileExistsError(f'Use a new output directory: {out}')

    old_train = read_ids(args.original_train_ids)
    development = read_ids(args.development_ids)
    additions = set(read_ids(args.addition_candidate_ids))
    if len(old_train) != len(set(old_train)) or len(development) != len(set(development)):
        raise ValueError('Duplicate IDs in fixed split manifests')
    if set(old_train) & set(development) or additions & (set(old_train) | set(development)):
        raise ValueError('Train, development, and addition ID sets overlap')

    with (args.build_dir/'metadata/protein_counts.csv').open(newline='') as handle:
        all_rows = {row['pdb_id'].upper(): row for row in csv.DictReader(handle)}
    missing_base = (set(old_train) | set(development)) - all_rows.keys()
    if missing_base:
        raise FileNotFoundError(f'Missing original split structures: {sorted(missing_base)[:10]}')
    missing_add = additions - all_rows.keys()
    if missing_add:
        # Graph builder records parse failures separately. They are omitted from training,
        # matching the previous label-audited assembly behavior.
        print(f'Addition candidates without successful builds: {len(missing_add)}', flush=True)
    eligible_additions = sorted(
        pid for pid in additions & all_rows.keys()
        if all_rows[pid]['training_eligible'] == 'True'
    )
    train_ids = old_train + eligible_additions
    final_ids = list(dict.fromkeys(train_ids + development))

    original_positive = sum(int(all_rows[pid]['positives']) for pid in old_train)
    added_positive = sum(int(all_rows[pid]['positives']) for pid in eligible_additions)
    if args.verify_established_counts and (len(old_train), len(development), len(eligible_additions),
            original_positive, added_positive) != (8047, 2012, 9652, 38900, 64305):
        raise ValueError('Rebuilt counts differ from the established split: '
                         f'old_train={len(old_train)}, dev={len(development)}, '
                         f'added_train={len(eligible_additions)}, old_pos={original_positive}, '
                         f'added_pos={added_positive}')

    for sub in ('structures', 'candidates', 'metadata', 'splits'):
        (out/sub).mkdir(parents=True, exist_ok=True)
    rows = [all_rows[pid] for pid in final_ids]
    columns = list(rows[0])
    with (out/'metadata/protein_counts.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    for pid in final_ids:
        for sub, suffix in (('structures', '.pt'), ('candidates', '.pt'), ('metadata', '.json')):
            src = args.build_dir/sub/f'{pid}{suffix}'
            if not src.is_file():
                raise FileNotFoundError(src)
            link_or_copy(src, out/sub/src.name)

    (out/'splits/train_ids.txt').write_text('\n'.join(train_ids)+'\n')
    shutil.copyfile(args.development_ids, out/'splits/development_ids.txt')
    dev_hash = hashlib.sha256((out/'splits/development_ids.txt').read_bytes()).hexdigest()
    summary = {
        'schema': 'two_branch_geometry_v1',
        'original_train_proteins': len(old_train), 'added_training_proteins': len(eligible_additions),
        'final_train_proteins': len(train_ids), 'fixed_development_proteins': len(development),
        'original_train_positive_pairs': original_positive, 'added_positive_pairs': added_positive,
        'final_train_positive_pairs': original_positive+added_positive,
        'addition_candidates': len(additions), 'addition_candidates_without_successful_build': len(missing_add),
        'development_split_sha256': dev_hash,
        'benchmark_identity_threshold': 0.70, 'benchmark_coverage_threshold_either_chain': 0.80,
        'development_identity_threshold': 0.40, 'development_coverage_threshold_either_chain': 0.90,
    }
    (out/'metadata/dataset_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out/'build_config.json').write_text(json.dumps({
        'schema':'two_branch_geometry_v1','graph_layout':'compact_neighbors_v1',
        
        'label_source':'PDB SSBOND records, matching the existing pipeline',
        'benchmark_filter':{'min_identity':0.70,'coverage_either_chain':0.80},
        'development_filter':{'min_identity':0.40,'coverage_either_chain':0.90},
        'source':'rebuilt from selected entries in rcsb_mmcif_gz.tar.zst',
    }, indent=2)+'\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
