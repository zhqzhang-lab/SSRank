#!/usr/bin/env python3
"""Build backbone-geometry graph and pair data for extra RCSB training PDBs.

Labels use PDB SSBOND records, matching the existing two-branch training
dataset's annotation convention. Output contains compact graph and pair-geometry fields.
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from build_graph_dataset import Config, candidate_pairs, graph_data, label_audit, parse_input, tensor
from geometry import angle, torsion

PROJECT=Path(__file__).resolve().parents[1]


def make_pair_data(xyz,info,tree,pairs,labels,cfg):
    features=[];flat=[];ptr=[0]
    neighborhoods=tree.query_ball_point(xyz[:,1],cfg.local_radius)
    for i,j in pairs:
        i,j=int(i),int(j)
        d=np.linalg.norm(xyz[i,:,None,:]-xyz[j,None,:,:],axis=-1).ravel()
        same=info[i]['chain_index']==info[j]['chain_index']
        sep=min(abs(info[i]['chain_position']-info[j]['chain_position']),128) if same else 0
        phi,valid=torsion(xyz[i,1],xyz[i,4],xyz[j,4],xyz[j,1])
        ai=angle(xyz[i,1],xyz[i,4],xyz[j,4]);aj=angle(xyz[i,4],xyz[j,4],xyz[j,1])
        features.append([*d,float(same),np.log1p(sep)/np.log(129),np.sin(phi) if valid else 0.,
                         np.cos(phi) if valid else 0.,float(valid),np.cos(ai),np.cos(aj)])
        local=sorted(set(neighborhoods[i])|set(neighborhoods[j])|
                     set(range(5*i,5*i+5))|set(range(5*j,5*j+5)))
        flat.extend(local);ptr.append(len(flat))
    n=len(pairs)
    # Compact pair geometry fields only.
    return dict(schema='two_branch_geometry_v1',pair_index=tensor(pairs.T,torch.long),
                pair_features=tensor(np.array(features).reshape(n,32),torch.float32),
                local_atom_indices=tensor(flat,torch.long),local_atom_ptr=tensor(ptr,torch.long),
                labels=tensor(labels,torch.long))


def build_one(task):
    pid,pdb_path,out,cfg=task
    pdb_path,out=Path(pdb_path),Path(out)
    graph_path=out/'structures'/f'{pid}.pt';pair_path=out/'candidates'/f'{pid}.pt';meta_path=out/'metadata'/f'{pid}.json'
    if meta_path.exists() and graph_path.exists() and pair_path.exists():
        saved=json.loads(meta_path.read_text())
        if saved.get('builder_revision')==3:return saved['summary']
    xyz,info,raw,problems=parse_input(pdb_path)
    graph,tree=graph_data(xyz,info,cfg,compact=True)
    pairs=candidate_pairs(xyz,cfg.ca_cutoff,cfg.cb_cutoff)
    labels,annotations,ambiguous=label_audit(pdb_path,info,raw,pairs)
    counts=Counter(a['status'] for a in annotations)
    unrepresented=sum(n for status,n in counts.items() if status not in ('included','duplicate_record'))
    eligible=bool(labels.sum()>0 and unrepresented==0 and not ambiguous)
    candidates=make_pair_data(xyz,info,tree,pairs,labels,cfg)
    for payload in (graph,candidates):
        for key,value in payload.items():
            if isinstance(value,torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():
                raise ValueError(f'{pid}: nonfinite {key}')
    summary=dict(pdb_id=pid,status='ok',residues=len(info),atoms=len(xyz)*5,candidates=len(pairs),
                 positives=int(labels.sum()),assumed_negatives=int((labels==0).sum()),
                 ssbond_records=len(annotations),included_unique_annotations=counts['included'],
                 unrepresented_annotations=unrepresented,ambiguous_partners=ambiguous,
                 training_eligible=eligible,skipped_residues=len(problems))
    meta=dict(schema='two_branch_geometry_v1',builder_revision=3,graph_layout='compact_neighbors_v1',
              source_pdb=str(pdb_path.resolve()),residue_mapping=info,
              ssbond_audit=annotations,skipped_residue_audit=problems,summary=summary)
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out,prefix=f'.{pid}.') as tmp:
        tmp=Path(tmp);torch.save(graph,tmp/'graph.pt');torch.save(candidates,tmp/'pairs.pt')
        (tmp/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        os.replace(tmp/'graph.pt',graph_path);os.replace(tmp/'pairs.pt',pair_path);os.replace(tmp/'meta.json',meta_path)
    return summary


def screen_against_development(candidate_ids, development_ids, cache, out, mmseqs, threads,
                              min_identity=.40, min_coverage=.90):
    """Keep candidates outside the fixed development split's homology envelope."""
    cache=Path(cache);out=Path(out);mapping={};seqs={};token=None
    with (cache/'training_chains.csv').open(newline='') as h:
        for r in csv.DictReader(h):mapping[r['token']]=r['protein_id'].upper()
    with (cache/'training.fasta').open() as h:
        for line in h:
            if line.startswith('>'):token=line.strip()[1:]
            elif line.strip():seqs[token]=line.strip().upper()
    token_to_pid={t:p for t,p in mapping.items()}
    candidate_tokens=[t for t,p in token_to_pid.items() if p in candidate_ids]
    dev_tokens=[t for t,p in token_to_pid.items() if p in development_ids]
    missing={p for p in candidate_ids if p not in {token_to_pid[t] for t in candidate_tokens}}
    excluded={};
    dev_exact={seq:token_to_pid[t] for t in dev_tokens if (seq:=seqs.get(t))}
    for t in candidate_tokens:
        seq=seqs.get(t)
        if not seq:excluded[token_to_pid[t]]='missing_cached_sequence'
        elif seq in dev_exact:excluded[token_to_pid[t]]=f'exact_sequence_to_development:{dev_exact[seq]}'
    for pid in missing:excluded[pid]='missing_cached_sequence'
    safe_tokens=[t for t in candidate_tokens if token_to_pid[t] not in excluded]
    tmp=out/'development_homology_screen';tmp.mkdir(parents=True,exist_ok=True)
    query=tmp/'query.fasta';target=tmp/'development.fasta'
    hits=tmp/f'hits_{int(min_identity*100)}_{int(min_coverage*100)}.tsv'
    with query.open('w') as h:
        for t in safe_tokens:
            if seqs[t]:h.write(f'>{t}\n{seqs[t]}\n')
    with target.open('w') as h:
        for t in dev_tokens:
            if seqs.get(t):h.write(f'>{t}\n{seqs[t]}\n')
    if safe_tokens and dev_tokens:
        cmd=[mmseqs,'easy-search',str(query),str(target),str(hits),str(tmp/'mmseqs_tmp_relaxed'),
             '--min-seq-id',str(min_identity),'-c','0','-s','7.5','--threads',str(threads),
             '--max-seqs',str(max(10000,len(dev_tokens))),'--alignment-mode','3',
             '--format-output','query,target,fident,qcov,tcov,evalue,bits']
        (tmp/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
        subprocess.run(cmd,check=True)
        with hits.open() as h:
            for line in h:
                q,t,identity,qcov,tcov,evalue,bits=line.rstrip().split('\t')
                if float(identity)+1e-6>=min_identity and max(float(qcov),float(tcov))+1e-6>=min_coverage:
                    pid=token_to_pid[q];excluded[pid]=f"development_homolog:{token_to_pid[t]}"
    kept=candidate_ids-set(excluded)
    with (tmp/'excluded.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['pdb_id','reason']);w.writerows(sorted(excluded.items()))
    (tmp/'summary.json').write_text(json.dumps({'candidate_pdbs':len(candidate_ids),
        'development_pdbs':len(development_ids),'homology_or_sequence_exclusions':len(excluded),
        'safe_addition_candidates':len(kept),'identity_threshold':min_identity,
        'coverage_threshold_either_chain':min_coverage,'sensitivity':7.5},indent=2)+'\n')
    return kept


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-pdb-dir',type=Path,default=PROJECT/'data')
    ap.add_argument('--retained-ids',type=Path,default=PROJECT/'two_branch_ablation/benchmark70/retained_pdb_ids.txt')
    ap.add_argument('--existing-ids',type=Path,default=PROJECT/'processed_train/splits/train_ids.txt')
    ap.add_argument('--development-ids',type=Path,default=PROJECT/'processed_train/splits/development_ids.txt')
    ap.add_argument('--sequence-cache',type=Path,default=PROJECT/'test_homology_filter')
    ap.add_argument('--mmseqs',default='mmseqs',help='Path to the mmseqs binary (default: found on PATH)')
    ap.add_argument('--development-min-identity',type=float,default=.40)
    ap.add_argument('--development-coverage',type=float,default=.90)
    ap.add_argument('--pre-screened',action='store_true',
                    help='Use only with the curated transfer-package ID manifest, already screened against development at 40%% identity/90%% coverage')
    ap.add_argument('--output-dir',type=Path,default=PROJECT/'processed_train_expansion')
    ap.add_argument('--workers',type=int,default=16)
    args=ap.parse_args()
    if args.workers<1:ap.error('--workers must be positive')
    out=args.output_dir
    for sub in ('structures','candidates','metadata'):(out/sub).mkdir(parents=True,exist_ok=True)
    keep={x.strip().upper() for x in args.retained_ids.read_text().splitlines() if x.strip()}
    existing={x.strip().upper() for x in args.existing_ids.read_text().splitlines() if x.strip()}
    dev={x.strip().upper() for x in args.development_ids.read_text().splitlines() if x.strip()}
    if existing&dev:raise ValueError('Existing training and development IDs overlap')
    candidates=[]
    for p in sorted(args.input_pdb_dir.glob('*.pdb')):
        pid=p.stem.upper()
        if pid not in keep or pid in existing or pid in dev:continue
        candidates.append((pid,p))
    candidate_ids={x[0] for x in candidates}
    if args.pre_screened:
        safe_ids=candidate_ids
        screen_dir=out/'development_homology_screen';screen_dir.mkdir(parents=True,exist_ok=True)
        with (screen_dir/'excluded.csv').open('w',newline='') as h:
            csv.writer(h).writerow(['pdb_id','reason'])
        (screen_dir/'summary.json').write_text(json.dumps({
            'candidate_pdbs':len(candidate_ids),'development_pdbs':len(dev),
            'homology_or_sequence_exclusions':0,'safe_addition_candidates':len(safe_ids),
            'identity_threshold':args.development_min_identity,
            'coverage_threshold_either_chain':args.development_coverage,
            'screening_source':'curated transfer-package manifest; pre-screened against the fixed development set',
        },indent=2)+'\n')
    else:
        safe_ids=screen_against_development(candidate_ids,dev,args.sequence_cache,
                                            out,args.mmseqs,args.workers,args.development_min_identity,
                                            args.development_coverage)
    inputs=[(pid,str(p),str(out),Config()) for pid,p in candidates if pid in safe_ids]
    if not inputs:raise RuntimeError('No new retained PDBs found')
    config={'schema':'two_branch_geometry_v1','graph_layout':'compact_neighbors_v1',
            'builder_revision':3,
            'source_id_count':len(inputs),'available_candidates':len(candidates),
            'development_homology_threshold':{'min_identity':args.development_min_identity,
                                               'coverage_either_chain':args.development_coverage},
            'benchmark_homology_protection':'alternate retained list: <70% identity or <80% coverage of either chain',
            'label_source':'PDB SSBOND records',
            'builder_config':Config().__dict__,
            'note':'Backbone-only two-branch geometry features.'}
    cp=out/'build_config.json'
    if cp.exists():
        old=json.loads(cp.read_text())
        for key in ('schema','graph_layout','builder_config','note','label_source'):
            if old.get(key)!=config.get(key):raise ValueError(f'Output config differs in {key}')
    cp.write_text(json.dumps(config,indent=2)+'\n')
    rows=[];failures=[]
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=torch.set_num_threads,initargs=(1,)) as pool:
        futures={pool.submit(build_one,t):t[0] for t in inputs}
        for n,f in enumerate(as_completed(futures),1):
            pid=futures[f]
            try:rows.append(f.result())
            except Exception as exc:
                failures.append({'pdb_id':pid,'error':f'{type(exc).__name__}: {exc}'})
            if n%50==0 or n==len(inputs):
                print(f'[{n}/{len(inputs)}] completed={len(rows)} failed={len(failures)}',flush=True)
    cols=list(rows[0]) if rows else ['pdb_id','status','residues','atoms','candidates','positives','assumed_negatives','ssbond_records','included_unique_annotations','unrepresented_annotations','ambiguous_partners','training_eligible','skipped_residues']
    with (out/'metadata/protein_counts.csv').open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=cols);w.writeheader();w.writerows(sorted(rows,key=lambda r:r['pdb_id']))
    (out/'metadata/failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    print(json.dumps({'input_proteins':len(inputs),'completed':len(rows),'failed':len(failures),
                      'eligible':sum(r['training_eligible'] for r in rows),
                      'eligible_positive_pairs':sum(r['positives'] for r in rows if r['training_eligible']),
                      'unrepresented_annotations':sum(r['unrepresented_annotations'] for r in rows),
                      'output_dir':str(out)},indent=2),flush=True)

if __name__=='__main__':main()
