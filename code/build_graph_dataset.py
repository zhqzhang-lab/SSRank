#!/usr/bin/env python3
"""
Build identity-free protein geometry data. No training or splitting is run.

Example:

  python build_graph_dataset.py \
    --input-dir /path/to/pdb_files \
    --output-dir /path/to/output_dataset \
    --compact --workers 16 --resume
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree
from geometry import ROLES, beta, angle, torsion, candidate_pairs

from local_graph import compact_graph

PROJECT = Path(__file__).resolve().parents[1]
SCHEMA = 'two_branch_geometry_v1'


@dataclass(frozen=True)
class Config:
    ca_cutoff: float = 8.
    cb_cutoff: float = 6.
    spatial_cutoff: float = 5.
    max_spatial_neighbors: int = 24
    angle_max_neighbors: int = 12
    local_radius: float = 10.
    peptide_cutoff: float = 1.9
    rbf_count: int = 16
    negative_ratio: int = 5
    seed: int = 42

    def validate(self):
        for key, value in asdict(self).items():
            if key != 'seed' and value <= 0: raise ValueError(f'{key} must be positive')
        if self.rbf_count < 2: raise ValueError('rbf_count must be >=2')
        if self.local_radius < 5.: raise ValueError('local_radius must be >=5 angstrom')


def tensor(a, dtype=None):
    return torch.as_tensor(np.asarray(a), dtype=dtype)


def parse_input(path):
    structure = PDBParser(QUIET=True).get_structure(path.stem, str(path))
    model = next(structure.get_models())
    xyz, info, raw, problems = [], [], {}, []
    for chain_id, chain in enumerate(model):
        position = -1
        for residue in chain:
            if not is_aa(residue, standard=False): continue
            position += 1
            key = (chain.id, residue.id[1], residue.id[2])
            if key in raw: raise ValueError(f'Ambiguous residue identity at {key}')
            raw[key] = residue
            # Pick ONE residue-wide alternate location, never mix A/B per atom.
            variants = residue.disordered_get_list() if residue.is_disordered()==2 else [residue]
            choices = []
            for variant in variants:
                labels = {a.altloc for a in variant.get_unpacked_list() if a.name in ROLES[:4] and a.altloc.strip()} or {' '}
                for alt in sorted(labels):
                    selected = {}
                    for atom in variant.get_unpacked_list():
                        if atom.name not in ROLES[:4] or atom.altloc not in (' ', alt): continue
                        if atom.name not in selected or atom.altloc == alt: selected[atom.name] = atom
                    if all(name in selected for name in ROLES[:4]):
                        coords = np.stack([selected[name].coord for name in ROLES[:4]]).astype(float)
                        occupancy = sum(selected[name].occupancy or 0. for name in ROLES[:4])
                        choices.append((occupancy, alt, coords))
            if not choices:
                problems.append(dict(chain=chain.id, residue_number=key[1], insertion_code=key[2], reason='incomplete_backbone')); continue
            choices.sort(key=lambda v:(-v[0], v[1]))
            coords = choices[0][2]
            try:
                if not np.isfinite(coords).all(): raise ValueError('nonfinite coordinates')
                cb = beta(*coords[:3])
                # Verify non-degenerate backbone local frame.
                if np.linalg.norm(np.cross(coords[1]-coords[0],cb-coords[1]))<1e-7: raise ValueError('degenerate frame')
            except ValueError as exc:
                problems.append(dict(chain=chain.id,residue_number=key[1],insertion_code=key[2],reason=str(exc))); continue
            xyz.append(np.vstack([coords, cb]))
            info.append(dict(chain=chain.id, chain_index=chain_id, residue_number=key[1], insertion_code=key[2], chain_position=position))
    if not xyz: raise ValueError('No residues with a complete finite backbone')
    return np.stack(xyz), info, raw, problems


def peptide_pairs(xyz, info, cfg):
    pairs = []
    for j in range(1,len(info)):
        i=j-1
        if info[i]['chain_index']==info[j]['chain_index'] and info[j]['chain_position']==info[i]['chain_position']+1 and np.linalg.norm(xyz[i,2]-xyz[j,0])<=cfg.peptide_cutoff:
            pairs.append((i,j))
    return pairs


def graph_data(xyz, info, cfg, compact=False):
    pos=xyz.reshape(-1,3); n=len(pos); tree=cKDTree(pos); edges={}
    for i in range(len(xyz)):
        for a,b in ((0,1),(1,2),(2,3),(1,4)):
            u,v=5*i+a,5*i+b;edges[min(u,v),max(u,v)]=0
    peptides=peptide_pairs(xyz,info,cfg)
    for i,j in peptides: edges[5*i+2,5*j]=1
    distances, neighbors=tree.query(pos,k=min(n,cfg.max_spatial_neighbors+1),distance_upper_bound=cfg.spatial_cutoff)
    if neighbors.ndim==1: neighbors=neighbors[:,None];distances=distances[:,None]
    for a in range(n):
        for b,d in zip(neighbors[a],distances[a]):
            if b>=n or a==b or not np.isfinite(d):continue
            edges.setdefault((min(a,int(b)),max(a,int(b))),2)
    directed=sorted([(a,b,t) for (a,b),t in edges.items() for a,b in ((a,b),(b,a))])
    ei=np.array([[a,b] for a,b,_ in directed],np.int64).T
    kind=np.array([t for _,_,t in directed]); a,b=ei
    d=np.linalg.norm(pos[a]-pos[b],axis=1)
    chain=np.array([r['chain_index'] for r in info]); seq=np.array([r['chain_position'] for r in info]); ar,br=a//5,b//5
    same=chain[ar]==chain[br]
    sep=np.where(same,np.minimum(np.abs(seq[ar]-seq[br]),128),0)
    centers=np.linspace(0,cfg.spatial_cutoff,cfg.rbf_count)
    rbf=np.exp(-((d[:,None]-centers)/(centers[1]-centers[0]))**2)
    ef=np.column_stack([d,rbf,np.eye(3)[kind],ar==br,same,np.log1p(sep)/np.log(129)])
    triples=[]; line_edges=[]; af=[]
    if not compact:
        outgoing=[[] for _ in range(n)]; lookup={}
        for k,(a,b,t) in enumerate(directed):outgoing[a].append((t,float(np.linalg.norm(pos[a]-pos[b])),b));lookup[a,b]=k
        for center,adj in enumerate(outgoing):
            adj=sorted(adj)[:cfg.angle_max_neighbors]
            for x in range(len(adj)):
                for y in range(x+1,len(adj)):
                    a,b=adj[x][2],adj[y][2]
                    theta=float(angle(pos[a],pos[center],pos[b]))
                    triples.append([a,center,b]);af.append([np.cos(theta),np.sin(theta)])
                    line_edges.extend([[lookup[a,center],lookup[center,b]],[lookup[b,center],lookup[center,a]]])
    torsions=[]; tf=[]; tm=[]
    for i,j in peptides:
        for ids in ([5*i+2,5*j,5*j+1,5*j+2],[5*i,5*i+1,5*i+2,5*j],[5*i+1,5*i+2,5*j,5*j+1]):
            v,m=torsion(*pos[ids]);torsions.append(ids);tf.append([np.sin(v) if m else 0.,np.cos(v) if m else 0.]);tm.append(bool(m))
    result=dict(schema=SCHEMA,pos=tensor(pos,torch.float32),x=tensor(np.eye(5)[np.arange(n)%5],torch.float32),atom_role=tensor(np.arange(n)%5,torch.long),atom_to_residue=tensor(np.arange(n)//5,torch.long),residue_to_chain=tensor(chain,torch.long),edge_index=tensor(ei,torch.long),edge_type=tensor(kind,torch.long),edge_features=tensor(ef,torch.float32),angle_index=tensor(np.array(triples).reshape(-1,3).T,torch.long),angle_features=tensor(np.array(af).reshape(-1,2),torch.float32),line_edge_index=tensor(np.array(line_edges).reshape(-1,2).T,torch.long),line_edge_features=tensor(np.repeat(np.array(af).reshape(-1,2),2,axis=0),torch.float32),backbone_torsion_index=tensor(np.array(torsions).reshape(-1,4).T,torch.long),backbone_torsion_features=tensor(np.array(tf).reshape(-1,2),torch.float32),backbone_torsion_mask=tensor(tm,torch.bool))
    if compact: result=compact_graph(result,cfg.angle_max_neighbors)
    return result,tree


def label_audit(path, info, raw, pairs):
    mapping={(r['chain'],r['residue_number'],r['insertion_code']):i for i,r in enumerate(info)}
    candidates={tuple(p):k for k,p in enumerate(pairs.tolist())}; labels=np.zeros(len(pairs),np.int64)
    audits=[]; seen=set(); partners={}
    with path.open() as h:
        for line in h:
            if not line.startswith('SSBOND'):continue
            row={'record':line.rstrip()}
            try:
                a=(line[15],int(line[17:21]),line[21]); b=(line[29],int(line[31:35]),line[35]); key=tuple(sorted((a,b)))
                row.update(endpoint_i=a,endpoint_j=b)
                if key in seen: row['status']='duplicate_record';audits.append(row);continue
                seen.add(key)
                if a==b:row['status']='self_pair'
                elif a not in mapping or b not in mapping:row['status']='missing_complete_backbone'
                else:
                    pair=tuple(sorted((mapping[a],mapping[b])));row['node_pair']=pair
                    for u,v in ((a,b),(b,a)):partners.setdefault(u,set()).add(v)
                    if 'SG' in raw[a] and 'SG' in raw[b]:row['observed_sg_distance_audit_only']=float(np.linalg.norm(raw[a]['SG'].coord-raw[b]['SG'].coord))
                    if pair not in candidates:row['status']='outside_geometric_candidates'
                    else:labels[candidates[pair]]=1;row['status']='included'
            except Exception as exc:row['status']='malformed_record';row['error']=str(exc)
            audits.append(row)
    ambiguous=any(len(p)>1 for p in partners.values())
    return labels,audits,ambiguous


def candidate_data(xyz,info,tree,pairs,labels,cfg):
    feature=[];locals_flat=[];ptr=[0]
    neighborhoods=tree.query_ball_point(xyz[:,1],cfg.local_radius)
    for i,j in pairs:
        i,j=int(i),int(j)
        dist=np.linalg.norm(xyz[i,:,None,:]-xyz[j,None,:,:],axis=-1).ravel()
        same=info[i]['chain_index']==info[j]['chain_index']
        sep=min(abs(info[i]['chain_position']-info[j]['chain_position']),128) if same else 0
        phi,valid=torsion(xyz[i,1],xyz[i,4],xyz[j,4],xyz[j,1])
        ai=angle(xyz[i,1],xyz[i,4],xyz[j,4]);aj=angle(xyz[i,4],xyz[j,4],xyz[j,1])
        feature.append([*dist,float(same),np.log1p(sep)/np.log(129),np.sin(phi) if valid else 0.,np.cos(phi) if valid else 0.,float(valid),np.cos(ai),np.cos(aj)])
        local=sorted(set(neighborhoods[i])|set(neighborhoods[j])|set(range(5*i,5*i+5))|set(range(5*j,5*j+5)))
        locals_flat.extend(local);ptr.append(len(locals_flat))
    count=len(pairs)
    return dict(schema=SCHEMA,pair_index=tensor(pairs.T,torch.long),pair_features=tensor(np.array(feature).reshape(count,32),torch.float32),local_atom_indices=tensor(locals_flat,torch.long),local_atom_ptr=tensor(ptr,torch.long),labels=tensor(labels,torch.long),label_status=tensor(labels,torch.long))


def build_one(task):
    path,out,cfg,resume,compact=task;path=Path(path);out=Path(out);pid=path.stem
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    config=asdict(cfg);meta_path=out/'metadata'/f'{pid}.json'
    if meta_path.exists():
        meta=json.loads(meta_path.read_text())
        if resume and meta.get('graph_layout','expanded')==('compact_neighbors_v1' if compact else 'expanded') and meta.get('source_sha256')==source_hash and meta.get('config')==config and meta.get('schema')==SCHEMA and (out/'structures'/f'{pid}.pt').exists() and (out/'candidates'/f'{pid}.pt').exists():return meta['summary']
        raise FileExistsError(f'{pid}: output exists or config changed; use a new output directory')
    xyz,info,raw,problems=parse_input(path)
    graph,tree=graph_data(xyz,info,cfg,compact=compact)
    pairs=candidate_pairs(xyz,cfg.ca_cutoff,cfg.cb_cutoff)
    labels,audits,ambiguous=label_audit(path,info,raw,pairs)
    data=candidate_data(xyz,info,tree,pairs,labels,cfg)
    for payload in (graph,data):
        for key,value in payload.items():
            if isinstance(value,torch.Tensor) and value.is_floating_point() and not torch.isfinite(value).all():raise ValueError(f'Nonfinite {key}')
    counts=Counter(r['status'] for r in audits)
    unrepresented=sum(n for status,n in counts.items() if status not in ('included','duplicate_record'))
    eligible=bool(labels.sum()>0 and unrepresented==0 and not ambiguous)
    summary=dict(pdb_id=pid,status='ok',residues=len(info),atoms=len(xyz)*5,candidates=len(pairs),positives=int(labels.sum()),assumed_negatives=int((labels==0).sum()),ssbond_records=len(audits),included_unique_annotations=counts['included'],unrepresented_annotations=unrepresented,ambiguous_partners=ambiguous,training_eligible=eligible,skipped_residues=len(problems))
    meta=dict(schema=SCHEMA,graph_layout='compact_neighbors_v1' if compact else 'expanded',source_path=str(path.resolve()),source_sha256=source_hash,config=config,residue_mapping=info,skipped_residue_audit=problems,ssbond_audit=audits,summary=summary)
    # Publish metadata last; an interrupted pair is rebuilt on resume.
    with tempfile.TemporaryDirectory(dir=out,prefix=f'.{pid}.') as tmp:
        tmp=Path(tmp);torch.save(graph,tmp/'graph.pt');torch.save(data,tmp/'pairs.pt');(tmp/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        os.replace(tmp/'graph.pt',out/'structures'/f'{pid}.pt');os.replace(tmp/'pairs.pt',out/'candidates'/f'{pid}.pt');os.replace(tmp/'meta.json',meta_path)
    return summary


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-dir',type=Path,default=PROJECT/'data')
    ap.add_argument('--output-dir',type=Path,default=PROJECT/'processed_train')
    default_cfg=Path(__file__).with_name('dataset_config.json')
    ap.add_argument('--config',type=Path,default=None,help='Optional JSON config (defaults to built-in Config())')
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--limit',type=int,default=None,help='Optional small build; use a distinct output directory')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--compact',action='store_true',help='Save compact angle-neighbor tables instead of expanded line graphs')
    args=ap.parse_args()
    cfg_path=args.config if args.config is not None else (default_cfg if default_cfg.is_file() else None)
    cfg=Config(**json.loads(cfg_path.read_text())) if cfg_path is not None else Config()
    cfg.validate()
    if args.workers<1 or (args.limit is not None and args.limit<1):ap.error('workers/limit must be positive')
    paths=sorted(args.input_dir.glob('*.pdb'))
    if args.limit is not None:paths=paths[:args.limit]
    if not paths:ap.error('No input PDBs')
    out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    for d in ('structures','candidates','metadata','splits'):(out/d).mkdir(exist_ok=True)
    signature={'schema':SCHEMA,'config':asdict(cfg),'graph_layout':'compact_neighbors_v1' if args.compact else 'expanded'}
    run_path=out/'build_config.json'
    if run_path.exists() and json.loads(run_path.read_text())!=signature:raise ValueError('Output config differs; use a new output directory')
    run_path.write_text(json.dumps(signature,indent=2)+'\n')
    rows=[];failures=[]
    # Avoid each worker starting a separate large tensor thread pool.
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=torch.set_num_threads,initargs=(1,)) as pool:
        futures={pool.submit(build_one,(str(p),str(out),cfg,args.resume,args.compact)):p for p in paths}
        for n,future in enumerate(as_completed(futures),1):
            p=futures[future]
            try:rows.append(future.result())
            except Exception as exc:
                failure=dict(pdb_id=p.stem,error=f'{type(exc).__name__}: {exc}')
                failures.append(failure)
                print(f"[ERROR] {p.stem}: {failure['error']}",flush=True)
                with (out/'metadata'/'failures_inprogress.jsonl').open('a') as error_log:
                    error_log.write(json.dumps(failure)+'\n')
                    error_log.flush()
            print(f'[{n}/{len(paths)}] {p.stem} completed={len(rows)} failed={len(failures)}',flush=True)
    with (out/'metadata'/'protein_counts.csv').open('w',newline='') as h:
        if rows:
            w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(sorted(rows,key=lambda r:r['pdb_id']))
    (out/'metadata'/'failures.json').write_text(json.dumps(failures,indent=2)+'\n')
    totals={k:sum(r[k] for r in rows) for k in ('residues','atoms','candidates','positives','assumed_negatives','ssbond_records','included_unique_annotations','unrepresented_annotations')}
    denominator=totals['included_unique_annotations']+totals['unrepresented_annotations']
    totals.update(input_pdbs=len(paths),completed=len(rows),failed=len(failures),training_eligible=sum(r['training_eligible'] for r in rows),annotation_candidate_coverage=totals['included_unique_annotations']/denominator if denominator else None)
    (out/'metadata'/'summary.json').write_text(json.dumps(totals,indent=2)+'\n');print(json.dumps(totals,indent=2))
    return 1 if failures else 0

if __name__=='__main__':raise SystemExit(main())
