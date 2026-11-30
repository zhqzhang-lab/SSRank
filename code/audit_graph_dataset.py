#!/usr/bin/env python3
"""Read-only audit of a built geometry dataset; reports go to a separate folder."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.spatial import cKDTree
from build_graph_dataset import Config, parse_input, candidate_data
from geometry import candidate_pairs, angle, torsion
from sampling import sample_training_pairs
from local_graph import extract_local_graph


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args();root=args.dataset;out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    errors=[];proteins=[];positives=[]
    def check(ok,pid,message):
        if not bool(ok): errors.append({'pdb_id':pid,'issue':message})
    for source in sorted((root/'structures').glob('*.pt')):
        pid=source.stem;g=torch.load(source,weights_only=True,map_location='cpu');c=torch.load(root/'candidates'/source.name,weights_only=True,map_location='cpu')
        if g.get('graph_layout') == 'compact_neighbors_v1':
            # Reconstruct the full angle relations only for this audit; training
            # extracts selected local patches instead.
            membership={'local_atom_indices':torch.arange(len(g['pos'])),
                        'local_atom_ptr':torch.tensor([0,len(g['pos'])])}
            g={**g,**extract_local_graph(g,membership,0)}
        meta=json.loads((root/'metadata'/f'{pid}.json').read_text());cfg=Config(**meta['config'])
        xyz,info,raw,problems=parse_input(Path(meta['source_path']));xyz_saved=g['pos'].numpy().reshape(-1,5,3);n=len(xyz);pairs=c['pair_index'].numpy().T;labels=c['labels'].numpy();count=len(pairs)
        check(np.allclose(xyz,xyz_saved,atol=1e-5),pid,'saved coordinates differ from identity-free source reconstruction')
        check(g['x'].shape==(5*n,5),pid,'node feature shape')
        check(torch.equal(g['x'],torch.eye(5).repeat(n,1)),pid,'node features are not only five atom-role indicators')
        check(np.allclose(np.linalg.norm(xyz[:,4]-xyz[:,1],axis=1),1.53,atol=1e-5),pid,'rebuilt CB bond length')
        for payload in (g,c):
            for key,val in payload.items():
                check(isinstance(val,(str,torch.Tensor)),pid,f'unexpected metadata in model file: {key}')
                if isinstance(val,torch.Tensor) and val.is_floating_point():check(torch.isfinite(val).all(),pid,f'nonfinite: {key}')
        expected=candidate_pairs(xyz,cfg.ca_cutoff,cfg.cb_cutoff)
        check(np.array_equal(pairs,expected),pid,'candidate list differs from full geometry-screened pairs')
        ca=np.linalg.norm(xyz[pairs[:,0],1]-xyz[pairs[:,1],1],axis=1);cb=np.linalg.norm(xyz[pairs[:,0],4]-xyz[pairs[:,1],4],axis=1)
        check(np.all(ca<=cfg.ca_cutoff+1e-5) and np.all(cb<=cfg.cb_cutoff+1e-5),pid,'candidate cutoff violation')
        check(np.allclose(c['pair_features'][:,6],ca,atol=1e-5) and np.allclose(c['pair_features'][:,24],cb,atol=1e-5),pid,'saved CA/CB distance columns')
        annotation_pairs={tuple(a['node_pair']) for a in meta['ssbond_audit'] if a['status']=='included'}
        observed_pairs={tuple(p) for p in pairs[labels==1]}
        check(annotation_pairs==observed_pairs,pid,'positive labels disagree with mapped SSBOND')
        check(not any(tuple(p) in annotation_pairs for p in pairs[labels==0]),pid,'negative contains known positive')
        # Recompute angles in float64. Near-collinear triplets amplify float32
        # arccos rounding and should not be reported as corrupted features.
        ei=g['edge_index'].numpy();pos=g['pos'].numpy().astype(np.float64);ef=g['edge_features'].numpy()
        check(ei.min()>=0 and ei.max()<len(pos),pid,'edge atom index out of range')
        check(np.allclose(np.linalg.norm(pos[ei[0]]-pos[ei[1]],axis=1),ef[:,0],atol=1e-5),pid,'edge distances')
        check(np.all((g['edge_type'].numpy()>=0)&(g['edge_type'].numpy()<=2)),pid,'unknown edge type')
        edge_pairs=set(map(tuple,ei.T));check(all((b,a) in edge_pairs for a,b in edge_pairs),pid,'missing reverse edge')
        ids=g['angle_index'].numpy();theta=angle(pos[ids[0]],pos[ids[1]],pos[ids[2]])
        check(np.allclose(g['angle_features'].numpy(),np.stack([np.cos(theta),np.sin(theta)],axis=1),atol=1e-5),pid,'angle features')
        le=g['line_edge_index'].numpy()
        check(np.all(ei[1,le[0]]==ei[0,le[1]]),pid,'line-graph edges do not share central atom')
        ti=g['backbone_torsion_index'].numpy();phi,mask=torsion(*pos[ti]);encoded=np.stack([np.where(mask,np.sin(phi),0.),np.where(mask,np.cos(phi),0.)],axis=1)
        check(np.allclose(encoded,g['backbone_torsion_features'].numpy(),atol=1e-5),pid,'backbone torsion features')
        check(np.array_equal(mask,g['backbone_torsion_mask'].numpy()),pid,'backbone torsion mask')
        # Recompute local membership for all positives + 20 seeded negatives.
        rng=np.random.default_rng(42);neg=np.flatnonzero(labels==0);subset=np.concatenate([np.flatnonzero(labels==1),rng.choice(neg,min(20,len(neg)),replace=False)])
        tree=cKDTree(pos);ptr=c['local_atom_ptr'].numpy();flat=c['local_atom_indices'].numpy()
        for q in subset:
            i,j=pairs[q];local_ids=flat[ptr[q]:ptr[q+1]]
            expected_local=set(tree.query_ball_point(xyz[i,1],cfg.local_radius))|set(tree.query_ball_point(xyz[j,1],cfg.local_radius))|set(range(5*i,5*i+5))|set(range(5*j,5*j+5))
            check(set(local_ids)==expected_local,pid,f'local environment mismatch at pair {q}')
        a=sample_training_pairs(labels,negative_ratio=5,epoch=0,geometry=c['pair_features'][:,[6,24]].numpy())
        b=sample_training_pairs(labels,negative_ratio=5,epoch=1,geometry=c['pair_features'][:,[6,24]].numpy())
        check((labels[a]==1).sum()==labels.sum(),pid,'sampler dropped positives')
        check((labels[a]==0).sum()==min((labels==0).sum(),5*labels.sum()),pid,'wrong 1:5 sampled ratio')
        check(len(a)==len(set(a)),pid,'sampler duplicates')
        for record in meta['ssbond_audit']:
            if record['status']!='included':continue
            key1=tuple(record['endpoint_i']);key2=tuple(record['endpoint_j']);ri,rj=raw[key1],raw[key2];i,j=record['node_pair']
            row=dict(pdb_id=pid,endpoint_i=str(key1),endpoint_j=str(key2),ca_distance=float(np.linalg.norm(xyz[i,1]-xyz[j,1])),rebuilt_cb_distance=float(np.linalg.norm(xyz[i,4]-xyz[j,4])))
            if all(atom in res for res in (ri,rj) for atom in ('N','CA','CB','SG')):
                ni,cai,cbi,si=[ri[x].coord for x in ('N','CA','CB','SG')];nj,caj,cbj,sj=[rj[x].coord for x in ('N','CA','CB','SG')]
                ss=float(np.linalg.norm(si-sj));row.update(observed_ss_distance=ss,observed_cb_distance=float(np.linalg.norm(cbi-cbj)),observed_cb_sg_i=float(np.linalg.norm(cbi-si)),observed_cb_sg_j=float(np.linalg.norm(cbj-sj)),observed_cb_ss_angle_i=float(np.rad2deg(angle(cbi,si,sj))),observed_cb_ss_angle_j=float(np.rad2deg(angle(si,sj,cbj))),ss_distance_review=not(1.8<=ss<=2.3))
                for name,atoms in [('chi1_i',(ni,cai,cbi,si)),('chi2_i',(cai,cbi,si,sj)),('chi3',(cbi,si,sj,cbj)),('chi2_j',(si,sj,cbj,caj)),('chi1_j',(sj,cbj,caj,nj))]:
                    value,valid=torsion(*atoms);row[name+'_degrees']=float(np.rad2deg(value)) if valid else None
            else:row['observed_sg_missing']=True
            positives.append(row)
        proteins.append(dict(pdb_id=pid,residues=n,nodes=len(pos),node_features=g['x'].shape[1],edges=ei.shape[1],edge_features=ef.shape[1],angles=ids.shape[1],candidates=count,positives=int(labels.sum()),assumed_negatives=int((labels==0).sum()),negative_ca_min=float(ca[labels==0].min()) if (labels==0).any() else None,negative_ca_max=float(ca[labels==0].max()) if (labels==0).any() else None,negative_cb_min=float(cb[labels==0].min()) if (labels==0).any() else None,negative_cb_max=float(cb[labels==0].max()) if (labels==0).any() else None,sampled_positive=int((labels[a]==1).sum()),sampled_negative=int((labels[a]==0).sum()),negative_draw_changes=not np.array_equal(np.sort(a),np.sort(b))))
    for name,rows in [('proteins',proteins),('positive_geometry',positives),('errors',errors)]:
        (out/(name+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
        if rows:
            columns=sorted(set().union(*(r.keys() for r in rows)))
            with (out/(name+'.csv')).open('w',newline='') as h:
                w=csv.DictWriter(h,fieldnames=columns);w.writeheader();w.writerows(rows)
    report=dict(proteins=len(proteins),positives=len(positives),errors=len(errors),ss_distance_review=sum(bool(r.get('ss_distance_review')) for r in positives),missing_observed_sg=sum(bool(r.get('observed_sg_missing')) for r in positives),checks='Full stored graph/candidate/feature invariants; source SSBOND geometry audit.')
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));print(json.dumps(proteins,indent=2));print(json.dumps(positives,indent=2));print(json.dumps(errors,indent=2))
    return int(bool(errors))

if __name__=='__main__':raise SystemExit(main())
