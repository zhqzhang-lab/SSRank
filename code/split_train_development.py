#!/usr/bin/env python3
"""Split eligible structures 80:20, grouping any sequence-linked whole PDBs.

Uses cached raw-chain sequences ONLY for homology grouping, never model features.
Does not copy/move PT files. External AF2 sources are not added to either split.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess

PROJECT=Path(__file__).resolve().parents[1]

class UnionFind:
    def __init__(self, keys): self.parent={k:k for k in keys}
    def find(self,k):
        while self.parent[k]!=k:
            self.parent[k]=self.parent[self.parent[k]];k=self.parent[k]
        return k
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        if a!=b:self.parent[max(a,b)]=min(a,b)


def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf-8') as h:
        w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)



def allocate_groups(groups, records, ratio, seed, trials=128):
    """Exact protein-count packing; choose a seed-reproducible balanced proposal.

    Labels only stratify the split, never model selection/test performance.
    Balance positive count, candidate workload and number of distinct groups,
    avoiding a development set almost entirely occupied by one large family.
    """
    groups=sorted(groups,key=lambda g:g[0])
    n=sum(map(len,groups));target=round(n*ratio)
    mask=(1<<(target+1))-1;rng=random.Random(seed)
    totals={k:sum(int(records[p][k]) for g in groups for p in g) for k in ('positives','candidates')}
    best=None
    for trial in range(trials):
        shuffled=groups.copy();rng.shuffle(shuffled)
        bits=1;history=[]
        for group in shuffled:
            history.append(bits);bits=(bits|(bits<<len(group)))&mask
        size=max(i for i in range(target+1) if (bits>>i)&1)
        if size==0:continue
        remaining=size;chosen=[]
        for group,before in reversed(list(zip(shuffled,history))):
            if (before>>remaining)&1:continue
            if remaining<len(group) or not ((before>>(remaining-len(group)))&1):raise AssertionError('Subset reconstruction error')
            chosen.append(group);remaining-=len(group)
        assert remaining==0
        dev={p for g in chosen for p in g}
        fractions={k:sum(int(records[p][k]) for p in dev)/totals[k] for k in totals}
        fractions['groups']=len(chosen)/len(groups)
        score=100*abs(size/n-ratio)+sum(((value-ratio)/ratio)**2 for value in fractions.values())
        if best is None or score<best[0]:best=(score,dev,dict(proposal=trial,score=score,development_fractions=fractions,trials=trials))
    if best is None:raise ValueError('No nonempty development assignment at requested count')
    return best[1],best[2]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=PROJECT/'processed_train')
    ap.add_argument('--sequence-cache',type=Path,default=PROJECT/'test_homology_filter')
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--mmseqs',default='mmseqs',help='Path to the mmseqs binary (default: found on PATH)')
    ap.add_argument('--threads',type=int,default=16)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--development-ratio',type=float,default=.20)
    ap.add_argument('--min-identity',type=float,default=.30)
    ap.add_argument('--coverage',type=float,default=.80)
    args=ap.parse_args();root=args.dataset.resolve();out=args.output_dir or root/'splits'
    if not 0<args.development_ratio<1 or not 0<args.min_identity<=1 or not 0<args.coverage<=1 or args.threads<1:ap.error('Invalid ratio/threshold/threads')
    out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ('train_ids.txt','development_ids.txt','split_summary.json')):raise FileExistsError('Split already exists; choose a new output directory')
    with (root/'metadata/protein_counts.csv').open() as h:records={r['pdb_id']:r for r in csv.DictReader(h)}
    ids=sorted(k for k,r in records.items() if r['training_eligible']=='True')
    if not ids:raise ValueError('No eligible proteins')
    for pid in ids:
        for d in ('structures','candidates','metadata'):
            suffix='.json' if d=='metadata' else '.pt'
            if not (root/d/(pid+suffix)).is_file():raise FileNotFoundError(root/d/(pid+suffix))
    eligible_ids=set(ids)
    with (args.sequence_cache/'training_chains.csv').open() as h:tokens={r['token']:r for r in csv.DictReader(h) if r['protein_id'] in eligible_ids}
    sequences=defaultdict(set);seq_tokens=defaultdict(list);token=None;chunks=[]
    def add():
        if token in tokens:
            seq=''.join(chunks).upper()
            if not seq:raise ValueError('Empty chain sequence')
            sequences[seq].add(tokens[token]['protein_id']);seq_tokens[seq].append(token)
    with (args.sequence_cache/'training.fasta').open() as h:
        for line in h:
            if line.startswith('>'):add();token=line.strip()[1:];chunks=[]
            elif line.strip():chunks.append(line.strip())
        add()
    represented=set().union(*sequences.values())
    if represented!=set(ids):raise ValueError(f'Missing chain sequences: {set(ids)-represented}')
    # Reject stale cached PDB inputs before trusting sequence provenance.
    stamp=json.loads((args.sequence_cache/'training_extraction.json').read_text())
    cached={r[2]:r for r in stamp['inputs']}
    for pid in ids:
        if pid not in cached:raise ValueError(f'No source fingerprint for {pid}')
        entry=cached[pid];p=Path(entry[3]);stat=p.stat()
        if stat.st_size!=entry[4] or stat.st_mtime_ns!=entry[5]:raise ValueError(f'Source changed since sequence extraction: {pid}')
    uf=UnionFind(ids);unique={};mapping=[]
    # Keep exact short-chain matches; statistical homology search uses >=30 aa.
    for index,seq in enumerate(sorted(sequences)):
        key=f'S{index:07}';pids=sorted(sequences[seq]);unique[key]=(seq,pids)
        for pid in pids[1:]:uf.union(pids[0],pid)
        for pid in pids:mapping.append(dict(sequence_id=key,pdb_id=pid,length=len(seq),sequence_sha256=hashlib.sha256(seq.encode()).hexdigest()))
    write_csv(out/'sequence_to_pdb.csv',mapping,['sequence_id','pdb_id','length','sequence_sha256'])
    fasta=out/'unique_chain_sequences.fasta'
    with fasta.open('w') as h:
        for key,(seq,pids) in unique.items():
            if len(seq)>=30:h.write(f'>{key}\n{seq}\n')
    cmd=[args.mmseqs,'easy-search',str(fasta),str(fasta),str(out/'chain_matches.tsv'),str(out/'mmseqs_tmp'),
         '--min-seq-id',str(args.min_identity),'-c','0','-s','7.5','--threads',str(args.threads),
         '--max-seqs',str(max(10000,len(unique))),'--alignment-mode','3',
         '--format-output','query,target,fident,qcov,tcov,evalue,bits']
    (out/'search_command.json').write_text(json.dumps(cmd,indent=2)+'\n')
    print(f'Eligible PDBs={len(ids)}, chain records={len(tokens)}, unique sequences={len(unique)}. Starting homology search.',flush=True)
    with (out/'mmseqs.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    links=[]
    with (out/'chain_matches.tsv').open() as h:
        for line in h:
            q,t,identity,qcov,tcov,evalue,bits=line.rstrip().split('\t')
            if float(identity)+1e-6>=args.min_identity and max(float(qcov),float(tcov))+1e-6>=args.coverage:
                uf.union(unique[q][1][0],unique[t][1][0]);links.append((q,t))
    components=defaultdict(list)
    for pid in ids:components[uf.find(pid)].append(pid)
    groups=sorted(components.values(),key=lambda members:members[0])
    dev,balance=allocate_groups(groups,records,args.development_ratio,args.seed)
    train=set(ids)-dev
    if not train:raise ValueError('Empty training split')
    allocation={pid:('development' if pid in dev else 'train') for pid in ids}
    group_ids={pid:f'H{index:06}' for index,members in enumerate(sorted(components.values(),key=lambda x:x[0])) for pid in members}
    # Directly verify every detected homology link and exact duplicate assignment.
    for seq,pids in sequences.items():assert len({allocation[p] for p in pids})==1
    for q,t in links:assert allocation[unique[q][1][0]]==allocation[unique[t][1][0]]
    assert not train&dev and train|dev==set(ids)
    manifest=[]
    for pid in ids:
        manifest.append(dict(pdb_id=pid,split=allocation[pid],homology_group=group_ids[pid],residues=int(records[pid]['residues']),positives=int(records[pid]['positives']),assumed_negatives=int(records[pid]['assumed_negatives']),candidates=int(records[pid]['candidates']),graph_path=str(root/'structures'/f'{pid}.pt'),candidates_path=str(root/'candidates'/f'{pid}.pt')))
    fields=list(manifest[0]);write_csv(out/'split_manifest.csv',manifest,fields)
    for name,chosen in [('train',train),('development',dev)]:
        (out/f'{name}_ids.txt').write_text('\n'.join(sorted(chosen))+'\n');write_csv(out/f'{name}_manifest.csv',[r for r in manifest if r['pdb_id'] in chosen],fields)
    quarantined=[]
    for pid,r in sorted(records.items()):
        if pid in allocation:continue
        reason=[]
        if int(r['positives'])==0:reason.append('no_included_positive')
        if int(r['unrepresented_annotations']):reason.append('unrepresented_annotation')
        if r['ambiguous_partners']=='True':reason.append('ambiguous_partners')
        quarantined.append(dict(pdb_id=pid,reasons=';'.join(reason),positives=r['positives'],unrepresented_annotations=r['unrepresented_annotations']))
    write_csv(out/'needs_review.csv',quarantined,['pdb_id','reasons','positives','unrepresented_annotations'])
    totals={}
    for name,chosen in [('train',train),('development',dev)]:
        subset=[r for r in manifest if r['pdb_id'] in chosen]
        totals[name]={'proteins':len(chosen),'homology_groups':len({group_ids[p] for p in chosen}),**{k:sum(r[k] for r in subset) for k in ['residues','positives','assumed_negatives','candidates']}}
        totals[name]['training_sampled_negatives_per_epoch_at_ratio5']=sum(min(r['assumed_negatives'],5*r['positives']) for r in subset) if name=='train' else None
    summary=dict(dataset=str(root),seed=args.seed,balance=balance,requested_ratio=[.8,.2] if args.development_ratio==.2 else [1-args.development_ratio,args.development_ratio],eligible_proteins=len(ids),needs_review_proteins=len(quarantined),total_homology_groups=len(groups),largest_group_proteins=max(map(len,groups)),sequence_identity=args.min_identity,coverage_of_either_chain=args.coverage,homology_search_min_length=30,exact_short_sequences_grouped=True,external_af2_test_included=False,sequence_used_for_grouping_only=True,cross_split_detected_homology_links=0,detected_homology_links_verified=len(links),pt_files_copied=0,partitions=totals)
    (out/'split_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'README.md').write_text('''# Training/development split\n\nOnly training_eligible=True structures are assigned. PT files remain in structures/ and candidates/; manifests and ID lists define membership. Other completed structures are listed in needs_review.csv. No files were deleted or copied.\n\nWhole PDBs linked by any identical chain or MMseqs2 hit (identity>=30%, coverage>=80% of either chain, sensitivity7.5, default E-value1e-3) stay together. Statistical search excludes chains shorter than30aa, but exact short-chain sequences are still grouped. Homology components are transitive across all chains of a PDB. Seed42 and whole-component subset packing target80:20 by protein count. Among128 reproducible proposals, select the assignment balancing positive count, candidate count and homology group count; no model or external test performance enters this selection. All detected matches and exact duplicates were checked for zero cross-split links; distant homology below search sensitivity is not ruled out.\n\nRaw sequences are grouping metadata only, never model features. Cached input size/mtime fingerprints were checked. External AF2 test structures were not added here; the prior external-homology exclusion remains separate.\n\nTrain uses dynamic1:5 sampling. Development ranks every screened candidate. Do not mine negatives, fit normalization, tune models or thresholds using the external test sets. This partition is preliminary: full physical and crystal-symmetry label audits remain outstanding. Any later exclusion must preserve homology group membership and update manifests; never silently change an excluded positive into a negative.\n''')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
