"""Streaming protein-local batches. Labels and provenance never enter model inputs."""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info
from local_graph import prepare, patch
from sampling import sample_training_pairs
from pt_cache import cached_pt

INPUT_KEYS = ('x','edge_index','edge_features','line_edge_index','line_edge_features',
              'node_batch','endpoint_i','endpoint_j','pair_features')


def read_split(root, split):
    root=Path(root)
    with (root/'metadata/protein_counts.csv').open() as f:
        counts={r['pdb_id']:r for r in csv.DictReader(f)}
    ids=(root/'splits'/f'{split}_ids.txt').read_text().split()
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate split IDs')
    result=[]
    for index,pid in enumerate(ids):
        row=counts[pid].copy()
        if row['training_eligible']!='True':raise ValueError(f'{pid} is not eligible')
        for key in ('candidates','positives','assumed_negatives','residues'):row[key]=int(row[key])
        row['sampling_index']=index;result.append(row)
    return result


def subset(rows, count, seed, smoke=False):
    if not count or count>=len(rows):return list(rows)
    pool=list(rows)
    if smoke:
        small=[r for r in pool if 50<=r['candidates']<=1000]
        if len(small)>=count:pool=small
    rng=np.random.default_rng(seed)
    indices=rng.choice(len(pool),count,replace=False)
    return [pool[i] for i in sorted(indices)]


def one_patch(graph, candidates, prep, q):
    lo,hi=candidates['local_atom_ptr'][q:q+2].tolist()
    local=candidates['local_atom_indices'][lo:hi].numpy()
    item=patch(graph,prep,local,rebuild=True,model_only=True)
    i,j=candidates['pair_index'][:,q].tolist()
    item['endpoint_i']=torch.as_tensor(local//5==i)
    item['endpoint_j']=torch.as_tensor(local//5==j)
    if int(item['endpoint_i'].sum())!=5 or int(item['endpoint_j'].sum())!=5:
        raise ValueError(f'Pair {q}: incomplete endpoint atoms')
    for key in ('pair_features',):
        item[key]=candidates[key][q].clone()
    # No absolute coordinates, residue labels or atom-to-original-ID mappings are
    # sent to the model. Candidate endpoint membership is supplied symmetrically.
    return {k:item[k] for k in ('x','edge_index','edge_features','line_edge_index',
            'line_edge_features','endpoint_i','endpoint_j','pair_features')}


def pack(items, labels, groups):
    """Concatenate variable-sized local graphs; groups index ranking comparisons."""
    if not items:raise ValueError('Cannot pack an empty batch')
    nodes=sum(len(item['x']) for item in items)
    edges=sum(item['edge_index'].shape[1] for item in items)
    lines=sum(item['line_edge_index'].shape[1] for item in items)
    # Allocate each final buffer once; write shifted indices directly rather
    # than holding a second list of shifted copies and concatenating it again.
    result=dict(x=torch.empty((nodes,6),dtype=torch.float32),
                edge_index=torch.empty((2,edges),dtype=torch.long),
                edge_features=torch.empty((edges,23),dtype=torch.float32),
                line_edge_index=torch.empty((2,lines),dtype=torch.long),
                line_edge_features=torch.empty((lines,2),dtype=torch.float32),
                node_batch=torch.empty(nodes,dtype=torch.long),
                endpoint_i=torch.empty(nodes,dtype=torch.bool),
                endpoint_j=torch.empty(nodes,dtype=torch.bool))
    no=eo=lo=0
    for b,item in enumerate(items):
        n=len(item['x']);e=item['edge_index'].shape[1];l=item['line_edge_index'].shape[1]
        result['x'][no:no+n,:5].copy_(item['x'])
        result['x'][no:no+n,5].copy_(item['endpoint_i']|item['endpoint_j'])
        torch.add(item['edge_index'],no,out=result['edge_index'][:,eo:eo+e])
        result['edge_features'][eo:eo+e].copy_(item['edge_features'])
        torch.add(item['line_edge_index'],eo,out=result['line_edge_index'][:,lo:lo+l])
        result['line_edge_features'][lo:lo+l].copy_(item['line_edge_features'])
        result['node_batch'][no:no+n].fill_(b)
        result['endpoint_i'][no:no+n].copy_(item['endpoint_i'])
        result['endpoint_j'][no:no+n].copy_(item['endpoint_j'])
        no+=n;eo+=e;lo+=l
    for key in ('pair_features',):
        result[key]=torch.stack([item[key] for item in items])
    ranking=[]
    for group in groups:
        ranking.extend([[group[0],negative] for negative in group[1:]])
    result['labels']=torch.as_tensor(labels,dtype=torch.float32)
    result['ranking_pairs']=torch.as_tensor(ranking,dtype=torch.long).reshape(-1,2).T
    return result


class LocalBatchStream(IterableDataset):
    """Loads each protein once, prepares adjacency once, streams its pair batches.

    New worker processes are created per epoch; persistent_workers must be False.
    CPU worker memory is bounded by one protein plus one output batch, with no
    growing Python graph cache. OS filesystem caching is shared across workers.
    """
    def __init__(self,root,rows,training,seed=42,negative_ratio=5,groups_per_batch=4,pairs_per_batch=32,mmap=False,cache_dir=None):
        super().__init__();self.root=Path(root);self.rows=rows;self.training=training
        self.seed=seed;self.ratio=negative_ratio;self.groups=groups_per_batch;self.pairs=pairs_per_batch;self.epoch=0
        self.mmap=mmap
        self.cache_dir=cache_dir
        if min(self.groups,self.pairs)<1:raise ValueError('Invalid batch size')
        if self.ratio<0:raise ValueError('negative_ratio must be nonnegative')

    def __len__(self):
        return sum(math.ceil(r['positives']/self.groups) if self.training else math.ceil(r['candidates']/self.pairs) for r in self.rows)

    def __iter__(self):
        order=np.arange(len(self.rows))
        if self.training:np.random.default_rng(self.seed+self.epoch).shuffle(order)
        worker=get_worker_info()
        if worker is not None:order=order[worker.id::worker.num_workers]
        for index in order:
            row=self.rows[index];pid=row['pdb_id']
            try:
                # Read-only use of mapped storages: local indexing/pack creates
                # the actual batch. Avoid eagerly reading every candidate's
                # every graph edge for a few sampled pairs.
                graph_path=cached_pt(self.root/'structures'/f'{pid}.pt',self.cache_dir,'structures')
                pair_path=cached_pt(self.root/'candidates'/f'{pid}.pt',self.cache_dir,'candidates')
                graph=torch.load(graph_path,map_location='cpu',weights_only=True,mmap=self.mmap)
                candidates=torch.load(pair_path,map_location='cpu',weights_only=True,mmap=self.mmap)
                if graph.get('graph_layout')!='compact_neighbors_v1':raise ValueError('Expected compact layout')
                labels=candidates['labels'].numpy()
                if len(labels)!=row['candidates'] or int(labels.sum())!=row['positives']:raise ValueError('Manifest/labels mismatch')
                prep=prepare(graph)
                if self.training:
                    selected=sample_training_pairs(labels,negative_ratio=self.ratio,seed=self.seed,
                        epoch=self.epoch,protein_index=row['sampling_index'],
                        geometry=candidates['pair_features'][:,[6,24]].numpy())
                    positive=selected[labels[selected]==1];negative=selected[labels[selected]==0]
                    # One positive and up to ratio negatives form a ranking group.
                    # Each sampled pair is used once; no known positive is treated
                    # as a negative for another positive.
                    chunks=np.array_split(negative,len(positive))
                    selections=[[int(p),*map(int,neg)] for p,neg in zip(positive,chunks)]
                    for start in range(0,len(selections),self.groups):
                        chosen=selections[start:start+self.groups];items=[];ys=[];groups=[];qids=[]
                        for selection in chosen:
                            group=[]
                            for q in selection:
                                group.append(len(items));items.append(one_patch(graph,candidates,prep,q));ys.append(labels[q]);qids.append(q)
                            groups.append(group)
                        batch=pack(items,ys,groups)
                        batch['meta']=dict(pid=pid,candidate_ids=qids,candidate_count=len(labels),positive_count=row['positives'])
                        yield batch
                else:
                    for start in range(0,len(labels),self.pairs):
                        qids=list(range(start,min(len(labels),start+self.pairs)))
                        items=[one_patch(graph,candidates,prep,q) for q in qids]
                        batch=pack(items,labels[qids],[])
                        batch['meta']=dict(pid=pid,candidate_ids=qids,candidate_count=len(labels),positive_count=row['positives'])
                        yield batch
            except Exception as exc:
                raise RuntimeError(f'{pid}: {type(exc).__name__}: {exc}') from exc


def worker_init(worker_id):
    torch.set_num_threads(1)


def device_inputs(batch,device):
    return {key:batch[key].to(device,non_blocking=device.type=='cuda') for key in INPUT_KEYS}
