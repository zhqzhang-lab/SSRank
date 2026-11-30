"""CPU local graph extraction using precomputed compact adjacency. No labels used."""
import numpy as np
import torch

def prepare(g, cap=12):
    if g.get('graph_layout') == 'compact_neighbors_v1':
        return dict(pos=g['pos'].numpy().astype(np.float64),ei=g['edge_index'].numpy(),
                    ptr=g['edge_ptr'].numpy(),nb=g['angular_neighbors'].numpy(),
                    ne=g['angular_neighbor_edges'].numpy(),reverse=g['reverse_edge'].numpy())
    pos=g['pos'].numpy().astype(np.float64);ei=g['edge_index'].numpy();kind=g['edge_type'].numpy();n=len(pos);e=ei.shape[1]
    counts=np.bincount(ei[0],minlength=n);ptr=np.r_[0,np.cumsum(counts)]
    assert np.all(np.diff(ei[0])>=0), 'Expected source-sorted directed edges'
    distance=np.linalg.norm(pos[ei[0]]-pos[ei[1]],axis=1)
    nb=np.full((n,cap),-1,np.int64);ne=nb.copy()
    keys=ei[0]*n+ei[1]; reverse=np.searchsorted(keys,ei[1]*n+ei[0])
    for a in range(n):
        ids=np.arange(ptr[a],ptr[a+1]);order=np.lexsort((ei[1,ids],distance[ids],kind[ids]));ids=ids[order[:cap]]
        nb[a,:len(ids)]=ei[1,ids];ne[a,:len(ids)]=ids
    result=dict(pos=pos,ei=ei,ptr=ptr,nb=nb,ne=ne,reverse=reverse)
    return result


def patch(g,prep,local,rebuild,model_only=False):
    ei=prep['ei'];n=len(prep['pos'])
    # Reuse work arrays within this protein/worker, clearing only entries that
    # were touched by the previous patch. Returned arrays own their data.
    if '_node_remap' not in prep:
        prep['_node_remap']=np.full(n,-1,np.int64)
        prep['_edge_remap']=np.full(ei.shape[1],-1,np.int64)
        prep['_previous_local']=np.empty(0,np.int64)
        prep['_previous_edges']=np.empty(0,np.int64)
        prep['_angle_pairs']=np.triu_indices(prep['nb'].shape[1],1)
    remap=prep['_node_remap'];remap[prep['_previous_local']]=-1
    remap[local]=np.arange(len(local));prep['_previous_local']=np.array(local,copy=True)
    starts=prep['ptr'][local];length=prep['ptr'][local+1]-starts
    gids=np.repeat(starts,length)+np.arange(length.sum())-np.repeat(np.cumsum(length)-length,length)
    gids=gids[remap[ei[1,gids]]>=0]
    local_ei=remap[ei[:,gids]];edge_map=prep['_edge_remap']
    edge_map[prep['_previous_edges']]=-1;edge_map[gids]=np.arange(len(gids));prep['_previous_edges']=gids
    if rebuild:
        nb=prep['nb'][local];ne=prep['ne'][local];u,v=prep['_angle_pairs']
        a=nb[:,u];b=nb[:,v];ma=remap[np.maximum(a,0)];mb=remap[np.maximum(b,0)]
        valid=(a>=0)&(b>=0)&(ma>=0)&(mb>=0)
        centers=np.broadcast_to(np.arange(len(local))[:,None],a.shape)[valid]
        atoms=None if model_only else np.stack([ma[valid],centers,mb[valid]])
        incoming_a=prep['reverse'][np.maximum(ne[:,u][valid],0)];out_b=ne[:,v][valid]
        incoming_b=prep['reverse'][np.maximum(ne[:,v][valid],0)];out_a=ne[:,u][valid]
        le=np.empty((2,2*len(centers)),np.int64)
        le[0,::2]=edge_map[incoming_a];le[0,1::2]=edge_map[incoming_b]
        le[1,::2]=edge_map[out_b];le[1,1::2]=edge_map[out_a]
        p=prep['pos'][local];vec1=p[ma[valid]]-p[centers];vec2=p[mb[valid]]-p[centers]
        denom=np.maximum(np.linalg.norm(vec1,axis=1)*np.linalg.norm(vec2,axis=1),1e-8);cosine=np.clip(np.sum(vec1*vec2,axis=1)/denom,-1.,1.)
        af=np.column_stack([cosine,np.sqrt(np.maximum(0,1-cosine*cosine))]).astype(np.float32)
    else:
        global_angles=g['angle_index'].numpy()
        valid=np.all(remap[global_angles]>=0,axis=0)
        atoms=remap[global_angles[:,valid]]
        af=g['angle_features'].numpy()[valid]
        le=edge_map[g['line_edge_index'].numpy()[:,np.repeat(valid,2)]]
    result=dict(x=g['x'][local],edge_index=torch.from_numpy(local_ei),edge_features=g['edge_features'][gids],line_edge_index=torch.from_numpy(le),line_edge_features=torch.from_numpy(np.repeat(af,2,axis=0)))
    if not model_only:result.update(pos=g['pos'][local],angle_index=torch.from_numpy(atoms),angle_features=torch.from_numpy(af))
    return result



def compact_graph(graph, cap=12):
    """Keep neighbor tables, sharing atom/edge features; omit expanded line graph."""
    prep = prepare(graph, cap)
    result = {key:value for key,value in graph.items()
              if key not in ('angle_index','angle_features','line_edge_index','line_edge_features')}
    result.update(graph_layout='compact_neighbors_v1',
                  edge_ptr=torch.from_numpy(prep['ptr']),
                  angular_neighbors=torch.from_numpy(prep['nb']),
                  angular_neighbor_edges=torch.from_numpy(prep['ne']),
                  reverse_edge=torch.from_numpy(prep['reverse']))
    return result


def extract_local_graph(graph, candidates, pair_id):
    """Reuses saved local membership and neighbor tables; no spatial re-search."""
    prep = prepare(graph)
    lo, hi = candidates['local_atom_ptr'][pair_id:pair_id+2].tolist()
    local = candidates['local_atom_indices'][lo:hi].numpy()
    return patch(graph, prep, local, rebuild=True)
