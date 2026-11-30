"""Losses and exhaustive per-protein ranking evaluation."""
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from training_data import device_inputs,worker_init


def loader(stream,workers,device):
    kwargs=dict(dataset=stream,batch_size=None,num_workers=workers,pin_memory=device.type=='cuda',worker_init_fn=worker_init)
    if workers:kwargs.update(prefetch_factor=1,persistent_workers=False,timeout=120)
    return DataLoader(**kwargs)


def objective(scores,batch,device,bce_weight=.25,margin=0.):
    targets=batch['labels'].to(device)
    pairs=batch['ranking_pairs'].to(device)
    rank=F.softplus(scores[pairs[1]]-scores[pairs[0]]+margin).mean() if pairs.numel() else scores.sum()*0.
    bce=F.binary_cross_entropy_with_logits(scores,targets)
    return rank+bce_weight*bce,rank,bce


def protein_metrics(scores,labels):
    scores=np.asarray(scores);labels=np.asarray(labels,dtype=np.int64)
    # Stable tie-breaking by candidate order, never by labels.
    order=np.argsort(-scores,kind='stable');y=labels[order];npos=int(labels.sum());hits=np.cumsum(y)
    ap=float(np.sum((hits/(np.arange(len(y))+1))*y)/npos) if npos else None
    result={'candidates':len(y),'positives':npos,'AP':ap}
    for k in (1,5,10,20):
        denom=min(k,len(y));tp=int(hits[denom-1]) if denom else 0
        result[f'precision@{k}']=tp/denom if denom else 0.
        result[f'recall@{k}']=tp/npos if npos else None
        result[f'hits@{k}']=tp
    return result


@torch.inference_mode()
def evaluate(model,stream,device,workers,logger,output,scope,amp=False,save_scores=False,log_every=1000):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if save_scores:(output/'scores').mkdir(exist_ok=True)
    was_training=model.training;model.eval();pending={};records=[];start=perf_counter();candidates_scored=0
    expected_candidates=sum(r['candidates'] for r in stream.rows)
    last_ready=last_log=start;data_wait=0.
    gpu_probe=[]
    iterator=loader(stream,workers,device)
    for step,batch in enumerate(iterator,1):
        data_wait+=perf_counter()-last_ready
        # Attribute transfer/forward latency for 20 batches after 5 warmups.
        # scores.cpu() below already waits for this stream, so timing adds no
        # explicit whole-device synchronization and does not change candidates.
        probe=device.type=='cuda' and 5<step<=25
        if probe:
            events=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            events[0].record(torch.cuda.current_stream(device))
        inputs=device_inputs(batch,device)
        if probe:events[1].record(torch.cuda.current_stream(device))
        with torch.autocast(device_type=device.type,enabled=amp and device.type=='cuda',dtype=torch.float16):
            scores=model(inputs)
        if probe:events[2].record(torch.cuda.current_stream(device))
        scores=scores.float().cpu().numpy();ys=batch['labels'].numpy().astype(np.uint8);meta=batch['meta'];pid=meta['pid'];idx=np.asarray(meta['candidate_ids'],dtype=np.int64)
        if probe:
            gpu_probe.append(dict(pairs=len(scores),transfer_ms=events[0].elapsed_time(events[1]),forward_ms=events[1].elapsed_time(events[2]),payload_MiB=sum(v.numel()*v.element_size() for v in inputs.values())/1024**2))
            if step==25:
                logger.info('%s CUDA probe: H2D=%.1fms forward=%.1fms payload=%.1fMiB/batch (20 batches after warmup)',scope,*(np.mean([p[k] for p in gpu_probe]) for k in ('transfer_ms','forward_ms','payload_MiB')))
        if not np.isfinite(scores).all():raise FloatingPointError(f'{pid}: nonfinite evaluation scores')
        if pid not in pending:
            n=int(meta['candidate_count']);pending[pid]=[np.empty(n,np.float32),np.empty(n,np.uint8),np.zeros(n,bool)]
        score_buffer,label_buffer,seen=pending[pid]
        if seen[idx].any():raise ValueError(f'{pid}: duplicated evaluation candidates')
        score_buffer[idx]=scores;label_buffer[idx]=ys;seen[idx]=True;candidates_scored+=len(idx)
        if seen.all():
            record={'pdb_id':pid,**protein_metrics(score_buffer,label_buffer)};records.append(record)
            if save_scores:np.savez_compressed(output/'scores'/f'{pid}.npz',logits=score_buffer,labels=label_buffer)
            del pending[pid]
        if step%log_every==0 or perf_counter()-last_log>=15:
            elapsed=perf_counter()-start
            rate=candidates_scored/max(elapsed,1e-6)
            eta=max(0,expected_candidates-candidates_scored)/max(rate,1e-6)/60
            logger.info('%s: proteins=%d/%d candidates=%d/%d (%.1f%%) rate=%.1f pairs/s ETA=%.1fmin data_wait=%.1fs(%.0f%%)',scope,len(records),len(stream.rows),candidates_scored,expected_candidates,100*candidates_scored/max(expected_candidates,1),rate,eta,data_wait,100*data_wait/max(elapsed,1e-6))
            last_log=perf_counter()
        last_ready=perf_counter()
    if pending or len(records)!=len(stream.rows):raise RuntimeError(f'Incomplete evaluation: {len(records)}/{len(stream.rows)}, pending={list(pending)[:5]}')
    if not records:raise ValueError('Empty evaluation split')
    elapsed=perf_counter()-start
    valid=[r for r in records if r['AP'] is not None]
    summary={'scope':scope,'proteins':len(records),'candidates':candidates_scored,'positive_pairs':sum(r['positives'] for r in records),'MAP':float(np.mean([r['AP'] for r in valid])),'seconds':elapsed,'pairs_per_second':candidates_scored/max(elapsed,1e-6),'all_screened_candidates_scored':True}
    for k in (1,5,10,20):
        summary[f'precision@{k}']=float(np.mean([r[f'precision@{k}'] for r in records]))
        summary[f'recall@{k}']=float(np.mean([r[f'recall@{k}'] for r in valid]))
        summary[f'micro_recall@{k}']=sum(r[f'hits@{k}'] for r in records)/max(summary['positive_pairs'],1)
    summary['metric_note']='Macro per-protein ranking against known labels; unlabeled candidates are assumed negatives. Logits are not calibrated probabilities.'
    summary['data_wait_seconds']=data_wait
    summary['data_wait_fraction']=data_wait/max(elapsed,1e-6)
    summary['cuda_probe_after_warmup']=gpu_probe
    with (output/'per_protein_metrics.csv').open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(records[0]));writer.writeheader();writer.writerows(sorted(records,key=lambda r:r['pdb_id']))
    (output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    logger.info('%s: MAP=%.6f Recall@20=%.6f Precision@5=%.6f time=%.1fs',scope,summary['MAP'],summary['recall@20'],summary['precision@5'],elapsed)
    model.train(was_training)
    return summary
