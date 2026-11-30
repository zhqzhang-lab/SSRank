#!/usr/bin/env python3
"""
Train the identity-free two-branch geometry ranker on the fixed train/development split.

Example:

  python train_geometry.py \
    --dataset /path/to/processed_dataset \
    --run-dir runs/exp1 \
    --device cuda:0 --epochs 50 --workers 8 \
    --batch-groups 256 --eval-batch-pairs 1024 \
    --full-eval-every 5 --monitor-proteins 64

Model variants (--model-variant): two_branch_v1 (default), graph_only_v1
(remove the residue-pair geometry branch), geometry_only_v1 (remove the local
atom/line graph branch). Use --no-angles to disable line-graph angular messages.
"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import shutil
import signal
import sys
from time import perf_counter

import numpy as np
import torch
from model_geometry import GeometryRanker,ModelConfig
from training_data import LocalBatchStream,read_split,subset,device_inputs
from training_engine import loader,objective,evaluate

PROJECT=Path(__file__).resolve().parents[1]


def setup_logger(directory):
    logger=logging.getLogger('geometry_training');logger.setLevel(logging.INFO);logger.handlers.clear()
    formatter=logging.Formatter('%(asctime)s | %(message)s')
    for handler in (logging.StreamHandler(sys.stdout),logging.FileHandler(directory/'train.log')):
        handler.setFormatter(formatter);logger.addHandler(handler)
    return logger


def atomic_save(payload,path):
    tmp=path.with_suffix(path.suffix+'.tmp');torch.save(payload,tmp);os.replace(tmp,path)


def choose_device(requested):
    if requested.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is not visible in this execution environment. Run in the GPU server terminal, or use --device cpu --smoke for a small diagnostic only.')
    return torch.device(requested)


def make_stream(root,rows,training,args):
    return LocalBatchStream(root,rows,training,seed=args.seed,negative_ratio=args.negative_ratio,groups_per_batch=args.batch_groups,pairs_per_batch=args.eval_batch_pairs,mmap=args.mmap,cache_dir=args.cache_dir)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',type=Path,default=PROJECT/'processed_train')
    ap.add_argument('--run-dir',type=Path)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--epochs',type=int,default=50)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--cpu-threads',type=int,default=4)
    ap.add_argument('--batch-groups',type=int,default=4,help='Ranking groups per batch; default 4*(1+5)=24 local graphs')
    ap.add_argument('--eval-batch-pairs',type=int,default=32)
    ap.add_argument('--hidden',type=int,default=64)
    ap.add_argument('--layers',type=int,default=2)
    ap.add_argument('--model-variant',choices=('two_branch_v1','graph_only_v1','geometry_only_v1'),default='two_branch_v1',
                    help='two_branch_v1 is full model; graph_only_v1 removes pair geometry; geometry_only_v1 removes local atom/line graph')
    ap.add_argument('--lr',type=float,default=1e-3)
    ap.add_argument('--weight-decay',type=float,default=1e-4)
    ap.add_argument('--negative-ratio',type=int,default=5)
    ap.add_argument('--bce-weight',type=float,default=.25)
    ap.add_argument('--rank-margin',type=float,default=0.)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--full-eval-every',type=int,default=5,help='Full development at these epochs and at final epoch')
    ap.add_argument('--monitor-proteins',type=int,default=64,help='Fixed development subset on other epochs; all candidates per selected protein')
    ap.add_argument('--patience',type=int,default=10,help='Unimproved FULL evaluations, not epochs')
    ap.add_argument('--log-every',type=int,default=50)
    ap.add_argument('--no-amp',action='store_true')
    ap.add_argument('--mmap',dest='mmap',action='store_true',help='Opt-in lazy PT mapping; benchmark before using on HDD')
    ap.add_argument('--no-mmap',dest='mmap',action='store_false')
    ap.set_defaults(mmap=False)
    ap.add_argument('--cache-dir',type=Path,help='Optional local SSD cache; each PT is copied once on first access')
    ap.add_argument('--no-angles',action='store_true')
    ap.add_argument('--no-save-scores',action='store_true')
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--smoke',action='store_true',help='Small CPU/GPU diagnostic: 8 train/4 development proteins, <=3 epochs, width32, one layer')
    args=ap.parse_args()
    if min(args.epochs,args.batch_groups,args.eval_batch_pairs,args.hidden,args.layers,args.full_eval_every,args.monitor_proteins,args.cpu_threads,args.log_every,args.patience)<1 or args.workers<0 or args.negative_ratio<0:ap.error('Invalid count/batch setting')
    if args.smoke:
        args.epochs=min(args.epochs,3);args.hidden=32;args.layers=1;args.monitor_proteins=4;args.full_eval_every=1
    device=choose_device(args.device);torch.set_num_threads(args.cpu_threads)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(args.seed)
    root=args.dataset.resolve();checkpoint=torch.load(args.resume,map_location='cpu',weights_only=True) if args.resume else None
    if checkpoint and bool(checkpoint['smoke_diagnostic'])!=args.smoke:
        raise ValueError('Resume must preserve smoke/full scope; pass --smoke for a diagnostic checkpoint')
    config=ModelConfig(**checkpoint['model_config']) if checkpoint else ModelConfig(hidden=args.hidden,layers=args.layers,use_angles=not args.no_angles,architecture=args.model_variant)
    if checkpoint and config.architecture!=args.model_variant:
        raise ValueError('Resume checkpoint architecture differs from --model-variant')
    if checkpoint and checkpoint['dataset']!=str(root):raise ValueError('Resume dataset differs from checkpoint')
    train_rows=read_split(root,'train');development_rows=read_split(root,'development')
    if set(r['pdb_id'] for r in train_rows)&set(r['pdb_id'] for r in development_rows):raise ValueError('Overlapping split IDs')
    if args.smoke:
        train_rows=subset(train_rows,8,args.seed,smoke=True);development_rows=subset(development_rows,4,args.seed+1,smoke=True)
    monitor_rows=subset(development_rows,args.monitor_proteins,args.seed+100)
    split_hashes={n:hashlib.sha256((root/'splits'/f'{n}_ids.txt').read_bytes()).hexdigest() for n in ('train','development')}
    if checkpoint and checkpoint['split_sha256']!=split_hashes:raise ValueError('Split lists changed since checkpoint')
    directory=args.run_dir or (args.resume.parent if args.resume else PROJECT/'RUN/train'/('geometry_'+('smoke_' if args.smoke else '')+datetime.now().strftime('%Y%m%d_%H%M%S')))
    directory=directory.resolve()
    if directory.exists() and not args.resume:raise FileExistsError(f'Run already exists: {directory}')
    directory.mkdir(parents=True,exist_ok=True);logger=setup_logger(directory)
    run_config={'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},'model':asdict(config),'dataset':str(root),'split_sha256':split_hashes,'train_proteins':len(train_rows),'development_proteins':len(development_rows),'train_positive_pairs':sum(r['positives'] for r in train_rows),'development_candidates':sum(r['candidates'] for r in development_rows),'monitor_candidates':sum(r['candidates'] for r in monitor_rows),'smoke_diagnostic':args.smoke,'selection_rule':'best_model uses full fixed development MAP, Recall@20 breaks ties. Smoke results use smoke_best_model; monitor-only results use best_monitor_model.'}
    (directory/('resume_config.json' if checkpoint else 'run_config.json')).write_text(json.dumps(run_config,indent=2)+'\n')
    (directory/'train_ids.txt').write_text('\n'.join(r['pdb_id'] for r in train_rows)+'\n')
    (directory/'development_ids.txt').write_text('\n'.join(r['pdb_id'] for r in development_rows)+'\n')
    (directory/'monitor_ids.txt').write_text('\n'.join(r['pdb_id'] for r in monitor_rows)+'\n')
    snapshot=directory/'code_snapshot'
    if checkpoint:snapshot=snapshot/('resume_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    snapshot.mkdir(parents=True,exist_ok=True)
    for name in ('train_geometry.py','model_geometry.py','training_data.py','training_engine.py','local_graph.py','sampling.py','evaluate_geometry.py','pt_cache.py'):
        path=Path(__file__).with_name(name)
        if path.exists() and not (snapshot/name).exists():shutil.copy2(path,snapshot/name)
    model=GeometryRanker(config).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.lr*.05)
    amp=device.type=='cuda' and not args.no_amp;scaler=torch.amp.GradScaler('cuda',enabled=amp)
    start_epoch=1;best=(-1.,-1.);best_monitor=-1.;stale=0
    if checkpoint:
        model.load_state_dict(checkpoint['model_state_dict']);optimizer.load_state_dict(checkpoint['optimizer_state_dict']);scheduler.load_state_dict(checkpoint['scheduler_state_dict']);scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_epoch=checkpoint['next_epoch'];best=tuple(checkpoint['best_full']);best_monitor=checkpoint['best_monitor'];stale=checkpoint['stale_full_evaluations'];torch.set_rng_state(checkpoint['torch_rng'])
        if device.type=='cuda' and checkpoint.get('cuda_rng'):torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        if start_epoch>args.epochs:raise ValueError('Checkpoint already reached --epochs; increase --epochs to continue')
        scheduler.T_max=args.epochs
    logger.info('RUN=%s | variant=%s | device=%s | parameters=%d | AMP=%s',directory,config.architecture,device,sum(p.numel() for p in model.parameters()),amp)
    logger.info('train=%d proteins/%d positives | development=%d proteins/%d candidates | monitor=%d proteins/%d candidates',len(train_rows),run_config['train_positive_pairs'],len(development_rows),run_config['development_candidates'],len(monitor_rows),run_config['monitor_candidates'])
    logger.info('ranking softplus(negative-positive) + %.3f*BCE | dynamic ratio=1:%d | groups/batch=%d | full eval every=%d',args.bce_weight,args.negative_ratio,args.batch_groups,args.full_eval_every)
    logger.info('PT mmap=%s | SSD cache=%s | data_wait includes worker I/O, CPU graph assembly and IPC',args.mmap,args.cache_dir)
    if args.smoke:logger.info('SMOKE DIAGNOSTIC ONLY: small selected proteins; metrics do not represent the full development set.')
    (directory/'status.json').write_text(json.dumps({'status':'running','device':str(device),'next_epoch':start_epoch,'smoke':args.smoke},indent=2)+'\n')
    def state(epoch,metrics,next_epoch):
        return dict(format_version=1,model_config=asdict(config),model_state_dict=model.state_dict(),optimizer_state_dict=optimizer.state_dict(),scheduler_state_dict=scheduler.state_dict(),scaler_state_dict=scaler.state_dict(),dataset=str(root),split_sha256=split_hashes,epoch=epoch,next_epoch=next_epoch,best_full=list(best),best_monitor=best_monitor,stale_full_evaluations=stale,metrics=metrics,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],smoke_diagnostic=args.smoke)
    def interrupt(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupt)
    current_epoch=start_epoch;last_metrics=None
    try:
        for epoch in range(start_epoch,args.epochs+1):
            current_epoch=epoch;model.train();stream=make_stream(root,train_rows,True,args);stream.epoch=epoch-1
            stats=np.zeros(3);pairs_seen=0;start=perf_counter();last=perf_counter();epoch_steps=0;data_wait=0.
            for step,batch in enumerate(loader(stream,args.workers,device),1):
                # Time blocked waiting for DataLoader, not a GPU utilization
                # measurement. This includes worker I/O, CPU patches and IPC.
                data_wait+=perf_counter()-last
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type,enabled=amp,dtype=torch.float16):
                    scores=model(device_inputs(batch,device));loss,rank,bce=objective(scores,batch,device,args.bce_weight,args.rank_margin)
                if not torch.isfinite(loss):raise FloatingPointError(f'Nonfinite loss at {batch["meta"]["pid"]}')
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                # AMP may overflow during its initial loss-scale calibration.
                # GradScaler has already recorded that in unscale_; let it skip
                # the step and lower the scale rather than aborting the run.
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=not amp)
                if amp and not torch.isfinite(norm):logger.warning('AMP gradient overflow: skipping step and reducing loss scale')
                scaler.step(optimizer);scaler.update()
                n=len(scores);stats+=np.array([loss.item(),rank.item(),bce.item()])*n;pairs_seen+=n;epoch_steps=step
                if step%args.log_every==0:
                    elapsed=perf_counter()-start;logger.info('epoch=%d step=%d/%d loss=%.5f rank=%.5f BCE=%.5f pairs=%d rate=%.1f/s elapsed=%.1fs data_wait=%.1fs(%.0f%%)',epoch,step,len(stream),*(stats/max(pairs_seen,1)),pairs_seen,pairs_seen/max(elapsed,1e-6),elapsed,data_wait,100*data_wait/max(elapsed,1e-6))
                last=perf_counter()
            if not pairs_seen:raise RuntimeError('No training pairs')
            train_seconds=perf_counter()-start;scheduler.step()
            logger.info('epoch=%d TRAIN done | loss=%.6f rank=%.6f BCE=%.6f | pairs=%d steps=%d time=%.1fs',epoch,*(stats/pairs_seen),pairs_seen,epoch_steps,train_seconds)
            # Save before potentially expensive full validation; recoverable even
            # if evaluation is interrupted. best checkpoints still require eval.
            atomic_save(state(epoch,None,epoch+1),directory/'last_model.pth')
            full=epoch%args.full_eval_every==0 or epoch==args.epochs
            rows=development_rows if full else monitor_rows
            scope=('smoke_development' if args.smoke else 'development_full') if full else 'development_monitor'
            validation_stream=make_stream(root,rows,False,args)
            metrics=evaluate(model,validation_stream,device,args.workers,logger,directory/'evaluation'/f'epoch_{epoch:03}_{scope}',scope,amp=amp,save_scores=full and not args.no_save_scores)
            last_metrics=metrics;is_best=False
            if full:
                key=(metrics['MAP'],metrics['recall@20']);is_best=key>best
                if is_best:best=key;stale=0
                else:stale+=1
            elif metrics['MAP']>best_monitor:
                best_monitor=metrics['MAP'];atomic_save(state(epoch,metrics,epoch+1),directory/'best_monitor_model.pth')
            if is_best:
                name='smoke_best_model.pth' if args.smoke else 'best_model.pth'
                atomic_save(state(epoch,metrics,epoch+1),directory/name);logger.info('Updated %s: MAP=%.6f Recall@20=%.6f',name,*best)
            atomic_save(state(epoch,metrics,epoch+1),directory/'last_model.pth')
            history=dict(epoch=epoch,train_loss=stats[0]/pairs_seen,ranking_loss=stats[1]/pairs_seen,bce=stats[2]/pairs_seen,train_pairs=pairs_seen,train_seconds=train_seconds,eval_scope=scope,MAP=metrics['MAP'],recall_at_20=metrics['recall@20'],precision_at_5=metrics['precision@5'],eval_seconds=metrics['seconds'],lr=optimizer.param_groups[0]['lr'],best_updated=is_best)
            csvpath=directory/'history.csv';exists=csvpath.exists()
            with csvpath.open('a',newline='') as h:
                writer=csv.DictWriter(h,fieldnames=list(history))
                if not exists:writer.writeheader()
                writer.writerow(history)
            if full and stale>=args.patience:logger.info('Early stop after %d unimproved full evaluations',stale);break
        (directory/'status.json').write_text(json.dumps({'status':'completed','last_epoch':current_epoch,'best_full_MAP':best[0],'smoke':args.smoke},indent=2)+'\n')
    except KeyboardInterrupt:
        atomic_save(state(current_epoch,last_metrics,current_epoch),directory/'interrupted_model.pth')
        (directory/'status.json').write_text(json.dumps({'status':'interrupted','epoch':current_epoch},indent=2)+'\n');logger.info('Interrupted; saved interrupted_model.pth. Resume restarts this partial epoch.');return 130
    except Exception as exc:
        logger.exception('Training failed; saving a recovery checkpoint and the error status.')
        atomic_save(state(current_epoch,last_metrics,current_epoch),directory/'failed_model.pth')
        (directory/'status.json').write_text(json.dumps({'status':'failed','epoch':current_epoch,'error':str(exc)},indent=2)+'\n')
        return 1
    return 0

if __name__=='__main__':raise SystemExit(main())
