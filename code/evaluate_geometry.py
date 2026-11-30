#!/usr/bin/env python3
"""Exhaustively evaluate a checkpoint on the fixed development set."""
import argparse
from datetime import datetime
import json
import logging
from pathlib import Path
import torch
from model_geometry import GeometryRanker,ModelConfig
from training_data import read_split,LocalBatchStream
from training_engine import evaluate


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--dataset',type=Path,default=None,help='Dataset path (defaults to checkpoint dataset)')
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--batch-pairs',type=int,default=32)
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--cache-dir',type=Path)
    ap.add_argument('--mmap',action='store_true')
    args=ap.parse_args()
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA is not visible; execute in the GPU server terminal')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint.get('smoke_diagnostic'):raise ValueError('This checkpoint is a smoke-test model, not a full training model')
    device=torch.device(args.device);torch.set_num_threads(4)
    root=(args.dataset or Path(checkpoint['dataset'])).resolve();rows=read_split(root,'development')
    # Explicitly prevent evaluation against a different silently changed split.
    import hashlib
    actual=hashlib.sha256((root/'splits/development_ids.txt').read_bytes()).hexdigest()
    if actual!=checkpoint['split_sha256']['development']:raise ValueError('Development split changed since training')
    model=GeometryRanker(ModelConfig(**checkpoint['model_config'])).to(device);model.load_state_dict(checkpoint['model_state_dict'])
    stream=LocalBatchStream(root,rows,False,pairs_per_batch=args.batch_pairs,cache_dir=args.cache_dir,mmap=args.mmap)
    out=args.output_dir or args.checkpoint.parent/'evaluation'/('standalone_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    logging.basicConfig(level=logging.INFO,format='%(asctime)s | %(message)s')
    summary=evaluate(model,stream,device,args.workers,logging.getLogger('evaluate'),out,'development_full',amp=device.type=='cuda',save_scores=True)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
