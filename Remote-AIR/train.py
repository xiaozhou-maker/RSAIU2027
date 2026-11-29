"""Train the final frozen-feature retrieval baseline; use torchrun for multi-GPU."""
import argparse
from rsair.common import load_config
from rsair.training import train

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--output');p.add_argument('--resume',action='store_true');p.add_argument('--epochs',type=int);p.add_argument('--max-steps',type=int,help='Smoke test only; use an independent output directory.')
    args=p.parse_args();cfg=load_config(args.config)
    if args.output: cfg['output']=args.output
    if args.epochs: cfg['epochs']=args.epochs
    train(cfg,args.resume,args.max_steps)
