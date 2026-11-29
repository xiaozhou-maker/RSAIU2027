"""Rebuild frozen features from unpacked images and raw audio."""
import argparse
from rsair.common import load_config
from rsair.preparation import prepare, extract_images

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--stage',choices=['all','images','audio','validation'],default='all');p.add_argument('--extract-archive',help='Extract once before invoking multi-GPU feature preparation.');p.add_argument('--extract-only',action='store_true')
    args=p.parse_args();cfg=load_config(args.config)
    if args.extract_archive:
        import os
        if int(os.getenv('WORLD_SIZE','1'))!=1: raise RuntimeError('Run extraction with plain python, not torchrun.')
        extract_images(cfg,args.extract_archive)
    if not args.extract_only: prepare(cfg,args.stage)
