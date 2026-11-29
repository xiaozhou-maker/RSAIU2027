import json, os, random
from pathlib import Path
from datetime import timedelta
import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]

def load_config(path=None):
    path = Path(path) if path else ROOT / 'configs/baseline.json'
    cfg = json.loads(path.read_text())
    for key in ['image_root', 'audio_root', 'manifest', 'splits', 'cache', 'hubert', 'remoteclip', 'output']:
        if cfg.get(key) is not None:
            cfg[key] = str((ROOT / cfg[key]).resolve())
    return cfg

def setup(cfg):
    rank, world, local = int(os.getenv('RANK', '0')), int(os.getenv('WORLD_SIZE', '1')), int(os.getenv('LOCAL_RANK', '0'))
    if not torch.cuda.is_available(): raise RuntimeError('CUDA is required for training/evaluation.')
    torch.cuda.set_device(local); torch.set_num_threads(cfg['cpu_threads'])
    if world > 1: dist.init_process_group('nccl', timeout=timedelta(hours=2))
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    return rank, world, torch.device('cuda', local)

def barrier():
    if dist.is_initialized(): dist.barrier()

def finish():
    if dist.is_initialized(): dist.destroy_process_group()

def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp'); tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False)); tmp.replace(path)

def atomic_save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp'); torch.save(data, tmp); tmp.replace(path)
