from pathlib import Path
import json, zipfile, shutil
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn import functional as F
from .common import setup, barrier, finish, atomic_save, atomic_json
from .data import read_manifest, read_split, canonical_groups, evaluation_groups, AudioGroups, Images
from .model import RetrievalModel

def extract_images(cfg, archive):
    root=Path(cfg['image_root']).resolve(); root.mkdir(parents=True,exist_ok=True)
    wanted={r['image_zip_path'] for r in read_manifest(cfg)}
    with zipfile.ZipFile(archive) as z:
        infos=[i for i in z.infolist() if i.filename in wanted]
        if len(infos)!=len(wanted): raise ValueError('Archive does not contain every manifest image.')
        required=sum(i.file_size for i in infos)
        if shutil.disk_usage(root).free<required*1.1: raise OSError('Insufficient free disk space.')
        for n,info in enumerate(infos,1):
            target=(root/info.filename).resolve()
            if root not in target.parents: raise ValueError('Unsafe ZIP path.')
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists() and target.stat().st_size==info.file_size: continue
            tmp=target.with_suffix(target.suffix+'.tmp')
            with z.open(info) as src,tmp.open('wb') as dst: shutil.copyfileobj(src,dst,8*1024*1024)
            tmp.replace(target)
            if n%1000==0: print(f'extracted={n}/{len(infos)}',flush=True)

def prepare(cfg, stage):
    rank,world,device=setup(cfg); manifest=read_manifest(cfg); cache=Path(cfg['cache'])
    if rank==0: cache.mkdir(parents=True,exist_ok=True)
    barrier(); model=RetrievalModel(cfg).to(device).eval(); paths=[r['image_zip_path'] for r in manifest]
    if stage in ['all','images']:
        ordered=sorted(manifest,key=lambda r:r['image_zip_path'])[rank::world]
        loader=DataLoader(Images(ordered,cfg,model.image_preprocess),batch_size=cfg['image_batch'],num_workers=cfg['workers'],persistent_workers=cfg['workers']>0,pin_memory=True)
        features=torch.zeros(len(manifest),512,device=device)
        with torch.inference_mode():
            for n,(indices,images) in enumerate(loader):
                with torch.autocast('cuda',dtype=torch.bfloat16): z=model.image_encoder.encode_image(images.to(device))
                features[indices.to(device)]=F.normalize(z.float(),dim=-1)
                if n%20==0: print(f'images rank={rank} batch={n+1}/{len(loader)}',flush=True)
        if world>1: dist.all_reduce(features)
        if rank==0: atomic_save(cache/'image_features.pt',dict(features=features.cpu(),paths=paths))
        del loader,features;barrier()
    for name in ['audio','validation']:
        if stage not in ['all',name]: continue
        if name=='audio': groups=canonical_groups(manifest); total=len(manifest); file='audio_features.pt'; ids_paths=paths
        else:
            rows=read_split(cfg,'validation'); groups=[[dict(rows[i],id=i) for i in b] for b in evaluation_groups(rows)]
            total=len(rows);file='validation_audio.pt';ids_paths=[r['image_zip_path'] for r in rows]
        loader=DataLoader(AudioGroups(groups[rank::world],cfg),batch_size=None,num_workers=cfg['workers'],persistent_workers=cfg['workers']>0,pin_memory=True)
        features=torch.zeros(total,768,device=device)
        with torch.inference_mode():
            for n,(indices,audio,mask) in enumerate(loader):
                features[indices.to(device)]=model.audio_pool(audio.to(device),mask.to(device))
                if n%100==0: print(f'{name} rank={rank} batch={n+1}/{len(loader)}',flush=True)
        if world>1: dist.all_reduce(features)
        if rank==0:
            if name=='audio': atomic_save(cache/file,dict(features=features.cpu(),paths=ids_paths))
            else: atomic_save(cache/file,dict(audio=features.cpu(),paths=ids_paths))
        del loader,features;barrier()
    if rank==0: atomic_json(cache/'protocol.json',dict(audio_layer=cfg['audio_layer'],logical_shards=2,physical_gpus=world,audio_batches=[8,4,2],thresholds=[35,50],sample_rate=cfg['sample_rate'],precision=cfg['precision'],image_batch=cfg['image_batch'],augmentation=False))
    finish()
