import json
from pathlib import Path
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.nn import functional as F
from PIL import Image
from .common import setup, finish, barrier, atomic_json, atomic_save
from .model import PROJECTION_KEYS, RetrievalModel, read_checkpoint
from .data import read_manifest, read_split, evaluation_groups, AudioGroups, apply_noise_protocol
from .metrics import retrieval_metrics

def evaluate(cfg, checkpoint, split, output, limit=None, raw_images=False, noise_protocol=None):
    rank,world,device=setup(cfg); rows=read_split(cfg,split)
    if noise_protocol is not None:
        rows = apply_noise_protocol(rows, split, noise_protocol)
    if limit: rows=rows[:limit]
    state = read_checkpoint(checkpoint)
    projection_only = set(state) == PROJECTION_KEYS
    model = RetrievalModel(cfg, pretrained=projection_only)
    model.load_state_dict(state, strict=not projection_only)
    del state
    model.to(device).eval()
    groups=evaluation_groups(rows)
    local=[]
    for indices in groups[rank::world]: local.append([dict(rows[i],id=i) for i in indices])
    loader=DataLoader(AudioGroups(local,cfg),batch_size=None,num_workers=cfg['workers'],persistent_workers=cfg['workers']>0,pin_memory=True)
    image=torch.zeros(len(rows),512,device=device); audio=torch.zeros_like(image)
    if not raw_images:
        cached=torch.load(Path(cfg['cache'])/'image_features.pt',map_location='cpu',weights_only=False)
        if cached['paths'] != [r['image_zip_path'] for r in read_manifest(cfg)]: raise ValueError('Image cache/manifest order mismatch.')
        lookup={p:i for i,p in enumerate(cached['paths'])}
        image=cached['features'][[lookup[r['image_zip_path']] for r in rows]].to(device)
    with torch.inference_mode():
        for batch,(indices,wave,mask) in enumerate(loader):
            wave=wave.to(device);mask=mask.to(device)
            if raw_images:
                images=[]
                for index in indices.tolist():
                    with Image.open(Path(cfg['image_root'])/rows[index]['image_zip_path']) as im: images.append(model.image_preprocess(im.convert('RGB')))
                images=torch.stack(images).to(device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if raw_images: im=model.image_encoder.encode_image(images).float()
                pooled=model.audio_pool(wave,mask); au=model.audio_projection(pooled).float()
            if raw_images: image[indices.to(device)]=F.normalize(im,dim=-1)
            audio[indices.to(device)]=F.normalize(au,dim=-1)
            if batch%10==0: print(f'evaluate split={split} rank={rank} batches={batch+1}/{len(loader)}',flush=True)
    if world>1:
        if raw_images: dist.all_reduce(image)
        dist.all_reduce(audio)
    if rank==0:
        scores=retrieval_metrics(image,audio); result=dict(split=split,samples=len(rows),candidates=len(rows),checkpoint=str(checkpoint),metrics=scores,mode=('raw unpacked images' if raw_images else 'canonical cached frozen image features')+' and raw audio; fixed original evaluation batches',smoke_subset=bool(limit))
        result['audio_source'] = 'fixed_mixed' if noise_protocol is not None else 'clean'
        atomic_json(output,result); print(json.dumps(result,indent=2),flush=True)
        if not limit: atomic_save(Path(output).with_suffix('.features.pt'),dict(image=image.cpu(),audio=audio.cpu(),paths=[r['image_zip_path'] for r in rows]))
    barrier();finish()
