import csv, json, math, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from .common import setup, barrier, finish, atomic_json, atomic_save
from .data import read_manifest, read_split
from .model import ProjectionHead
from .losses import ddp_global_contrastive_loss, reduce_batch_loss_stats
from .metrics import retrieval_metrics

def train(cfg, resume=False, max_steps=None):
    rank, world, device = setup(cfg); output=Path(cfg['output']); cache=Path(cfg['cache'])
    if cfg['global_batch'] % world: raise ValueError('global_batch must be divisible by GPU count.')
    if rank==0:
        for name in ['logs','checkpoints','results']: (output/name).mkdir(parents=True,exist_ok=True)
        if not resume and (output/'checkpoints/latest.pt').exists(): raise FileExistsError('Use a new output directory or --resume.')
        atomic_json(output/'config.json',cfg)
    barrier(); manifest=read_manifest(cfg); lookup={r['image_zip_path']:i for i,r in enumerate(manifest)}
    im=torch.load(cache/'image_features.pt',map_location='cpu',weights_only=False); au=torch.load(cache/'audio_features.pt',map_location='cpu',weights_only=False)
    paths=[r['image_zip_path'] for r in manifest]
    if im['paths']!=paths or au['paths']!=paths: raise ValueError('Cache/manifest order mismatch.')
    image=im['features'].to(device); audio=au['features'].to(device); del im,au
    splits={s:read_split(cfg,s) for s in ['train','validation']}
    indices={s:torch.tensor([lookup[r['image_zip_path']] for r in rr],device=device) for s,rr in splits.items()}
    validation=torch.load(cache/'validation_audio.pt',map_location='cpu',weights_only=False)
    if validation['paths']!=[r['image_zip_path'] for r in splits['validation']]: raise ValueError('Validation cache order mismatch.')
    vi=image[indices['validation']]; va=validation['audio'].to(device)
    model=ProjectionHead(cfg).to(device); wrapped=DDP(model,device_ids=[device.index]) if world>1 else model
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    start_epoch=1; best=-1.; best_epoch=0
    if resume:
        state=torch.load(output/'checkpoints/latest.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        start_epoch=state['epoch']+1; best=state['best_mean_recall']; best_epoch=state['best_epoch']
    batches=math.ceil(len(indices['train'])/cfg['global_batch']); total=batches*cfg['epochs']
    for epoch in range(start_epoch,cfg['epochs']+1):
        begin=time.monotonic(); generator=torch.Generator(device=device).manual_seed(cfg['seed']+epoch)
        order=indices['train'][torch.randperm(len(indices['train']),generator=generator,device=device)]; losses=[]; ils=[]; als=[]
        for step in range(batches):
            progress=((epoch-1)*batches+step+1)/total; warm=cfg['warmup_fraction']
            factor=min(1.,progress/warm)*(cfg['min_lr_ratio']+(1-cfg['min_lr_ratio'])*.5*(1+math.cos(math.pi*max(0.,progress-warm)/(1-warm))))
            for group in optimizer.param_groups: group['lr']=cfg['learning_rate']*factor
            full=order[step*cfg['global_batch']:(step+1)*cfg['global_batch']]; local=full[rank::world]
            optimizer.zero_grad(set_to_none=True)
            if world>1:
                loss,li,la,ls,gs=ddp_global_contrastive_loss(wrapped,image[local],audio[local],None,device,rank,world,label_smoothing=cfg['label_smoothing'])
                loss.backward(); optimizer.step(); value,iv,av=reduce_batch_loss_stats(li,la,ls,device,gs)
            else:
                i,a,scale=model(image[local],audio[local]); logits=scale*(i@a.T); labels=torch.arange(len(local),device=device)
                li=F.cross_entropy(logits,labels,label_smoothing=cfg['label_smoothing']); la=F.cross_entropy(logits.T,labels,label_smoothing=cfg['label_smoothing'])
                loss=(li+la)/2; loss.backward(); optimizer.step(); value,iv,av=float(loss.detach()),float(li.detach()),float(la.detach())
            if not math.isfinite(value): raise FloatingPointError('Nonfinite loss.')
            losses.append(value); ils.append(iv); als.append(av)
            if rank==0 and (step==0 or (step+1)%25==0): print(f'epoch={epoch}/{cfg["epochs"]} batch={step+1}/{batches} global_batch={len(full)} loss={value:.6f}',flush=True)
            if max_steps and step+1>=max_steps: break
        prediction=torch.zeros(len(va),512,device=device); sel=torch.arange(rank,len(va),world,device=device)
        with torch.inference_mode(): prediction[sel]=model(vi[sel],va[sel])[1]
        if world>1: dist.all_reduce(prediction)
        if rank==0:
            scores=retrieval_metrics(vi,prediction); improved=scores['mean_recall']>best
            if improved: best=scores['mean_recall']; best_epoch=epoch
            state=dict(model={k:v.cpu() for k,v in model.state_dict().items()},optimizer=optimizer.state_dict(),epoch=epoch,best_epoch=best_epoch,best_mean_recall=best,config=cfg)
            atomic_save(output/'checkpoints/latest.pt',state)
            if improved: atomic_save(output/'checkpoints/best_head.pt',state)
            row=dict(epoch=epoch,train_loss=sum(losses)/len(losses),image_loss=sum(ils)/len(ils),audio_loss=sum(als)/len(als),**scores,epoch_seconds=time.monotonic()-begin,learning_rate=optimizer.param_groups[0]['lr'],best_epoch=best_epoch)
            path=output/'logs/epoch_metrics.csv'; exists=path.exists()
            with path.open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                if not exists: writer.writeheader()
                writer.writerow(row)
            atomic_json(output/'status.json',dict(phase='training',epoch=epoch,best_epoch=best_epoch,best_mean_recall=best))
            print('VALIDATION',json.dumps(row),flush=True)
        barrier()
    if rank==0: atomic_json(output/'status.json',dict(phase='training_finished',best_epoch=best_epoch,best_mean_recall=best))
    finish()
