#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from audio_res.losses import segmentation_loss
from audio_res.runtime import (
    PROJECT, Runtime, add_common_arguments, evaluate, forward_batch, load_config, make_loader, make_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train audio referring expression segmentation")
    add_common_arguments(parser)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-limit", dest="sample_limit", type=int, help="Use a seeded training subset; validate on the full split")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path, help="Resume an interrupted run from last.pth")
    return parser.parse_args()


def make_optimizer(model, options):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            exempt = name.endswith("bias") or "norm" in name.lower() or "bn" in name.lower()
            (no_decay if exempt else decay).append(param)
    return AdamW([
        {"params": decay, "weight_decay": options["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=options["lr"])


def train_epoch(model, loader, optimizer, scheduler, runtime, loss_cfg, amp, epoch, grad_clip_norm=None):
    model.train()
    device = runtime.device
    progress = tqdm(loader, desc=f"train {epoch}", disable=not runtime.main)
    for batch in progress:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits, target = forward_batch(model, batch, device)
        loss, _ = segmentation_loss(logits.float(), target, **loss_cfg)
        loss.backward()
        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()
        scheduler.step()
        if runtime.main:
            progress.set_postfix(loss=f"{loss.item():.4f}")


def save_checkpoint(state, output, improved):
    # Stage the large checkpoint in the same filesystem before publishing it.
    with tempfile.TemporaryDirectory(dir=output) as directory:
        pending = Path(directory) / "checkpoint.pth"
        torch.save(state, pending)
        if improved:
            best = Path(directory) / "best.pth"
            best.hardlink_to(pending)
        pending.replace(output / "last.pth")
        if improved:
            best.replace(output / "best.pth")


def train(args, runtime):
    resume = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    cfg = load_config(args, resume["config"] if resume else None)
    options = cfg["train"]
    for key in ("batch_size", "workers", "epochs", "amp", "sample_limit"):
        if getattr(args, key) is not None:
            options[key] = getattr(args, key)
    if options["epochs"] < 1:
        raise ValueError("--epochs must be positive")
    sample_limit = options.get("sample_limit")
    if sample_limit is not None and sample_limit < 1:
        raise ValueError("--train-limit must be positive")
    if sample_limit is not None and args.limit is not None:
        raise ValueError("Use either --train-limit or --limit")
    warmup_ratio = options.get("warmup_ratio", 0.0)
    if not 0 <= warmup_ratio < 1:
        raise ValueError("train.warmup_ratio must be in [0, 1)")
    grad_clip_norm = options.get("grad_clip_norm")
    if grad_clip_norm is not None and grad_clip_norm <= 0:
        raise ValueError("train.grad_clip_norm must be positive")
    amp = options["amp"]
    if amp and runtime.device.type != "cuda":
        raise ValueError("--amp requires CUDA")
    limit = args.limit if args.limit is not None else (resume.get("limit") if resume else None)
    default_output = args.resume.resolve().parent if resume else PROJECT / "runs" / cfg["data"]["dataset"]
    output = (args.output_dir or default_output).resolve()
    if resume is None and (output / "last.pth").exists():
        raise FileExistsError(f"{output / 'last.pth'} exists. Use --resume or a new --output-dir.")
    if runtime.main:
        output.mkdir(parents=True, exist_ok=True)

    seed = options["seed"] + runtime.rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loader, sampler = make_loader(
        cfg, "train", options, runtime, sample_limit if sample_limit is not None else limit,
        subset_seed=options["seed"] if sample_limit is not None else None,
    )
    eval_cfg = cfg.get("eval", {})
    val_options = {**options, "batch_size": options.get("val_batch_size", options["batch_size"])}
    val_loader, _ = make_loader(cfg, "val", val_options, runtime, limit)
    shuffle_seed = eval_cfg.get("audio_shuffle_seed")
    shuffled_val_loader = None
    if shuffle_seed is not None:
        shuffled_val_loader, _ = make_loader(cfg, "val", val_options, runtime, limit, shuffle_audio_seed=shuffle_seed)
    if runtime.main:
        print(
            f"{cfg['data']['dataset']} on {runtime.world_size} rank(s), "
            f"rank 0 train batches={len(loader)}, val batches={len(val_loader)}",
            flush=True,
        )

    model = make_model(cfg, runtime.device, pretrained=resume is None)
    if runtime.distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    optimizer = make_optimizer(model, options)
    steps = len(loader) * options["epochs"]
    warmup_steps = int(steps * warmup_ratio)

    def lr_multiplier(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (steps - warmup_steps)
        return max(0.0, 1.0 - progress) ** options["poly_power"]

    scheduler = LambdaLR(optimizer, lr_multiplier)
    if runtime.main:
        hubert_trainable = sum(p.numel() for p in model.audio_encoder.encoder.parameters() if p.requires_grad)
        print(
            f"HuBERT trainable parameters: {hubert_trainable}; steps={steps}, warmup steps={warmup_steps}, "
            f"grad_clip_norm={grad_clip_norm}",
            flush=True,
        )

    start_epoch, best_miou = 1, -1.0
    if resume:
        old_options = resume["config"]["train"]
        same_schedule = all(
            options.get(key) == old_options.get(key)
            for key in ("epochs", "poly_power", "batch_size", "seed", "sample_limit", "warmup_ratio")
        ) and steps == resume["steps"] and cfg["data"] == resume["config"]["data"] and limit == resume["limit"]
        same_schedule = same_schedule and cfg["model"] == resume["config"]["model"]
        if not same_schedule:
            raise ValueError("Resume with the original dataset, schedule, seed, batch size and sample limit")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        start_epoch, best_miou = resume["epoch"] + 1, resume["best_mIoU"]
        del resume
    if start_epoch > options["epochs"]:
        if runtime.main:
            print("Checkpoint already reached the configured epoch count.")
        return

    train_model = model
    if runtime.distributed:
        train_model = DistributedDataParallel(
            model, device_ids=[runtime.local_rank], find_unused_parameters=True
        )

    for epoch in range(start_epoch, options["epochs"] + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_epoch(train_model, loader, optimizer, scheduler, runtime, cfg["loss"], amp, epoch, grad_clip_norm)
        if runtime.distributed:
            # Synchronize running statistics once, then evaluate each disjoint shard.
            for buffer in model.buffers():
                dist.broadcast(buffer, src=0)
        scores = evaluate(
            model, val_loader, runtime, cfg["loss"], amp=amp,
            report_audio=eval_cfg.get("report_audio_features", False),
        )
        summary = {"epoch": epoch, "val": scores}
        if shuffled_val_loader is not None:
            shuffled = evaluate(model, shuffled_val_loader, runtime, cfg["loss"], amp=amp, split="val (shuffled audio)")
            summary["val_audio_shuffled"] = shuffled
            summary["audio_miou_gap"] = scores["mIoU"] - shuffled["mIoU"]
        if runtime.main:
            print(json.dumps(summary), flush=True)
            improved = scores["mIoU"] > best_miou
            best_miou = max(scores["mIoU"], best_miou)
            save_checkpoint({
                "model": model.state_dict(),
                "config": cfg,
                "epoch": epoch,
                "steps": steps,
                "limit": limit,
                "best_mIoU": best_miou,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, output, improved)
        if runtime.distributed:
            dist.barrier()


def main():
    args = parse_args()
    runtime = Runtime(args.device)
    try:
        train(args, runtime)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
