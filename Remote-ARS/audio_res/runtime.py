from __future__ import annotations

import os
import random
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
import yaml
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

from .data import AudioRefDataset
from .losses import segmentation_loss
from .metrics import mask_metric_sums
from .model import AudioRES


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs/baseline.yaml"


def add_common_arguments(parser):
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--audio-source", choices=("clean", "mixed", "fixed_mixed"))
    parser.add_argument("--audio-noise-manifest", type=Path)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--amp", action="store_true", default=None, help="Use CUDA bfloat16 autocast")
    parser.add_argument("--limit", type=int, help="Use only the first N examples of each split")


def load_config(args, checkpoint_config=None):
    if args.config is not None or checkpoint_config is None:
        with (args.config or DEFAULT_CONFIG).open(encoding="utf-8") as file:
            cfg = yaml.safe_load(file)
    else:
        cfg = deepcopy(checkpoint_config)

    data = cfg["data"]
    for section, keys in (
        (cfg["model"], ("eupe_weights", "hubert_model_path")),
        (data, ("data_root", "refsfile", "instancesfile", "split_indices_file", "audio_noise_manifest")),
    ):
        for key in keys:
            if section.get(key):
                section[key] = str((PROJECT / section[key]).resolve())
    if args.data_root is not None:
        for key in ("refsfile", "instancesfile", "split_indices_file", "audio_noise_manifest"):
            data.pop(key, None)
        data["data_root"] = str(args.data_root.resolve())
    if args.audio_source:
        data["audio_source"] = args.audio_source
        for split in ("train", "val", "test"):
            data.pop(f"{split}_audio_source", None)
    if args.audio_noise_manifest:
        data["audio_noise_manifest"] = str(args.audio_noise_manifest.resolve())
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")
    return cfg


class Runtime:
    def __init__(self, requested_device=None):
        kind = requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        if kind == "cuda":
            self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            self.device = torch.device("cuda", self.local_rank)
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")
        self.distributed = self.world_size > 1
        if self.distributed:
            if kind != "cuda":
                raise ValueError("Distributed training and testing require CUDA")
            dist.init_process_group("nccl")

    @property
    def main(self):
        return self.rank == 0

    def close(self):
        if self.distributed:
            dist.destroy_process_group()


def make_loader(cfg, split, options, runtime, limit=None, *, subset_seed=None, shuffle_audio_seed=None):
    data = AudioRefDataset(cfg["data"], split)
    indices = range(len(data))
    if limit is not None and limit < len(data):
        if subset_seed is not None:
            indices = sorted(random.Random(subset_seed).sample(indices, limit))
        else:
            indices = range(limit)
    if shuffle_audio_seed is not None:
        data.shuffle_audio(indices, shuffle_audio_seed)
    if len(indices) < len(data):
        data = Subset(data, indices)
    training = split == "train"
    sampler = None
    if runtime.distributed and training:
        sampler = DistributedSampler(data, seed=cfg["train"]["seed"])
    elif runtime.distributed:
        # Evaluating disjoint subsets avoids padding the splits with duplicate samples.
        data = Subset(data, range(runtime.rank, len(data), runtime.world_size))
    loader = DataLoader(
        data,
        batch_size=options["batch_size"],
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=options["workers"],
        pin_memory=runtime.device.type == "cuda",
        persistent_workers=options["workers"] > 0,
    )
    return loader, sampler


def make_model(cfg, device, pretrained):
    model_cfg = cfg["model"]
    return AudioRES(
        model_cfg["eupe_weights"],
        model_cfg["hubert_model_path"],
        pretrained=pretrained,
        freeze_hubert=model_cfg.get("freeze_hubert", False),
        checkpoint_image_blocks=model_cfg.get("checkpoint_image_blocks", False),
    ).to(device)


def forward_batch(model, batch, device, return_audio_embeddings=False):
    image = batch["image"].to(device, non_blocking=True)
    target = batch["mask"].to(device, non_blocking=True)
    paths = batch["audio_path"]
    if return_audio_embeddings:
        output = model(image, paths, return_audio_embeddings=True)
    else:
        output = model(image, paths)
    return output, target


@torch.inference_mode()
def evaluate(model, loader, runtime, loss_cfg, amp=False, split="val", report_audio=False):
    model.eval()
    loss_sum = miou_sum = inter_sum = union_sum = count = batches = empty = 0.0
    device = runtime.device
    if report_audio:
        width = model.audio_encoder.encoder.config.hidden_size
        feature_sum = torch.zeros((2, width), dtype=torch.float64, device=device)
        feature_square_sum = torch.zeros(2, dtype=torch.float64, device=device)

    for batch in tqdm(loader, desc=split, disable=not runtime.main):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            output, target = forward_batch(model, batch, device, return_audio_embeddings=report_audio)
        if report_audio:
            logits, embedding = output
            unit = F.normalize(embedding, dim=-1).to(torch.float64)
            feature_sum += unit.sum(dim=0)
            feature_square_sum += unit.square().sum(dim=(0, 2))
        else:
            logits = output
        logits = logits.float()
        loss, _ = segmentation_loss(logits, target, **loss_cfg)
        miou, inter, union, samples, empty_predictions = mask_metric_sums(logits, target, return_empty=True)
        loss_sum += loss.item()
        miou_sum += miou
        inter_sum += inter
        union_sum += union
        count += samples
        batches += 1
        empty += empty_predictions
    totals = torch.tensor(
        [loss_sum, miou_sum, inter_sum, union_sum, count, batches, empty], dtype=torch.float64, device=device
    )
    if runtime.distributed:
        dist.all_reduce(totals)
        if report_audio:
            dist.all_reduce(feature_sum)
            dist.all_reduce(feature_square_sum)
    loss_sum, miou_sum, inter_sum, union_sum, count, batches, empty = totals.tolist()
    scores = {
        "loss": loss_sum / max(batches, 1),
        "mIoU": 100 * miou_sum / count,
        "oIoU": 100 * inter_sum / max(union_sum, 1),
        "empty_prediction_pct": 100 * empty / count,
        "samples": int(count),
    }
    if report_audio and count > 1:
        # Sum of pairwise dot products without constructing the N-by-N matrix.
        cosine = (feature_sum.square().sum(dim=1) - feature_square_sum) / (count * (count - 1))
        scores["hubert_mean_cosine"], scores["audio_projection_mean_cosine"] = cosine.tolist()
    return scores
