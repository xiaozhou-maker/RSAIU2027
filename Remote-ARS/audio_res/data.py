from __future__ import annotations

import json
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pycocotools.mask as mask_utils
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_SIZE = 896
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class AudioRefDataset(Dataset):
    """Read the released Remote-ARS data or the original flat Omni layout."""

    def __init__(self, cfg, split):
        root = Path(cfg["data_root"])
        self.mixed_root = root / "Mixed_Audio"
        media_index = root / "manifest.jsonl"
        media = None
        if media_index.is_file():
            with media_index.open(encoding="utf-8") as file:
                rows = (json.loads(line) for line in file if line.strip())
                media = {str(row["id"]): row for row in rows if row["split"] == split}
            if not media:
                raise ValueError(f"No {split!r} examples are available in {media_index}")
        refs_path = Path(cfg.get("refsfile") or root / "rrsisd/refs(unc)_omni.p")
        instances_path = Path(cfg.get("instancesfile") or root / "rrsisd/instances.json")
        split_path = Path(cfg.get("split_indices_file") or root / "split_indices_visual_prompt.json")
        split_ids = None
        if split_path.is_file() or cfg.get("split_indices_file"):
            ids = json.loads(split_path.read_text(encoding="utf-8")).get(split, {}).get("text_audio")
            if ids is not None:
                split_ids = {str(item) for item in ids}

        source = cfg.get(f"{split}_audio_source", cfg.get("audio_source", "clean"))
        if source not in {"clean", "mixed", "fixed_mixed"}:
            raise ValueError(f"Unsupported audio source: {source}")
        noisy_ids = set()
        if source == "fixed_mixed":
            manifest_path = Path(cfg.get("audio_noise_manifest") or root / "audio_noise_manifest_25pct.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("mode") != "fixed_mixed_audio" or split not in manifest["splits"]:
                raise ValueError(f"{manifest_path} has no fixed-mixed audio split {split!r}")
            noisy_ids = {str(item) for item in manifest["splits"][split]}

        with instances_path.open(encoding="utf-8") as file:
            instances = json.load(file)
        annotations = {str(row["id"]): row for row in instances["annotations"]}
        images = {str(row["id"]): row for row in instances["images"]}
        with refs_path.open("rb") as file:
            refs = pickle.load(file)

        image_root = root / "images/rrsisd/JPEGImages"
        self.samples = []
        for ref in refs:
            if ref.get("split") != split:
                continue
            sample_id = str(ref.get("sample_id", ref.get("ann_id", ref.get("ref_id"))))
            if split_ids is not None and sample_id not in split_ids:
                continue
            ann_id = str(ref.get("ann_id", ref.get("ref_id", sample_id)))
            ann = annotations[ann_id]
            bbox = ann.get("bbox") or []
            empty = len(bbox) < 4 or bbox[2] <= 0 or bbox[3] <= 0 or ann.get("area", 0) <= 0
            if empty and not cfg.get("include_negative_samples", True):
                continue
            img_info = images.get(str(ref.get("image_id", ann.get("image_id"))), {})
            file_name = ref.get("file_name") or img_info["file_name"]
            audio = ref.get("audio") or {}
            wav_name = audio.get("file_name") or audio.get("clean") or f"{sample_id}.wav"
            mixed = source == "mixed" or sample_id in noisy_ids
            if media is None:
                folder, key = ("Mixed_Audio", "mixed") if mixed else ("Design_Audio", "clean")
                wav_path = root / folder / Path(audio.get(key) or wav_name).name
                image_path = image_root / Path(file_name).name
            else:
                item = media[sample_id]
                wav_path = root / item["audio_noisy" if mixed else "audio_clean"]
                image_path = root / item["image"]
            segmentation = None if empty else ann.get("segmentation")
            self.samples.append((sample_id, image_path, str(wav_path), segmentation, img_info))

        if not self.samples:
            raise ValueError(f"No audio examples for split {split!r} in {refs_path}")

    def shuffle_audio(self, indices, seed):
        """Assign a different prompt within the same clean/mixed group."""
        groups = defaultdict(list)
        for index in indices:
            is_mixed = Path(self.samples[index][2]).is_relative_to(self.mixed_root)
            groups[is_mixed].append(index)
        rng = random.Random(seed)
        for group in groups.values():
            rng.shuffle(group)
            paths = [self.samples[index][2] for index in group]
            for index, wav in zip(group, paths[1:] + paths[:1]):
                sample_id, image, _, segmentation, info = self.samples[index]
                self.samples[index] = (sample_id, image, wav, segmentation, info)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample_id, image_path, wav_path, segmentation, img_info = self.samples[index]
        with Image.open(image_path) as source:
            width, height = source.size
            rgb = source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        image = torch.from_numpy(np.asarray(rgb).copy()).permute(2, 0, 1).float() / 255
        image = (image - IMAGENET_MEAN) / IMAGENET_STD
        mask = self._mask(segmentation, img_info.get("height") or height, img_info.get("width") or width)
        return {"image": image, "mask": mask, "audio_path": wav_path, "sample_id": sample_id}

    @staticmethod
    def _mask(segmentation, height, width):
        if not segmentation:
            return torch.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=torch.long)
        if isinstance(segmentation, dict):
            rle = segmentation
            if isinstance(rle["counts"], list):
                rle = mask_utils.frPyObjects(rle, height, width)
        elif isinstance(segmentation[0], dict):
            rle = mask_utils.merge([
                mask_utils.frPyObjects(item, height, width) if isinstance(item["counts"], list) else item
                for item in segmentation
            ])
        else:
            polygons = segmentation if isinstance(segmentation[0], list) else [segmentation]
            rle = mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))
        mask = mask_utils.decode(rle).astype(np.uint8)
        mask = Image.fromarray(mask * 255).resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
        return torch.from_numpy((np.asarray(mask) != 0).astype(np.int64))
