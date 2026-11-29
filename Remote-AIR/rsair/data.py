import csv, json, math
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from scipy.signal import resample_poly
from PIL import Image

def read_split(cfg, name):
    if cfg.get('splits') is None:
        rows = [row for row in read_manifest(cfg) if row['split'] == name]
    else:
        with (Path(cfg['splits']) / f'{name}.csv').open(encoding='utf-8-sig', newline='') as file:
            rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No examples for split {name!r}. Set the manifest or split CSVs for that split.")
    return rows


def read_manifest(cfg):
    return json.loads(Path(cfg['manifest']).read_text(encoding='utf-8'))


def apply_noise_protocol(rows, split, path):
    protocol = json.loads(path.read_text(encoding="utf-8"))["splits"].get(split)
    if protocol is None or protocol["total"] != len(rows):
        raise ValueError(f"Noise protocol {path} does not match the {split!r} split.")
    positions = {Path(row["image_zip_path"]).stem: index for index, row in enumerate(rows)}
    selected = {item["stem"] for item in protocol["selection"]}
    if len(positions) != len(rows) or not selected <= positions.keys():
        raise ValueError(f"Noise protocol {path} does not match the image IDs in {split!r}.")
    if len(selected) != len(protocol["selection"]) or len(selected) != protocol["noisy"]:
        raise ValueError(f"Unexpected noisy sample count in {path} for {split!r}.")
    rows = rows.copy()
    for stem in selected:
        index = positions[stem]
        row = rows[index]
        if not row.get("noisy_wav_path"):
            raise ValueError(f"Missing noisy WAV path for {stem!r} in {split!r}.")
        rows[index] = dict(row, wav_path=row["noisy_wav_path"])
    return rows


def canonical_groups(rows):
    groups = []
    for shard in [0, 1]:
        local = rows[shard::2]; local = sorted(local, key=lambda r: float(r['duration_seconds'])); start = 0
        while start < len(local):
            t = float(local[start]['duration_seconds']); size = 2 if t > 50 else (4 if t > 35 else 8)
            groups.append(local[start:start+size]); start += size
    return groups

def evaluation_groups(rows):
    buckets = {}
    for i, row in enumerate(rows):
        duration = float(row['duration_seconds'])
        for lo, hi, size in [(0,20,16),(20,30,10),(30,40,8),(40,50,8),(50,float('inf'),4)]:
            if lo <= duration < hi: buckets.setdefault((lo,hi,size), []).append(i); break
    return [indices[j:j+key[2]] for key, indices in sorted(buckets.items()) for j in range(0,len(indices),key[2])]

def load_audio(row, cfg):
    # Paths are relative to the configured root unless already absolute.
    path = Path(row['wav_path'])
    if not path.is_absolute(): path = Path(cfg['audio_root']) / path
    wave, sr = sf.read(path, dtype='float32')
    if wave.ndim == 2: wave = wave.mean(1)
    if sr != cfg['sample_rate']:
        g = math.gcd(sr, cfg['sample_rate']); wave = resample_poly(wave, cfg['sample_rate']//g, sr//g).astype(np.float32)
    if len(wave) == 0: raise ValueError(f'Empty audio: {path}')
    wave = (wave-wave.mean()) / np.sqrt(wave.var()+1e-7)
    return torch.from_numpy(wave)

class AudioGroups(Dataset):
    def __init__(self, groups, cfg): self.groups, self.cfg = groups, cfg
    def __len__(self): return len(self.groups)
    def __getitem__(self, index):
        rows = self.groups[index]; waves = [load_audio(r,self.cfg) for r in rows]
        lengths = torch.tensor([len(w) for w in waves]); audio = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)
        mask = (torch.arange(audio.shape[1])[None] < lengths[:,None]).long()
        return torch.tensor([r['id'] for r in rows]), audio, mask

class Images(Dataset):
    def __init__(self, rows, cfg, transform): self.rows, self.cfg, self.transform = rows, cfg, transform
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(Path(self.cfg['image_root']) / row['image_zip_path']) as im: image = self.transform(im.convert('RGB'))
        return row['id'], image
