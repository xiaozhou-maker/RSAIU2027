from __future__ import annotations

import wave

import numpy as np
import torch
from torch import nn
from transformers import AutoFeatureExtractor, HubertConfig, HubertModel


class HubertAudioTokenEncoder(nn.Module):
    """Encode spoken prompts at 16 kHz with the original ten-second window."""

    target_sample_rate = 16000
    target_num_samples = 160000

    def __init__(self, model_path, pretrained=True, freeze_encoder=False):
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(768), nn.Linear(768, 768), nn.GELU(), nn.Linear(768, 768)
        )
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_path, local_files_only=True)
        if pretrained:
            self.encoder = HubertModel.from_pretrained(model_path, local_files_only=True)
        else:
            config = HubertConfig.from_pretrained(model_path, local_files_only=True)
            self.encoder = HubertModel(config)
        # Keep the HuBERT execution graph consistent across GPU ranks.
        self.encoder.config.layerdrop = 0.0
        self.freeze_encoder = freeze_encoder
        if self.freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def forward(self, paths, device, return_embeddings=False):
        waveforms = [self._resample(*self._read_wav(path)) for path in paths]
        if any(len(wav) < 400 for wav in waveforms):
            raise ValueError(f"Audio must contain at least 25 ms at 16 kHz: {paths}")
        inputs = self.feature_extractor(
            waveforms,
            sampling_rate=self.target_sample_rate,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.target_num_samples,
            return_attention_mask=True,
        ).to(device)
        hidden = self.encoder(**inputs, return_dict=True).last_hidden_state
        mask = self.encoder._get_feature_vector_attention_mask(
            hidden.shape[1], inputs.attention_mask
        ).bool()
        tokens = self.project(hidden.to(dtype=self.project[0].weight.dtype))
        if return_embeddings:
            valid = mask.unsqueeze(-1)
            count = valid.sum(dim=1).clamp_min(1)
            raw_mean = (hidden.float() * valid).sum(dim=1) / count
            projected_mean = (tokens.float() * valid).sum(dim=1) / count
            return tokens, mask, torch.stack((raw_mean, projected_mean), dim=1)
        return tokens, mask

    def _read_wav(self, path):
        with wave.open(path, "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frames = wav_file.readframes(wav_file.getnframes())
        if sample_width != 2:
            raise ValueError(f"Only 16-bit PCM WAV is supported: {path}")
        waveform = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            waveform = waveform.reshape(-1, channels).mean(axis=1)
        return waveform, sample_rate

    def _resample(self, waveform, sample_rate):
        if sample_rate == self.target_sample_rate:
            return waveform.astype(np.float32)
        new_length = max(1, int(round(len(waveform) * self.target_sample_rate / sample_rate)))
        old_x = np.linspace(0.0, 1.0, num=len(waveform), endpoint=False)
        new_x = np.linspace(0.0, 1.0, num=new_length, endpoint=False)
        return np.interp(new_x, old_x, waveform).astype(np.float32)
