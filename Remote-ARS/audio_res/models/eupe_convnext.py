from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .in_backbone_fusion import RemoteSAMCIM, RemoteSAMStageConditionFusion


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2).contiguous()


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x).permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = (self.gamma * x).permute(0, 3, 1, 2).contiguous()
        return shortcut + x


class EUPEConvNeXtB(nn.Module):
    """EUPE ConvNeXt-B encoder matching the checkpoint contract.

    The local EUPE-ConvNeXt-B checkpoint uses ConvNeXt-B dims [128, 256, 512,
    1024] and depths [3, 3, 27, 3]. The returned tuple is ordered as
    (c1, c2, c3, c4), which is the order expected by the decoder.
    """

    dims = (128, 256, 512, 1024)
    depths = (3, 3, 27, 3)

    def __init__(self, weights_path: str | Path | None = None, checkpoint_blocks: bool = False):
        super().__init__()
        self.checkpoint_blocks = checkpoint_blocks
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(nn.Conv2d(3, self.dims[0], 4, stride=4), LayerNorm2d(self.dims[0])))
        for idx in range(3):
            self.downsample_layers.append(
                nn.Sequential(LayerNorm2d(self.dims[idx]), nn.Conv2d(self.dims[idx], self.dims[idx + 1], 2, stride=2))
            )
        self.stages = nn.ModuleList(
            nn.Sequential(*[ConvNeXtBlock(dim) for _ in range(depth)])
            for dim, depth in zip(self.dims, self.depths)
        )
        self.norms = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for dim in self.dims])
        self.stage_fusions = nn.ModuleList(
            RemoteSAMStageConditionFusion(dim, condition_dim=768, num_heads=1)
            for dim in self.dims
        )
        self.cross_scale_refiner = RemoteSAMCIM(self.dims)
        if weights_path is not None:
            self.load_eupe_weights(weights_path)

    def load_eupe_weights(self, weights_path: str | Path) -> None:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = {
            key: value for key, value in state.items()
            if key.startswith(("downsample_layers.", "stages.", "norms."))
        }
        report = self.load_state_dict(state, strict=False)
        missing = [
            key for key in report.missing_keys if key.startswith(("downsample_layers.", "stages."))
        ]
        if missing or report.unexpected_keys:
            raise RuntimeError(
                f"EUPE ConvNeXt-B weight mismatch. Missing: {missing[:8]}. "
                f"Unexpected: {report.unexpected_keys[:8]}."
            )

    def forward(self, x, audio_tokens, audio_mask):
        outputs = []
        recompute = self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        for downsample, stage, norm, fusion in zip(
            self.downsample_layers, self.stages, self.norms, self.stage_fusions
        ):
            x = downsample(x)
            if recompute:
                # These blocks have no dropout or running statistics.
                for block in stage:
                    x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = stage(x)
            batch, channels, height, width = x.shape
            tokens = x.flatten(2).transpose(1, 2)
            tokens, conditioned = fusion(tokens, height, width, audio_tokens, audio_mask)
            x = tokens.transpose(1, 2).reshape(batch, channels, height, width).contiguous()
            output = norm(conditioned).transpose(1, 2).reshape(batch, channels, height, width)
            outputs.append(output.contiguous())
        return self.cross_scale_refiner(tuple(outputs))
