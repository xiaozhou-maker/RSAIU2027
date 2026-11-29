# RSAIU 2027 Baselines

Baseline code for the ICME 2027 Remote Sensing Audio Understanding Challenge. Each track includes its training configuration, a training entry point, and a checkpoint evaluation entry point.

[Challenge website](https://remote-audio.github.io/RSAIU-Challenge/) · [Dataset repository](https://huggingface.co/datasets/RSAIUChallenge/RSAIU2027) · [ModelScope checkpoints](https://www.modelscope.cn/models/JuneJayZ/RSAIU2027/files)

## Tracks

| Track | Task | Baseline | Guide |
| --- | --- | --- | --- |
| 1 · Remote-ARS | Segment the object described by a spoken prompt in a remote-sensing image | EUPE ConvNeXt-B with frozen HuBERT and audio-conditioned mask prediction | [Remote-ARS](Remote-ARS/README.md) |
| 2 · Remote-AIR | Retrieve the matching image from audio, or the matching audio from an image | Frozen RemoteCLIP and HuBERT with a trained audio projection | [Remote-AIR](Remote-AIR/README.md) |

## Released checkpoints

| Track | Checkpoint | Default evaluation path |
| --- | --- | --- |
| Remote-ARS | [remote-ars.pt](https://www.modelscope.cn/models/JuneJayZ/RSAIU2027/resolve/master/remote-ars.pt) | `assets/checkpoints/remote-ars.pt` |
| Remote-AIR | [remote-air.pt](https://www.modelscope.cn/models/JuneJayZ/RSAIU2027/resolve/master/remote-air.pt) | `assets/checkpoints/remote-air.pt` |

[SHA-256 checksums](https://www.modelscope.cn/models/JuneJayZ/RSAIU2027/resolve/master/SHA256SUMS)

## Getting started

Use Python 3.11 and a CUDA GPU with BF16 support. Each track guide gives the environment, dataset layout, pretrained model downloads, training command, and validation command. Use a separate Python environment for each track to reproduce its dependency versions.

```bash
git clone https://github.com/xiaozhou-maker/RSAIU2027.git
cd RSAIU2027
```

Put downloaded datasets in `data/`, pretrained encoders in `assets/`, and released checkpoints in `assets/checkpoints/` at the repository root. The two tracks share the HuBERT download.

```text
RSAIU2027/
├── Remote-ARS/      # segmentation baseline
├── Remote-AIR/      # retrieval baseline
├── data/           # local datasets
└── assets/         # local pretrained encoders
```

Use the labeled validation split for local evaluation. The challenge website provides information about official test submissions.
