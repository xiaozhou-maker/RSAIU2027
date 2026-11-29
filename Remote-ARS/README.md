# Track 1 · Remote-ARS

Audio referring segmentation takes a remote-sensing image and a spoken description and predicts a binary mask for the referred object. The baseline uses an EUPE ConvNeXt-B image backbone and frozen HuBERT. In the default protocol, a fixed 25% of the samples in each split use the provided noisy WAV. The others use their clean WAV.

## Environment

Run the commands in this guide from the repository root unless a command first changes the directory. Use Python 3.11. The baseline was checked with CUDA PyTorch 2.7.1 and Transformers 5.5.4. Select the CUDA build for your GPU and driver from [PyTorch](https://pytorch.org/get-started/locally/).

```bash
python3.11 -m venv .venv-ars
source .venv-ars/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r Remote-ARS/requirements.txt "huggingface_hub>=0.34"
```

## Dataset and pretrained encoders

```bash
hf download RSAIUChallenge/RSAIU2027 --repo-type dataset --include "Remote-ARS/**" --local-dir data
```

Download the pretrained encoders for training from scratch.

```bash
hf download facebook/hubert-base-ls960 config.json preprocessor_config.json pytorch_model.bin --local-dir assets/hubert-base
hf download facebook/EUPE-ConvNeXt-B EUPE-ConvNeXt-B.pt --local-dir assets
```

```text
data/Remote-ARS/
├── Design_Audio/
├── Mixed_Audio/
├── images/rrsisd/JPEGImages/
├── rrsisd/
│   ├── instances.json
│   └── refs(unc)_omni.p
├── manifest.jsonl
└── audio_noise_manifest_25pct.json
```

The loader follows the media paths in `manifest.jsonl`, including their shard subdirectories. It reads the same fixed noisy sample IDs on every epoch. To use the original flat Omni-RRSISD layout, point `--data-root` at that dataset directory.

## Training

```bash
cd Remote-ARS
CUDA_VISIBLE_DEVICES=0 python train.py --output-dir runs/baseline --batch-size 2
```

For the two-GPU configuration with batch size 12 **per GPU**, run the following command from `Remote-ARS/`. Adjust the batch size for your GPU memory.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py --output-dir runs/baseline
```

The training script saves `best.pth` by validation mIoU and saves `last.pth` for resuming.

## Evaluation

From the repository root, download the released checkpoint and HuBERT configuration for evaluation. The checkpoint already contains the encoder weights.

```bash
mkdir -p assets/checkpoints
curl -fL https://www.modelscope.cn/models/JuneJayZ/RSAIU2027/resolve/master/remote-ars.pt \
  -o assets/checkpoints/remote-ars.pt
hf download facebook/hubert-base-ls960 config.json preprocessor_config.json --local-dir assets/hubert-base
```

From `Remote-ARS/`, evaluate the same checkpoint on clean WAVs and on the fixed 25% noisy selection. To evaluate a checkpoint from your own run, pass `--checkpoint runs/baseline/best.pth`.

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py --split val --audio-source clean \
  --output runs/baseline/val_clean.json

CUDA_VISIBLE_DEVICES=0 python eval.py --split val --audio-source fixed_mixed \
  --output runs/baseline/val_fixed25.json
```

Evaluation reports mIoU (mean per-sample intersection over union) and oIoU (total intersection divided by total union), both as percentages. For a local labeled test split, pass `--split test` and point `--data-root` at the corresponding dataset.

## Pretrained model sources

- [EUPE](https://github.com/facebookresearch/EUPE) · [EUPE ConvNeXt-B weights](https://huggingface.co/facebook/EUPE-ConvNeXt-B)
- [HuBERT base](https://huggingface.co/facebook/hubert-base-ls960)
