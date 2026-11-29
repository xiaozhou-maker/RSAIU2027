# Track 2 · Remote-AIR

Remote-AIR benchmarks spoken audio to remote-sensing image retrieval and the reverse direction. The baseline extracts frozen RemoteCLIP ViT-B/32 and HuBERT features and learns an audio projection with a bidirectional contrastive loss. It uses the clean WAV paths in the dataset manifest.

## Environment

Run the setup commands from the repository root. Use Python 3.11 and a CUDA GPU with BF16 support. The requirements specify the versions used by this baseline. Select another CUDA wheel index if required by your GPU and driver. [PyTorch](https://pytorch.org/get-started/locally/)

```bash
python3.11 -m venv .venv-air
source .venv-air/bin/activate
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r Remote-AIR/requirements.txt "huggingface_hub>=0.34" zstandard
```

## Dataset and pretrained encoders

Once the Remote-AIR dataset is available in the [shared dataset repository](https://huggingface.co/datasets/RSAIUChallenge/RSAIU2027), download and extract both splits. If you already have the extracted dataset, place it in `data/Remote-AIR/` or set `image_root`, `audio_root`, and `manifest` in `configs/baseline.json`. Relative config paths are resolved from `Remote-AIR/`.

```bash
hf download RSAIUChallenge/RSAIU2027 --repo-type dataset --include "Remote-AIR/**" --local-dir data
(cd data/Remote-AIR && python extract.py --output .)

hf download facebook/hubert-base-ls960 config.json preprocessor_config.json pytorch_model.bin --local-dir assets/hubert-base
hf download chendelong/RemoteCLIP RemoteCLIP-ViT-B-32.pt --local-dir assets
```

```text
data/Remote-AIR/
├── manifest.json
├── train/
│   ├── images/
│   └── audio/clean/
└── validation/
    ├── images/
    └── audio/clean/
```

The baseline reads the image, WAV, duration, and split fields from `manifest.json`. Set `splits` to the CSV directory when using the original data layout with separate split CSVs.

## Prepare features and train

```bash
cd Remote-AIR
CUDA_VISIBLE_DEVICES=0 python prepare_features.py
CUDA_VISIBLE_DEVICES=0 python train.py
```

The preparation step writes reusable frozen feature caches in `cache/`. The training step saves the best projection checkpoint as `runs/baseline/checkpoints/best_head.pt`, selected by validation mean recall. To use two GPUs, run either step with `torchrun --standalone --nproc_per_node=2` and set `CUDA_VISIBLE_DEVICES=0,1`. The configured `global_batch` is divided across GPUs. Reduce `image_batch` or use more memory for feature extraction if needed.

## Evaluation

From `Remote-AIR/`, use the validation split with the same feature cache as training.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py --split validation \
  --checkpoint runs/baseline/checkpoints/best_head.pt \
  --output runs/baseline/results/validation.json
```

Use `--raw-images` to recompute image features during evaluation. For local labeled test data, configure its manifest or split CSV and evaluate with `--split test --raw-images`.

The script reports Recall@1/5/10, mean reciprocal rank, and median rank in both directions. Mean recall averages the six Recall@K values.

[Third-party model sources](THIRD_PARTY_NOTICES.md)
