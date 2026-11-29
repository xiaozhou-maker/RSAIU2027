#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch

from audio_res.runtime import PROJECT, Runtime, add_common_arguments, evaluate, load_config, make_loader, make_model


def main():
    parser = argparse.ArgumentParser(description="Evaluate an Audio-RES checkpoint")
    add_common_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT.parent / "assets/checkpoints/remote-ars.pt")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, help="Also write metrics as JSON")
    args = parser.parse_args()

    runtime = Runtime(args.device)
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        cfg = load_config(args, checkpoint.get("config"))
        options = cfg["eval"]
        for key in ("batch_size", "workers"):
            if getattr(args, key) is not None:
                options[key] = getattr(args, key)
        if args.amp and runtime.device.type != "cuda":
            raise ValueError("--amp requires CUDA")
        loader, _ = make_loader(cfg, args.split, options, runtime, args.limit)
        model = make_model(cfg, runtime.device, pretrained=False)
        model.load_state_dict(checkpoint["model"])
        del checkpoint
        metrics = evaluate(
            model, loader, runtime, cfg["loss"], amp=bool(args.amp), split=args.split,
            report_audio=options.get("report_audio_features", False),
        )
        scores = {"dataset": cfg["data"]["dataset"], "split": args.split, **metrics}
        shuffle_seed = options.get("audio_shuffle_seed")
        if shuffle_seed is not None:
            shuffled_loader, _ = make_loader(
                cfg, args.split, options, runtime, args.limit, shuffle_audio_seed=shuffle_seed,
            )
            shuffled = evaluate(
                model, shuffled_loader, runtime, cfg["loss"], amp=bool(args.amp),
                split=f"{args.split} (shuffled audio)",
            )
            scores["audio_shuffled"] = shuffled
            scores["audio_miou_gap"] = metrics["mIoU"] - shuffled["mIoU"]
        if runtime.main:
            result = json.dumps(scores, indent=2)
            print(result)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(result + "\n", encoding="utf-8")
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
