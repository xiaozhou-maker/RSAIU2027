"""Evaluate audio–image retrieval from a trained checkpoint."""
import argparse
from pathlib import Path

from rsair.common import load_config, ROOT
from rsair.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--checkpoint", type=Path, default=ROOT.parent / "assets/checkpoints/remote-air.pt")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output", default=str(ROOT / "runs/baseline/results/validation.json"))
    parser.add_argument("--limit", type=int, help="Run on a subset for a smoke check.")
    parser.add_argument("--raw-images", action="store_true", help="Compute image features from the dataset.")
    parser.add_argument("--noise-protocol", type=Path, help="Fixed noisy sample selection from the dataset.")
    args = parser.parse_args()
    evaluate(
        load_config(args.config), args.checkpoint, args.split, args.output,
        args.limit, args.raw_images, args.noise_protocol,
    )


if __name__ == "__main__":
    main()
