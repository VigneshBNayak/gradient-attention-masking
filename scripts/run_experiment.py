"""CLI entry point for the modular EuroSAT experiment pipeline."""
# pyright: reportMissingImports=false

import argparse
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spurious_satellite.config import ExperimentConfig  # type: ignore
from spurious_satellite.pipeline import run_pipeline  # type: ignore


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EuroSAT robust classification pipeline")
    parser.add_argument("--data-dir", type=str, default="Dataset", help="Dataset root directory")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Output directory")
    parser.add_argument("--baseline-epochs", type=int, default=10, help="Baseline training epochs")
    parser.add_argument("--robust-epochs", type=int, default=10, help="Robust model training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--lambda-attention", type=float, default=0.05, help="Attention regularization weight")
    return parser.parse_args()


def main() -> None:
    args = build_args()
    config = ExperimentConfig(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        baseline_epochs=args.baseline_epochs,
        robust_epochs=args.robust_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lambda_attention=args.lambda_attention,
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
