import argparse
import csv
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spurious_satellite.config import ExperimentConfig  # type: ignore
from spurious_satellite.experiments import run_publication_study  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publication sweep for EuroSAT spurious-correlation mitigation")
    parser.add_argument("--data-dir", type=str, default="Dataset")
    parser.add_argument("--output-dir", type=str, default="outputs/publication")
    parser.add_argument("--baseline-epochs", type=int, default=10)
    parser.add_argument("--robust-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-attention", type=float, default=0.05)
    parser.add_argument("--freeze-backbone", action="store_true", default=False)
    parser.add_argument("--sample-fraction", type=float, default=1.0)
    parser.add_argument("--ablation-seed", type=int, default=42)
    parser.add_argument("--main-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--skip-ablation", action="store_true", help="Skip ablation block and run only main full-model seeds")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume and rerun requested seeds from scratch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        baseline_epochs=args.baseline_epochs,
        robust_epochs=args.robust_epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        lambda_attention=args.lambda_attention,
        freeze_backbone=args.freeze_backbone,
        sample_fraction=args.sample_fraction,
    )

    results = run_publication_study(
        config=config,
        full_model_seeds=args.main_seeds,
        ablation_seed=args.ablation_seed,
        skip_ablation=args.skip_ablation,
        resume=not args.no_resume,
    )
    table_rows = results["ablation_rows"]
    summary = results["summary"]

    config.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = config.output_dir / "ablation_table.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        if table_rows:
            fieldnames = list(table_rows[0].keys())
        else:
            fieldnames = ["variant", "clean_accuracy", "clean_f1", "shifted_accuracy", "shifted_f1", "model_path"]

        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        if table_rows:
            writer.writerows(table_rows)

    summary_path = config.output_dir / "publication_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print("\nAblation summary written to:")
    print(f"- {summary_path}")
    print(f"- {table_path}")
    print("\nAggregate results:")
    for row in table_rows:
        print(row)


if __name__ == "__main__":
    main()
