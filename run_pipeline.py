from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from wave_height.config import load_experiment_config
from wave_height.pipeline import run_prediction, run_training


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Modular current-time significant-wave-height pipeline."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train one configured experiment.")
    train_parser.add_argument("--config", required=True, help="Experiment JSON config.")
    train_parser.add_argument(
        "--output-root",
        help="Override artifacts.root_dir.",
    )
    train_parser.add_argument(
        "--run-name",
        help="Override artifacts.run_name.",
    )
    train_parser.add_argument(
        "--output-dir",
        help="Compatibility shortcut for one exact, non-timestamped run directory.",
    )
    train_parser.add_argument("--device", help="Override trainer.device.")

    predict_parser = subparsers.add_parser(
        "predict",
        help="Predict with a modular or legacy checkpoint.",
    )
    predict_parser.add_argument("--checkpoint", required=True)
    predict_parser.add_argument("--test-csv", required=True)
    predict_parser.add_argument("--output-json", required=True)
    predict_parser.add_argument("--batch-size", type=int, default=512)
    predict_parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        config = load_experiment_config(args.config)
        trainer_config = config.trainer
        if args.output_dir is not None:
            trainer_config = replace(trainer_config, output_dir=args.output_dir)
        if args.device is not None:
            trainer_config = replace(trainer_config, device=args.device)
        artifact_config = config.artifacts
        if args.output_root is not None:
            artifact_config = replace(
                artifact_config,
                root_dir=args.output_root,
            )
        if args.run_name is not None:
            artifact_config = replace(
                artifact_config,
                run_name=args.run_name,
            )
        if args.output_dir is not None:
            output_path = Path(args.output_dir)
            artifact_config = replace(
                artifact_config,
                root_dir=str(output_path.parent),
                run_name=output_path.name,
                timestamped=False,
            )
        config = replace(
            config,
            trainer=trainer_config,
            artifacts=artifact_config,
        )
        artifacts = run_training(config)
        print(f"Training complete: {artifacts.output_dir}")
        print(f"Best checkpoint: {artifacts.best_checkpoint}")
        print(f"Metrics: {artifacts.metrics_json}")
        print(f"History: {artifacts.history_csv}")
        print(f"Predictions: {artifacts.predictions_csv}")
        return

    result = run_prediction(
        checkpoint_path=args.checkpoint,
        test_csv=args.test_csv,
        output_json=args.output_json,
        batch_size=args.batch_size,
        device_name=args.device,
    )
    metrics = result["metrics"]
    print(f"Prediction JSON: {args.output_json}")
    print(
        f"RMSE={metrics['RMSE']:.4f} "
        f"MAE={metrics['MAE']:.4f} "
        f"R2={metrics['R2']:.4f}"
    )


if __name__ == "__main__":
    main()
