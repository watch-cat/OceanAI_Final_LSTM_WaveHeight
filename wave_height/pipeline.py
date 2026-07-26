from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from wave_height.config import ExperimentConfig, save_experiment_config
from wave_height.data import WaveHeightDataModule, WaveHeightInferenceDataModule
from wave_height.engine import (
    Trainer,
    load_checkpoint,
    predict,
    save_checkpoint,
)
from wave_height.models import build_model
from wave_height.utils import resolve_device, set_seed


@dataclass(frozen=True)
class TrainingArtifacts:
    output_dir: Path
    best_checkpoint: Path
    last_checkpoint: Path
    config_json: Path
    metrics_json: Path
    history_csv: Path
    predictions_json: Path
    predictions_csv: Path
    manifest_json: Path


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def _safe_run_name(value: str) -> str:
    normalized = re.sub(r"[^0-9A-Za-z_.-]+", "_", value.strip())
    return normalized.strip("._") or "experiment"


def _create_run_directory(config: ExperimentConfig) -> Path:
    artifact_config = config.artifacts
    root = Path(artifact_config.root_dir)
    root.mkdir(parents=True, exist_ok=True)
    base_name = _safe_run_name(
        artifact_config.run_name or config.experiment_name
    )
    if artifact_config.timestamped:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{base_name}_{timestamp}"

    candidate = root / base_name
    if candidate.exists() and not artifact_config.allow_existing:
        if not artifact_config.timestamped:
            raise FileExistsError(
                f"Experiment directory already exists: {candidate}. "
                "Choose another run_name or enable artifacts.allow_existing."
            )
        suffix = 1
        while (root / f"{base_name}_{suffix:02d}").exists():
            suffix += 1
        candidate = root / f"{base_name}_{suffix:02d}"
    candidate.mkdir(parents=True, exist_ok=artifact_config.allow_existing)
    return candidate


def _history_rows(history: list[dict[str, object]]) -> list[dict[str, object]]:
    flattened: list[dict[str, object]] = []
    for row in history:
        output_row: dict[str, object] = {
            "epoch": row["epoch"],
            "train_mse_norm": row["train_mse_norm"],
        }
        for split_name, split_value in row.items():
            if split_name in {"epoch", "train_mse_norm"}:
                continue
            if not isinstance(split_value, dict):
                continue
            for metric_name, metric_value in split_value.items():
                output_row[f"{split_name}_{metric_name}"] = metric_value
        flattened.append(output_row)
    return flattened


def run_training(config: ExperimentConfig) -> TrainingArtifacts:
    """Run one fully configured experiment through shared pipeline components."""

    set_seed(config.trainer.seed)
    device = resolve_device(config.trainer.device)
    output_dir = _create_run_directory(config)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config_json = output_dir / "config.json"
    save_experiment_config(config, config_json)

    data_module = WaveHeightDataModule(config.data)
    data_module.setup()
    train_loader = data_module.train_dataloader()

    if config.trainer.selection_split == "val":
        if data_module.val is None:
            raise ValueError(
                "selection_split='val' requires data.val_csv or "
                "data.validation_ratio > 0."
            )
        selection_loader = data_module.val_dataloader()
    else:
        selection_loader = data_module.test_dataloader()

    model = build_model(
        config.model.name,
        input_size=data_module.num_features,
        **config.model.params,
    )
    trainer = Trainer(
        config.trainer,
        config.optimizer,
        device=device,
    )
    training_result = trainer.fit(
        model,
        train_loader,
        selection_loader,
        target_scaler=data_module.y_scaler,
        selection_name=config.trainer.selection_split,
    )

    model.load_state_dict(training_result.best_model_state)
    test_split = WaveHeightDataModule._require(data_module.test, "test")
    prediction = predict(
        model,
        data_module.test_dataloader(),
        times=test_split.times,
        target_scaler=data_module.y_scaler,
        device=device,
    )
    split_summary = data_module.split_summary()

    best_checkpoint = checkpoint_dir / "best.pt"
    last_checkpoint = checkpoint_dir / "last.pt"
    save_checkpoint(
        best_checkpoint,
        model=model,
        config=config,
        input_size=data_module.num_features,
        x_scaler=data_module.x_scaler,
        y_scaler=data_module.y_scaler,
        checkpoint_kind="best",
        epoch=training_result.best_epoch,
        best_epoch=training_result.best_epoch,
        best_metrics=training_result.best_selection_metrics,
        final_test_metrics=prediction.evaluation.metrics,
        optimizer_state=training_result.best_optimizer_state,
        split_summary=split_summary,
        history=training_result.history,
        model_state=training_result.best_model_state,
    )
    save_checkpoint(
        last_checkpoint,
        model=model,
        config=config,
        input_size=data_module.num_features,
        x_scaler=data_module.x_scaler,
        y_scaler=data_module.y_scaler,
        checkpoint_kind="last",
        epoch=config.trainer.epochs,
        best_epoch=training_result.best_epoch,
        best_metrics=training_result.best_selection_metrics,
        final_test_metrics=prediction.evaluation.metrics,
        optimizer_state=training_result.last_optimizer_state,
        split_summary=split_summary,
        history=training_result.history,
        model_state=training_result.last_model_state,
    )

    metrics_json = output_dir / "metrics.json"
    metrics_object = {
        "meta": {
            "experiment_name": config.experiment_name,
            "device": str(device),
            "selection_split": config.trainer.selection_split,
            "best_epoch": training_result.best_epoch,
            "splits": split_summary,
        },
        "best_selection_metrics": training_result.best_selection_metrics,
        "final_test_metrics": prediction.evaluation.metrics,
        "history": training_result.history,
    }
    _write_json(metrics_json, metrics_object)

    history_csv = output_dir / "history.csv"
    pd.DataFrame(_history_rows(training_result.history)).to_csv(
        history_csv,
        index=False,
    )

    predictions_json = output_dir / "predictions.json"
    prediction_records = prediction.records()
    _write_json(
        predictions_json,
        {
            "meta": {
                "checkpoint": str(best_checkpoint.resolve()),
                "test_csv": str(Path(config.data.test_csv).resolve()),
                "model": config.model.name,
                "seq_len": config.data.seq_len,
                "forecast_horizon": config.data.forecast_horizon,
                "features": list(config.data.features),
                "n_points_raw": len(test_split.frame),
                "n_predictions": len(test_split.dataset),
                "device": str(device),
            },
            "metrics": prediction.evaluation.metrics,
            "data": prediction_records,
        },
    )
    predictions_csv = output_dir / "predictions.csv"
    pd.DataFrame(prediction_records).to_csv(predictions_csv, index=False)

    manifest_json = output_dir / "manifest.json"
    _write_json(
        manifest_json,
        {
            "format_version": 1,
            "experiment_name": config.experiment_name,
            "run_directory": str(output_dir.resolve()),
            "artifacts": {
                "config": config_json.name,
                "metrics": metrics_json.name,
                "history": history_csv.name,
                "predictions_json": predictions_json.name,
                "predictions_csv": predictions_csv.name,
                "best_checkpoint": str(best_checkpoint.relative_to(output_dir)),
                "last_checkpoint": str(last_checkpoint.relative_to(output_dir)),
            },
        },
    )
    return TrainingArtifacts(
        output_dir=output_dir,
        best_checkpoint=best_checkpoint,
        last_checkpoint=last_checkpoint,
        config_json=config_json,
        metrics_json=metrics_json,
        history_csv=history_csv,
        predictions_json=predictions_json,
        predictions_csv=predictions_csv,
        manifest_json=manifest_json,
    )


def run_prediction(
    *,
    checkpoint_path: str,
    test_csv: str,
    output_json: str,
    batch_size: int = 512,
    device_name: str = "auto",
    expected_frequency: str | None = "1h",
) -> dict[str, Any]:
    """Predict from either a modular checkpoint or an existing legacy checkpoint."""

    device = resolve_device(device_name)
    loaded = load_checkpoint(checkpoint_path, map_location="cpu")
    loaded.model.to(device)
    loaded.model.eval()

    data = loaded.data_config
    inference = WaveHeightInferenceDataModule(
        csv_path=test_csv,
        features=tuple(data["features"]),
        target=data.get("target", "swh"),
        time_column=data.get("time_column", "time"),
        seq_len=int(data["seq_len"]),
        forecast_horizon=int(data.get("forecast_horizon", 0)),
        batch_size=batch_size,
        expected_frequency=expected_frequency,
        x_scaler=loaded.x_scaler,
        y_scaler=loaded.y_scaler,
    )
    inference.setup()
    if inference.split is None:
        raise RuntimeError("Inference data setup failed.")
    result = predict(
        loaded.model,
        inference.dataloader(),
        times=inference.split.times,
        target_scaler=loaded.y_scaler,
        device=device,
    )
    output = {
        "meta": {
            "checkpoint": str(Path(checkpoint_path).resolve()),
            "checkpoint_format": "legacy" if loaded.legacy else "modular",
            "test_csv": str(Path(test_csv).resolve()),
            "model": loaded.model_config["name"],
            "seq_len": int(data["seq_len"]),
            "forecast_horizon": int(data.get("forecast_horizon", 0)),
            "features": list(data["features"]),
            "n_points_raw": len(inference.split.frame),
            "n_predictions": len(inference.split.dataset),
            "device": str(device),
            "batch_size": batch_size,
        },
        "metrics": result.evaluation.metrics,
        "data": result.records(),
    }
    _write_json(Path(output_json), output)
    return output
