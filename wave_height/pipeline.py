from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    metrics_json: Path
    predictions_json: Path


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)


def run_training(config: ExperimentConfig) -> TrainingArtifacts:
    """Run one fully configured experiment through shared pipeline components."""

    set_seed(config.trainer.seed)
    device = resolve_device(config.trainer.device)
    output_dir = Path(config.trainer.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_experiment_config(config, output_dir / "config.json")

    data_module = WaveHeightDataModule(config.data)
    data_module.setup()
    train_loader = data_module.train_dataloader()

    if config.trainer.selection_split == "val":
        if data_module.val is None:
            raise ValueError(
                "selection_split='val' requires data.val_csv to be configured."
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

    best_checkpoint = checkpoint_dir / "best.pt"
    last_checkpoint = checkpoint_dir / "last.pt"
    save_checkpoint(
        best_checkpoint,
        model=model,
        config=config,
        input_size=data_module.num_features,
        x_scaler=data_module.x_scaler,
        y_scaler=data_module.y_scaler,
        epoch=training_result.best_epoch,
        best_metrics=training_result.best_selection_metrics,
        model_state=training_result.best_model_state,
    )
    save_checkpoint(
        last_checkpoint,
        model=model,
        config=config,
        input_size=data_module.num_features,
        x_scaler=data_module.x_scaler,
        y_scaler=data_module.y_scaler,
        epoch=config.trainer.epochs,
        best_metrics=training_result.best_selection_metrics,
        model_state=training_result.last_model_state,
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

    metrics_json = output_dir / "metrics.json"
    metrics_object = {
        "meta": {
            "experiment_name": config.experiment_name,
            "device": str(device),
            "selection_split": config.trainer.selection_split,
            "best_epoch": training_result.best_epoch,
            "n_train_windows": len(WaveHeightDataModule._require(data_module.train, "train").dataset),
            "n_test_windows": len(test_split.dataset),
        },
        "best_selection_metrics": training_result.best_selection_metrics,
        "final_test_metrics": prediction.evaluation.metrics,
        "history": training_result.history,
    }
    _write_json(metrics_json, metrics_object)

    predictions_json = output_dir / "predictions.json"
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
            "data": prediction.records(),
        },
    )
    return TrainingArtifacts(
        output_dir=output_dir,
        best_checkpoint=best_checkpoint,
        last_checkpoint=last_checkpoint,
        metrics_json=metrics_json,
        predictions_json=predictions_json,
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
