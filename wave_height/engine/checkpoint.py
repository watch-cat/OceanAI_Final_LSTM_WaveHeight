from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wave_height.config import ExperimentConfig
from wave_height.data.scaler import ArrayStandardScaler
from wave_height.models import ForecastModel, build_model


@dataclass(frozen=True)
class LoadedCheckpoint:
    model: ForecastModel
    x_scaler: ArrayStandardScaler
    y_scaler: ArrayStandardScaler
    data_config: dict[str, Any]
    model_config: dict[str, Any]
    raw: dict[str, Any]
    legacy: bool


def save_checkpoint(
    path: str | Path,
    *,
    model: ForecastModel,
    config: ExperimentConfig,
    input_size: int,
    x_scaler: ArrayStandardScaler,
    y_scaler: ArrayStandardScaler,
    checkpoint_kind: str,
    epoch: int,
    best_epoch: int,
    best_metrics: dict[str, float],
    final_test_metrics: dict[str, float],
    optimizer_state: dict[str, Any],
    split_summary: dict[str, dict[str, object]],
    history: list[dict[str, object]],
    model_state: dict[str, torch.Tensor] | None = None,
) -> None:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model_params = dict(config.model.params)
    model_params["input_size"] = input_size
    checkpoint = {
        "format_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_kind": checkpoint_kind,
        "model": {
            "name": config.model.name,
            "params": model_params,
            "state": model_state or model.state_dict(),
        },
        "optimizer": {
            "name": config.optimizer.name,
            "params": {
                "lr": config.optimizer.lr,
                "weight_decay": config.optimizer.weight_decay,
            },
            "state": optimizer_state,
        },
        "scheduler": None,
        "data": {
            "features": list(config.data.features),
            "target": config.data.target,
            "time_column": config.data.time_column,
            "seq_len": config.data.seq_len,
            "forecast_horizon": config.data.forecast_horizon,
            "expected_frequency": config.data.expected_frequency,
            "scaler_fit_scope": config.data.scaler_fit_scope,
            "splits": split_summary,
        },
        "scalers": {
            "x": x_scaler.state_dict(),
            "y": y_scaler.state_dict(),
        },
        "training": {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "final_test_metrics": final_test_metrics,
            "history": history,
            "experiment_config": config.to_dict(),
        },
    }
    torch.save(checkpoint, checkpoint_path)


def _load_modular_checkpoint(raw: dict[str, Any]) -> LoadedCheckpoint:
    model_config = raw["model"]
    params = dict(model_config["params"])
    input_size = int(params.pop("input_size"))
    model = build_model(model_config["name"], input_size=input_size, **params)
    model.load_state_dict(model_config["state"])
    return LoadedCheckpoint(
        model=model,
        x_scaler=ArrayStandardScaler.from_state_dict(raw["scalers"]["x"]),
        y_scaler=ArrayStandardScaler.from_state_dict(raw["scalers"]["y"]),
        data_config=dict(raw["data"]),
        model_config={
            "name": model_config["name"],
            "params": {"input_size": input_size, **params},
        },
        raw=raw,
        legacy=False,
    )


def _load_legacy_checkpoint(raw: dict[str, Any]) -> LoadedCheckpoint:
    model_params = {
        "input_size": int(raw["input_size"]),
        "hidden_size": int(raw["hidden_size"]),
        "num_layers": int(raw["num_layers"]),
        "dropout": float(raw["dropout"]),
    }
    model = build_model("lstm", **model_params)
    model.load_state_dict(raw["model_state"])
    x_scaler = ArrayStandardScaler(
        mean_=np.asarray(raw["x_mean"], dtype=np.float32),
        std_=np.asarray(raw["x_std"], dtype=np.float32),
    )
    y_scaler = ArrayStandardScaler(
        mean_=np.asarray(raw["y_mean"], dtype=np.float32),
        std_=np.asarray(raw["y_std"], dtype=np.float32),
    )
    data_config = {
        "features": list(raw.get("columns", ["u10", "v10"])),
        "target": "swh",
        "time_column": "time",
        "seq_len": int(raw["seq_len"]),
        "forecast_horizon": 0,
        "expected_frequency": "1h",
        "scaler_fit_scope": "window",
    }
    return LoadedCheckpoint(
        model=model,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        data_config=data_config,
        model_config={"name": "lstm", "params": model_params},
        raw=raw,
        legacy=True,
    )


def load_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> LoadedCheckpoint:
    raw = torch.load(path, map_location=map_location, weights_only=False)
    if raw.get("format_version") in {1, 2} and "model" in raw:
        return _load_modular_checkpoint(raw)
    if "model_state" in raw:
        return _load_legacy_checkpoint(raw)
    raise ValueError(f"Unsupported checkpoint format: {path}")
