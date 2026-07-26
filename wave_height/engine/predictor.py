from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wave_height.data.scaler import ArrayStandardScaler

from .evaluator import EvaluationResult, evaluate


def _format_timestamp(timestamp: object) -> str:
    if isinstance(timestamp, np.datetime64):
        return np.datetime_as_string(timestamp, unit="s").replace("T", " ")
    return str(timestamp).replace("T", " ")


@dataclass(frozen=True)
class PredictionResult:
    evaluation: EvaluationResult
    times: np.ndarray

    def records(self) -> list[dict[str, object]]:
        true_values = self.evaluation.y_true.reshape(-1)
        predicted_values = self.evaluation.y_pred.reshape(-1)
        return [
            {
                "time": _format_timestamp(timestamp),
                "swh_true": float(y_true),
                "swh_pred": float(y_pred),
            }
            for timestamp, y_true, y_pred in zip(
                self.times,
                true_values,
                predicted_values,
                strict=True,
            )
        ]


def predict(
    model: nn.Module,
    loader: DataLoader,
    *,
    times: np.ndarray,
    target_scaler: ArrayStandardScaler,
    device: torch.device,
) -> PredictionResult:
    evaluation = evaluate(
        model,
        loader,
        target_scaler=target_scaler,
        device=device,
    )
    if len(times) != len(evaluation.y_pred):
        raise ValueError(
            f"Prediction count {len(evaluation.y_pred)} does not match "
            f"timestamp count {len(times)}."
        )
    return PredictionResult(evaluation=evaluation, times=np.asarray(times))
