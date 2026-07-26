from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wave_height.data.scaler import ArrayStandardScaler
from wave_height.metrics import regression_metrics


@dataclass(frozen=True)
class EvaluationResult:
    metrics: dict[str, float]
    y_true: np.ndarray
    y_pred: np.ndarray
    y_true_normalized: np.ndarray
    y_pred_normalized: np.ndarray


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    *,
    target_scaler: ArrayStandardScaler,
    device: torch.device,
) -> EvaluationResult:
    model.eval()
    normalized_targets: list[np.ndarray] = []
    normalized_predictions: list[np.ndarray] = []

    for x_batch, y_batch in loader:
        prediction = model(x_batch.to(device)).cpu().numpy()
        normalized_targets.append(y_batch.numpy())
        normalized_predictions.append(prediction)

    if not normalized_targets:
        raise ValueError("Cannot evaluate an empty DataLoader.")

    y_true_normalized = np.concatenate(normalized_targets, axis=0)
    y_pred_normalized = np.concatenate(normalized_predictions, axis=0)
    y_true = target_scaler.inverse_transform(y_true_normalized)
    y_pred = target_scaler.inverse_transform(y_pred_normalized)
    return EvaluationResult(
        metrics=regression_metrics(y_true, y_pred),
        y_true=y_true,
        y_pred=y_pred,
        y_true_normalized=y_true_normalized,
        y_pred_normalized=y_pred_normalized,
    )
