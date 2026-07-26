from __future__ import annotations

import numpy as np


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute the legacy RMSE, MAE and R2 definitions."""

    true = np.asarray(y_true).reshape(-1)
    predicted = np.asarray(y_pred).reshape(-1)
    difference = predicted - true
    rmse = float(np.sqrt(np.mean(difference**2)))
    mae = float(np.mean(np.abs(difference)))
    ss_res = float(np.sum((true - predicted) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "R2": r2}
