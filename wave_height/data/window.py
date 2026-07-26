from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowedArrays:
    x: np.ndarray
    y: np.ndarray
    times: np.ndarray


def make_sliding_windows(
    features: np.ndarray,
    targets: np.ndarray,
    times: np.ndarray,
    *,
    seq_len: int,
    forecast_horizon: int = 0,
) -> WindowedArrays:
    """
    Build samples with input ending at t and target at t + forecast_horizon.

    The project baseline uses forecast_horizon=0:
      features[t-seq_len+1:t+1] -> target[t]
    """

    x = np.asarray(features)
    y = np.asarray(targets).reshape(-1, 1)
    timestamps = np.asarray(times)

    if x.ndim != 2:
        raise ValueError(f"features must have shape [T,F], got {x.shape}.")
    if len(x) != len(y) or len(x) != len(timestamps):
        raise ValueError("features, targets and times must have equal length.")
    if seq_len <= 0:
        raise ValueError("seq_len must be positive.")
    if forecast_horizon < 0:
        raise ValueError("forecast_horizon cannot be negative.")

    last_input_end = len(x) - forecast_horizon - 1
    if last_input_end < seq_len - 1:
        raise ValueError(
            f"T={len(x)} is too short for seq_len={seq_len} and "
            f"forecast_horizon={forecast_horizon}."
        )

    x_windows: list[np.ndarray] = []
    y_windows: list[np.ndarray] = []
    target_times: list[object] = []
    for input_end in range(seq_len - 1, last_input_end + 1):
        input_start = input_end - seq_len + 1
        target_index = input_end + forecast_horizon
        x_windows.append(x[input_start : input_end + 1])
        y_windows.append(y[target_index])
        target_times.append(timestamps[target_index])

    return WindowedArrays(
        x=np.stack(x_windows, axis=0),
        y=np.stack(y_windows, axis=0),
        times=np.asarray(target_times),
    )
