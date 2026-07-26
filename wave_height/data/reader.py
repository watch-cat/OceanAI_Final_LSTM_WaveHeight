from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_point_csv(
    csv_path: str | Path,
    *,
    features: tuple[str, ...] = ("u10", "v10"),
    target: str = "swh",
    time_column: str = "time",
    expected_frequency: str | None = "1h",
) -> pd.DataFrame:
    """Read and validate one point time series in chronological order."""

    path = Path(csv_path)
    frame = pd.read_csv(path)
    required = {time_column, target, *features}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{path} missing columns: {sorted(missing_columns)}; "
            f"required={sorted(required)}"
        )

    frame[time_column] = pd.to_datetime(frame[time_column])
    frame = frame.sort_values(time_column).reset_index(drop=True)

    if frame[list(required)].isna().any().any():
        null_counts = frame[list(required)].isna().sum()
        raise ValueError(
            f"{path} contains missing values: "
            f"{null_counts[null_counts > 0].to_dict()}"
        )
    if frame[time_column].duplicated().any():
        duplicate_count = int(frame[time_column].duplicated().sum())
        raise ValueError(f"{path} contains {duplicate_count} duplicate timestamps.")

    if expected_frequency is not None and len(frame) > 1:
        expected_delta = pd.to_timedelta(expected_frequency)
        deltas = frame[time_column].diff().dropna()
        invalid = deltas != expected_delta
        if invalid.any():
            first_bad_position = int(invalid.to_numpy().nonzero()[0][0]) + 1
            previous_time = frame.loc[first_bad_position - 1, time_column]
            current_time = frame.loc[first_bad_position, time_column]
            raise ValueError(
                f"{path} is not continuous at row {first_bad_position}: "
                f"{previous_time} -> {current_time}, expected {expected_delta}."
            )

    return frame


def crop_frame_by_time(
    frame: pd.DataFrame,
    *,
    time_column: str = "time",
    months: int | None = None,
    anchor: str = "end",
    time_min: str | None = None,
    time_max: str | None = None,
) -> pd.DataFrame:
    """Crop a chronological frame while preserving the legacy boundaries."""

    result = frame.sort_values(time_column).reset_index(drop=True)
    if time_min is not None or time_max is not None:
        lower = pd.to_datetime(time_min) if time_min is not None else result[time_column].min()
        upper = pd.to_datetime(time_max) if time_max is not None else result[time_column].max()
        return result[
            (result[time_column] >= lower) & (result[time_column] <= upper)
        ].copy().reset_index(drop=True)

    if months is None:
        return result
    if months <= 0:
        raise ValueError("months must be positive when provided.")
    if anchor != "end":
        raise ValueError("Only crop_anchor='end' is currently supported.")

    end_time = result[time_column].max()
    start_time = end_time - pd.DateOffset(months=months)
    return result[
        (result[time_column] > start_time) & (result[time_column] <= end_time)
    ].copy().reset_index(drop=True)
