from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from wave_height.config import DataConfig

from .dataset import PointSequenceDataset
from .reader import crop_frame_by_time, read_point_csv
from .scaler import ArrayStandardScaler
from .window import WindowedArrays, make_sliding_windows


@dataclass(frozen=True)
class DataSplit:
    name: str
    frame: pd.DataFrame
    windows_raw: WindowedArrays
    x_normalized: np.ndarray
    y_normalized: np.ndarray
    dataset: PointSequenceDataset

    @property
    def times(self) -> np.ndarray:
        return self.windows_raw.times


class WaveHeightDataModule:
    """Owns the complete, model-independent training data pipeline."""

    def __init__(
        self,
        config: DataConfig,
        *,
        x_scaler: ArrayStandardScaler | None = None,
        y_scaler: ArrayStandardScaler | None = None,
    ):
        self.config = config
        self.x_scaler = x_scaler or ArrayStandardScaler()
        self.y_scaler = y_scaler or ArrayStandardScaler()
        self.train: DataSplit | None = None
        self.val: DataSplit | None = None
        self.test: DataSplit | None = None

    @property
    def num_features(self) -> int:
        return len(self.config.features)

    @property
    def eval_batch_size(self) -> int:
        return self.config.eval_batch_size or self.config.batch_size * 4

    def _read(self, path: str) -> pd.DataFrame:
        return read_point_csv(
            path,
            features=self.config.features,
            target=self.config.target,
            time_column=self.config.time_column,
            expected_frequency=self.config.expected_frequency,
        )

    def _make_raw_windows(self, frame: pd.DataFrame) -> WindowedArrays:
        return make_sliding_windows(
            frame[list(self.config.features)].to_numpy(dtype=np.float32),
            frame[self.config.target].to_numpy(dtype=np.float32),
            frame[self.config.time_column].to_numpy(),
            seq_len=self.config.seq_len,
            forecast_horizon=self.config.forecast_horizon,
        )

    def _fit_scalers(
        self,
        train_frame: pd.DataFrame,
        train_windows: WindowedArrays,
    ) -> None:
        if self.config.scaler_fit_scope == "window":
            x_fit = train_windows.x.reshape(-1, train_windows.x.shape[-1])
        else:
            x_fit = train_frame[list(self.config.features)].to_numpy(dtype=np.float32)
        self.x_scaler.fit(x_fit)
        self.y_scaler.fit(train_windows.y)

    def _transform_split(
        self,
        name: str,
        frame: pd.DataFrame,
        windows: WindowedArrays | None = None,
    ) -> DataSplit:
        raw = windows or self._make_raw_windows(frame)
        x_shape = raw.x.shape
        x_normalized = self.x_scaler.transform(
            raw.x.reshape(-1, x_shape[-1])
        ).reshape(x_shape)
        y_normalized = self.y_scaler.transform(raw.y)
        return DataSplit(
            name=name,
            frame=frame,
            windows_raw=raw,
            x_normalized=x_normalized,
            y_normalized=y_normalized,
            dataset=PointSequenceDataset(x_normalized, y_normalized),
        )

    def setup(self) -> None:
        train_frame = crop_frame_by_time(
            self._read(self.config.train_csv),
            time_column=self.config.time_column,
            months=self.config.train_months,
            anchor=self.config.crop_anchor,
            time_min=self.config.train_time_min,
            time_max=self.config.train_time_max,
        )
        train_windows = self._make_raw_windows(train_frame)
        self._fit_scalers(train_frame, train_windows)
        self.train = self._transform_split("train", train_frame, train_windows)

        if self.config.val_csv is not None:
            val_frame = self._read(self.config.val_csv)
            self.val = self._transform_split("val", val_frame)

        test_frame = self._read(self.config.test_csv)
        self.test = self._transform_split("test", test_frame)

    @staticmethod
    def _require(split: DataSplit | None, name: str) -> DataSplit:
        if split is None:
            raise RuntimeError(f"DataModule.setup() must create the {name} split first.")
        return split

    def train_dataloader(self) -> DataLoader:
        split = self._require(self.train, "train")
        return DataLoader(
            split.dataset,
            batch_size=self.config.batch_size,
            shuffle=self.config.shuffle_train,
        )

    def val_dataloader(self) -> DataLoader:
        split = self._require(self.val, "val")
        return DataLoader(split.dataset, batch_size=self.eval_batch_size, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        split = self._require(self.test, "test")
        return DataLoader(split.dataset, batch_size=self.eval_batch_size, shuffle=False)


class WaveHeightInferenceDataModule:
    """Build an evaluation loader using preprocessing stored in a checkpoint."""

    def __init__(
        self,
        *,
        csv_path: str,
        features: tuple[str, ...],
        target: str,
        time_column: str,
        seq_len: int,
        forecast_horizon: int,
        batch_size: int,
        expected_frequency: str | None,
        x_scaler: ArrayStandardScaler,
        y_scaler: ArrayStandardScaler,
    ):
        self.csv_path = csv_path
        self.features = tuple(features)
        self.target = target
        self.time_column = time_column
        self.seq_len = seq_len
        self.forecast_horizon = forecast_horizon
        self.batch_size = batch_size
        self.expected_frequency = expected_frequency
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        self.split: DataSplit | None = None

    def setup(self) -> None:
        frame = read_point_csv(
            self.csv_path,
            features=self.features,
            target=self.target,
            time_column=self.time_column,
            expected_frequency=self.expected_frequency,
        )
        raw = make_sliding_windows(
            frame[list(self.features)].to_numpy(dtype=np.float32),
            frame[self.target].to_numpy(dtype=np.float32),
            frame[self.time_column].to_numpy(),
            seq_len=self.seq_len,
            forecast_horizon=self.forecast_horizon,
        )
        x_shape = raw.x.shape
        x_normalized = self.x_scaler.transform(
            raw.x.reshape(-1, x_shape[-1])
        ).reshape(x_shape)
        y_normalized = self.y_scaler.transform(raw.y)
        self.split = DataSplit(
            name="inference",
            frame=frame,
            windows_raw=raw,
            x_normalized=x_normalized,
            y_normalized=y_normalized,
            dataset=PointSequenceDataset(x_normalized, y_normalized),
        )

    def dataloader(self) -> DataLoader:
        if self.split is None:
            raise RuntimeError("InferenceDataModule.setup() must be called first.")
        return DataLoader(self.split.dataset, batch_size=self.batch_size, shuffle=False)
