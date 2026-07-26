from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import train_lstm_point as legacy
from wave_height.config import (
    ArtifactConfig,
    DataConfig,
    ExperimentConfig,
    ModelConfig,
    OptimizerConfig,
    TrainerConfig,
    load_experiment_config,
)
from wave_height.data import (
    ArrayStandardScaler,
    PointSequenceDataset,
    WaveHeightDataModule,
    WaveHeightInferenceDataModule,
    make_sliding_windows,
)
from wave_height.engine import Trainer, evaluate, load_checkpoint
from wave_height.models import available_models, build_model
from wave_height.pipeline import run_training

ROOT = Path(__file__).resolve().parents[1]


class WindowAndDataConsistencyTests(unittest.TestCase):
    def test_current_time_window_matches_legacy(self) -> None:
        features = np.arange(30, dtype=np.float32).reshape(15, 2)
        targets = np.arange(15, dtype=np.float32) * 0.25
        times = pd.date_range("2025-01-01", periods=15, freq="h").to_numpy()

        legacy_x, legacy_y = legacy.make_sliding_windows(features, targets, 4)
        modular = make_sliding_windows(
            features,
            targets,
            times,
            seq_len=4,
            forecast_horizon=0,
        )

        np.testing.assert_array_equal(modular.x, legacy_x)
        np.testing.assert_array_equal(modular.y, legacy_y)
        np.testing.assert_array_equal(modular.x[0], features[:4])
        self.assertEqual(float(modular.y[0, 0]), float(targets[3]))
        self.assertEqual(modular.times[0], times[3])

    def test_standard_scaler_matches_legacy(self) -> None:
        rng = np.random.default_rng(42)
        values = rng.normal(size=(32, 2)).astype(np.float32)
        legacy_scaler = legacy.StandardScaler().fit(values)
        modular_scaler = ArrayStandardScaler().fit(values)

        np.testing.assert_array_equal(modular_scaler.mean_, legacy_scaler.mean_)
        np.testing.assert_array_equal(modular_scaler.std_, legacy_scaler.std_)
        np.testing.assert_array_equal(
            modular_scaler.transform(values),
            legacy_scaler.transform(values),
        )

    def test_real_data_module_matches_legacy_arrays(self) -> None:
        config = load_experiment_config(ROOT / "configs/lstm_baseline.json")
        legacy_data_config = replace(config.data, validation_ratio=0.0)
        data_module = WaveHeightDataModule(legacy_data_config)
        data_module.setup()

        train_frame = legacy.read_point_csv(str(ROOT / config.data.train_csv))
        test_frame = legacy.read_point_csv(str(ROOT / config.data.test_csv))
        train_features = train_frame[["u10", "v10"]].to_numpy(dtype=np.float32)
        test_features = test_frame[["u10", "v10"]].to_numpy(dtype=np.float32)
        train_targets = train_frame["swh"].to_numpy(dtype=np.float32)
        test_targets = test_frame["swh"].to_numpy(dtype=np.float32)
        legacy_train_x, legacy_train_y = legacy.make_sliding_windows(
            train_features,
            train_targets,
            config.data.seq_len,
        )
        legacy_test_x, legacy_test_y = legacy.make_sliding_windows(
            test_features,
            test_targets,
            config.data.seq_len,
        )
        legacy_x_scaler = legacy.StandardScaler().fit(
            legacy_train_x.reshape(-1, legacy_train_x.shape[-1])
        )
        legacy_y_scaler = legacy.StandardScaler().fit(legacy_train_y)
        legacy_train_x_normalized = legacy_x_scaler.transform(
            legacy_train_x.reshape(-1, legacy_train_x.shape[-1])
        ).reshape(legacy_train_x.shape)
        legacy_test_x_normalized = legacy_x_scaler.transform(
            legacy_test_x.reshape(-1, legacy_test_x.shape[-1])
        ).reshape(legacy_test_x.shape)

        self.assertIsNotNone(data_module.train)
        self.assertIsNotNone(data_module.test)
        train_split = data_module.train
        test_split = data_module.test
        assert train_split is not None
        assert test_split is not None
        np.testing.assert_array_equal(train_split.windows_raw.x, legacy_train_x)
        np.testing.assert_array_equal(train_split.windows_raw.y, legacy_train_y)
        np.testing.assert_array_equal(test_split.windows_raw.x, legacy_test_x)
        np.testing.assert_array_equal(test_split.windows_raw.y, legacy_test_y)
        np.testing.assert_array_equal(
            train_split.x_normalized,
            legacy_train_x_normalized,
        )
        np.testing.assert_array_equal(
            test_split.x_normalized,
            legacy_test_x_normalized,
        )
        np.testing.assert_array_equal(
            train_split.y_normalized,
            legacy_y_scaler.transform(legacy_train_y),
        )

    def test_chronological_train_validation_test_split(self) -> None:
        config = load_experiment_config(ROOT / "configs/lstm_baseline.json")
        data_module = WaveHeightDataModule(config.data)
        data_module.setup()
        assert data_module.train is not None
        assert data_module.val is not None
        assert data_module.test is not None

        train = data_module.train
        val = data_module.val
        test = data_module.test
        self.assertEqual(len(train.frame) + len(val.frame), 8784)
        self.assertLess(
            train.frame[config.data.time_column].max(),
            val.frame[config.data.time_column].min(),
        )
        self.assertLess(
            val.frame[config.data.time_column].max(),
            test.frame[config.data.time_column].min(),
        )
        np.testing.assert_array_equal(
            val.windows_raw.x[0, 0],
            val.frame[list(config.data.features)].iloc[0].to_numpy(
                dtype=np.float32
            ),
        )

        expected_mean = train.windows_raw.x.reshape(
            -1,
            train.windows_raw.x.shape[-1],
        ).mean(axis=0, keepdims=True)
        np.testing.assert_array_equal(data_module.x_scaler.mean_, expected_mean)
        self.assertEqual(set(data_module.split_summary()), {"train", "val", "test"})


class ModelAndEngineConsistencyTests(unittest.TestCase):
    def test_registry_model_matches_legacy_forward(self) -> None:
        self.assertIn("lstm", available_models())
        torch.manual_seed(7)
        legacy_model = legacy.LSTMRegressor(
            input_size=2,
            hidden_size=16,
            num_layers=2,
            dropout=0.1,
        )
        modular_model = build_model(
            "lstm",
            input_size=2,
            hidden_size=16,
            num_layers=2,
            dropout=0.1,
        )
        modular_model.load_state_dict(legacy_model.state_dict())
        legacy_model.eval()
        modular_model.eval()
        values = torch.randn(5, 8, 2)

        with torch.no_grad():
            legacy_output = legacy_model(values)
            modular_output = modular_model(values)
        torch.testing.assert_close(modular_output, legacy_output, rtol=0, atol=0)

    @staticmethod
    def _legacy_train(
        model: nn.Module,
        train_loader: DataLoader,
        y_scaler: ArrayStandardScaler,
        *,
        epochs: int = 2,
        lr: float = 1e-3,
        selection_loader: DataLoader | None = None,
    ) -> tuple[list[dict[str, object]], dict[str, torch.Tensor]]:
        selection_loader = selection_loader or train_loader
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        history: list[dict[str, object]] = []
        for epoch in range(1, epochs + 1):
            model.train()
            running = 0.0
            count = 0
            for x_batch, y_batch in train_loader:
                optimizer.zero_grad()
                prediction = model(x_batch)
                loss = loss_fn(prediction, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                running += loss.item() * x_batch.size(0)
                count += x_batch.size(0)

            train_true_n, train_pred_n = legacy.predict_all(
                model,
                train_loader,
                "cpu",
            )
            selection_true_n, selection_pred_n = legacy.predict_all(
                model,
                selection_loader,
                "cpu",
            )
            train_metrics = legacy.metrics_np(
                y_scaler.inverse_transform(train_true_n),
                y_scaler.inverse_transform(train_pred_n),
            )
            selection_metrics = legacy.metrics_np(
                y_scaler.inverse_transform(selection_true_n),
                y_scaler.inverse_transform(selection_pred_n),
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_mse_norm": running / count,
                    "train": train_metrics,
                    "test": selection_metrics,
                }
            )
        state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        return history, state

    def test_trainer_matches_legacy_loop(self) -> None:
        rng = np.random.default_rng(9)
        x = rng.normal(size=(24, 5, 2)).astype(np.float32)
        y_raw = rng.normal(size=(24, 1)).astype(np.float32)
        y_scaler = ArrayStandardScaler().fit(y_raw)
        y = y_scaler.transform(y_raw)
        loader = DataLoader(
            PointSequenceDataset(x, y),
            batch_size=6,
            shuffle=False,
        )

        torch.manual_seed(11)
        initial_model = build_model(
            "lstm",
            input_size=2,
            hidden_size=8,
            num_layers=1,
            dropout=0.1,
        )
        initial_state = deepcopy(initial_model.state_dict())

        legacy_model = legacy.LSTMRegressor(
            input_size=2,
            hidden_size=8,
            num_layers=1,
            dropout=0.1,
        )
        legacy_model.load_state_dict(initial_state)
        legacy_history, legacy_last_state = self._legacy_train(
            legacy_model,
            loader,
            y_scaler,
        )

        modular_model = build_model(
            "lstm",
            input_size=2,
            hidden_size=8,
            num_layers=1,
            dropout=0.1,
        )
        modular_model.load_state_dict(initial_state)
        trainer = Trainer(
            TrainerConfig(
                epochs=2,
                grad_clip=1.0,
                seed=42,
                device="cpu",
                selection_split="test",
                log_every=0,
            ),
            OptimizerConfig(name="adam", lr=1e-3),
            device=torch.device("cpu"),
        )
        result = trainer.fit(
            modular_model,
            loader,
            loader,
            target_scaler=y_scaler,
            selection_name="test",
        )

        self.assertEqual(len(result.history), len(legacy_history))
        for modular_row, legacy_row in zip(
            result.history,
            legacy_history,
            strict=True,
        ):
            self.assertAlmostEqual(
                modular_row["train_mse_norm"],
                legacy_row["train_mse_norm"],
                places=12,
            )
            for split in ("train", "test"):
                for metric in ("RMSE", "MAE", "R2"):
                    self.assertAlmostEqual(
                        modular_row[split][metric],
                        legacy_row[split][metric],
                        places=12,
                    )
        for key, legacy_value in legacy_last_state.items():
            torch.testing.assert_close(
                result.last_model_state[key],
                legacy_value,
                rtol=0,
                atol=0,
            )

    def test_real_data_one_epoch_training_matches_legacy(self) -> None:
        config = load_experiment_config(ROOT / "configs/lstm_baseline.json")
        legacy_data_config = replace(config.data, validation_ratio=0.0)
        data_module = WaveHeightDataModule(legacy_data_config)
        data_module.setup()
        train_loader = data_module.train_dataloader()
        test_loader = data_module.test_dataloader()

        torch.manual_seed(config.trainer.seed)
        seed_model = build_model(
            config.model.name,
            input_size=data_module.num_features,
            **config.model.params,
        )
        initial_state = deepcopy(seed_model.state_dict())
        training_rng_state = torch.get_rng_state().clone()

        legacy_model = legacy.LSTMRegressor(
            input_size=data_module.num_features,
            **config.model.params,
        )
        legacy_model.load_state_dict(initial_state)
        torch.set_rng_state(training_rng_state.clone())
        legacy_history, legacy_last_state = self._legacy_train(
            legacy_model,
            train_loader,
            data_module.y_scaler,
            epochs=1,
            lr=config.optimizer.lr,
            selection_loader=test_loader,
        )

        modular_model = build_model(
            config.model.name,
            input_size=data_module.num_features,
            **config.model.params,
        )
        modular_model.load_state_dict(initial_state)
        torch.set_rng_state(training_rng_state.clone())
        trainer = Trainer(
            TrainerConfig(
                epochs=1,
                grad_clip=config.trainer.grad_clip,
                seed=config.trainer.seed,
                device="cpu",
                selection_split="test",
                log_every=0,
            ),
            config.optimizer,
            device=torch.device("cpu"),
        )
        result = trainer.fit(
            modular_model,
            train_loader,
            test_loader,
            target_scaler=data_module.y_scaler,
            selection_name="test",
        )

        self.assertEqual(result.history, legacy_history)
        for key, legacy_value in legacy_last_state.items():
            torch.testing.assert_close(
                result.last_model_state[key],
                legacy_value,
                rtol=0,
                atol=0,
            )

    def test_existing_legacy_checkpoint_prediction_is_preserved(self) -> None:
        checkpoint_path = ROOT / "data/outputs_lstm_point/best_model.pt"
        prediction_json = (
            ROOT
            / "data/outputs_predict_test/test_predictions_20251216_020649.json"
        )
        loaded = load_checkpoint(checkpoint_path)
        self.assertTrue(loaded.legacy)

        inference = WaveHeightInferenceDataModule(
            csv_path=str(ROOT / "data/point_timeseries_25Feb.csv"),
            features=tuple(loaded.data_config["features"]),
            target=loaded.data_config["target"],
            time_column=loaded.data_config["time_column"],
            seq_len=loaded.data_config["seq_len"],
            forecast_horizon=loaded.data_config["forecast_horizon"],
            batch_size=512,
            expected_frequency="1h",
            x_scaler=loaded.x_scaler,
            y_scaler=loaded.y_scaler,
        )
        inference.setup()
        result = evaluate(
            loaded.model,
            inference.dataloader(),
            target_scaler=loaded.y_scaler,
            device=torch.device("cpu"),
        )
        saved = json.loads(prediction_json.read_text(encoding="utf-8"))
        for metric in ("RMSE", "MAE", "R2"):
            self.assertAlmostEqual(
                result.metrics[metric],
                saved["metrics"][metric],
                places=7,
            )


class PipelineSmokeTests(unittest.TestCase):
    @staticmethod
    def _write_series(path: Path, periods: int, start: str) -> None:
        index = np.arange(periods, dtype=np.float32)
        frame = pd.DataFrame(
            {
                "time": pd.date_range(start, periods=periods, freq="h"),
                "u10": np.sin(index / 3),
                "v10": np.cos(index / 5),
                "swh": 1.5 + 0.2 * np.sin(index / 4),
            }
        )
        frame.to_csv(path, index=False)

    def test_full_training_pipeline_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            train_csv = root / "train.csv"
            test_csv = root / "test.csv"
            self._write_series(train_csv, 36, "2024-01-01")
            self._write_series(test_csv, 16, "2025-01-01")

            config = ExperimentConfig(
                experiment_name="smoke",
                data=DataConfig(
                    train_csv=str(train_csv),
                    test_csv=str(test_csv),
                    seq_len=4,
                    batch_size=8,
                    eval_batch_size=16,
                    validation_ratio=0.25,
                ),
                model=ModelConfig(
                    name="lstm",
                    params={
                        "hidden_size": 8,
                        "num_layers": 1,
                        "dropout": 0.1,
                    },
                ),
                optimizer=OptimizerConfig(name="adam", lr=1e-3),
                trainer=TrainerConfig(
                    epochs=1,
                    grad_clip=1.0,
                    seed=42,
                    device="cpu",
                    selection_split="val",
                    log_every=0,
                ),
                artifacts=ArtifactConfig(
                    root_dir=str(root),
                    run_name="output",
                    timestamped=False,
                ),
            )
            artifacts = run_training(config)

            self.assertTrue(artifacts.best_checkpoint.exists())
            self.assertTrue(artifacts.last_checkpoint.exists())
            self.assertTrue(artifacts.config_json.exists())
            self.assertTrue(artifacts.metrics_json.exists())
            self.assertTrue(artifacts.history_csv.exists())
            self.assertTrue(artifacts.predictions_json.exists())
            self.assertTrue(artifacts.predictions_csv.exists())
            self.assertTrue(artifacts.manifest_json.exists())
            loaded = load_checkpoint(artifacts.best_checkpoint)
            self.assertFalse(loaded.legacy)
            self.assertEqual(loaded.raw["format_version"], 2)
            self.assertEqual(loaded.raw["checkpoint_kind"], "best")
            self.assertIn("state", loaded.raw["optimizer"])
            self.assertEqual(
                set(loaded.raw["data"]["splits"]),
                {"train", "val", "test"},
            )
            self.assertEqual(loaded.model_config["name"], "lstm")
            self.assertEqual(loaded.data_config["forecast_horizon"], 0)
            history = pd.read_csv(artifacts.history_csv)
            self.assertIn("val_RMSE", history.columns)
            self.assertNotIn("test_RMSE", history.columns)
            predictions = json.loads(
                artifacts.predictions_json.read_text(encoding="utf-8")
            )
            self.assertEqual(predictions["meta"]["forecast_horizon"], 0)
            self.assertEqual(predictions["meta"]["n_predictions"], 13)
            self.assertEqual(
                predictions["data"][0]["time"],
                "2025-01-01 03:00:00",
            )
            with self.assertRaises(FileExistsError):
                run_training(config)


if __name__ == "__main__":
    unittest.main()
