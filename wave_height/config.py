from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    """Configuration for reading, windowing and batching point time series."""

    train_csv: str
    test_csv: str
    val_csv: str | None = None
    features: tuple[str, ...] = ("u10", "v10")
    target: str = "swh"
    time_column: str = "time"
    seq_len: int = 24
    forecast_horizon: int = 0
    batch_size: int = 64
    eval_batch_size: int | None = None
    shuffle_train: bool = False
    train_months: int | None = None
    crop_anchor: str = "end"
    train_time_min: str | None = None
    train_time_max: str | None = None
    validation_ratio: float = 0.15
    expected_frequency: str | None = "1h"
    scaler_fit_scope: str = "window"

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", tuple(self.features))
        if not self.features:
            raise ValueError("DataConfig.features must contain at least one column.")
        if self.seq_len <= 0:
            raise ValueError("DataConfig.seq_len must be positive.")
        if self.forecast_horizon < 0:
            raise ValueError("DataConfig.forecast_horizon cannot be negative.")
        if self.batch_size <= 0:
            raise ValueError("DataConfig.batch_size must be positive.")
        if self.eval_batch_size is not None and self.eval_batch_size <= 0:
            raise ValueError("DataConfig.eval_batch_size must be positive when set.")
        if not 0.0 <= self.validation_ratio < 1.0:
            raise ValueError("DataConfig.validation_ratio must be in [0, 1).")
        if self.scaler_fit_scope not in {"window", "raw"}:
            raise ValueError("DataConfig.scaler_fit_scope must be 'window' or 'raw'.")


@dataclass(frozen=True)
class ModelConfig:
    """A registry key plus model-specific constructor parameters."""

    name: str = "lstm"
    params: dict[str, Any] = field(
        default_factory=lambda: {
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.1,
        }
    )


@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "adam"
    lr: float = 5e-4
    weight_decay: float = 0.0


@dataclass(frozen=True)
class TrainerConfig:
    epochs: int = 70
    grad_clip: float | None = 1.0
    seed: int = 42
    device: str = "auto"
    selection_split: str = "val"
    log_every: int = 1

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("TrainerConfig.epochs must be positive.")
        if self.selection_split not in {"val", "test"}:
            raise ValueError("TrainerConfig.selection_split must be 'val' or 'test'.")
        if self.log_every < 0:
            raise ValueError("TrainerConfig.log_every cannot be negative.")


@dataclass(frozen=True)
class ArtifactConfig:
    """Controls creation of one isolated experiment artifact directory."""

    root_dir: str = "data/outputs_modular"
    run_name: str | None = None
    timestamped: bool = True
    allow_existing: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    artifacts: ArtifactConfig = field(default_factory=ArtifactConfig)
    experiment_name: str = "lstm_baseline"

    @staticmethod
    def from_dict(values: dict[str, Any]) -> "ExperimentConfig":
        data_values = dict(values["data"])
        data_values["features"] = tuple(data_values.get("features", ("u10", "v10")))
        trainer_values = dict(values.get("trainer", {}))
        artifact_values = dict(values.get("artifacts", {}))

        # Compatibility with the first modular config format.
        legacy_output_dir = trainer_values.pop("output_dir", None)
        if legacy_output_dir is not None and not artifact_values:
            output_path = Path(legacy_output_dir)
            artifact_values = {
                "root_dir": str(output_path.parent),
                "run_name": output_path.name,
                "timestamped": False,
                "allow_existing": True,
            }
        return ExperimentConfig(
            data=DataConfig(**data_values),
            model=ModelConfig(**values.get("model", {})),
            optimizer=OptimizerConfig(**values.get("optimizer", {})),
            trainer=TrainerConfig(**trainer_values),
            artifacts=ArtifactConfig(**artifact_values),
            experiment_name=values.get("experiment_name", "lstm_baseline"),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["data"]["features"] = list(self.data.features)
        return result


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load the single experiment configuration source from JSON."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        values = json.load(file)
    return ExperimentConfig.from_dict(values)


def save_experiment_config(config: ExperimentConfig, path: str | Path) -> None:
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config.to_dict(), file, ensure_ascii=False, indent=2)
