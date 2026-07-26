from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ArrayStandardScaler:
    """NumPy standard scaler compatible with the original implementation."""

    eps: float = 1e-8
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, values: np.ndarray) -> "ArrayStandardScaler":
        array = np.asarray(values)
        self.mean_ = array.mean(axis=0, keepdims=True)
        self.std_ = array.std(axis=0, keepdims=True) + self.eps
        return self

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler must be fitted before use.")

    def transform(self, values: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return (np.asarray(values) - self.mean_) / self.std_

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.asarray(values) * self.std_ + self.mean_

    def state_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "eps": self.eps,
            "mean": self.mean_,
            "std": self.std_,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "ArrayStandardScaler":
        return cls(
            eps=float(state.get("eps", 1e-8)),
            mean_=np.asarray(state["mean"], dtype=np.float32),
            std_=np.asarray(state["std"], dtype=np.float32),
        )
