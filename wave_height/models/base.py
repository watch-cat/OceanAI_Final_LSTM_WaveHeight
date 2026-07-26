from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class ForecastModel(nn.Module, ABC):
    """Common contract for every current-time sequence regressor."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map [batch, sequence, features] to [batch, 1]."""
