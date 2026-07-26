from __future__ import annotations

import torch
import torch.nn as nn

from .base import ForecastModel
from .registry import register_model


@register_model("lstm")
class LSTMRegressor(ForecastModel):
    """The original LSTM baseline expressed as a model-only component."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_size < 2:
            raise ValueError("hidden_size must be at least 2.")
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        return self.head(sequence_output[:, -1, :])
