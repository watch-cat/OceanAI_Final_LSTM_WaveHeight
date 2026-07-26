from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class PointSequenceDataset(Dataset):
    """Minimal tensor dataset shared by every sequence model."""

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.from_numpy(np.asarray(x)).float()
        self.y = torch.from_numpy(np.asarray(y)).float()

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]
