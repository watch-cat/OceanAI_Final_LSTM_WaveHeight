from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from wave_height.config import OptimizerConfig, TrainerConfig
from wave_height.data.scaler import ArrayStandardScaler

from .evaluator import evaluate


@dataclass(frozen=True)
class TrainingResult:
    history: list[dict[str, object]]
    best_epoch: int
    best_selection_metrics: dict[str, float]
    best_model_state: dict[str, torch.Tensor]
    last_model_state: dict[str, torch.Tensor]


def build_optimizer(
    model: nn.Module,
    config: OptimizerConfig,
) -> torch.optim.Optimizer:
    name = config.name.lower()
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
    raise KeyError(f"Unsupported optimizer '{config.name}'.")


class Trainer:
    """Model-agnostic regression trainer for [B,L,F] -> [B,1] models."""

    def __init__(
        self,
        config: TrainerConfig,
        optimizer_config: OptimizerConfig,
        *,
        device: torch.device,
        loss_fn: nn.Module | None = None,
    ):
        self.config = config
        self.optimizer_config = optimizer_config
        self.device = device
        self.loss_fn = loss_fn or nn.MSELoss()

    def fit(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        selection_loader: DataLoader,
        *,
        target_scaler: ArrayStandardScaler,
        selection_name: str,
    ) -> TrainingResult:
        model.to(self.device)
        optimizer = build_optimizer(model, self.optimizer_config)
        history: list[dict[str, object]] = []
        best_rmse = float("inf")
        best_epoch = 0
        best_metrics: dict[str, float] = {}
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(1, self.config.epochs + 1):
            model.train()
            running_loss = 0.0
            sample_count = 0

            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                prediction = model(x_batch)
                loss = self.loss_fn(prediction, y_batch)
                loss.backward()

                if self.config.grad_clip is not None and self.config.grad_clip > 0:
                    nn.utils.clip_grad_norm_(
                        model.parameters(),
                        self.config.grad_clip,
                    )
                optimizer.step()

                batch_size = int(x_batch.size(0))
                running_loss += float(loss.item()) * batch_size
                sample_count += batch_size

            train_result = evaluate(
                model,
                train_loader,
                target_scaler=target_scaler,
                device=self.device,
            )
            selection_result = evaluate(
                model,
                selection_loader,
                target_scaler=target_scaler,
                device=self.device,
            )
            row: dict[str, object] = {
                "epoch": epoch,
                "train_mse_norm": running_loss / max(sample_count, 1),
                "train": train_result.metrics,
                selection_name: selection_result.metrics,
            }
            history.append(row)

            if selection_result.metrics["RMSE"] < best_rmse:
                best_rmse = selection_result.metrics["RMSE"]
                best_epoch = epoch
                best_metrics = dict(selection_result.metrics)
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

            if self.config.log_every and epoch % self.config.log_every == 0:
                train_metrics = train_result.metrics
                selection_metrics = selection_result.metrics
                print(
                    f"Epoch {epoch:03d} | "
                    f"train: RMSE={train_metrics['RMSE']:.4f} "
                    f"MAE={train_metrics['MAE']:.4f} "
                    f"R2={train_metrics['R2']:.4f} | "
                    f"{selection_name}: RMSE={selection_metrics['RMSE']:.4f} "
                    f"MAE={selection_metrics['MAE']:.4f} "
                    f"R2={selection_metrics['R2']:.4f}"
                )

        if best_state is None:
            raise RuntimeError("Training completed without a valid best model.")

        last_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        model.load_state_dict(deepcopy(best_state))
        return TrainingResult(
            history=history,
            best_epoch=best_epoch,
            best_selection_metrics=best_metrics,
            best_model_state=best_state,
            last_model_state=last_state,
        )
