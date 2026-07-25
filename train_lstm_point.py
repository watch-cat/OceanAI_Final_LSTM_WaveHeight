from __future__ import annotations

import os
import json
import argparse
from dataclasses import dataclass
from typing import Tuple, Dict, List, Optional
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# =========================
# 参数统一管理
# =========================
TRAIN_CSV_PATH = r"data/point_timeseries_24All.csv"
TEST_CSV_PATH  = r"data/point_timeseries_25Feb.csv"
OUT_DIR        = r"data/outputs_lstm_point"
RUN_MODE = "single"


SEQ_LEN    = 24
BATCH_SIZE = 64
EPOCHS     = 70
# LR         = 1e-3
LR         = 5e-4

HIDDEN_SIZE = 64
NUM_LAYERS  = 2
# DROPOUT     = 0.1
DROPOUT     = 0
GRAD_CLIP   = 1.0
SEED        = 42
# =========================


# -----------------------------
# 0) Reproducibility
# -----------------------------
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# 1) Sliding windows + Scaler
# -----------------------------
def make_sliding_windows(X: np.ndarray, y: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    X: [T, F]
    y: [T] or [T, 1]
    Return:
      X_seq: [N, seq_len, F]
      y_seq: [N, 1]  (label = y at window end)
    """
    if y.ndim == 1:
        y = y[:, None]
    T = X.shape[0]
    if T < seq_len:
        raise ValueError(f"T={T} is smaller than seq_len={seq_len}. Increase data length or reduce seq_len.")
    X_list, y_list = [], []
    for end in range(seq_len - 1, T):
        start = end - seq_len + 1
        X_list.append(X[start:end + 1])
        y_list.append(y[end])
    return np.stack(X_list, axis=0), np.stack(y_list, axis=0)


class StandardScaler:
    """Standardize using train stats only."""
    def __init__(self, eps: float = 1e-8):
        self.mean_ = None
        self.std_ = None
        self.eps = eps

    def fit(self, x: np.ndarray):
        self.mean_ = x.mean(axis=0, keepdims=True)
        self.std_ = x.std(axis=0, keepdims=True) + self.eps
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std_ + self.mean_


# -----------------------------
# 2) Dataset
# -----------------------------
class PointSeqDataset(Dataset):
    def __init__(self, X_seq: np.ndarray, y_seq: np.ndarray):
        self.X = torch.from_numpy(X_seq).float()  # [N, L, F]
        self.y = torch.from_numpy(y_seq).float()  # [N, 1]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def crop_train_df_by_time(
    df: pd.DataFrame,
    months: Optional[int],
    anchor: str = "end",
    time_min: Optional[str] = None,
    time_max: Optional[str] = None,
) -> pd.DataFrame:
    """
    裁剪训练集时间范围：
    - 若 time_min/time_max 给定：按明确起止裁剪（便于你未来扩展到“裁剪具体月份段”）
    - 否则若 months 给定：取“锚点(anchor)附近的最近 months 个月”
      - anchor="end"：取最后 months 个月（推荐）
    """
    if "time" not in df.columns:
        raise ValueError("DataFrame must contain 'time' column.")
    df = df.sort_values("time").reset_index(drop=True)

    # 1) 明确起止优先
    if time_min is not None or time_max is not None:
        tmin = pd.to_datetime(time_min) if time_min is not None else df["time"].min()
        tmax = pd.to_datetime(time_max) if time_max is not None else df["time"].max()
        out = df[(df["time"] >= tmin) & (df["time"] <= tmax)].copy().reset_index(drop=True)
        return out

    # 2) 按 months 裁剪
    if months is None:
        return df

    if anchor != "end":
        raise ValueError("Currently only anchor='end' is implemented. (easy to extend)")

    end_time = df["time"].max()
    start_time = end_time - pd.DateOffset(months=months)
    out = df[(df["time"] > start_time) & (df["time"] <= end_time)].copy().reset_index(drop=True)
    return out


# -----------------------------
# 3) 模型定义
# -----------------------------
class LSTMRegressor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=(dropout if num_layers > 1 else 0.0),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x):
        # x: [B, L, F]
        out, _ = self.lstm(x)        # out: [B, L, H]
        last = out[:, -1, :]         # [B, H]
        y_hat = self.head(last)      # [B, 1]
        return y_hat


# -----------------------------
# 4) Metrics (on original scale)
# -----------------------------
def metrics_np(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    y_true, y_pred: shape [N] or [N,1] in original scale
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    diff = y_pred - y_true

    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    # R2 = 1 - SS_res / SS_tot
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    return {"RMSE": rmse, "MAE": mae, "R2": r2}


@torch.no_grad()
def predict_all(model: nn.Module, loader: DataLoader, device: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return y_true_norm, y_pred_norm in numpy (normalized scale)
    """
    model.eval()
    ys, yhats = [], []
    for X, y in loader:
        X = X.to(device)
        y_hat = model(X).cpu().numpy()
        ys.append(y.numpy())
        yhats.append(y_hat)
    y_true = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(yhats, axis=0)
    return y_true, y_pred


# -----------------------------
# 5) CSV文件读取
# -----------------------------
def read_point_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"time", "u10", "v10", "swh"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} missing columns: {missing}. Need columns: time,u10,v10,swh")

    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


# -----------------------------
# 6) 训练循环控制和参数定义
# -----------------------------
@dataclass
class TrainConfig:
    seq_len: int = 24
    batch_size: int = 64
    epochs: int = 50
    lr: float = 1e-3
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42

    @staticmethod
    def from_globals(g: dict) -> "TrainConfig":
        """从脚本顶部变量区读取默认训练配置"""
        return TrainConfig(
            seq_len=g.get("SEQ_LEN", 24),
            batch_size=g.get("BATCH_SIZE", 64),
            epochs=g.get("EPOCHS", 50),
            lr=g.get("LR", 1e-3),
            hidden_size=g.get("HIDDEN_SIZE", 64),
            num_layers=g.get("NUM_LAYERS", 2),
            dropout=g.get("DROPOUT", 0.1),
            grad_clip=g.get("GRAD_CLIP", 1.0),
            seed=g.get("SEED", 42),
        )


@dataclass(frozen=True)
class TrainPaths:
    train_csv: str
    test_csv: str
    out_dir: str
    run_mode: str = "single"
    tag: str = ""

    # ===== 增量字段：用于批处理与裁剪 =====
    tag: str = ""  # 输出文件名后缀，如 "_m12"
    train_months: Optional[int] = None  # 训练集取“最后N个月”
    crop_anchor: str = "end"  # "end"（推荐）或未来可扩展 "start"
    train_time_min: Optional[str] = None  # 可选：明确起始时间（ISO字符串）
    train_time_max: Optional[str] = None  # 可选：明确结束时间（ISO字符串）
    # ====================================

    @staticmethod
    def from_globals(g: dict) -> "TrainPaths":
        return TrainPaths(
            train_csv=g["TRAIN_CSV_PATH"],
            test_csv=g["TEST_CSV_PATH"],
            out_dir=g["OUT_DIR"],
            run_mode=g.get("RUN_MODE", "single"),
            tag=g.get("TAG", ""),
        )


def train_and_log(
    train_csv: str,
    test_csv: str,
    out_dir: str,
    cfg: TrainConfig,
    paths: TrainPaths,
    # train_months: int | None = None,     # 改为直接读取paths
    crop_anchor: str = "end",
    train_time_min: str | None = None,
    train_time_max: str | None = None,
):
    os.makedirs(out_dir, exist_ok=True)
    set_seed(cfg.seed)

    meta = {
        # ---- 实验标识 / 裁剪信息 ----
        "tag": paths.tag,
        "train_months": paths.train_months,
        "crop_anchor": crop_anchor,
        "train_time_min": train_time_min,
        "train_time_max": train_time_max,

        # ---- 训练超参数（一次性写入）----
        "seq_len": cfg.seq_len,
        "batch_size": cfg.batch_size,
        "epochs": cfg.epochs,
        "lr": cfg.lr,
        "hidden_size": cfg.hidden_size,
        "num_layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "grad_clip": cfg.grad_clip,
        "seed": cfg.seed,
    }

    # ---- Read CSV ----
    df_train = read_point_csv(train_csv)
    df_test = read_point_csv(test_csv)

    # ===== 增量：按月裁剪训练集 =====
    # 需要你把 train_and_log 的签名加上这些参数（见下方）
    df_train = crop_train_df_by_time(
        df_train,
        months=paths.train_months,
        anchor=crop_anchor,
        time_min=train_time_min,
        time_max=train_time_max,
    )

    # print(df_train.values)

    if len(df_train) < cfg.seq_len:
        raise ValueError(
            f"After cropping, train length={len(df_train)} < seq_len={cfg.seq_len}. "
            f"Increase months or reduce seq_len."
        )
    # ================================

    # ---- Build features ----
    # Only u10,v10
    X_train_raw = df_train[["u10", "v10"]].to_numpy(dtype=np.float32)
    X_test_raw  = df_test[["u10", "v10"]].to_numpy(dtype=np.float32)

    # Future option: add wind speed (Just delete the comments)
    # ws_train = np.sqrt(X_train_raw[:, 0]**2 + X_train_raw[:, 1]**2).astype(np.float32)
    # ws_test  = np.sqrt(X_test_raw[:, 0]**2 + X_test_raw[:, 1]**2).astype(np.float32)
    # X_train_raw = np.column_stack([X_train_raw, ws_train]).astype(np.float32)
    # X_test_raw  = np.column_stack([X_test_raw, ws_test]).astype(np.float32)

    y_train_raw = df_train["swh"].to_numpy(dtype=np.float32)
    y_test_raw  = df_test["swh"].to_numpy(dtype=np.float32)

    # ---- Sliding windows ----
    X_train_seq, y_train_seq = make_sliding_windows(X_train_raw, y_train_raw, cfg.seq_len)
    X_test_seq,  y_test_seq  = make_sliding_windows(X_test_raw,  y_test_raw,  cfg.seq_len)

    # ---- Standardize (fit on train only) ----
    x_scaler = StandardScaler().fit(X_train_seq.reshape(-1, X_train_seq.shape[-1]))
    y_scaler = StandardScaler().fit(y_train_seq)  # [N,1]

    X_train_n = x_scaler.transform(X_train_seq.reshape(-1, X_train_seq.shape[-1])).reshape(X_train_seq.shape)
    X_test_n  = x_scaler.transform(X_test_seq.reshape(-1, X_test_seq.shape[-1])).reshape(X_test_seq.shape)

    y_train_n = y_scaler.transform(y_train_seq)
    y_test_n  = y_scaler.transform(y_test_seq)

    # ---- DataLoaders ----
    train_loader = DataLoader(PointSeqDataset(X_train_n, y_train_n), batch_size=cfg.batch_size, shuffle=False)
    test_loader  = DataLoader(PointSeqDataset(X_test_n,  y_test_n),  batch_size=cfg.batch_size * 4, shuffle=False)

    # ---- 模型调用 ----
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = "cpu"
    model = LSTMRegressor(
        input_size=X_train_n.shape[-1],
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    history: List[Dict] = []
    best_test_rmse = float("inf")
    best_test_mae = float("inf")
    best_test_r2 = -float("inf")

    best_by_test_rmse = None
    best_by_test_mae = None
    best_by_test_r2 = None
    best_state = None

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        n = 0

        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            opt.zero_grad()
            y_hat = model(Xb)
            loss = loss_fn(y_hat, yb)
            loss.backward()

            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            opt.step()

            bsz = Xb.size(0)
            running += loss.item() * bsz
            n += bsz

        train_mse_norm = running / max(n, 1)

        # ---- Metrics on original scale (inverse transform) ----
        ytr_n, ytrhat_n = predict_all(model, train_loader, device)
        yte_n, ytehat_n = predict_all(model, test_loader, device)

        ytr = y_scaler.inverse_transform(ytr_n)
        ytrhat = y_scaler.inverse_transform(ytrhat_n)
        yte = y_scaler.inverse_transform(yte_n)
        ytehat = y_scaler.inverse_transform(ytehat_n)

        m_train = metrics_np(ytr, ytrhat)
        m_test  = metrics_np(yte, ytehat)

        row = {
            "epoch": epoch,
            "train_mse_norm": float(train_mse_norm),
            "train": m_train,
            "test": m_test,
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d} | "
            f"train: RMSE={m_train['RMSE']:.4f} MAE={m_train['MAE']:.4f} R2={m_train['R2']:.4f} | "
            f"test:  RMSE={m_test['RMSE']:.4f} MAE={m_test['MAE']:.4f} R2={m_test['R2']:.4f}"
        )

        # # track best by test RMSE
        # if m_test["RMSE"] < best_test_rmse:
        #     best_test_rmse = m_test["RMSE"]
        #     best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # ---- 新最佳值记录体系 ----
        def _pack_best(epoch_i: int):
            # 记录“该epoch下”三指标的完整快照（train/test都带上，便于诊断）
            return {
                "epoch": int(epoch_i),
                "train": {
                    "RMSE": float(m_train["RMSE"]),
                    "MAE": float(m_train["MAE"]),
                    "R2": float(m_train["R2"]),
                },
                "test": {
                    "RMSE": float(m_test["RMSE"]),
                    "MAE": float(m_test["MAE"]),
                    "R2": float(m_test["R2"]),
                },
            }

        # ---- 1) best by TEST RMSE (also used to save best model) ----
        if m_test["RMSE"] < best_test_rmse:
            best_test_rmse = m_test["RMSE"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_by_test_rmse = _pack_best(epoch)

        # ---- 2) best by TEST MAE (record only) ----
        if m_test["MAE"] < best_test_mae:
            best_test_mae = m_test["MAE"]
            best_by_test_mae = _pack_best(epoch)

        # ---- 3) best by TEST R2 (record only; larger is better) ----
        # 这里加一下健壮性：避免 R2 不是有限数（NaN/inf）时污染 best
        if np.isfinite(m_test["R2"]) and m_test["R2"] > best_test_r2:
            best_test_r2 = m_test["R2"]
            best_by_test_r2 = _pack_best(epoch)

    # ---- 生成时间字符串 ----
    readable_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    # ---- 存储评估值至json ----
    if paths.run_mode == "crop_batch":
        metrics_path = os.path.join(out_dir, f"metrics{paths.tag}.json")
    else:
        metrics_path = os.path.join(out_dir, f"metrics_{readable_time}.json")

    if best_by_test_rmse is None:
        best_by_test_rmse = {"error": "no valid RMSE tracked"}
    if best_by_test_mae is None:
        best_by_test_mae = {"error": "no valid MAE tracked"}
    if best_by_test_r2 is None:
        best_by_test_r2 = {"error": "no valid R2 tracked"}

    metrics_obj = {
        "meta": meta,
        "best_by_test_rmse": best_by_test_rmse,
        "best_by_test_mae": best_by_test_mae,
        "best_by_test_r2": best_by_test_r2,
        "history": history,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_obj, f, ensure_ascii=False, indent=2)

    print(f"Saved metrics to: {metrics_path}")

    # ---- Save best checkpoint ----
    if best_state is not None:
        model.load_state_dict(best_state)

    ckpt = {
        "model_state": model.state_dict(),
        "seq_len": cfg.seq_len,
        "input_size": int(X_train_n.shape[-1]),
        "hidden_size": cfg.hidden_size,
        "num_layers": cfg.num_layers,
        "dropout": cfg.dropout,
        "x_mean": x_scaler.mean_,
        "x_std": x_scaler.std_,
        "y_mean": y_scaler.mean_,
        "y_std": y_scaler.std_,
        "columns": ["u10", "v10"],
    }
    if paths.run_mode == "crop_batch":
        ckpt_path = os.path.join(out_dir, f"best_model{paths.tag}.pt")
    else:
        ckpt_path = os.path.join(out_dir, f"best_model_{readable_time}.pt")
    torch.save(ckpt, ckpt_path)
    print(f"Saved best model to: {ckpt_path}")


# -----------------------------
# 7) 模型训练入口 (暴露给外部批处理调用)
# -----------------------------
def run_train(cfg: Optional[TrainConfig] = None, paths: Optional[TrainPaths] = None):
    """
    核心训练入口（供外部脚本批处理调用）
    - cfg=None/paths=None：使用脚本顶部变量区默认值
    - 外部传入 cfg/paths：覆盖参数用于批处理
    """
    if cfg is None:
        cfg = TrainConfig.from_globals(globals())
    if paths is None:
        paths = TrainPaths.from_globals(globals())

    # 复用你原来的函数，不动主体逻辑
    train_and_log(paths.train_csv, paths.test_csv, paths.out_dir, cfg, paths)


def main():
    # print(torch.cuda.is_available())

    run_train()


if __name__ == "__main__":
    main()
