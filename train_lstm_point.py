import os
import json
import argparse
from dataclasses import dataclass
from typing import Tuple, Dict, List
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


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


def train_and_log(
    train_csv: str,
    test_csv: str,
    out_dir: str,
    cfg: TrainConfig,
):
    os.makedirs(out_dir, exist_ok=True)
    set_seed(cfg.seed)

    # ---- 读取CSV ----
    df_train = read_point_csv(train_csv)
    df_test = read_point_csv(test_csv)

    # ---- Build features ----
    # Only u10,v10
    X_train_raw = df_train[["u10", "v10"]].to_numpy(dtype=np.float32)
    X_test_raw  = df_test[["u10", "v10"]].to_numpy(dtype=np.float32)

    # Future option: add wind speed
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
    device = "cuda" if torch.cuda.is_available() else "cpu"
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

        # track best by test RMSE
        if m_test["RMSE"] < best_test_rmse:
            best_test_rmse = m_test["RMSE"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ---- 生成时间字符串 ----
    readable_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    # ---- Save metrics json ----
    metrics_path = os.path.join(out_dir, f"metrics_{readable_time}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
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
        "columns": ["u10", "v10"],  # wind_speed currently disabled
    }
    ckpt_path = os.path.join(out_dir, f"best_model_{readable_time}.pt")
    torch.save(ckpt, ckpt_path)
    print(f"Saved best model to: {ckpt_path}")


# -----------------------------
# 7) CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Point ERA5 u10/v10 -> SWH LSTM trainer with per-epoch metrics JSON.")
    # p.add_argument("--train_csv", type=str, required=True, help="Path to train CSV (time,u10,v10,swh).")
    # p.add_argument("--test_csv", type=str, required=True, help="Path to test CSV (time,u10,v10,swh).")
    p.add_argument("--out_dir", type=str, default=r"data/outputs_lstm_point", help="Output directory.")
    p.add_argument("--seq_len", type=int, default=24)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_size", type=int, default=64)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    print(torch.cuda.is_available())

    args = parse_args()
    cfg = TrainConfig(
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        grad_clip=args.grad_clip,
        seed=args.seed,
    )
    train_csv = "data/point_timeseries_24All.csv"
    test_csv = "data/point_timeseries_25Feb.csv"
    # train_and_log(args.train_csv, args.test_csv, args.out_dir, cfg)
    train_and_log(train_csv, test_csv, args.out_dir, cfg)


if __name__ == "__main__":
    main()
