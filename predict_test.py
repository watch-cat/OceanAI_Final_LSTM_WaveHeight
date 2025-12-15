import os
import json
from typing import Tuple, Dict
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ---- 生成时间字符串 ----
readable_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())

# =========================
# 统一管理参数
# =========================
CKPT_PATH = r"data\outputs_lstm_point\best_model.pt"
TEST_CSV_PATH = r"data\point_timeseries_25Feb.csv"
OUT_JSON_PATH = rf"data\outputs_predict_test\test_predictions_{readable_time}.json"
BATCH_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =========================

# 请设计一个统一的参数控制方式，使得核心功能可被暴露为一个函数以便外部脚本进行批处理调用，且原变量控制参数的位置不变


# -------- 模型定义（与训练代码相同） --------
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
        out, _ = self.lstm(x)     # [B, L, H]
        last = out[:, -1, :]      # [B, H]
        return self.head(last)    # [B, 1]


# -------- Utils --------
def read_point_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"time", "u10", "v10", "swh"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} missing columns: {missing}. Need columns: time,u10,v10,swh")

    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def make_sliding_windows(X: np.ndarray, y: np.ndarray, seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    y = y.reshape(-1, 1)
    T = X.shape[0]
    if T < seq_len:
        raise ValueError(f"T={T} < seq_len={seq_len}.")
    X_list, y_list = [], []
    for end in range(seq_len - 1, T):
        start = end - seq_len + 1
        X_list.append(X[start:end + 1])
        y_list.append(y[end])
    return np.stack(X_list, axis=0), np.stack(y_list, axis=0)


def metrics_np(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    diff = y_pred - y_true

    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def main():
    # ---- Load checkpoint ----
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    seq_len = int(ckpt["seq_len"])
    input_size = int(ckpt["input_size"])
    hidden_size = int(ckpt["hidden_size"])
    num_layers = int(ckpt["num_layers"])
    dropout = float(ckpt["dropout"])

    x_mean = np.array(ckpt["x_mean"], dtype=np.float32)  # [1, F]
    x_std  = np.array(ckpt["x_std"], dtype=np.float32)
    y_mean = np.array(ckpt["y_mean"], dtype=np.float32)  # [1, 1]
    y_std  = np.array(ckpt["y_std"], dtype=np.float32)

    columns = ckpt.get("columns", ["u10", "v10"])  # should be ["u10","v10"]

    model = LSTMRegressor(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(DEVICE)
    model.eval()

    # ---- Read test data ----
    df = read_point_csv(TEST_CSV_PATH)
    X_raw = df[columns].to_numpy(dtype=np.float32)
    y_raw = df["swh"].to_numpy(dtype=np.float32)

    # ---- Sliding windows ----
    X_seq, y_seq = make_sliding_windows(X_raw, y_raw, seq_len=seq_len)  # [N,L,F], [N,1]
    times = df["time"].iloc[seq_len - 1:].reset_index(drop=True)        # window end time

    # ---- Normalize X with saved stats ----
    X_norm = (X_seq - x_mean.reshape(1, 1, -1)) / x_std.reshape(1, 1, -1)
    y_true = y_seq.reshape(-1, 1)  # original scale

    # ---- Predict ----
    preds = []
    n = X_norm.shape[0]

    with torch.no_grad():
        for i in range(0, n, BATCH_SIZE):
            xb = torch.from_numpy(X_norm[i:i + BATCH_SIZE]).float().to(DEVICE)
            y_hat_norm = model(xb).cpu().numpy()         # normalized y
            y_hat = y_hat_norm * y_std + y_mean          # inverse to original
            preds.append(y_hat)

    y_pred = np.concatenate(preds, axis=0).reshape(-1, 1)

    # ---- Metrics ----
    m = metrics_np(y_true, y_pred)

    # ---- Build JSON ----
    records = []
    for t, yt, yp in zip(times.astype(str).tolist(), y_true.reshape(-1).tolist(), y_pred.reshape(-1).tolist()):
        records.append({"time": t, "swh_true": float(yt), "swh_pred": float(yp)})

    out_obj = {
        "meta": {
            "ckpt": os.path.abspath(CKPT_PATH),
            "test_csv": os.path.abspath(TEST_CSV_PATH),
            "seq_len": seq_len,
            "features": columns,
            "n_points_raw": int(len(df)),
            "n_predictions": int(len(records)),
            "device": DEVICE,
        },
        "metrics": m,
        "data": records,
    }

    os.makedirs(os.path.dirname(os.path.abspath(OUT_JSON_PATH)) or ".", exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print(f"Saved JSON to: {OUT_JSON_PATH}")
    print(f"Metrics: RMSE={m['RMSE']:.4f}  MAE={m['MAE']:.4f}  R2={m['R2']:.4f}")


if __name__ == "__main__":
    main()
