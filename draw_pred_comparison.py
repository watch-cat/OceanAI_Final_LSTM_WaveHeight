# import json
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import time
#
# # ---- 生成时间字符串 ----
# readable_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
#
# # =========================
# # 统一管理参数
# # =========================
# JSON_PATH = r"data\outputs_predict_test\test_predictions_20251216_020649.json"
# OUT_PNG = rf"data\outputs_predict_test\true_vs_pred_{readable_time}.png"  # 设为 None 则直接弹窗显示
# MAX_POINTS = None  # 例如 2000 用于超长序列抽样预览；None 表示不抽样
# # =========================
#
#
# def plot_pred_json(json_path: str, out_png: str = None, max_points: int = None):
#     with open(json_path, "r", encoding="utf-8") as f:
#         obj = json.load(f)
#
#     data = obj["data"]
#     metrics = obj.get("metrics", {})
#     meta = obj.get("meta", {})
#
#     df = pd.DataFrame(data)
#     df["time"] = pd.to_datetime(df["time"])
#     df = df.sort_values("time").reset_index(drop=True)
#
#     if max_points is not None and len(df) > max_points:
#         idx = np.linspace(0, len(df) - 1, max_points).astype(int)
#         df = df.iloc[idx].reset_index(drop=True)
#
#     x = df["time"]
#     y_true = df["swh_true"].to_numpy()
#     y_pred = df["swh_pred"].to_numpy()
#
#     plt.figure(figsize=(12, 5))
#     plt.plot(x, y_true, "o", color="red", markersize=3, label="True (SWH)")
#     plt.plot(x, y_pred, "-", color="blue", linewidth=1.5, label="Pred (SWH)")
#
#     plt.xlabel("Time")
#     plt.ylabel("Significant Wave Height (SWH)")
#     title = "SWH: True vs Pred"
#     if "seq_len" in meta:
#         title += f"  (seq_len={meta['seq_len']})"
#     plt.title(title)
#
#     rmse = metrics.get("RMSE", float("nan"))
#     mae = metrics.get("MAE", float("nan"))
#     r2 = metrics.get("R2", float("nan"))
#     text = f"RMSE = {rmse:.4f}\nMAE  = {mae:.4f}\nR²   = {r2:.4f}"
#     plt.gca().text(
#         0.02, 0.98, text,
#         transform=plt.gca().transAxes,
#         verticalalignment="top",
#         bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
#     )
#
#     plt.legend()
#     plt.tight_layout()
#
#     if out_png:
#         plt.savefig(out_png, dpi=200)
#         print(f"Saved plot to: {out_png}")
#     else:
#         plt.show()
#
#
# if __name__ == "__main__":
#     plot_pred_json(JSON_PATH, OUT_PNG, MAX_POINTS)

import json
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time


# ---- 生成时间字符串 ----
readable_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())

# =========================
# ✅ 你在这里改参数即可（位置不变）
# =========================
JSON_PATH = r"data\outputs_predict_test\test_predictions_20251216_020649.json"
OUT_PNG = rf"data\outputs_predict_test\true_vs_pred_{readable_time}.png"  # 设为 None 则直接弹窗显示
MAX_POINTS = None  # e.g. 2000；None 表示不抽样
# =========================


@dataclass(frozen=True)
class PlotConfig:
    json_path: str
    out_png: Optional[str] = None
    max_points: Optional[int] = None

    @staticmethod
    def from_globals(g: dict) -> "PlotConfig":
        return PlotConfig(
            json_path=g["JSON_PATH"],
            out_png=g.get("OUT_PNG", None),
            max_points=g.get("MAX_POINTS", None),
        )


def run_plot(cfg: Optional[PlotConfig] = None):
    if cfg is None:
        cfg = PlotConfig.from_globals(globals())

    with open(cfg.json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    df = pd.DataFrame(obj["data"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    if cfg.max_points is not None and len(df) > cfg.max_points:
        idx = np.linspace(0, len(df) - 1, cfg.max_points).astype(int)
        df = df.iloc[idx].reset_index(drop=True)

    metrics = obj.get("metrics", {})
    meta = obj.get("meta", {})

    x = df["time"]
    y_true = df["swh_true"].to_numpy()
    y_pred = df["swh_pred"].to_numpy()

    plt.figure(figsize=(12, 5))
    plt.plot(x, y_true, "o", color="red", markersize=3, label="True (SWH)")
    plt.plot(x, y_pred, "-", color="blue", linewidth=1.5, label="Pred (SWH)")

    plt.xlabel("Time")
    plt.ylabel("Significant Wave Height (SWH)")
    title = "SWH: True vs Pred"
    if "seq_len" in meta:
        title += f"  (seq_len={meta['seq_len']})"
    plt.title(title)

    rmse = metrics.get("RMSE", float("nan"))
    mae = metrics.get("MAE", float("nan"))
    r2 = metrics.get("R2", float("nan"))
    text = f"RMSE = {rmse:.4f}\nMAE  = {mae:.4f}\nR²   = {r2:.4f}"
    plt.gca().text(
        0.02, 0.98, text,
        transform=plt.gca().transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
    )

    plt.legend()
    plt.tight_layout()

    if cfg.out_png:
        plt.savefig(cfg.out_png, dpi=200)
        print(f"Saved plot to: {cfg.out_png}")
    else:
        plt.show()


def main():
    run_plot()


if __name__ == "__main__":
    main()

