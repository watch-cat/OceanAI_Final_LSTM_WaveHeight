import os
import re
import json
import time
from dataclasses import replace
from itertools import product
import pandas as pd

import train_lstm_point as tr


# ---- 生成时间字符串 ----
readable_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())

# =========================
# 路径与搜索空间参数
# =========================
ROOT_OUT_DIR = rf"data\lstm_point_gridsearch_{readable_time}"   # 新实验总输出文件夹
# ROOT_OUT_DIR = rf"data\lstm_point_gridsearch"   # 新实验总输出文件夹
TRAIN_CSV_PATH = r"data\point_timeseries_24All.csv"
TEST_CSV_PATH  = r"data\point_timeseries_25Feb.csv"
RUN_MODE = "crop_batch"

# 固定轮次
EPOCHS_FIXED = 70

# 网格搜索空间
# SEQ_LEN_LIST     = [24, 48, 72]
SEQ_LEN_LIST     = [12, 24]
BATCH_SIZE_LIST  = [32, 64]
# LR_LIST          = [1e-3, 5e-4]
LR_LIST          = [5e-4]
# HIDDEN_SIZE_LIST = [64, 128]
HIDDEN_SIZE_LIST = [64]
NUM_LAYERS_LIST  = [1, 2]
# NUM_LAYERS_LIST  = [2]
# DROPOUT_LIST     = [0.0, 0.1, 0.2]
DROPOUT_LIST     = [0.1]
GRAD_CLIP_LIST   = [1.0]

# 是否生成汇总表（每个组合一行）
WRITE_SUMMARY_CSV = True
SUMMARY_CSV_PATH = os.path.join(ROOT_OUT_DIR, "grid_summary.csv")
# =========================


def safe_tag(s: str) -> str:
    """把 tag 里可能出现的非法字符替换成 '_'，避免 Windows 路径问题。"""
    s = s.replace('.', 'p')
    s = re.sub(r"[^0-9A-Za-z_\-]+", "_", s)
    return s



def read_best_from_metrics_json(metrics_path: str):
    """
    兼容两种 metrics.json 结构：
    1) 旧：list[{"epoch":..., "test":{...}, ...}]
    2) 新：{"meta":..., "history":[...]}
    取 test_RMSE 最小的 epoch 作为 best，返回 best 指标 dict。
    """
    with open(metrics_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "history" in obj:
        hist = obj["history"]
    elif isinstance(obj, list):
        hist = obj
    else:
        raise ValueError(f"Unknown metrics format in {metrics_path}")

    best = None
    best_rmse = float("inf")
    for row in hist:
        test = row.get("test", {})
        rmse = test.get("RMSE", None)
        if rmse is None:
            continue
        if rmse < best_rmse:
            best_rmse = rmse
            best = row

    if best is None:
        return None

    return {
        "best_epoch": best.get("epoch"),
        "test_RMSE": best["test"]["RMSE"],
        "test_MAE": best["test"]["MAE"],
        "test_R2": best["test"]["R2"],
        "train_RMSE": best["train"]["RMSE"],
        "train_MAE": best["train"]["MAE"],
        "train_R2": best["train"]["R2"],
    }


def main():
    os.makedirs(ROOT_OUT_DIR, exist_ok=True)

    # 读取训练脚本中的默认配置（来自它自己的顶部变量区）
    default_cfg = tr.TrainConfig.from_globals(tr.__dict__)
    default_paths = tr.TrainPaths.from_globals(tr.__dict__)

    # 固定不变的部分（轮次固定 + 其它默认不变）
    base_cfg = replace(default_cfg, epochs=EPOCHS_FIXED)

    # 固定不变的路径部分
    base_paths = replace(
        default_paths,
        train_csv=TRAIN_CSV_PATH,
        test_csv=TEST_CSV_PATH,
        out_dir=ROOT_OUT_DIR,
        run_mode=RUN_MODE
    )

    # 组合遍历
    grid = list(product(
        SEQ_LEN_LIST,
        BATCH_SIZE_LIST,
        LR_LIST,
        HIDDEN_SIZE_LIST,
        NUM_LAYERS_LIST,
        DROPOUT_LIST,
        GRAD_CLIP_LIST,
    ))

    summary_rows = []
    total = len(grid)
    for idx, (seq_len, batch_size, lr, hidden_size, num_layers, dropout, grad_clip) in enumerate(grid, start=1):
        raw_tag = (
            f"_L{seq_len}"
            f"_B{batch_size}"
            f"_E{EPOCHS_FIXED}"
            f"_LR{lr:g}"
            f"_H{hidden_size}"
            f"_N{num_layers}"
            f"_D{dropout:g}"
            f"_GC{grad_clip:g}"
        )
        tag = safe_tag(raw_tag)

        print("\n" + "=" * 90)
        print(f"[{idx}/{total}] Training tag={tag}")
        print("=" * 90)

        cfg = replace(
            base_cfg,
            seq_len=seq_len,
            batch_size=batch_size,
            lr=lr,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            grad_clip=grad_clip,
        )

        paths = replace(base_paths, tag=tag)

        # ---- 训练（输出会写到 ROOT_OUT_DIR 下，文件名带 tag 后缀）----
        tr.run_train(cfg=cfg, paths=paths)

        # ---- 读取本次训练的 metrics{tag}.json，汇总最佳测试指标 ----
        metrics_path = os.path.join(ROOT_OUT_DIR, f"metrics{tag}.json")
        best = read_best_from_metrics_json(metrics_path)

        if best is None:
            print(f"WARNING: metrics json has no valid test RMSE: {metrics_path}")
            continue

        row = {
            "tag": tag,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "epochs": EPOCHS_FIXED,
            "lr": lr,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "dropout": dropout,
            "grad_clip": grad_clip,
            **best,
            "metrics_path": metrics_path,
            "ckpt_path": os.path.join(ROOT_OUT_DIR, f"best_model{tag}.pt"),
        }
        summary_rows.append(row)

        if WRITE_SUMMARY_CSV:
            pd.DataFrame(summary_rows).to_csv(SUMMARY_CSV_PATH, index=False, encoding="utf-8-sig")
            print(f"Updated summary: {SUMMARY_CSV_PATH}")

    if WRITE_SUMMARY_CSV:
        print("\nDone.")
        print(f"Final summary saved: {SUMMARY_CSV_PATH}")
    else:
        print("\nDone. (Summary CSV disabled)")


if __name__ == "__main__":
    main()
