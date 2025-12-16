import os
from dataclasses import replace

import train_lstm_point as tr
import predict_test as pr
import draw_pred_comparison as pl


# =========================
# ✅ 统一在这里控制路径与实验设置
# =========================
ROOT_OUT_DIR = r"data\lstm_point_span_exp"   # 新文件夹：12次实验都输出到这里
TRAIN_CSV_PATH = r"data\point_timeseries_24All.csv"
TEST_CSV_PATH  = r"data\point_timeseries_25Feb.csv"
RUN_MODE = "crop_batch"

EPOCHS = 50      # 每次实验 50 轮
SEQ_LEN = 24     # 与原始一致
BATCH_SIZE = 64  # 与原始一致
LR = 1e-3        # 与原始一致

# 12个月 -> 1个月
MONTH_LIST = list(range(12, 0, -1))
# =========================


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def main():
    ensure_dir(ROOT_OUT_DIR)

    # 取训练脚本的默认配置（来自你顶部变量区），然后用 replace 覆盖少量字段
    default_cfg = tr.TrainConfig.from_globals(tr.__dict__)
    default_paths = tr.TrainPaths.from_globals(tr.__dict__)

    # 预测/绘图默认配置（同理：来自其顶部变量区）
    default_pred_cfg = pr.PredictConfig.from_globals(pr.__dict__)
    default_plot_cfg = pl.PlotConfig.from_globals(pl.__dict__)

    # 固定不变的训练超参数（“使用和初始相同的参数”）
    base_cfg = replace(
        default_cfg,
        epochs=EPOCHS,
        seq_len=SEQ_LEN,
        batch_size=BATCH_SIZE,
        lr=LR
    )

    for months in MONTH_LIST:
        tag = f"_m{months:02d}"  # 文件后缀标记：_m12 ... _m01

        print("\n" + "=" * 80)
        print(f"[Experiment] Train span = last {months} month(s) | tag = {tag}")
        print("=" * 80)

        # 1) 训练（内部会裁剪训练集为最后 months 个月）
        paths = replace(
            default_paths,
            train_csv=TRAIN_CSV_PATH,
            test_csv=TEST_CSV_PATH,
            out_dir=ROOT_OUT_DIR,
            run_mode=RUN_MODE,
            tag=tag,
            train_months=months,          # ✅ 关键：控制裁剪跨度
            crop_anchor="end",            # 用训练集末尾作为锚点（推荐）
        )
        tr.run_train(cfg=base_cfg, paths=paths)

        # 2) 测试预测导出 JSON（用本次训练得到的 best_model{tag}.pt）
        ckpt_path = os.path.join(ROOT_OUT_DIR, f"best_model{tag}.pt")
        pred_json = os.path.join(ROOT_OUT_DIR, f"test_predictions{tag}.json")

        pred_cfg = replace(
            default_pred_cfg,
            ckpt_path=ckpt_path,
            test_csv_path=TEST_CSV_PATH,
            out_json_path=pred_json,
            batch_size=512,
            device=default_pred_cfg.device,  # 保持默认（cpu/cuda自动）
        )
        pr.run_predict(pred_cfg)

        # 3) 绘图（读本次 pred_json，输出 png）
        out_png = os.path.join(ROOT_OUT_DIR, f"true_vs_pred{tag}.png")
        plot_cfg = replace(
            default_plot_cfg,
            json_path=pred_json,
            out_png=out_png,
            max_points=None,
        )
        pl.run_plot(plot_cfg)

    print("\nAll experiments finished.")
    print(f"Outputs saved in: {ROOT_OUT_DIR}")


if __name__ == "__main__":
    main()
