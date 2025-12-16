import argparse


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
    pass
    # print(torch.cuda.is_available())

    # run_train()

    # args = parse_args()
    # cfg = TrainConfig(
    #     seq_len=args.seq_len,
    #     batch_size=args.batch_size,
    #     epochs=args.epochs,
    #     lr=args.lr,
    #     hidden_size=args.hidden_size,
    #     num_layers=args.num_layers,
    #     dropout=args.dropout,
    #     grad_clip=args.grad_clip,
    #     seed=args.seed,
    # )
    # train_csv = "data/point_timeseries_24All.csv"
    # test_csv = "data/point_timeseries_25Feb.csv"
    # # train_and_log(args.train_csv, args.test_csv, args.out_dir, cfg)
    # train_and_log(train_csv, test_csv, args.out_dir, cfg)



