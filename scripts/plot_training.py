"""Vẽ đường cong huấn luyện từ log.csv và ghi lại thành log TensorBoard.

log.csv do scripts/pretrain.py và scripts/sft.py ghi ra trong thư mục chạy. Khi chạy trên
Kaggle, file log.csv nhỏ nên được sao về kho mã; script này dựng lại biểu đồ PNG và file
sự kiện TensorBoard từ đó (xem bằng `tensorboard --logdir results/tb`).

Ví dụ:
  python scripts/plot_training.py --kind pretrain --csv results/logs/pre_14m.csv results/logs/pre_30m.csv \
      --labels 14M 30M --out results/pretrain_curves --tb results/tb
  python scripts/plot_training.py --kind sft --csv results/logs/sft_14m.csv results/logs/sft_30m.csv \
      --labels 14M 30M --out results/sft_curves --tb results/tb
"""
import argparse
import csv
import os


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    num = lambda v: float(v) if v not in ("", None) else None
    return [{k: num(v) for k, v in r.items()} for r in rows]


def write_tensorboard(rows, kind, logdir):
    from torch.utils.tensorboard import SummaryWriter
    w = SummaryWriter(logdir)
    for r in rows:
        step = int(r["step"])
        if kind == "pretrain":
            for key, tag in (("train_loss", "loss/train"), ("val_loss", "loss/val"), ("lr", "lr"),
                             ("grad_norm", "grad_norm"), ("tok_per_s", "tokens_per_s")):
                if r.get(key) is not None and not (key == "tok_per_s" and r[key] == 0):
                    w.add_scalar(tag, r[key], step)
        else:
            for key, tag in (("train_loss", "sft/train_loss"), ("dev_nll", "sft/dev_nll"), ("dev_acc", "sft/dev_acc"),
                             ("lr", "sft/lr")):
                if r.get(key) is not None:
                    w.add_scalar(tag, r[key], step)
    w.close()


def plot(runs, kind, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ncol = 2 if kind == "pretrain" else 3
    fig, axes = plt.subplots(1, ncol, figsize=(5.5 * ncol, 3.6))
    for label, rows in runs:
        if kind == "pretrain":
            tr = [(r["tokens"] / 1e6, r["train_loss"]) for r in rows if r.get("train_loss") is not None]
            va = [(r["tokens"] / 1e6, r["val_loss"]) for r in rows if r.get("val_loss") is not None]
            line, = axes[0].plot(*zip(*tr), lw=0.8, alpha=0.6, label=f"{label} train")
            axes[0].plot(*zip(*va), "o-", ms=2, color=line.get_color(), label=f"{label} val")
            axes[1].plot([r["tokens"] / 1e6 for r in rows], [r["lr"] for r in rows], label=label)
        else:
            tr = [(r["step"], r["train_loss"]) for r in rows if r.get("train_loss") is not None]
            dv = [(r["epoch"], 100 * r["dev_acc"]) for r in rows if r.get("dev_acc") is not None]
            dn = [(r["epoch"], r["dev_nll"]) for r in rows if r.get("dev_nll") is not None]
            if tr:
                axes[0].plot(*zip(*tr), "o-", ms=3, label=label)
            if dn:
                axes[1].plot(*zip(*dn), "o-", ms=3, label=label)
            axes[2].plot(*zip(*dv), "o-", ms=3, label=label)
    if kind == "pretrain":
        axes[0].set(xlabel="Triệu token", ylabel="Cross-entropy", title="Loss huấn luyện nền")
        axes[0].set_ylim(top=min(axes[0].get_ylim()[1], 4.0))
        axes[1].set(xlabel="Triệu token", ylabel="Learning rate", title="Lịch learning rate")
    else:
        axes[0].set(xlabel="Bước", ylabel="Cross-entropy (phần trả lời)", title="Loss SFT")
        axes[1].set(xlabel="Epoch", ylabel="NLL lời giải chuẩn", title="NLL trên 500 bài dev (chọn checkpoint)")
        axes[2].set(xlabel="Epoch", ylabel="Độ chính xác greedy (%)", title="Độ chính xác greedy trên dev")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["pretrain", "sft"], required=True)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", required=True, help="tiền tố file PNG")
    ap.add_argument("--tb", default=None, help="thư mục gốc ghi log TensorBoard")
    args = ap.parse_args()
    if len(args.csv) != len(args.labels):
        ap.error("--csv và --labels phải cùng số phần tử")
    runs = [(lab, read_csv(p)) for lab, p in zip(args.labels, args.csv)]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plot(runs, args.kind, args.out)
    if args.tb:
        for lab, rows in runs:
            write_tensorboard(rows, args.kind, os.path.join(args.tb, f"{args.kind}_{lab}"))
    print("Đã ghi", args.out + ".png", "và log TensorBoard" if args.tb else "")


if __name__ == "__main__":
    main()
