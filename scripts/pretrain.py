"""Huấn luyện nền mô hình từ khởi tạo ngẫu nhiên: dự đoán token kế tiếp trên dữ liệu đã mã hóa.

Ví dụ (Kaggle, GPU T4):
  python scripts/pretrain.py --data data/pretrain --out runs/pretrain --max-tokens 300e6
Chạy tiếp từ checkpoint cuối (khi phiên bị ngắt):
  python scripts/pretrain.py ... --resume runs/pretrain/ckpt_last.pt
Ghi log ra TensorBoard (runs/pretrain/tb) và CSV (runs/pretrain/log.csv).
"""
import argparse
import contextlib
import csv
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.generate import generate
from llm.model import GPT, ModelConfig
from llm.tokenizer import Tokenizer
from llm.train_utils import TokenStream, cosine_lr, load_model, make_optimizer, save_checkpoint


@torch.no_grad()
def evaluate(model, stream, iters, batch_size, device, autocast):
    model.eval()
    losses = []
    for _ in range(iters):
        x, y = stream.batch(batch_size, device)
        with autocast():
            _, loss = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/pretrain")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out", default="runs/pretrain")
    ap.add_argument("--resume", default=None)
    # kiến trúc
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--ffn-hidden", type=int, default=1024)
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.0)
    # tối ưu
    ap.add_argument("--batch-size", type=int, default=16, help="số chuỗi mỗi lần forward")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-tokens", type=float, default=300e6, help="tổng số token huấn luyện")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--compile", action="store_true", help="dùng torch.compile (nhanh hơn, khởi động lâu)")
    # ghi log
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--log-interval", type=int, default=20)
    ap.add_argument("--save-interval", type=int, default=500)
    ap.add_argument("--save-minutes", type=float, default=20.0, help="lưu checkpoint ít nhất mỗi N phút")
    ap.add_argument("--time-limit-hours", type=float, default=11.0,
                    help="dừng và lưu checkpoint trước giới hạn 12 giờ của Kaggle")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = args.precision == "fp16" and device.type == "cuda"
    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_fp16 else contextlib.nullcontext
    os.makedirs(args.out, exist_ok=True)

    tok = Tokenizer.load(args.tokenizer)
    if args.resume:
        model, ck = load_model(args.resume, device)
        cfg = model.cfg
    else:
        cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.n_layers,
                          n_heads=args.n_heads, ffn_hidden=args.ffn_hidden,
                          block_size=args.block_size, dropout=args.dropout)
        model, ck = GPT(cfg).to(device), None
    train = TokenStream(os.path.join(args.data, "train.bin"), cfg.block_size, seed=args.seed)
    val = TokenStream(os.path.join(args.data, "val.bin"), cfg.block_size, seed=args.seed + 1)

    tokens_per_step = args.batch_size * args.grad_accum * cfg.block_size
    total_steps = math.ceil(args.max_tokens / tokens_per_step)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    step, best_val = 0, float("inf")
    if ck is not None:
        optimizer.load_state_dict(ck["optimizer"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        step, best_val = ck["step"], ck.get("best_val", float("inf"))
    fwd = torch.compile(model) if args.compile else model

    print(f"{model.num_params():,} tham số | {len(train):,} token train, {len(val):,} token val | "
          f"{tokens_per_step:,} token/bước | {total_steps:,} bước | bắt đầu từ bước {step}", flush=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({**vars(args), "model_config": cfg.to_dict(), "total_steps": total_steps}, f, indent=2)
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(args.out, "tb"))
    except ImportError:
        print("Không có tensorboard, chỉ ghi log CSV")
    log_f = open(os.path.join(args.out, "log.csv"), "a", newline="")
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(["step", "tokens", "train_loss", "val_loss", "lr", "grad_norm", "tok_per_s", "elapsed_s"])

    def checkpoint(name):
        save_checkpoint(os.path.join(args.out, name), model, optimizer, scaler, step=step,
                        best_val=best_val, tokens=step * tokens_per_step, args=vars(args))

    t_start = t_log = t_saved = time.time()
    model.train()
    while step < total_steps:
        lr = cosine_lr(step, args.lr, args.min_lr, args.warmup_steps, total_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            x, y = train.batch(args.batch_size, device)
            with autocast():
                _, loss = fwd(x, targets=y)
            scaler.scale(loss / args.grad_accum).backward()
            loss_acc += loss.item() / args.grad_accum
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        val_loss = None
        if step % args.eval_interval == 0 or step == total_steps:
            val_loss = evaluate(model, val, args.eval_iters, args.batch_size, device, autocast)
            if val_loss < best_val:
                best_val = val_loss
                checkpoint("ckpt_best.pt")
            prompt = tok.encode("Question: Tom has 3 apples and buys 5 more. How many apples does he have?\n")
            with autocast():
                sample = generate(model, prompt, 60, temperature=0.0)[0]["tokens"]
            print(f"  [mẫu] {tok.decode(sample)!r}", flush=True)
            model.train()
        if step % args.log_interval == 0 or val_loss is not None:
            now = time.time()
            tps = args.log_interval * tokens_per_step / max(now - t_log, 1e-9) if step % args.log_interval == 0 else 0
            t_log = now
            elapsed = now - t_start
            mem = f" | VRAM đỉnh {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""
            print(f"bước {step:6d}/{total_steps} | loss {loss_acc:.4f}"
                  + (f" | val {val_loss:.4f}" if val_loss is not None else "")
                  + f" | lr {lr:.2e} | grad {grad_norm:.2f} | {tps:,.0f} token/s{mem} | {elapsed / 60:.1f} phút", flush=True)
            log.writerow([step, step * tokens_per_step, f"{loss_acc:.5f}",
                          "" if val_loss is None else f"{val_loss:.5f}", f"{lr:.3e}", f"{grad_norm:.3f}",
                          f"{tps:.0f}", f"{elapsed:.0f}"])
            log_f.flush()
            if writer:
                writer.add_scalar("loss/train", loss_acc, step)
                writer.add_scalar("lr", lr, step)
                writer.add_scalar("grad_norm", grad_norm, step)
                if val_loss is not None:
                    writer.add_scalar("loss/val", val_loss, step)
        if not math.isfinite(loss_acc):
            raise RuntimeError(f"Loss không hữu hạn ở bước {step}")
        if step % args.save_interval == 0 or time.time() - t_saved > args.save_minutes * 60:
            checkpoint("ckpt_last.pt")
            t_saved = time.time()
        if time.time() - t_start > args.time_limit_hours * 3600:
            print("Hết thời gian cho phép, lưu checkpoint và dừng", flush=True)
            break
    checkpoint("ckpt_last.pt")
    log_f.close()
    if writer:
        writer.close()
    print(f"Xong ở bước {step}, val loss tốt nhất {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
