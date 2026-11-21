"""Tinh chỉnh có giám sát (SFT) mô hình nền trên GSM8K theo định dạng chuỗi tư duy.

Mỗi mẫu: "Question: ...\nAnswer: <think>lời giải từng bước</think> The answer is N.<eos>"
Loss chỉ tính trên phần câu trả lời. 500 bài dev (llm.data.gsm8k_dev_indices) không dùng
để huấn luyện. Cứ --eval-every-epochs epoch, đo NLL của lời giải chuẩn trên 500 bài dev và độ
chính xác greedy (có máy tính) trên --dev-size bài dev, rồi chọn checkpoint theo --select:
  acc_smooth (mặc định): độ chính xác dev trung bình trượt 3 lần đo liền kề, lấy lần sớm nhất nếu
              bằng nhau (bớt nhiễu khi chọn 1 trong 10 checkpoint chỉ dựa vào vài chục bài đúng)
  acc       : độ chính xác dev cao nhất
  nll       : NLL dev thấp nhất. Đây là tiêu chí ban đầu của đồ án; thực nghiệm cho thấy NLL dev
              tăng lại từ epoch 2-6 trong khi độ chính xác vẫn tăng đến epoch 16-20, nên bỏ.
--no-cot: thí nghiệm đối chứng, câu trả lời chỉ có "The answer is N." (không có chuỗi tư duy).

Ví dụ (Kaggle, GPU T4):
  python scripts/sft.py --base runs/pretrain/ckpt_best.pt --out runs/sft --epochs 20
"""
import argparse
import contextlib
import csv
import json
import math
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.calculator import Calculator
from llm.data import gsm8k_dev_indices
from llm.evaluation import extract_answer, gold_answer
from llm.generate import generate_batch
from llm.gsm8k import IGNORE, encode_example, encode_prompt, response_nll
from llm.tokenizer import Tokenizer
from llm.train_utils import cosine_lr, load_model, make_optimizer, save_checkpoint


def load_gsm8k():
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    train = list(ds["train"])
    dev_idx = sorted(gsm8k_dev_indices(len(train)))
    dev_set = set(dev_idx)
    return [r for i, r in enumerate(train) if i not in dev_set], [train[i] for i in dev_idx], list(ds["test"])


def make_batches(examples, batch_size, pad_id, rng):
    """Xáo trộn rồi gom các mẫu có độ dài gần nhau vào cùng batch để ít phải đệm."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    chunks = [order[i:i + batch_size * 50] for i in range(0, len(order), batch_size * 50)]
    batches = []
    for ch in chunks:
        ch.sort(key=lambda i: len(examples[i][0]))
        batches += [ch[i:i + batch_size] for i in range(0, len(ch), batch_size)]
    rng.shuffle(batches)
    for b in batches:
        L = max(len(examples[i][0]) for i in b)
        x = [examples[i][0] + [pad_id] * (L - len(examples[i][0])) for i in b]
        y = [examples[i][1] + [IGNORE] * (L - len(examples[i][1])) for i in b]
        yield torch.tensor(x), torch.tensor(y)


@torch.no_grad()
def evaluate_greedy(model, tok, rows, max_new_tokens, autocast, batch=64, calculator=False, cot=True):
    """Độ chính xác greedy trên `rows`; trả về (accuracy, vài câu trả lời mẫu)."""
    model.eval()
    eos = tok.token_id("<eos>")
    correct, samples = 0, []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        prompts = [encode_prompt(tok, r["question"]) for r in chunk]
        force = Calculator(tok).force_fn() if calculator else None
        with autocast():
            outs = generate_batch(model, prompts, max_new_tokens, stop_ids=[eos], force_fn=force)
        for r, o in zip(chunk, outs):
            text = tok.decode(o["tokens"]).replace("<eos>", "")
            ok = extract_answer(text, strict=True, require_think=cot) == gold_answer(r["answer"])
            correct += ok
            if len(samples) < 3:
                samples.append(text)
    model.train()
    return correct / max(len(rows), 1), samples


def smoothed(values, window=3):
    """Trung bình trượt cửa sổ `window` đặt giữa; ở hai đầu chỉ lấy các giá trị có sẵn."""
    h = window // 2
    return [sum(values[max(0, i - h):i + h + 1]) / len(values[max(0, i - h):i + h + 1]) for i in range(len(values))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="checkpoint mô hình nền")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every-epochs", type=float, default=2.0)
    ap.add_argument("--dev-size", type=int, default=500, help="số bài dev đo độ chính xác greedy")
    ap.add_argument("--select", choices=["acc_smooth", "acc", "nll"], default="acc_smooth",
                    help="tiêu chí chọn checkpoint")
    ap.add_argument("--no-dev-calculator", action="store_true", help="đo độ chính xác dev không dùng máy tính")
    ap.add_argument("--no-cot", action="store_true", help="đối chứng: bỏ chuỗi tư duy khỏi câu trả lời")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="mặc định: phân vị 99 độ dài câu trả lời + 32")
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--time-limit-hours", type=float, default=11.0)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = args.precision == "fp16" and device.type == "cuda"
    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if use_fp16 else contextlib.nullcontext
    os.makedirs(args.out, exist_ok=True)

    tok = Tokenizer.load(args.tokenizer)
    model, base_ck = load_model(args.base, device)
    model.cfg.dropout = args.dropout
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = args.dropout
    cot = not args.no_cot
    train_rows, dev_all, _ = load_gsm8k()
    dev_rows = dev_all[:args.dev_size]
    examples = [encode_example(tok, r["question"], r["answer"], cot) for r in train_rows]
    too_long = [e for e in examples if len(e[0]) > model.cfg.block_size]
    examples = [e for e in examples if len(e[0]) <= model.cfg.block_size]
    resp_lens = sorted(sum(l != IGNORE for l in e[1]) for e in examples)
    p99 = resp_lens[int(0.99 * (len(resp_lens) - 1))]
    max_new = args.max_new_tokens or p99 + 32
    steps_per_epoch = math.ceil(len(examples) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    eval_every = max(1, int(steps_per_epoch * args.eval_every_epochs))
    print(f"{len(examples):,} mẫu train (bỏ {len(too_long)} mẫu quá dài), {len(dev_rows)} bài dev | "
          f"độ dài câu trả lời p50 {resp_lens[len(resp_lens) // 2]}, p99 {p99} token -> sinh tối đa {max_new} | "
          f"{steps_per_epoch} bước/epoch, {total_steps} bước", flush=True)

    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({**vars(args), "max_new_tokens_used": max_new, "total_steps": total_steps,
                   "base_step": base_ck.get("step")}, f, indent=2)
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(args.out, "tb"))
    except ImportError:
        pass
    log_f = open(os.path.join(args.out, "log.csv"), "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["step", "epoch", "train_loss", "dev_nll", "dev_acc", "lr", "elapsed_s"])

    pad = tok.token_id("<pad>")
    step, best_score, best_acc, t0 = 0, -math.inf, 0.0, time.time()
    history = []

    def dev_eval():
        nll = sum(response_nll(model, tok, dev_all, autocast, cot)) / len(dev_all)
        acc, samples = evaluate_greedy(model, tok, dev_rows, max_new, autocast, cot=cot,
                                       calculator=not args.no_dev_calculator)
        return nll, acc, samples

    nll, acc, samples = dev_eval()
    print(f"Trước SFT: dev NLL {nll:.4f} | dev acc {acc:.3f}", flush=True)
    log.writerow([0, 0, "", f"{nll:.5f}", f"{acc:.4f}", "", 0])
    model.train()
    done = False
    for epoch in range(args.epochs):
        run_loss, n = 0.0, 0
        for x, y in make_batches(examples, args.batch_size, pad, rng):
            x, y = x.to(device), y.to(device)
            lr = cosine_lr(step, args.lr, args.min_lr, args.warmup_steps, total_steps)
            for g in optimizer.param_groups:
                g["lr"] = lr
            with autocast():
                _, loss = model(x[:, :-1], targets=y[:, 1:])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            run_loss += loss.item()
            n += 1
            if step % 50 == 0:
                print(f"bước {step}/{total_steps} | epoch {epoch + 1} | loss {run_loss / n:.4f} | lr {lr:.2e}", flush=True)
                if writer:
                    writer.add_scalar("sft/train_loss", run_loss / n, step)
                    writer.add_scalar("sft/lr", lr, step)
            if step % eval_every == 0 or step == total_steps:
                nll, acc, samples = dev_eval()
                elapsed = time.time() - t0
                print(f"== bước {step} | epoch {epoch + 1} | dev NLL {nll:.4f} | dev acc {acc:.3f} | "
                      f"{elapsed / 60:.1f} phút", flush=True)
                print("   mẫu:", repr(samples[0][:300]), flush=True)
                log.writerow([step, epoch + 1, f"{run_loss / max(n, 1):.5f}", f"{nll:.5f}", f"{acc:.4f}",
                              f"{lr:.3e}", f"{elapsed:.0f}"])
                log_f.flush()
                if writer:
                    writer.add_scalar("sft/dev_nll", nll, step)
                    writer.add_scalar("sft/dev_acc", acc, step)
                history.append({"step": step, "epoch": epoch + 1, "dev_nll": nll, "dev_acc": acc})
                if args.select == "acc_smooth":
                    # giữ mọi checkpoint đã đo, chọn ở cuối khi có đủ lần đo hai bên
                    save_checkpoint(os.path.join(args.out, f"ckpt_step{step}.pt"), model, step=step, epoch=epoch + 1,
                                    dev_acc=acc, dev_nll=nll, max_new_tokens=max_new, cot=cot)
                else:
                    score = -nll if args.select == "nll" else acc
                    if score > best_score:
                        best_score, best_acc = score, acc
                        save_checkpoint(os.path.join(args.out, "ckpt_best.pt"), model, step=step, epoch=epoch + 1,
                                        dev_acc=acc, dev_nll=nll, max_new_tokens=max_new, cot=cot)
                        print(f"   -> lưu ckpt_best (theo {args.select})", flush=True)
            if time.time() - t0 > args.time_limit_hours * 3600:
                done = True
                break
        if done:
            print("Hết thời gian cho phép", flush=True)
            break
    save_checkpoint(os.path.join(args.out, "ckpt_last.pt"), model, step=step, max_new_tokens=max_new, cot=cot)
    log_f.close()
    if args.select == "acc_smooth" and history:
        sm = smoothed([h["dev_acc"] for h in history])
        i = max(range(len(history)), key=lambda j: (sm[j], -j))       # lần đo sớm nhất nếu bằng nhau
        chosen = history[i]
        os.replace(os.path.join(args.out, f"ckpt_step{chosen['step']}.pt"), os.path.join(args.out, "ckpt_best.pt"))
        for h in history:
            path = os.path.join(args.out, f"ckpt_step{h['step']}.pt")
            if os.path.exists(path):
                os.remove(path)
        best_acc, best_score = chosen["dev_acc"], sm[i]
        with open(os.path.join(args.out, "selection.json"), "w") as f:
            json.dump({"rule": "acc_smooth", "chosen": chosen, "smoothed_acc": sm, "history": history}, f, indent=1)
        print(f"Chọn checkpoint epoch {chosen['epoch']} (bước {chosen['step']}): độ chính xác dev trung bình trượt "
              f"{sm[i]:.3f}, tại chỗ {chosen['dev_acc']:.3f}", flush=True)
    print(f"Xong. ckpt_best: tiêu chí {args.select} = {abs(best_score):.4f}, dev acc {best_acc:.3f}", flush=True)


if __name__ == "__main__":
    main()
