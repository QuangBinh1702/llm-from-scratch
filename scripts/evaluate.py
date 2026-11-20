"""Sinh câu trả lời cho GSM8K: 1 lời giải greedy + N mẫu (nhiệt độ T) cho mỗi bài.

Kết quả thô được ghi ra JSONL (mỗi bài một dòng) để scripts/analyze_eval.py tính
Greedy, Majority Voting, Best-of-N, Pass@k và phân tích lỗi mà không phải sinh lại.
Chạy tiếp được nếu bị ngắt: các bài đã có trong file sẽ được bỏ qua.

Ví dụ (Kaggle, GPU T4):
  python scripts/evaluate.py --ckpt runs/sft/ckpt_best.pt --split test --n-samples 20 \
      --temperature 0.7 --out results/test_t0.7.jsonl
  thêm --calculator để máy tính điền kết quả các phép tính <<...>>
  --prompt-format base: chấm mô hình nền chưa SFT (prompt "câu hỏi\n", đáp án sau '####')

Đáp án chính dùng cách trích nghiêm ("The answer is N"); cách trích dễ dãi (số cuối cùng)
được lưu kèm trong trường answer_lenient để so sánh. Với mô hình SFT, file còn lưu gold_nll:
NLL trung bình mỗi token của lời giải chuẩn (teacher forcing), một chỉ số liên tục.
"""
import argparse
import contextlib
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.calculator import Calculator
from llm.data import gsm8k_dev_indices
from llm.evaluation import arithmetic_check, extract_answer, extract_answer_base, gold_answer
from llm.generate import generate_batch
from llm.gsm8k import encode_base_prompt, encode_prompt, response_nll
from llm.tokenizer import Tokenizer
from llm.train_utils import load_model


def load_split(split):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")
    if split == "test":
        return list(ds["test"])
    train = list(ds["train"])
    return [train[i] for i in sorted(gsm8k_dev_indices(len(train)))]


def summarize(tok, out, gold, mode="cot"):
    """Thông tin cần cho phân tích, rút ra từ một lời giải sinh ra."""
    ids = out["tokens"]
    text = tok.decode(ids).replace("<eos>", "")
    think_open, think_close = tok.token_id("<think>"), tok.token_id("</think>")
    think_len = None
    if think_open in ids and think_close in ids and ids.index(think_close) > ids.index(think_open):
        think_len = ids.index(think_close) - ids.index(think_open) - 1
    checked, wrong = arithmetic_check(text)
    if mode == "base":
        ans = lenient = extract_answer_base(text)
    else:
        ans = extract_answer(text, strict=True, require_think=(mode == "cot"))
        lenient = extract_answer(text, strict=False, require_think=(mode == "cot"))
    return {"text": text, "answer": ans, "answer_lenient": lenient,
            "correct": ans is not None and ans == gold, "correct_lenient": lenient is not None and lenient == gold,
            "n_tokens": len(ids), "think_tokens": think_len, "mean_logprob": round(out["mean_logprob"], 5),
            "stopped": out["stopped"], "calc_checked": checked, "calc_wrong": wrong,
            "n_forced": out["n_forced"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N bài đầu (để thử)")
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="mặc định: giá trị lưu trong checkpoint SFT")
    ap.add_argument("--calculator", action="store_true")
    ap.add_argument("--questions-per-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-format", choices=["sft", "base"], default="sft")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if device.type == "cuda" else contextlib.nullcontext
    tok = Tokenizer.load(args.tokenizer)
    model, ck = load_model(args.ckpt, device)
    model.eval()
    max_new = args.max_new_tokens or ck.get("max_new_tokens") or 400
    base = args.prompt_format == "base"
    mode = "base" if base else ("cot" if ck.get("cot", True) else "nocot")
    rows = load_split(args.split)[:args.limit]
    eos = tok.token_id("<eos>")
    gen = torch.Generator(device=device).manual_seed(args.seed)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    todo = [(i, r) for i, r in enumerate(rows) if i not in done]
    print(f"{len(rows)} bài ({len(done)} đã có) | chế độ {mode} | {args.n_samples} mẫu, T={args.temperature} | "
          f"máy tính: {'bật' if args.calculator else 'tắt'} | sinh tối đa {max_new} token", flush=True)

    t0, n_greedy_ok, n_seen = time.time(), 0, 0
    with open(args.out, "a", encoding="utf-8") as f:
        for c in range(0, len(todo), args.questions_per_batch):
            chunk = todo[c:c + args.questions_per_batch]
            prompts = [(encode_base_prompt if base else encode_prompt)(tok, r["question"]) for _, r in chunk]
            nlls = [None] * len(chunk) if base else response_nll(model, tok, [r for _, r in chunk], autocast,
                                                                  cot=(mode == "cot"))
            golds = [gold_answer(r["answer"]) for _, r in chunk]
            with autocast():
                greedy = generate_batch(model, prompts, max_new, stop_ids=[eos],
                                        force_fn=Calculator(tok).force_fn() if args.calculator else None)
                samples = []
                if args.n_samples > 0:
                    rep = [p for p in prompts for _ in range(args.n_samples)]
                    samples = generate_batch(model, rep, max_new, temperature=args.temperature,
                                             top_k=args.top_k, stop_ids=[eos], generator=gen,
                                             force_fn=Calculator(tok).force_fn() if args.calculator else None)
            for j, (i, r) in enumerate(chunk):
                g = summarize(tok, greedy[j], golds[j], mode)
                ss = [summarize(tok, s, golds[j], mode) for s in samples[j * args.n_samples:(j + 1) * args.n_samples]]
                f.write(json.dumps({"id": i, "question": r["question"], "gold": golds[j],
                                    "reference": r["answer"], "greedy": g, "samples": ss,
                                    "gold_nll": None if nlls[j] is None else round(nlls[j], 5), "mode": mode,
                                    "temperature": args.temperature, "calculator": args.calculator},
                                   ensure_ascii=False) + "\n")
                n_greedy_ok += g["correct"]
                n_seen += 1
            f.flush()
            el = time.time() - t0
            print(f"  {len(done) + n_seen}/{len(rows)} bài | greedy đúng {n_greedy_ok}/{n_seen} "
                  f"({100 * n_greedy_ok / n_seen:.1f}%) | {el / 60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
