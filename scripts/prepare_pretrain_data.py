"""Mã hóa dữ liệu huấn luyện nền thành dãy token liền mạch (uint16) để đọc nhanh bằng memmap.

Nguồn (đúng cột Hướng C của đề):
  - Open-R1 tập default: đề bài + lời giải ngắn nhất đúng của mỗi bài
  - GSM8K train: câu hỏi + lời giải, lặp --gsm8k-repeat lần; KHÔNG gồm 500 bài dev
    (llm.data.gsm8k_dev_indices) dùng để chọn checkpoint sau này
Các văn bản được nối với nhau, ngăn cách bằng <eos>. Cứ --val-every văn bản Open-R1
thì lấy 1 văn bản cho tập val (không dùng để huấn luyện).

Ví dụ (Kaggle, cần Internet, không cần GPU):
  python scripts/prepare_pretrain_data.py --tokenizer tokenizer.json --out data/pretrain
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.data import gsm8k_dev_indices, gsm8k_text, openr1_text, pick_generation
from llm.tokenizer import Tokenizer

OPENR1_ID, OPENR1_CONFIG, GSM8K_ID = "open-r1/OpenR1-Math-220k", "default", "openai/gsm8k"
_TOK = None


def _init_worker(path):
    global _TOK
    _TOK = Tokenizer.load(path)


def _encode(text):
    ids = _TOK.encode(text, allow_special=True)
    ids.append(_TOK.token_id("<eos>"))
    return np.asarray(ids, dtype=np.uint16)


def iter_openr1_texts(rows, max_chars=None):
    for row in rows:
        gen, _ = pick_generation(row)
        if gen is None:
            continue
        text = openr1_text(row, gen)
        if max_chars and len(text) > max_chars:
            continue
        yield text


class BinWriter:
    def __init__(self, path):
        self.f = open(path, "wb")
        self.n_tokens = 0
        self.n_docs = 0

    def write(self, arr):
        arr.tofile(self.f)
        self.n_tokens += len(arr)
        self.n_docs += 1

    def close(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--out", default="data/pretrain")
    ap.add_argument("--gsm8k-repeat", type=int, default=5)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--openr1-max-chars", type=int, default=None,
                    help="bỏ các văn bản Open-R1 dài hơn ngưỡng này (mặc định: giữ hết)")
    ap.add_argument("--max-openr1-docs", type=int, default=None, help="giới hạn số văn bản (để chạy thử)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    from datasets import load_dataset
    tok = Tokenizer.load(args.tokenizer)
    assert tok.vocab_size <= 65536, "uint16 chỉ chứa được vocab tối đa 65.536"
    os.makedirs(args.out, exist_ok=True)
    train = BinWriter(os.path.join(args.out, "train.bin"))
    val = BinWriter(os.path.join(args.out, "val.bin"))
    t0 = time.time()

    stream = load_dataset(OPENR1_ID, OPENR1_CONFIG, split="train", streaming=True)
    texts = iter_openr1_texts(stream, args.openr1_max_chars)
    n_openr1, n_openr1_tokens = 0, 0
    with Pool(args.workers, initializer=_init_worker, initargs=(args.tokenizer,)) as pool:
        for i, arr in enumerate(pool.imap(_encode, texts, chunksize=32)):
            (val if i % args.val_every == args.val_every - 1 else train).write(arr)
            n_openr1 += 1
            n_openr1_tokens += len(arr)
            if n_openr1 % 10000 == 0:
                print(f"  Open-R1: {n_openr1:,} văn bản, {n_openr1_tokens / 1e6:.1f} triệu token, "
                      f"{time.time() - t0:.0f} giây", flush=True)
            if args.max_openr1_docs and n_openr1 >= args.max_openr1_docs:
                break

        gsm = load_dataset(GSM8K_ID, "main")["train"]
        dev = gsm8k_dev_indices(len(gsm))
        gsm_arrays = pool.map(_encode, [gsm8k_text(r) for i, r in enumerate(gsm) if i not in dev],
                              chunksize=64)
    rng = np.random.default_rng(0)
    n_gsm_tokens = 0
    for _ in range(args.gsm8k_repeat):
        for j in rng.permutation(len(gsm_arrays)):
            train.write(gsm_arrays[j])
            n_gsm_tokens += len(gsm_arrays[j])
    train.close()
    val.close()

    meta = {"tokenizer": os.path.abspath(args.tokenizer), "vocab_size": tok.vocab_size,
            "dtype": "uint16", "eos_id": tok.token_id("<eos>"),
            "train_tokens": train.n_tokens, "val_tokens": val.n_tokens,
            "train_docs": train.n_docs, "val_docs": val.n_docs,
            "openr1_docs": n_openr1, "openr1_tokens": n_openr1_tokens,
            "gsm8k_docs": len(gsm_arrays), "gsm8k_dev_excluded": len(dev), "gsm8k_repeat": args.gsm8k_repeat,
            "gsm8k_tokens_written": n_gsm_tokens, "args": vars(args),
            "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
