"""Kiểm tra rò rỉ dữ liệu: câu hỏi GSM8K test có xuất hiện trong dữ liệu huấn luyện Open-R1 không.

Theo cách của GPT-3 (Brown et al., 2020): một câu hỏi test bị coi là trùng nếu có ít nhất một
dãy N từ liên tiếp (mặc định N = 13, sau khi viết thường và bỏ dấu câu) cũng xuất hiện trong
một văn bản huấn luyện. Mặc định chỉ quét đề bài Open-R1 (nơi một câu hỏi bị chép sẽ nằm);
thêm --include-generations để quét cả lời giải (chậm hơn nhiều).

Ví dụ (Kaggle, cần Internet, không cần GPU):
  python scripts/check_contamination.py --out results/contamination.json
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.data import pick_generation

WORD_RE = re.compile(r"[a-z0-9]+")


def words(text):
    return WORD_RE.findall(text.lower())


def ngrams(ws, n):
    return {" ".join(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--include-generations", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from datasets import load_dataset
    test = list(load_dataset("openai/gsm8k", "main")["test"])
    index = {}                                   # n-gram -> các câu hỏi test chứa nó
    for i, r in enumerate(test):
        for g in ngrams(words(r["question"]), args.n):
            index.setdefault(g, set()).add(i)
    print(f"{len(test)} câu hỏi test, {len(index):,} dãy {args.n} từ", flush=True)

    rows = load_dataset("open-r1/OpenR1-Math-220k", "default", split="train")
    hits, examples, t0, n_docs = set(), {}, time.time(), 0
    for row in rows:
        gen, _ = pick_generation(row)
        if gen is None:
            continue                             # bài này không vào dữ liệu huấn luyện
        n_docs += 1
        texts = [row["problem"]] + ([gen] if args.include_generations else [])
        for t in texts:
            for g in ngrams(words(t), args.n):
                for i in index.get(g, ()):
                    if i not in hits:
                        hits.add(i)
                        examples[i] = {"test_question": test[i]["question"], "ngram": g,
                                       "openr1_problem": row["problem"][:400]}
    res = {"n": args.n, "include_generations": args.include_generations, "n_openr1_docs": n_docs,
           "n_test": len(test), "n_test_overlapping": len(hits), "share": len(hits) / len(test),
           "overlapping_ids": sorted(hits), "examples": [examples[i] for i in sorted(hits)[:10]],
           "seconds": round(time.time() - t0)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "examples"}, ensure_ascii=False)[:2000])
    for e in res["examples"][:5]:
        print("-", e["ngram"], "|", e["test_question"][:150])


if __name__ == "__main__":
    main()
