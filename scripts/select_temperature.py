"""Chọn nhiệt độ lấy mẫu trên tập dev từ các file JSONL của scripts/evaluate.py.

Tiêu chí: độ chính xác trung bình của MỘT mẫu (Pass@1 theo mẫu), tính trên mọi mẫu của
mọi bài dev. Với mô hình chỉ giải đúng vài phần trăm, Majority@K trên 500 bài chỉ dựa vào
khoảng chục bài đúng nên quá nhiễu; trung bình trên 500 x N mẫu ổn định hơn nhiều.

Ví dụ:
  python scripts/select_temperature.py runs/dev_t0.3.jsonl runs/dev_t0.5.jsonl runs/dev_t0.7.jsonl \
      --out results/temperature_dev.json
In ra nhiệt độ được chọn ở dòng cuối (để script shell đọc).
"""
import argparse
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.evaluation import majority_vote


def summarize(path, iters=1000, seed=0):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    per_q = [statistics.mean(s["correct"] for s in r["samples"]) for r in rows]
    rng = random.Random(seed)
    boots = sorted(statistics.mean(per_q[rng.randrange(len(per_q))] for _ in per_q) for _ in range(iters))
    maj = statistics.mean(
        majority_vote([s["answer"] for s in r["samples"]], [s["mean_logprob"] for s in r["samples"]]) == r["gold"]
        for r in rows)
    samples = [s for r in rows for s in r["samples"]]
    return {"file": path, "temperature": rows[0]["temperature"], "n_questions": len(rows),
            "n_samples": len(rows[0]["samples"]), "pass1_sampled": statistics.mean(per_q),
            "pass1_ci95": [boots[int(0.025 * iters)], boots[int(0.975 * iters) - 1]],
            "majority_at_n": maj, "share_truncated": statistics.mean(not s["stopped"] for s in samples),
            "share_no_answer": statistics.mean(s["answer"] is None for s in samples)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = sorted((summarize(p) for p in args.jsonl), key=lambda r: r["temperature"])
    best = max(res, key=lambda r: (r["pass1_sampled"], -r["temperature"]))
    for r in res:
        print(f"T={r['temperature']:<4} pass@1 theo mẫu {100 * r['pass1_sampled']:.2f}% "
              f"[{100 * r['pass1_ci95'][0]:.2f}, {100 * r['pass1_ci95'][1]:.2f}] | majority@{r['n_samples']} "
              f"{100 * r['majority_at_n']:.2f}% | bị cắt {100 * r['share_truncated']:.1f}% | "
              f"không có đáp án {100 * r['share_no_answer']:.1f}%")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"criterion": "pass1_sampled", "chosen": best["temperature"], "runs": res}, f, indent=2)
    print(best["temperature"])


if __name__ == "__main__":
    main()
