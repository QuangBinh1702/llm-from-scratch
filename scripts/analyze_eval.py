"""Tính các chỉ số từ file JSONL của scripts/evaluate.py (hoặc vẽ lại từ file .json đã tính).

  - Greedy và Pass@k (ước lượng không chệch)
  - Với K mẫu (K = 1, 3, 5, 10, ...; trung bình trên nhiều tập con ngẫu nhiên):
      maj      : Majority Voting (hòa phiếu: tổng mean log-prob cao hơn)
      bon_lp   : Best-of-N theo mean log-prob của mô hình
      bon_ver  : Best-of-N theo bộ kiểm tra tự viết (đủ đáp án > ít phép tính sai > log-prob)
      vote_ver : bỏ phiếu chỉ giữa các mẫu không có phép tính sai và không bị cắt
  - Khoảng tin cậy 95% bằng bootstrap theo câu hỏi, so sánh từng cặp với greedy
  - Độ dài chuỗi suy luận (<think>) và độ chính xác, phân tích TRONG cùng một bài
  - Phân loại lỗi của greedy và trích ví dụ cho phần Error Analysis

Ví dụ:
  python scripts/analyze_eval.py results/test_t0.7.jsonl --out results/test_t0.7
"""
import argparse
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.evaluation import majority_vote, pass_at_k


def pick_maj(sub):
    ans = majority_vote([s["answer"] for s in sub], scores=[s["mean_logprob"] for s in sub])
    return ans


def verifier_score(s):
    complete = s["stopped"] and s["answer"] is not None
    return (1 if complete else 0, -s["calc_wrong"], s["mean_logprob"])


def pick_bon_lp(sub):
    best = max(sub, key=lambda s: (s["answer"] is not None, s["mean_logprob"]))
    return best["answer"]


def pick_bon_ver(sub):
    return max(sub, key=verifier_score)["answer"]


def pick_vote_ver(sub):
    clean = [s for s in sub if s["stopped"] and s["answer"] is not None and s["calc_wrong"] == 0]
    return pick_maj(clean or sub)


METHODS = {"maj": pick_maj, "bon_lp": pick_bon_lp, "bon_ver": pick_bon_ver, "vote_ver": pick_vote_ver}


def per_question_scores(rows, K, subsets, rng):
    """Với mỗi phương pháp: danh sách (theo câu hỏi) xác suất đúng khi dùng K mẫu."""
    out = {m: [] for m in METHODS}
    for r in rows:
        S, gold = r["samples"], r["gold"]
        n = len(S)
        if K == n:
            draws = [S]
        else:
            draws = [rng.sample(S, K) for _ in range(subsets)]
        for m, fn in METHODS.items():
            out[m].append(sum(fn(d) == gold for d in draws) / len(draws))
    return out


def bootstrap_ci(values, iters=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def paired_diff_ci(a, b, iters=2000, seed=0):
    d = [x - y for x, y in zip(a, b)]
    lo, hi = bootstrap_ci(d, iters, seed)
    return sum(d) / len(d), lo, hi


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else float("nan")


def length_analysis(rows):
    pts = [(s["think_tokens"], s["correct"]) for r in rows for s in r["samples"] if s["think_tokens"] is not None]
    res = {"n_samples_with_think": len(pts)}
    if len(pts) < 10:
        return res
    lens = sorted(p[0] for p in pts)
    edges = [lens[int(q * (len(lens) - 1))] for q in (0, 0.2, 0.4, 0.6, 0.8, 1.0)]
    bins = []
    for lo, hi in zip(edges, edges[1:]):
        sel = [c for l, c in pts if lo <= l <= hi]
        bins.append({"from": lo, "to": hi, "n": len(sel), "acc": sum(sel) / max(len(sel), 1)})
    res["by_length_quintile"] = bins
    res["spearman_length_vs_correct"] = spearman([p[0] for p in pts], [int(p[1]) for p in pts])
    # Trong cùng một bài: lời giải đúng dài hơn hay ngắn hơn lời giải sai?
    diffs, longer = [], 0
    for r in rows:
        ok = [s["think_tokens"] for s in r["samples"] if s["correct"] and s["think_tokens"] is not None]
        bad = [s["think_tokens"] for s in r["samples"] if not s["correct"] and s["think_tokens"] is not None]
        if ok and bad:
            d = statistics.mean(ok) - statistics.mean(bad)
            diffs.append(d)
            longer += d > 0
    if diffs:
        lo, hi = bootstrap_ci(diffs)
        res["within_problem"] = {"n_problems": len(diffs), "mean_correct_minus_wrong": statistics.mean(diffs),
                                 "ci95": [lo, hi], "share_correct_longer": longer / len(diffs)}
    # Độ dài so với số bước của lời giải chuẩn (độ khó)
    steps = [(r["reference"].count("<<"), statistics.mean([s["think_tokens"] for s in r["samples"]
              if s["think_tokens"] is not None] or [0])) for r in rows]
    res["spearman_gold_steps_vs_length"] = spearman([a for a, _ in steps], [b for _, b in steps])
    return res


def classify_error(g):
    if g["answer"] is None or not g["stopped"]:
        return "khong_co_dap_an"
    if g["calc_wrong"] > 0:
        return "sai_phep_tinh"
    return "sai_lap_luan"


def error_analysis(rows, per_type=4):
    wrong = [r for r in rows if not r["greedy"]["correct"]]
    counts, examples = {}, {}
    for r in wrong:
        t = classify_error(r["greedy"])
        counts[t] = counts.get(t, 0) + 1
        examples.setdefault(t, [])
        if len(examples[t]) < per_type:
            examples[t].append({"id": r["id"], "question": r["question"], "gold": r["gold"],
                                "reference": r["reference"], "model": r["greedy"]["text"],
                                "model_answer": r["greedy"]["answer"], "calc_wrong": r["greedy"]["calc_wrong"]})
    return {"n_wrong": len(wrong), "counts": counts, "examples": examples}


def plot(metrics, lengths, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks = metrics["ks"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    labels = {"maj": "Majority Voting", "bon_lp": "Best-of-N (log-prob)", "bon_ver": "Best-of-N (kiểm tra phép tính)",
              "vote_ver": "Bỏ phiếu sau khi lọc"}
    for m, lab in labels.items():
        ax.plot(ks, [100 * metrics["at_k"][str(k)][m]["acc"] for k in ks], "o-", label=lab)
    ax.plot(ks, [100 * metrics["pass_at_k"][str(k)] for k in ks], "k--", label="Pass@k (cận trên)")
    ax.axhline(100 * metrics["greedy"]["acc"], color="gray", ls=":", label="Greedy")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Số mẫu K")
    ax.set_ylabel("Độ chính xác (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax = axes[1]
    if "by_length_quintile" in lengths:
        b = lengths["by_length_quintile"]
        ax.bar(range(len(b)), [100 * x["acc"] for x in b])
        ax.set_xticks(range(len(b)))
        ax.set_xticklabels([f"{x['from']}-{x['to']}" for x in b], fontsize=8)
        ax.set_xlabel("Số token trong <think> (theo ngũ phân vị)")
        ax.set_ylabel("Tỷ lệ mẫu đúng (%)")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=150)


def analyze(rows, ks=None, subsets=200, seed=0):
    n = min(len(r["samples"]) for r in rows)
    ks = ks or [k for k in (1, 2, 3, 5, 10, 20, 40) if k <= n]
    rng = random.Random(seed)
    greedy = [float(r["greedy"]["correct"]) for r in rows]
    metrics = {"n_questions": len(rows), "n_samples": n, "ks": ks,
               "temperature": rows[0].get("temperature"), "calculator": rows[0].get("calculator"),
               "greedy": {"acc": statistics.mean(greedy), "ci95": bootstrap_ci(greedy)},
               "pass_at_k": {str(k): statistics.mean(pass_at_k(len(r["samples"]), sum(s["correct"] for s in r["samples"]), k)
                                                     for r in rows) for k in ks},
               "at_k": {}}
    for k in ks:
        scores = per_question_scores(rows, k, subsets, rng)
        metrics["at_k"][str(k)] = {}
        for m, v in scores.items():
            d, lo, hi = paired_diff_ci(v, greedy)
            metrics["at_k"][str(k)][m] = {"acc": statistics.mean(v), "ci95": bootstrap_ci(v),
                                          "minus_greedy": d, "minus_greedy_ci95": [lo, hi]}
    samples = [s for r in rows for s in r["samples"]]
    metrics["sample_stats"] = {
        "acc_single_sample": statistics.mean(s["correct"] for s in samples),
        "share_truncated": statistics.mean(not s["stopped"] for s in samples),
        "share_no_answer": statistics.mean(s["answer"] is None for s in samples),
        "share_with_calc_error": statistics.mean(s["calc_wrong"] > 0 for s in samples),
        "mean_tokens": statistics.mean(s["n_tokens"] for s in samples)}
    return metrics


def write_markdown(metrics, lengths, errors, path):
    pct = lambda x: f"{100 * x:.2f}%"
    ci = lambda c: f"[{100 * c[0]:.2f}, {100 * c[1]:.2f}]"
    lines = [f"# Kết quả: {metrics['n_questions']} bài, {metrics['n_samples']} mẫu/bài, "
             f"T = {metrics['temperature']}, máy tính: {'bật' if metrics['calculator'] else 'tắt'}", "",
             f"Greedy: {pct(metrics['greedy']['acc'])} (KTC 95% {ci(metrics['greedy']['ci95'])})", "",
             "| K | Pass@K | Majority | Best-of-N (log-prob) | Best-of-N (kiểm tra) | Bỏ phiếu sau lọc |",
             "| --- | --- | --- | --- | --- | --- |"]
    for k in metrics["ks"]:
        a = metrics["at_k"][str(k)]
        lines.append(f"| {k} | {pct(metrics['pass_at_k'][str(k)])} | " + " | ".join(
            f"{pct(a[m]['acc'])} ({100 * a[m]['minus_greedy']:+.2f})" for m in METHODS) + " |")
    lines += ["", "Trong ngoặc: chênh lệch so với greedy (điểm %). KTC 95% của chênh lệch nằm trong metrics.json.", "",
              "## Độ dài chuỗi suy luận", "```", json.dumps(lengths, ensure_ascii=False, indent=2), "```", "",
              f"## Lỗi của greedy: {errors['n_wrong']} bài sai", "", json.dumps(errors["counts"], ensure_ascii=False), ""]
    for t, exs in errors["examples"].items():
        lines.append(f"### {t}")
        for e in exs:
            lines += [f"- Bài {e['id']} (đáp án {e['gold']}, mô hình {e['model_answer']}, phép tính sai {e['calc_wrong']})",
                      f"  - Đề: {e['question']}", f"  - Mô hình: {e['model'][:600]!r}"]
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", required=True, help="tiền tố file kết quả (.json, .md, .png)")
    ap.add_argument("--subsets", type=int, default=200)
    args = ap.parse_args()
    if args.jsonl.endswith(".json"):
        # Chỉ vẽ lại biểu đồ từ file kết quả đã tính (khi không còn file JSONL đầy đủ)
        with open(args.jsonl, encoding="utf-8") as f:
            res = json.load(f)
        plot(res["metrics"], res["lengths"], args.out)
        print("Đã vẽ lại", args.out + ".png")
        return
    with open(args.jsonl, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    metrics = analyze(rows, subsets=args.subsets)
    lengths = length_analysis(rows)
    errors = error_analysis(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "lengths": lengths, "errors": errors}, f, ensure_ascii=False, indent=2)
    write_markdown(metrics, lengths, errors, args.out + ".md")
    plot(metrics, lengths, args.out)
    print(open(args.out + ".md", encoding="utf-8").read()[:3000])


if __name__ == "__main__":
    main()
