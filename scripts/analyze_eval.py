"""Tính các chỉ số từ file JSONL của scripts/evaluate.py (hoặc vẽ lại từ file .json đã tính).

  - Greedy và Pass@k (ước lượng không chệch)
  - Với K mẫu (K = 1, 3, 5, 10, ...; trung bình trên nhiều tập con ngẫu nhiên):
      maj      : Majority Voting (hòa phiếu: tổng mean log-prob cao hơn)
      bon_lp   : Best-of-N theo mean log-prob của mô hình
      bon_ver  : Best-of-N theo bộ kiểm tra tự viết (đủ đáp án > ít phép tính sai > log-prob)
      vote_ver : bỏ phiếu chỉ giữa các mẫu không có phép tính sai và không bị cắt
  - Khoảng tin cậy 95%: Wilson cho tỷ lệ đúng/sai (greedy, các phương pháp ở K = N), bootstrap theo
    câu hỏi cho các chỉ số trung bình; kiểm định McNemar chính xác khi so từng cặp với greedy
  - Mức may rủi: đáp án ghép ngẫu nhiên với câu hỏi khác, và đáp án hằng tốt nhất
  - Thống kê bỏ phiếu: tỷ lệ bài phải phân xử hòa phiếu, phân bố số phiếu của đáp án thắng
  - Bước đầu đúng: kết quả phép tính <<...>> đầu tiên có khớp lời giải chuẩn không
  - Độ dài chuỗi suy luận (<think>) và độ chính xác (bỏ các mẫu bị cắt), phân tích TRONG cùng một bài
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
from llm.evaluation import CALC_RE, majority_vote, mcnemar_exact, normalize_number, pass_at_k, wilson_ci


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
    # Mẫu bị cắt vì hết độ dài luôn bị tính sai và luôn dài: để riêng, không đưa vào tương quan.
    all_s = [s for r in rows for s in r["samples"]]
    pts = [(s["think_tokens"], s["correct"]) for s in all_s if s["think_tokens"] is not None and s["stopped"]]
    res = {"n_samples_with_think": len(pts), "n_samples_truncated": sum(not s["stopped"] for s in all_s),
           "n_samples_total": len(all_s)}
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
        ok = [s["think_tokens"] for s in r["samples"] if s["correct"] and s["think_tokens"] is not None and s["stopped"]]
        bad = [s["think_tokens"] for s in r["samples"]
               if not s["correct"] and s["think_tokens"] is not None and s["stopped"]]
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
              if s["think_tokens"] is not None and s["stopped"]] or [0])) for r in rows]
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
    if not metrics.get("n_samples"):
        return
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


def first_result(text):
    """Kết quả của chú thích phép tính <<biểu thức=kết quả>> đầu tiên, hoặc None."""
    m = CALC_RE.search(text.split("</think>", 1)[0])
    return normalize_number(m.group(2)) if m else None


def chance_baselines(rows, iters=200, seed=0):
    """Mức đúng do may rủi: ghép đáp án của mô hình với đáp án chuẩn của một câu hỏi khác."""
    rng = random.Random(seed)
    golds = [r["gold"] for r in rows]
    n = len(rows)
    greedy_hits, any_hits = [], []
    for _ in range(iters):
        perm = list(range(n))
        rng.shuffle(perm)
        greedy_hits.append(sum(rows[i]["greedy"]["answer"] == golds[perm[i]] for i in range(n)) / n)
        any_hits.append(sum(any(s["answer"] == golds[perm[i]] for s in rows[i]["samples"]) for i in range(n)) / n)
    counts = {}
    for g in golds:
        counts[g] = counts.get(g, 0) + 1
    best_const, best_n = max(counts.items(), key=lambda kv: kv[1])
    return {"shuffled_gold_greedy": statistics.mean(greedy_hits),
            "shuffled_gold_any_sample": statistics.mean(any_hits) if rows[0]["samples"] else None,
            "best_constant_answer": best_const, "best_constant_acc": best_n / n}


def vote_stats(rows):
    """Bỏ phiếu trên toàn bộ N mẫu: bao nhiêu bài phải phân xử hòa phiếu, đáp án thắng được mấy phiếu."""
    tie, decided, mode_sizes = 0, 0, {}
    for r in rows:
        ans = [s["answer"] for s in r["samples"] if s["answer"] is not None]
        if not ans:
            mode_sizes["0"] = mode_sizes.get("0", 0) + 1
            continue
        c = {}
        for a in ans:
            c[a] = c.get(a, 0) + 1
        top = max(c.values())
        decided += 1
        tie += sum(v == top for v in c.values()) > 1
        mode_sizes[str(top)] = mode_sizes.get(str(top), 0) + 1
    return {"n_with_answer": decided, "share_tie_break": tie / max(decided, 1),
            "winner_votes_hist": dict(sorted(mode_sizes.items(), key=lambda kv: int(kv[0])))}


def analyze(rows, ks=None, subsets=200, seed=0):
    n = min(len(r["samples"]) for r in rows)
    ks = ks or sorted({k for k in (1, 2, 3, 5, 10, 20, 40) if k <= n} | ({n} if n else set()))
    rng = random.Random(seed)
    greedy = [float(r["greedy"]["correct"]) for r in rows]
    n_ok = int(sum(greedy))
    metrics = {"n_questions": len(rows), "n_samples": n, "ks": ks, "mode": rows[0].get("mode", "cot"),
               "temperature": rows[0].get("temperature"), "calculator": rows[0].get("calculator"),
               "greedy": {"acc": statistics.mean(greedy), "n_correct": n_ok, "ci95": wilson_ci(n_ok, len(rows)),
                          "acc_lenient": statistics.mean(r["greedy"].get("correct_lenient", r["greedy"]["correct"])
                                                         for r in rows),
                          "share_truncated": statistics.mean(not r["greedy"]["stopped"] for r in rows)},
               "chance": chance_baselines(rows)}
    firsts = [(first_result(r["greedy"]["text"]), first_result("<think>" + r["reference"] + "</think>"))
              for r in rows]
    firsts = [(m, g) for m, g in firsts if g is not None]
    if firsts:
        metrics["greedy"]["first_step_correct"] = sum(m == g for m, g in firsts) / len(firsts)
    nlls = [r["gold_nll"] for r in rows if r.get("gold_nll") is not None]
    if nlls:
        metrics["gold_nll_mean"] = statistics.mean(nlls)
    if n == 0:
        return metrics
    metrics.update({
               "pass_at_k": {str(k): statistics.mean(pass_at_k(len(r["samples"]), sum(s["correct"] for s in r["samples"]), k)
                                                     for r in rows) for k in ks},
               "at_k": {}, "votes": vote_stats(rows)})
    p1 = [sum(s["correct"] for s in r["samples"]) / len(r["samples"]) for r in rows]
    metrics["pass1_sampled"] = {"acc": statistics.mean(p1), "ci95": bootstrap_ci(p1)}
    for k in ks:
        scores = per_question_scores(rows, k, subsets, rng)
        metrics["at_k"][str(k)] = {}
        for m, v in scores.items():
            d, lo, hi = paired_diff_ci(v, greedy)
            entry = {"acc": statistics.mean(v), "ci95": bootstrap_ci(v),
                     "minus_greedy": d, "minus_greedy_ci95": [lo, hi]}
            if k == n:          # dùng hết N mẫu: kết quả mỗi bài là đúng/sai, dùng Wilson và McNemar
                won = sum(x == 1 and y == 0 for x, y in zip(v, greedy))
                lost = sum(x == 0 and y == 1 for x, y in zip(v, greedy))
                entry.update({"n_correct": int(sum(v)), "ci95": wilson_ci(int(sum(v)), len(v)),
                              "vs_greedy_wins": won, "vs_greedy_losses": lost,
                              "mcnemar_p": mcnemar_exact(won, lost)})
            metrics["at_k"][str(k)][m] = entry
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
    g = metrics["greedy"]
    ch = metrics["chance"]
    lines = [f"# Kết quả: {metrics['n_questions']} bài, {metrics['n_samples']} mẫu/bài, chế độ {metrics['mode']}, "
             f"T = {metrics['temperature']}, máy tính: {'bật' if metrics['calculator'] else 'tắt'}", "",
             f"- Greedy (trích nghiêm): {pct(g['acc'])} = {g['n_correct']}/{metrics['n_questions']} "
             f"(Wilson 95% {ci(g['ci95'])}); trích dễ dãi: {pct(g['acc_lenient'])}; bị cắt: {pct(g['share_truncated'])}",
             f"- Mức may rủi: ghép đáp án với câu hỏi khác {pct(ch['shuffled_gold_greedy'])} (greedy)"
             + (f", {pct(ch['shuffled_gold_any_sample'])} (ít nhất 1 trong N mẫu)" if ch["shuffled_gold_any_sample"]
                is not None else "")
             + f"; đáp án hằng tốt nhất ({ch['best_constant_answer']}): {pct(ch['best_constant_acc'])}"]
    if "first_step_correct" in g:
        lines.append(f"- Phép tính đầu tiên cho kết quả khớp lời giải chuẩn (greedy): {pct(g['first_step_correct'])}")
    if "gold_nll_mean" in metrics:
        lines.append(f"- NLL trung bình mỗi token của lời giải chuẩn (teacher forcing): {metrics['gold_nll_mean']:.4f}")
    if metrics["n_samples"]:
        p1 = metrics["pass1_sampled"]
        v = metrics["votes"]
        lines += [f"- Pass@1 theo mẫu (T = {metrics['temperature']}): {pct(p1['acc'])} (bootstrap 95% {ci(p1['ci95'])})",
                  f"- Bỏ phiếu trên {metrics['n_samples']} mẫu: {pct(v['share_tie_break'])} số bài phải phân xử hòa phiếu; "
                  f"số phiếu của đáp án thắng: {json.dumps(v['winner_votes_hist'])}", "",
                  "| K | Pass@K | Majority | Best-of-N (log-prob) | Best-of-N (kiểm tra) | Bỏ phiếu sau lọc |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for k in metrics["ks"]:
            a = metrics["at_k"][str(k)]
            lines.append(f"| {k} | {pct(metrics['pass_at_k'][str(k)])} | " + " | ".join(
                f"{pct(a[m]['acc'])} ({100 * a[m]['minus_greedy']:+.2f})" for m in METHODS) + " |")
        lines += ["", "Trong ngoặc: chênh lệch so với greedy (điểm %). Với K < N là trung bình trên các tập con ngẫu nhiên.", "",
                  f"So với greedy khi dùng cả {metrics['n_samples']} mẫu (McNemar chính xác):", ""]
        for m in METHODS:
            e = metrics["at_k"][str(metrics["n_samples"])][m] if str(metrics["n_samples"]) in metrics["at_k"] else None
            if e and "mcnemar_p" in e:
                lines.append(f"- {m}: {e['n_correct']} bài đúng, Wilson {ci(e['ci95'])}; thắng {e['vs_greedy_wins']}, "
                             f"thua {e['vs_greedy_losses']}, p = {e['mcnemar_p']:.3g}")
        if metrics["calculator"]:
            lines += ["", "Lưu ý: khi bật máy tính, mọi chú thích <<...>> đều đúng do bị ép, nên Best-of-N (kiểm tra) "
                          "chỉ còn xét câu trả lời đầy đủ và log-prob."]
    lines += ["", "## Độ dài chuỗi suy luận (bỏ các mẫu bị cắt)", "```", json.dumps(lengths, ensure_ascii=False, indent=2),
              "```", "", f"## Lỗi của greedy: {errors['n_wrong']} bài sai", "", json.dumps(errors["counts"], ensure_ascii=False), ""]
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
