"""Kiểm thử phần tổng hợp kết quả. Chạy:  python tests/test_analyze.py"""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from analyze_eval import analyze, error_analysis, length_analysis, pick_bon_ver, pick_maj, pick_vote_ver


def s(ans, ok, lp=-1.0, wrong=0, stopped=True, think=50):
    return {"answer": ans, "correct": ok, "mean_logprob": lp, "calc_wrong": wrong, "stopped": stopped,
            "think_tokens": think, "n_tokens": think + 10, "text": "x"}


def test_selectors():
    sub = [s("5", True, -0.2), s("7", False, -0.5, wrong=1), s("7", False, -0.6, wrong=2), s("5", True, -0.3)]
    assert pick_maj([s("5", True, -2.0), s("7", False, -0.5), s("7", False, -0.6), s("5", True, -1.5)]) == "7"
    assert pick_maj(sub) == "5"                     # hòa 2-2, tổng log-prob của 5 cao hơn
    assert pick_bon_ver(sub) == "5"                 # 7 có phép tính sai
    assert pick_vote_ver(sub) == "5"
    sub2 = [s(None, False, -0.1, stopped=False), s("3", True, -3.0)]
    assert pick_bon_ver(sub2) == "3"


def test_analyze_consistency():
    rng = random.Random(0)
    rows = []
    for i in range(60):
        p = rng.random()
        samples = [s("1" if rng.random() < p else str(rng.randint(2, 4)), False, -rng.random(), think=rng.randint(10, 90))
                   for _ in range(10)]
        for x in samples:
            x["correct"] = x["answer"] == "1"
        g = dict(samples[0])
        rows.append({"id": i, "question": "q", "gold": "1", "reference": "<<1+0=1>>", "greedy": g,
                     "samples": samples, "temperature": 0.7, "calculator": False})
    m = analyze(rows, subsets=50)
    assert m["ks"] == [1, 2, 3, 5, 10]
    # K = 1: đa số, Best-of-N... đều chỉ là 1 mẫu ngẫu nhiên -> bằng Pass@1 (sai số lấy mẫu nhỏ)
    for meth in ("maj", "bon_lp", "bon_ver", "vote_ver"):
        assert abs(m["at_k"]["1"][meth]["acc"] - m["pass_at_k"]["1"]) < 0.05
    # Pass@k tăng theo k và luôn >= mọi phương pháp chọn 1 đáp án
    pk = [m["pass_at_k"][str(k)] for k in m["ks"]]
    assert pk == sorted(pk)
    for k in m["ks"]:
        for meth in ("maj", "bon_lp", "bon_ver", "vote_ver"):
            # các phương pháp được ước lượng bằng tập con ngẫu nhiên nên có sai số Monte Carlo nhỏ
            assert m["at_k"][str(k)][meth]["acc"] <= m["pass_at_k"][str(k)] + 0.03
    lo, hi = m["greedy"]["ci95"]
    assert lo <= m["greedy"]["acc"] <= hi
    L = length_analysis(rows)
    assert "within_problem" in L and len(L["by_length_quintile"]) == 5
    E = error_analysis(rows)
    assert E["n_wrong"] == sum(not r["greedy"]["correct"] for r in rows)
    assert sum(E["counts"].values()) == E["n_wrong"]


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ĐẠT ", name)
    print(f"\nTất cả {len(tests)} kiểm thử đều đạt.")
