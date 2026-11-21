"""Kiểm thử phần chấm điểm GSM8K. Chạy:  python tests/test_evaluation.py"""
import os
import sys
from math import comb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llm.evaluation import (arithmetic_check, extract_answer, extract_answer_base, gold_answer, majority_vote,
                            mcnemar_exact, normalize_number, pass_at_k, safe_eval, wilson_ci)


def test_normalize_number():
    cases = {"1,234": "1234", "$7": "7", "3.0": "3", "3.50": "3.5", "-12": "-12", "0.25": "0.25",
             "18.": "18", "abc": None, "": None, None: None, ".5": "0.5"}
    for s, want in cases.items():
        assert normalize_number(s) == want, (s, normalize_number(s))


def test_gold_answer():
    assert gold_answer("Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72") == "72"
    assert gold_answer("... #### 1,000") == "1000"


def test_extract_answer():
    assert extract_answer("<think>48/2=24, 48+24=72</think> The answer is 72.") == "72"
    assert extract_answer("<think>x</think> The answer is $1,250.00") == "1250"
    assert extract_answer("<think>x</think> so it is 5 then 7") == "7"
    assert extract_answer("<think>the answer is 72</think>") is None     # số chỉ nằm trong think
    assert extract_answer("The answer is 72") is None                   # thiếu </think>
    assert extract_answer("<think>a</think> The answer is -3.") == "-3"


def test_majority_vote():
    assert majority_vote(["5", "7", "5", None, "7", "5"]) == "5"
    assert majority_vote([None, None]) is None
    assert majority_vote(["7", "5"]) == "7"                        # hòa: chọn đáp án xuất hiện trước
    assert majority_vote(["7", "5", "5", "7"], scores=[-9, -1, -1, -9]) == "5"


def test_pass_at_k_matches_brute_force():
    import itertools
    for n in range(1, 7):
        for c in range(n + 1):
            for k in range(1, n + 1):
                items = [1] * c + [0] * (n - c)
                hits = sum(any(s) for s in itertools.combinations(items, k))
                assert abs(pass_at_k(n, c, k) - hits / comb(n, k)) < 1e-12


def test_safe_eval_rejects_code():
    assert safe_eval("48/2") == 24 and safe_eval("(3+4)*2") == 14 and safe_eval("3 x 4") == 12
    assert safe_eval("-3 + 2 * (4 - 1)") == 3 and safe_eval("1/3*3") == 1
    assert safe_eval("2.5*4") == 10 and safe_eval("1,000 + 1") == 1001
    for bad in ["__import__('os')", "2**100000", "1/0", "open('f')", "a+b", "(1+2", "1+2)", "", "3 4"]:
        assert safe_eval(bad) is None, bad


def test_arithmetic_check():
    good = "<think>She sold 48/2 = <<48/2=24>>24 clips. In total 48+24 = 72.</think> The answer is 72."
    assert arithmetic_check(good) == (2, 0)
    bad = "<think>She sold <<48/2=25>>25 clips. Then 25 + 3 = 30.</think> The answer is 30."
    assert arithmetic_check(bad) == (2, 2)
    assert arithmetic_check("<think>Let x = 5 apples.</think> 5") == (0, 0)
    assert arithmetic_check("<think>So <<48/2=24>>25 clips.</think>") == (1, 1)    # chép sai kết quả
    assert arithmetic_check("<think>a</think> 3 + 4 = 9 after think") == (0, 0)


def test_strict_and_base_extraction():
    assert extract_answer("<think>x</think> so it is 5 then 7", strict=True) is None
    assert extract_answer("<think>x</think> The answer is 7.", strict=True) == "7"
    assert extract_answer("The answer is 9.", strict=True, require_think=False) == "9"
    assert extract_answer("The answer is 9.") is None
    assert extract_answer_base("48/2 = 24\n#### 1,200 and 5") == "1200"
    assert extract_answer_base("so 3 then 4") == "4"


def test_wilson_and_mcnemar():
    lo, hi = wilson_ci(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04                 # quy tắc ~3/n khi không có ca đúng nào
    lo, hi = wilson_ci(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(5, 5) == 1.0
    assert abs(mcnemar_exact(0, 6) - 2 / 64) < 1e-12   # 6 lần cùng một phía: p = 2 * (1/2)^6


def test_huge_numbers_do_not_crash():
    big = "9" * 400 + ".5"            # vượt giới hạn float: float(Fraction(big)) báo OverflowError
    text = f"<think>2 * 3 = {big}\n<<4*5={big}>>{big}</think> The answer is 5."
    checked, wrong = arithmetic_check(text)
    assert checked == 2 and wrong == 2
    assert normalize_number(big) is not None
    assert extract_answer(text, strict=True) == "5"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ĐẠT ", name)
    print(f"\nTất cả {len(tests)} kiểm thử đều đạt.")
