"""Chấm điểm GSM8K: trích đáp án số, bỏ phiếu đa số, Pass@k, kiểm tra lại phép tính."""
import math
import re
from collections import Counter
from fractions import Fraction

NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def normalize_number(s):
    """'1,234.50' -> '1234.5'; '$7' -> '7'; '3.0' -> '3'. Trả về None nếu không phải số."""
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        value = Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None
    if value.denominator == 1:
        return str(value.numerator)
    return format(float(value), ".10g")


def gold_answer(gsm8k_answer_field):
    """Đáp án chuẩn của GSM8K nằm sau '####'."""
    return normalize_number(gsm8k_answer_field.split("####")[-1])


def extract_answer(text):
    """Đáp án của mô hình: ưu tiên số sau 'The answer is' nằm sau </think>; không có thì
    lấy số cuối cùng sau </think>. Thiếu </think> thì coi như không có đáp án."""
    if "</think>" not in text:
        return None
    tail = text.split("</think>", 1)[1]
    m = re.search(r"answer is\s*\$?\s*(" + NUMBER_RE.pattern + ")", tail, flags=re.IGNORECASE)
    if m:
        return normalize_number(m.group(1))
    nums = NUMBER_RE.findall(tail)
    return normalize_number(nums[-1]) if nums else None


def majority_vote(answers, scores=None):
    """Đáp án xuất hiện nhiều nhất (bỏ qua None). Hòa phiếu thì chọn đáp án có tổng
    điểm `scores` cao hơn; không có scores thì chọn đáp án xuất hiện trước."""
    valid = [(i, a) for i, a in enumerate(answers) if a is not None]
    if not valid:
        return None
    counts = Counter(a for _, a in valid)
    best = max(counts.values())
    tied = [a for a in dict.fromkeys(a for _, a in valid) if counts[a] == best]
    if len(tied) == 1 or scores is None:
        return tied[0]
    total = {a: sum(scores[i] for i, x in valid if x == a) for a in tied}
    return max(tied, key=lambda a: total[a])


def pass_at_k(n, c, k):
    """Ước lượng không chệch của Pass@k (Chen et al., 2021): 1 - C(n-c, k) / C(n, k)."""
    if k > n:
        raise ValueError("k phải <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


_TOKEN_RE = re.compile(r"\s*(\d+(?:\.\d+)?|\.\d+|[-+*/()])")


def _tokenize_expr(expr):
    expr = expr.replace("x", "*").replace("×", "*").replace("÷", "/").replace(",", "")
    pos, out = 0, []
    while pos < len(expr):
        if expr[pos:].strip() == "":
            break
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            return None
        out.append(m.group(1))
        pos = m.end()
    return out


def safe_eval(expr):
    """Tính biểu thức chỉ gồm số và + - * / ( ) bằng bộ phân tích cú pháp đệ quy
    tự viết, số học phân số chính xác (Fraction). Không dùng eval. Trả về None nếu
    biểu thức không hợp lệ hoặc chia cho 0."""
    if len(expr) > 80:
        return None
    toks = _tokenize_expr(expr)
    if not toks:
        return None
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else None

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def factor(depth=0):
        if depth > 20:
            raise ValueError
        t = peek()
        if t == "-":
            take()
            return -factor(depth + 1)
        if t == "+":
            take()
            return factor(depth + 1)
        if t == "(":
            take()
            v = expr_(depth + 1)
            if take() != ")":
                raise ValueError
            return v
        if t is None or not (t[0].isdigit() or t[0] == "."):
            raise ValueError
        return Fraction(take())

    def term(depth=0):
        v = factor(depth)
        while peek() in ("*", "/"):
            op, rhs = take(), factor(depth)
            v = v * rhs if op == "*" else v / rhs
        return v

    def expr_(depth=0):
        v = term(depth)
        while peek() in ("+", "-"):
            op, rhs = take(), term(depth)
            v = v + rhs if op == "+" else v - rhs
        return v

    try:
        value = expr_()
        return value if pos == len(toks) else None
    except (ValueError, ZeroDivisionError, IndexError):
        return None


CALC_RE = re.compile(r"<<([^=<>]+)=([^<>]+)>>(-?\d[\d,]*(?:\.\d+)?)?")
EQ_RE = re.compile(r"((?:\d[\d,]*(?:\.\d+)?|\(|\))[\d,\.\s\+\-\*/x×÷\(\)]*?)\s*=\s*\$?(-?\d[\d,]*(?:\.\d+)?)")


def arithmetic_check(text):
    """Kiểm tra lại các phép tính trong chuỗi suy luận.

    Đọc cả chú thích máy tính của GSM8K (<<48/2=24>>24: phép tính phải đúng và số chép
    ra sau >> phải bằng kết quả) và các đẳng thức dạng 'a + b = c' trong câu. Trả về (số phép tính đọc được, số phép tính sai).
    """
    think = text.split("</think>", 1)[0]
    checked = wrong = 0
    spans = []
    for m in CALC_RE.finditer(think):
        spans.append(m.span())
        lhs, rhs = safe_eval(m.group(1)), normalize_number(m.group(2))
        if lhs is None or rhs is None:
            continue
        checked += 1
        bad = abs(float(lhs) - float(Fraction(rhs))) > 1e-6 * max(1.0, abs(float(lhs)))
        copied = normalize_number(m.group(3)) if m.group(3) else None
        bad = bad or (copied is not None and copied != rhs)     # chép sai kết quả ra sau >>
        wrong += bad
    for m in EQ_RE.finditer(think):
        if any(a <= m.start() < b for a, b in spans):
            continue
        expr = m.group(1)
        if not re.search(r"[\+\-\*/x×÷]", expr.strip().lstrip("-")):
            continue                    # chỉ là "x = 5", không phải phép tính
        lhs, rhs = safe_eval(expr), normalize_number(m.group(2))
        if lhs is None or rhs is None:
            continue
        checked += 1
        wrong += abs(float(lhs) - float(Fraction(rhs))) > 1e-6 * max(1.0, abs(float(lhs)))
    return checked, wrong
