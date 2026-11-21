"""Máy tính chèn vào lúc sinh: khi mô hình viết xong '<<biểu thức=' thì kết quả đúng
được tính và ép vào, thay vì để mô hình tự đoán từng chữ số.

Dùng với llm.generate.generate_batch(..., force_fn=Calculator(tok).force_fn()).
"""
from llm.evaluation import safe_eval


def format_value(v):
    """Fraction -> chuỗi số như trong GSM8K: '24', '0.5', '-3'; None nếu số quá lớn để ghi gọn."""
    if abs(v) >= 10**30:
        return None
    if v.denominator == 1:
        return str(v.numerator)
    return format(float(v), ".10g")


class Calculator:
    def __init__(self, tokenizer, max_tail=200):
        self.tok = tokenizer
        self.max_tail = max_tail
        self.n_calls = 0

    def _text_of(self, ids):
        tail = ids[-80:]          # biểu thức trong <<...>> luôn ngắn
        return self.tok.decode(tail)

    def force_fn(self):
        def force(row, ids):
            text = self._text_of(ids)
            if not text.endswith("="):
                return None
            start = text.rfind("<<")
            if start < 0 or text.rfind(">>") > start or "</think>" in text[start:]:
                return None
            value = safe_eval(text[start + 2:-1])
            out = None if value is None else format_value(value)
            if out is None:
                return None
            self.n_calls += 1
            return self.tok.encode(out + ">>", allow_special=False)
        return force
