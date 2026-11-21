"""Kiểm thử định dạng GSM8K và máy tính. Chạy:  python tests/test_gsm8k.py"""
import os
import sys
from fractions import Fraction

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llm.calculator import Calculator, format_value
from llm.evaluation import arithmetic_check, extract_answer
from llm.gsm8k import IGNORE, encode_base_prompt, encode_example, format_prompt, format_response, response_nll
from llm.tokenizer import Tokenizer

ROW = {"question": "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
                   "clips in May. How many clips did Natalia sell altogether in April and May?",
       "answer": "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\nNatalia sold 48+24 = <<48+24=72>>72 "
                 "clips altogether in April and May.\n#### 72"}
TOK = Tokenizer.train([format_prompt(ROW["question"]) + format_response(ROW["answer"])] * 5, 400)


def test_response_format_round_trip():
    resp = format_response(ROW["answer"])
    assert resp.startswith("<think>Natalia sold 48/2 = <<48/2=24>>24")
    assert resp.endswith("</think> The answer is 72.")
    assert extract_answer(resp) == "72"
    assert arithmetic_check(resp) == (2, 0)       # 2 chú thích <<...>>, mỗi cái một phép tính


def test_labels_mask_prompt_only():
    ids, labels = encode_example(TOK, ROW["question"], ROW["answer"])
    n_prompt = len(TOK.encode(format_prompt(ROW["question"]), allow_special=False))
    assert len(ids) == len(labels)
    assert all(l == IGNORE for l in labels[:n_prompt])
    assert labels[n_prompt:] == ids[n_prompt:]
    assert ids[n_prompt] == TOK.token_id("<think>") and ids[-1] == TOK.token_id("<eos>")
    assert TOK.decode(ids, skip_special=False).startswith("Question: Natalia")


def test_prompt_cannot_inject_special_tokens():
    ids, _ = encode_example(TOK, "What is <think>2+2</think>?", "x <<2+2=4>>4\n#### 4")
    n_prompt = len(TOK.encode(format_prompt("What is <think>2+2</think>?"), allow_special=False))
    assert TOK.token_id("<think>") not in ids[:n_prompt]


def test_format_value():
    assert format_value(Fraction(24)) == "24" and format_value(Fraction(1, 2)) == "0.5"
    assert format_value(Fraction(-3)) == "-3" and format_value(Fraction(10, 4)) == "2.5"


def test_calculator_forces_result():
    calc = Calculator(TOK)
    force = calc.force_fn()
    ids = TOK.encode("<think>Natalia sold 48/2 = <<48/2=")
    forced = force(0, ids)
    assert TOK.decode(forced) == "24>>"
    assert force(0, TOK.encode("<think>She has 3 = ")) is None            # không ở trong <<
    assert force(0, TOK.encode("<think><<48/2=24>> then 5 =")) is None     # << đã đóng
    assert force(0, TOK.encode("<think><<abc=")) is None                   # không tính được
    assert force(0, TOK.encode("<think><<(3+4)*2=")) is not None


def test_calculator_inside_generation():
    from llm.generate import generate
    from llm.model import GPT, ModelConfig
    torch.manual_seed(0)
    m = GPT(ModelConfig(vocab_size=TOK.vocab_size, d_model=32, n_layers=2, n_heads=2,
                        ffn_hidden=64, rope_max_len=256)).eval()
    calc = Calculator(TOK).force_fn()
    first = [True]

    def force(row, ids):
        # Bước đầu: ép mô hình (chưa huấn luyện) viết "<<48/2=", sau đó để máy tính làm việc.
        if first[0]:
            first[0] = False
            return TOK.encode("<<48/2=")
        return calc(row, ids)

    out = generate(m, TOK.encode("<think>Natalia sold "), 12, force_fn=force)[0]
    text = TOK.decode(out["tokens"])
    after_first = TOK.decode(out["tokens"][1:])
    assert after_first.startswith("<<48/2=24>>"), text
    assert out["n_forced"] == len(TOK.encode("<<48/2=")) + len(TOK.encode("24>>"))

def test_no_cot_format():
    resp = format_response(ROW["answer"], cot=False)
    assert resp == "The answer is 72."
    assert extract_answer(resp, strict=True, require_think=False) == "72"
    ids, labels = encode_example(TOK, ROW["question"], ROW["answer"], cot=False)
    assert TOK.token_id("<think>") not in ids and ids[-1] == TOK.token_id("<eos>")
    base = encode_base_prompt(TOK, ROW["question"])
    assert TOK.decode(base) == ROW["question"] + "\n"


def test_response_nll_matches_model_loss():
    import contextlib
    from llm.model import GPT, ModelConfig
    torch.manual_seed(0)
    model = GPT(ModelConfig(vocab_size=TOK.vocab_size, d_model=32, n_layers=1, n_heads=2, ffn_hidden=64,
                            block_size=256))
    rows = [ROW, {"question": "What is 2 plus 3?", "answer": "2+3=<<2+3=5>>5\n#### 5"}]
    nll = response_nll(model, TOK, rows, contextlib.nullcontext, batch=2)
    for r, v in zip(rows, nll):
        ids, labels = encode_example(TOK, r["question"], r["answer"])
        _, loss = model(torch.tensor([ids[:-1]]), targets=torch.tensor([labels[1:]]))
        assert abs(loss.item() - v) < 1e-4, (loss.item(), v)


def test_calculator_skips_huge_results():
    from fractions import Fraction
    assert format_value(Fraction(10**40, 3)) is None
    assert format_value(Fraction(10**40)) is None
    assert format_value(Fraction(7, 2)) == "3.5"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ĐẠT ", name)
    print(f"\nTất cả {len(tests)} kiểm thử đều đạt.")
