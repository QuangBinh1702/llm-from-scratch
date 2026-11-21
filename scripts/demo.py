"""Demo hỏi đáp toán: nhập câu hỏi, mô hình suy nghĩ trong <think> rồi trả lời.

Chiến lược: greedy, Majority Voting (K mẫu) hoặc Best-of-N có kiểm tra phép tính;
có thể bật máy tính để điền kết quả các phép tính <<...>>.

  python scripts/demo.py                    # giao diện dòng lệnh, mặc định checkpoints/m30_ckpt_best.pt
  python scripts/demo.py --gradio           # giao diện web Gradio (http://127.0.0.1:7860)
  python scripts/demo.py --ckpt runs/sft/ckpt_best.pt --gradio   # checkpoint tự huấn luyện
"""
import argparse
import contextlib
import os
import sys
from collections import Counter

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.calculator import Calculator
from llm.evaluation import arithmetic_check, extract_answer, majority_vote
from llm.generate import generate_batch
from llm.gsm8k import encode_prompt
from llm.tokenizer import Tokenizer
from llm.train_utils import load_model

STRATEGIES = ["Greedy", "Majority Voting", "Best-of-N (kiểm tra phép tính)"]


class Solver:
    def __init__(self, ckpt, tokenizer, max_new_tokens=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = Tokenizer.load(tokenizer)
        self.model, ck = load_model(ckpt, self.device)
        self.model.eval()
        self.max_new = max_new_tokens or ck.get("max_new_tokens") or 400
        self.autocast = ((lambda: torch.autocast("cuda", dtype=torch.float16))
                         if self.device.type == "cuda" else contextlib.nullcontext)

    def solve(self, question, strategy="Greedy", k=8, temperature=0.7, calculator=True, seed=0):
        if not question.strip():
            return "Hãy nhập một câu hỏi.", ""
        prompt = encode_prompt(self.tok, question)
        n = 1 if strategy == "Greedy" else int(k)
        force = Calculator(self.tok).force_fn() if calculator else None
        gen = torch.Generator(device=self.device).manual_seed(int(seed))
        with self.autocast():
            outs = generate_batch(self.model, [prompt] * n, self.max_new,
                                  temperature=0.0 if strategy == "Greedy" else float(temperature),
                                  stop_ids=[self.tok.token_id("<eos>")], generator=gen, force_fn=force)
        texts = [self.tok.decode(o["tokens"]).replace("<eos>", "") for o in outs]
        answers = [extract_answer(t) for t in texts]
        if strategy == "Greedy":
            return answers[0] or "(không có đáp án)", texts[0]
        if strategy == "Majority Voting":
            final = majority_vote(answers, scores=[o["mean_logprob"] for o in outs])
            counts = Counter(a for a in answers if a is not None).most_common()
            best = texts[answers.index(final)] if final in answers else texts[0]
            return final or "(không có đáp án)", f"Phiếu: {counts}\n\n{best}"
        scored = []
        for t, a, o in zip(texts, answers, outs):
            checked, wrong = arithmetic_check(t)
            scored.append(((o["stopped"] and a is not None), -wrong, o["mean_logprob"], t, a, wrong))
        best = max(scored, key=lambda x: x[:3])
        return best[4] or "(không có đáp án)", f"Phép tính sai trong lời giải được chọn: {best[5]}\n\n{best[3]}"


def run_terminal(solver, args):
    print("Nhập câu hỏi (tiếng Anh), dòng trống để thoát.")
    while True:
        try:
            q = input("\nCâu hỏi> ").strip()
        except EOFError:
            break
        if not q:
            break
        ans, detail = solver.solve(q, args.strategy, args.k, args.temperature, not args.no_calculator)
        print(f"\n{detail}\n\n=> Đáp án: {ans}")


def run_gradio(solver, args):
    import gradio as gr
    with gr.Blocks(title="LLM từ số 0 - giải toán GSM8K") as app:
        gr.Markdown("## Mô hình ngôn ngữ tự xây dựng từ số 0 giải toán đố (GSM8K)")
        q = gr.Textbox(label="Câu hỏi (tiếng Anh)", lines=3,
                       value="Natalia sold clips to 48 of her friends in April, and then she sold half as many "
                             "clips in May. How many clips did Natalia sell altogether in April and May?")
        with gr.Row():
            strategy = gr.Radio(STRATEGIES, value=args.strategy, label="Chiến lược")
            k = gr.Slider(1, 32, value=args.k, step=1, label="Số mẫu K")
            temp = gr.Slider(0.1, 1.5, value=args.temperature, step=0.1, label="Nhiệt độ")
            calc = gr.Checkbox(value=not args.no_calculator, label="Dùng máy tính cho <<...>>")
        btn = gr.Button("Giải")
        ans = gr.Textbox(label="Đáp án")
        detail = gr.Textbox(label="Chuỗi suy luận", lines=12)
        btn.click(solver.solve, [q, strategy, k, temp, calc], [ans, detail])
    app.launch(share=args.share)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/m30_ckpt_best.pt")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--gradio", action="store_true")
    ap.add_argument("--share", action="store_true", help="tạo đường dẫn Gradio công khai (khi chạy trên Kaggle/Colab)")
    ap.add_argument("--strategy", choices=STRATEGIES, default="Greedy")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.5,
                    help="mặc định 0.5 = nhiệt độ chọn trên tập dev cho mô hình 30M")
    ap.add_argument("--no-calculator", action="store_true")
    args = ap.parse_args()
    for path in (args.ckpt, args.tokenizer):
        if not os.path.exists(path):
            raise SystemExit(f"Không tìm thấy {path}. Xem mục 'Demo' trong README để tải checkpoint 30M "
                             "(Kaggle notebook llm-w3-sft-eval, tab Output: repo/runs/m30/sft/ckpt_best.pt) "
                             "và đặt vào checkpoints/m30_ckpt_best.pt.")
    solver = Solver(args.ckpt, args.tokenizer)
    (run_gradio if args.gradio else run_terminal)(solver, args)


if __name__ == "__main__":
    main()
