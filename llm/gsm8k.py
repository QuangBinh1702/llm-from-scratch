"""Định dạng GSM8K cho SFT và suy luận.

  prompt   : "Question: <câu hỏi>\nAnswer: "
  response : "<think><lời giải từng bước, giữ chú thích <<a*b=c>>></think> The answer is <số>."<eos>
  (thí nghiệm đối chứng không có chuỗi tư duy, cot=False: chỉ "The answer is <số>."<eos>)

Chú thích máy tính <<...>> của GSM8K được giữ lại: chúng cho biết chính xác phép tính
nào được thực hiện, nhờ đó máy tính (llm/calculator.py) và bộ kiểm tra phép tính
(llm/evaluation.arithmetic_check) đọc được.
"""
import torch
import torch.nn.functional as F

from llm.evaluation import gold_answer

IGNORE = -100


def format_prompt(question):
    return f"Question: {question.strip()}\nAnswer: "


def rationale(answer_field):
    return answer_field.split("####")[0].strip()


def format_response(answer_field, cot=True):
    final = f"The answer is {gold_answer(answer_field)}."
    return f"<think>{rationale(answer_field)}</think> {final}" if cot else final


def encode_prompt(tok, question):
    # allow_special=False: chữ "<think>" trong câu hỏi không thể biến thành token điều khiển.
    return tok.encode(format_prompt(question), allow_special=False)


def encode_base_prompt(tok, question):
    """Prompt cho mô hình nền chưa SFT, đúng định dạng GSM8K nó đã thấy khi huấn luyện nền: câu hỏi + xuống dòng."""
    return tok.encode(question.strip() + "\n", allow_special=False)


def encode_example(tok, question, answer_field, cot=True):
    """Trả về (input_ids, labels); labels = -100 ở phần prompt để chỉ tính loss trên câu trả lời."""
    p = encode_prompt(tok, question)
    r = tok.encode(format_response(answer_field, cot)) + [tok.token_id("<eos>")]
    return p + r, [IGNORE] * len(p) + r


@torch.no_grad()
def response_nll(model, tok, rows, autocast, cot=True, batch=32):
    """NLL trung bình mỗi token của lời giải chuẩn (teacher forcing), từng bài một.

    Dùng để chọn checkpoint SFT (ổn định hơn độ chính xác khi mô hình chỉ giải đúng vài bài)
    và như một chỉ số liên tục trên tập test.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    pad = tok.token_id("<pad>")
    out = []
    for i in range(0, len(rows), batch):
        ex = [encode_example(tok, r["question"], r["answer"], cot) for r in rows[i:i + batch]]
        ex = [(x[:model.cfg.block_size + 1], y[:model.cfg.block_size + 1]) for x, y in ex]
        L = max(len(x) for x, _ in ex)
        x = torch.tensor([a + [pad] * (L - len(a)) for a, _ in ex], device=device)
        y = torch.tensor([b + [IGNORE] * (L - len(b)) for _, b in ex], device=device)
        with autocast():
            logits, _ = model(x[:, :-1])
        tgt = y[:, 1:]
        nll = F.cross_entropy(logits.float().transpose(1, 2), tgt.clamp(min=0), reduction="none")
        mask = (tgt != IGNORE).float()
        out += ((nll * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist()
    if was_training:
        model.train()
    return out
