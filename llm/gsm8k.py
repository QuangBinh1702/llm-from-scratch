"""Định dạng GSM8K cho SFT và suy luận.

  prompt   : "Question: <câu hỏi>\nAnswer: "
  response : "<think><lời giải từng bước, giữ chú thích <<a*b=c>>></think> The answer is <số>."<eos>

Chú thích máy tính <<...>> của GSM8K được giữ lại: chúng cho biết chính xác phép tính
nào được thực hiện, nhờ đó máy tính (llm/calculator.py) và bộ kiểm tra phép tính
(llm/evaluation.arithmetic_check) đọc được.
"""
from llm.evaluation import gold_answer

IGNORE = -100


def format_prompt(question):
    return f"Question: {question.strip()}\nAnswer: "


def rationale(answer_field):
    return answer_field.split("####")[0].strip()


def format_response(answer_field):
    return f"<think>{rationale(answer_field)}</think> The answer is {gold_answer(answer_field)}."


def encode_prompt(tok, question):
    # allow_special=False: chữ "<think>" trong câu hỏi không thể biến thành token điều khiển.
    return tok.encode(format_prompt(question), allow_special=False)


def encode_example(tok, question, answer_field):
    """Trả về (input_ids, labels); labels = -100 ở phần prompt để chỉ tính loss trên câu trả lời."""
    p = encode_prompt(tok, question)
    r = tok.encode(format_response(answer_field)) + [tok.token_id("<eos>")]
    return p + r, [IGNORE] * len(p) + r
