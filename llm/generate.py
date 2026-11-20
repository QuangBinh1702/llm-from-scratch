"""Sinh văn bản tự hồi quy, có hoặc không dùng KV Cache.

Hỗ trợ greedy (temperature = 0) và lấy mẫu (temperature > 0, có top-k / top-p).
Sinh nhiều mẫu cho CÙNG một prompt bằng cách lặp prompt theo chiều batch,
nên không cần đệm (padding).

`force_fn` (tùy chọn) cho phép ép các token kế tiếp của từng mẫu, ví dụ để một
máy tính điền kết quả phép tính thay cho mô hình (xem llm/calculator.py).
"""
PAD_ID = 256          # <pad> theo bố cục ID của llm/tokenizer.py
import torch
import torch.nn.functional as F


def _filter_logits(logits, top_k=None, top_p=None):
    if top_k is not None and 0 < top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0 < top_p < 1:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        cum = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        drop = cum - F.softmax(sorted_logits, dim=-1) > top_p   # giữ token đầu tiên vượt ngưỡng
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, num_samples=1, temperature=0.0, top_k=None,
             top_p=None, stop_ids=(), use_cache=True, generator=None, pad_id=PAD_ID,
             force_fn=None, check_every=16):
    """Sinh `num_samples` chuỗi tiếp nối `prompt_ids`.

    Trả về danh sách dict (mỗi mẫu một dict):
      tokens       : các token mới sinh, gồm cả token dừng nếu gặp
      logprob      : tổng log-xác suất của các token đó theo mô hình (nhiệt độ 1)
      mean_logprob : logprob chia số token (dùng để so các chuỗi dài ngắn khác nhau)
      stopped      : True nếu dừng vì gặp token trong stop_ids
      n_forced     : số token do force_fn ép vào

    force_fn(row, tokens_so_far) -> list[int] | None: gọi sau mỗi token của mẫu `row`;
    trả về danh sách token cần ép ở các bước kế tiếp.
    check_every: số bước giữa hai lần kiểm tra "mọi mẫu đã dừng" (mỗi lần kiểm tra
    buộc CPU chờ GPU, nên không kiểm tra ở mọi bước).
    """
    if not prompt_ids:
        raise ValueError("prompt_ids không được rỗng")
    model.eval()
    device = next(model.parameters()).device
    if pad_id >= model.cfg.vocab_size:          # mô hình thử nghiệm có vocab nhỏ
        pad_id = 0
    B = num_samples
    seq = torch.tensor([list(prompt_ids)] * B, dtype=torch.long, device=device)
    stop = torch.tensor(list(stop_ids) or [-1], device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    logp_sum = torch.zeros(B, dtype=torch.float32, device=device)
    n_new = torch.zeros(B, dtype=torch.long, device=device)
    new_tokens = []
    queues = [[] for _ in range(B)]          # token đang chờ ép của từng mẫu
    n_forced = [0] * B
    rows_so_far = [[] for _ in range(B)] if force_fn is not None else None

    cache = model.new_cache(initial_capacity=len(prompt_ids) + max_new_tokens) if use_cache else None
    inp = seq
    for step in range(max_new_tokens):
        logits, _ = model(inp, cache=cache, last_only=True)
        logits = logits[:, -1, :].float()
        logp_all = F.log_softmax(logits, dim=-1)
        if temperature <= 0:
            tok = logits.argmax(dim=-1)
        else:
            probs = F.softmax(_filter_logits(logits / temperature, top_k, top_p), dim=-1)
            tok = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        if force_fn is not None and any(queues):
            tok = tok.clone()
            for b in range(B):
                if queues[b]:
                    tok[b] = queues[b].pop(0)
                    n_forced[b] += 1
        lp = logp_all.gather(-1, tok[:, None]).squeeze(-1)
        tok = torch.where(finished, torch.full_like(tok, pad_id), tok)
        logp_sum += torch.where(finished, torch.zeros_like(lp), lp)
        n_new += (~finished).long()
        new_tokens.append(tok)
        finished |= torch.isin(tok, stop)
        if force_fn is not None:
            done, toks = finished.tolist(), tok.tolist()
            for b in range(B):
                if not done[b]:
                    rows_so_far[b].append(toks[b])
                    if not queues[b]:
                        queues[b] = list(force_fn(b, rows_so_far[b]) or [])
        if (step + 1) % check_every == 0 and bool(finished.all()):
            break
        seq = torch.cat([seq, tok[:, None]], dim=1)
        inp = tok[:, None] if use_cache else seq

    out = torch.stack(new_tokens, dim=1).tolist() if new_tokens else [[] for _ in range(B)]
    n_new, logp_sum, finished = n_new.tolist(), logp_sum.tolist(), finished.tolist()
    return [{"tokens": out[b][:n_new[b]], "logprob": logp_sum[b],
             "mean_logprob": logp_sum[b] / max(n_new[b], 1), "stopped": finished[b],
             "n_forced": n_forced[b]} for b in range(B)]
