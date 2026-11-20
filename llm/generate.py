"""Sinh văn bản tự hồi quy, có hoặc không dùng KV Cache.

Hỗ trợ greedy (temperature = 0) và lấy mẫu (temperature > 0, có top-k / top-p).
Sinh nhiều mẫu cho CÙNG một prompt bằng cách lặp prompt theo chiều batch,
nên không cần đệm (padding).
"""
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
             top_p=None, stop_ids=(), use_cache=True, generator=None, pad_id=0):
    """Sinh `num_samples` chuỗi tiếp nối `prompt_ids`.

    Trả về danh sách dict (mỗi mẫu một dict):
      tokens   : các token mới sinh, gồm cả token dừng nếu gặp
      logprob  : tổng log-xác suất của các token đó theo mô hình (nhiệt độ 1)
      stopped  : True nếu dừng vì gặp token trong stop_ids
    """
    if not prompt_ids:
        raise ValueError("prompt_ids không được rỗng")
    model.eval()
    device = next(model.parameters()).device
    B = num_samples
    seq = torch.tensor([list(prompt_ids)] * B, dtype=torch.long, device=device)
    stop = torch.tensor(list(stop_ids) or [-1], device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    logp_sum = torch.zeros(B, dtype=torch.float32, device=device)
    n_new = torch.zeros(B, dtype=torch.long, device=device)
    new_tokens = []

    cache = model.new_cache() if use_cache else None
    inp = seq
    for _ in range(max_new_tokens):
        logits, _ = model(inp, cache=cache, last_only=True)
        logits = logits[:, -1, :].float()
        logp_all = F.log_softmax(logits, dim=-1)
        if temperature <= 0:
            tok = logits.argmax(dim=-1)
        else:
            probs = F.softmax(_filter_logits(logits / temperature, top_k, top_p), dim=-1)
            tok = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        lp = logp_all.gather(-1, tok[:, None]).squeeze(-1)
        tok = torch.where(finished, torch.full_like(tok, pad_id), tok)
        logp_sum += torch.where(finished, torch.zeros_like(lp), lp)
        n_new += (~finished).long()
        new_tokens.append(tok)
        finished |= torch.isin(tok, stop)
        if bool(finished.all()):
            break
        seq = torch.cat([seq, tok[:, None]], dim=1)
        inp = tok[:, None] if use_cache else seq

    out = torch.stack(new_tokens, dim=1).tolist() if new_tokens else [[] for _ in range(B)]
    n_new, logp_sum, finished = n_new.tolist(), logp_sum.tolist(), finished.tolist()
    return [{"tokens": out[b][:n_new[b]], "logprob": logp_sum[b], "stopped": finished[b]}
            for b in range(B)]
