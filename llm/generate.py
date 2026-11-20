"""Sinh văn bản tự hồi quy, có hoặc không dùng KV Cache.

Hỗ trợ greedy (temperature = 0) và lấy mẫu (temperature > 0, có top-k / top-p).
generate_batch() sinh cho nhiều prompt dài ngắn khác nhau cùng lúc: các prompt được
đệm bên trái bằng <pad>, mỗi chuỗi có vị trí RoPE riêng và mask che phần đệm.
generate() là trường hợp nhiều mẫu cho CÙNG một prompt (không cần đệm).

`force_fn` (tùy chọn) cho phép ép các token kế tiếp của từng chuỗi, ví dụ để một
máy tính điền kết quả phép tính thay cho mô hình (xem llm/calculator.py).
"""
import torch
import torch.nn.functional as F

PAD_ID = 256          # <pad> theo bố cục ID của llm/tokenizer.py


def _filter_logits(logits, top_k=None, top_p=None):
    if top_k is not None and 0 < top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and 0 < top_p < 1:
        sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        drop = torch.cumsum(probs, dim=-1) - probs > top_p   # giữ token đầu tiên vượt ngưỡng
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@torch.no_grad()
def generate_batch(model, prompts, max_new_tokens, temperature=0.0, top_k=None, top_p=None,
                   stop_ids=(), use_cache=True, generator=None, pad_id=PAD_ID, force_fn=None,
                   check_every=16):
    """Sinh tiếp cho từng prompt trong `prompts` (danh sách các danh sách ID).

    Trả về danh sách dict, mỗi prompt một dict:
      tokens       : các token mới sinh, gồm cả token dừng nếu gặp
      logprob      : tổng log-xác suất của các token đó theo mô hình (nhiệt độ 1)
      mean_logprob : logprob chia số token (để so các chuỗi dài ngắn khác nhau)
      stopped      : True nếu dừng vì gặp token trong stop_ids
      n_forced     : số token do force_fn ép vào

    force_fn(row, tokens_so_far) -> list[int] | None: gọi sau mỗi token của chuỗi `row`;
    trả về các token cần ép ở những bước kế tiếp.
    check_every: số bước giữa hai lần kiểm tra "mọi chuỗi đã dừng" (mỗi lần kiểm tra
    buộc CPU chờ GPU, nên không kiểm tra ở mọi bước).
    """
    if not prompts or any(len(p) == 0 for p in prompts):
        raise ValueError("Mỗi prompt phải có ít nhất 1 token")
    model.eval()
    device = next(model.parameters()).device
    if pad_id >= model.cfg.vocab_size:          # mô hình thử nghiệm có vocab nhỏ
        pad_id = 0
    B = len(prompts)
    L = max(len(p) for p in prompts)
    n_pad = torch.tensor([L - len(p) for p in prompts], device=device)
    padded = any(len(p) != L for p in prompts)
    seq = torch.tensor([[pad_id] * (L - len(p)) + list(p) for p in prompts], dtype=torch.long, device=device)
    real = torch.arange(L, device=device)[None, :] >= n_pad[:, None]        # (B, L): False ở phần đệm
    stop = torch.tensor(list(stop_ids) or [-1], device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    logp_sum = torch.zeros(B, dtype=torch.float32, device=device)
    n_new = torch.zeros(B, dtype=torch.long, device=device)
    new_tokens = []
    queues = [[] for _ in range(B)]
    n_forced = [0] * B
    rows_so_far = [[] for _ in range(B)] if force_fn is not None else None

    def full_mask(T_total):
        """Mask nhân quả + che phần đệm; mỗi vị trí luôn được nhìn chính nó để tránh
        hàng toàn -inf (gây NaN) ở các vị trí đệm."""
        idx = torch.arange(T_total, device=device)
        causal = idx[None, :] <= idx[:, None]
        allowed = causal[None] & (real[:, None, :T_total] | torch.eye(T_total, dtype=torch.bool, device=device)[None])
        return allowed[:, None]

    def positions_for(T_total, last_only_step):
        pos = (torch.arange(T_total, device=device)[None, :] - n_pad[:, None]).clamp(min=0)
        return pos[:, -1:] if last_only_step else pos

    cache = model.new_cache(initial_capacity=L + max_new_tokens) if use_cache else None
    for step in range(max_new_tokens):
        T_total = seq.shape[1]
        if not padded:
            inp = seq if (step == 0 or not use_cache) else seq[:, -1:]
            logits, _ = model(inp, cache=cache, last_only=True)
        elif use_cache and step > 0:
            logits, _ = model(seq[:, -1:], cache=cache, last_only=True,
                              positions=positions_for(T_total, True), attn_mask=real[:, None, None, :])
        else:
            logits, _ = model(seq, cache=cache, last_only=True,
                              positions=positions_for(T_total, False), attn_mask=full_mask(T_total))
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
        was_done = finished.tolist() if force_fn is not None else None
        finished |= torch.isin(tok, stop)
        if force_fn is not None:
            done, toks = finished.tolist(), tok.tolist()
            for b in range(B):
                if not was_done[b]:
                    rows_so_far[b].append(toks[b])
                    if not done[b] and not queues[b]:
                        queues[b] = list(force_fn(b, rows_so_far[b]) or [])
        if (step + 1) % check_every == 0 and bool(finished.all()):
            break
        seq = torch.cat([seq, tok[:, None]], dim=1)
        real = torch.cat([real, torch.ones(B, 1, dtype=torch.bool, device=device)], dim=1)

    out = torch.stack(new_tokens, dim=1).tolist() if new_tokens else [[] for _ in range(B)]
    n_new, logp_sum, finished = n_new.tolist(), logp_sum.tolist(), finished.tolist()
    return [{"tokens": out[b][:n_new[b]], "logprob": logp_sum[b],
             "mean_logprob": logp_sum[b] / max(n_new[b], 1), "stopped": finished[b],
             "n_forced": n_forced[b]} for b in range(B)]


def generate(model, prompt_ids, max_new_tokens, num_samples=1, **kwargs):
    """Sinh `num_samples` chuỗi tiếp nối CÙNG một prompt (xem generate_batch)."""
    if not prompt_ids:
        raise ValueError("prompt_ids không được rỗng")
    return generate_batch(model, [list(prompt_ids)] * num_samples, max_new_tokens, **kwargs)
