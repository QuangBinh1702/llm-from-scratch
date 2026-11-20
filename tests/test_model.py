"""Kiểm thử Transformer và KV Cache. Chạy:  python tests/test_model.py   (hoặc pytest)"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from llm.generate import generate, generate_batch
from llm.model import GPT, KVCache, ModelConfig, apply_rope, rope_tables

torch.manual_seed(0)
SMALL = ModelConfig(vocab_size=97, d_model=32, n_layers=3, n_heads=4, ffn_hidden=64,
                    block_size=64, rope_max_len=128)


def small_model(dtype=torch.float64):
    torch.manual_seed(0)
    return GPT(SMALL).to(dtype).eval()


def test_default_config_param_count():
    # Con số này được ghi trong đề cương (khoảng 13,8 triệu tham số).
    assert GPT(ModelConfig()).num_params() == 13_767_552


def test_shapes_and_loss():
    m = small_model()
    x = torch.randint(0, 97, (2, 10))
    logits, loss = m(x)
    assert logits.shape == (2, 10, 97) and loss is None
    logits, loss = m(x, targets=x)
    assert loss.ndim == 0 and torch.isfinite(loss)
    last, _ = m(x, last_only=True)
    assert torch.allclose(last[:, 0], logits[:, -1])


def test_loss_ignores_masked_targets():
    m = small_model()
    x = torch.randint(0, 97, (2, 10))
    y = x.clone()
    y[:, :6] = -100
    _, loss_masked = m(x, targets=y)
    logits, _ = m(x)
    ref = torch.nn.functional.cross_entropy(logits[:, 6:].reshape(-1, 97), x[:, 6:].reshape(-1))
    assert torch.allclose(loss_masked, ref)


def test_causality():
    m = small_model()
    x = torch.randint(0, 97, (1, 12))
    y = x.clone()
    y[0, 8:] = (y[0, 8:] + 1) % 97          # đổi các token tương lai
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[:, :8], b[:, :8])
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_kv_cache_matches_full_forward():
    m = small_model()
    x = torch.randint(0, 97, (3, 40))
    full, _ = m(x)
    # Nạp prompt theo các đoạn dài ngắn khác nhau, rồi từng token một.
    for chunks in ([40], [1] * 40, [7, 1, 1, 13, 18], [16, 16, 8]):
        cache = KVCache(SMALL.n_layers, initial_capacity=4)   # buộc cache phải tăng dung lượng nhiều lần
        outs, pos = [], 0
        for c in chunks:
            o, _ = m(x[:, pos:pos + c], cache=cache)
            outs.append(o)
            pos += c
        inc = torch.cat(outs, dim=1)
        assert cache.length == 40
        assert torch.allclose(inc, full, atol=1e-10), (chunks, (inc - full).abs().max())


def test_kv_cache_memory_accounting():
    m = small_model(torch.float32)
    cache = m.new_cache(initial_capacity=8)
    m(torch.randint(0, 97, (2, 5)), cache=cache)
    # 2 (K và V) x 3 lớp x batch 2 x 4 head x 5 vị trí x 8 chiều x 4 byte
    assert cache.nbytes() == 2 * 3 * 2 * 4 * 5 * 8 * 4
    assert cache.nbytes(used_only=False) == 2 * 3 * 2 * 4 * 8 * 8 * 4


def test_rope_depends_only_on_relative_position():
    cos, sin = rope_tables(8, 64)
    q, k = torch.randn(8, dtype=torch.float64), torch.randn(8, dtype=torch.float64)

    def rot(v, pos):
        return apply_rope(v.view(1, 1, 1, 8), cos[pos:pos + 1].double(), sin[pos:pos + 1].double()).view(8)

    d1 = rot(q, 10) @ rot(k, 3)
    d2 = rot(q, 37) @ rot(k, 30)
    assert torch.allclose(d1, d2)
    assert torch.allclose(rot(q, 0), q)          # vị trí 0 không quay
    assert torch.allclose(rot(q, 5).norm(), q.norm())


def test_generate_greedy_same_with_and_without_cache():
    m = small_model()
    prompt = [5, 17, 42, 3]
    a = generate(m, prompt, 30, use_cache=True)[0]
    b = generate(m, prompt, 30, use_cache=False)[0]
    assert a["tokens"] == b["tokens"] and len(a["tokens"]) == 30
    assert abs(a["logprob"] - b["logprob"]) < 1e-4


def test_generate_logprob_matches_forward():
    m = small_model()
    prompt = [1, 2, 3]
    out = generate(m, prompt, 12)[0]
    seq = torch.tensor([prompt + out["tokens"]])
    logits, _ = m(seq)
    lp = torch.log_softmax(logits[0, len(prompt) - 1:-1], -1)
    ref = lp.gather(-1, torch.tensor(out["tokens"])[:, None]).sum().item()
    # generate() cộng log-xác suất trong float32 nên chỉ khớp tới khoảng 1e-6.
    assert abs(ref - out["logprob"]) < 1e-4, (ref, out["logprob"])


def test_generate_stops_and_pads():
    m = small_model()
    first = generate(m, [9, 9], 1)[0]["tokens"][0]
    outs = generate(m, [9, 9], 20, num_samples=3, stop_ids=[first])
    for o in outs:
        assert o["tokens"] == [first] and o["stopped"]
    g = torch.Generator().manual_seed(1)
    samples = generate(m, [9, 9], 15, num_samples=8, temperature=1.0, generator=g, stop_ids=[first])
    for s in samples:
        assert (s["stopped"] and s["tokens"][-1] == first and first not in s["tokens"][:-1]) or \
               (not s["stopped"] and len(s["tokens"]) == 15 and first not in s["tokens"])


def test_sampling_is_reproducible_and_top_k_respected():
    m = small_model()
    s1 = generate(m, [4, 4], 10, num_samples=4, temperature=1.0, generator=torch.Generator().manual_seed(3))
    s2 = generate(m, [4, 4], 10, num_samples=4, temperature=1.0, generator=torch.Generator().manual_seed(3))
    assert [x["tokens"] for x in s1] == [x["tokens"] for x in s2]
    logits, _ = m(torch.tensor([[4, 4]]), last_only=True)
    allowed = set(torch.topk(logits[0, -1], 3).indices.tolist())
    for x in generate(m, [4, 4], 1, num_samples=50, temperature=1.0, top_k=3,
                      generator=torch.Generator().manual_seed(0)):
        assert x["tokens"][0] in allowed


def test_can_overfit_tiny_batch():
    torch.manual_seed(0)
    m = GPT(SMALL)
    x = torch.randint(0, 97, (4, 33))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        _, loss = m(x[:, :-1], targets=x[:, 1:])
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first, (first, loss.item())


def test_force_fn_overrides_tokens():
    m = small_model()
    calls = []

    def force(row, toks):
        calls.append((row, list(toks)))
        return [11, 12] if len(toks) == 2 else None

    outs = generate(m, [9, 9], 8, num_samples=2, temperature=1.0, force_fn=force,
                    generator=torch.Generator().manual_seed(0))
    for o in outs:
        assert o["tokens"][2:4] == [11, 12] and o["n_forced"] == 2
    free = generate(m, [9, 9], 8)[0]
    assert free["n_forced"] == 0
    assert abs(free["mean_logprob"] * len(free["tokens"]) - free["logprob"]) < 1e-6


def test_batched_prompts_with_left_padding_match_individual():
    m = small_model()
    prompts = [[5, 17, 42, 3, 8, 1, 9], [7], [11, 12, 13], [40, 41, 42, 43, 44, 45, 46]]
    for use_cache in (True, False):
        batched = generate_batch(m, prompts, 12, use_cache=use_cache, check_every=1)
        for p, b in zip(prompts, batched):
            single = generate(m, p, 12)[0]
            assert b["tokens"] == single["tokens"], (use_cache, p)
            assert abs(b["logprob"] - single["logprob"]) < 1e-4


def test_batched_logits_match_unpadded_forward():
    m = small_model()
    a, b = [3, 4, 5, 6, 7, 8], [9, 10]
    ref_b, _ = m(torch.tensor([b]))
    idx = torch.tensor([a, [0] * 4 + b])
    pos = torch.tensor([list(range(6)), [0, 0, 0, 0, 0, 1]])
    real = torch.tensor([[True] * 6, [False] * 4 + [True] * 2])
    causal = torch.ones(6, 6, dtype=torch.bool).tril()
    mask = (causal[None] & (real[:, None, :] | torch.eye(6, dtype=torch.bool)[None]))[:, None]
    out, _ = m(idx, positions=pos, attn_mask=mask)
    assert torch.allclose(out[1, 4:], ref_b[0], atol=1e-10)
    assert torch.isfinite(out).all()


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ĐẠT ", name)
    print(f"\nTất cả {len(tests)} kiểm thử đều đạt.")
