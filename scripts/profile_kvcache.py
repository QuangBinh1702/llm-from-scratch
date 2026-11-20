"""Đo hiệu năng sinh văn bản khi BẬT và TẮT KV Cache (yêu cầu nền tảng của đề).

Với mỗi độ dài ngữ cảnh L, mô hình nhận một prompt dài L token rồi sinh tiếp
--new-tokens token bằng greedy. Đo:
  - First Token Latency : thời gian xử lý cả prompt và sinh token đầu tiên (ms)
  - Next Token Latency  : thời gian trung bình sinh mỗi token sau đó (ms)
  - Tokens/giây         : số token mới chia tổng thời gian sinh
  - VRAM                : bộ nhớ GPU cấp phát thêm lúc cao nhất so với khi chỉ có trọng số (MB)
L = 2048 dài hơn block size khi huấn luyện (1.024): chỉ dùng để đo tốc độ và bộ nhớ,
không phản ánh chất lượng sinh ở độ dài đó.
Tốc độ không phụ thuộc giá trị trọng số, nên có thể đo trên mô hình khởi tạo ngẫu
nhiên hoặc truyền --ckpt để đo trên checkpoint đã huấn luyện.

Ví dụ (Kaggle, GPU T4):
  python scripts/profile_kvcache.py --out results/profiling
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from llm.model import GPT, ModelConfig


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def run_once(model, prompt, new_tokens, use_cache):
    """Sinh greedy, trả về (thời gian từng bước tính bằng giây, số byte KV Cache)."""
    device = prompt.device
    times = []
    # Cấp sẵn dung lượng cho cả chuỗi để phép đo không lẫn chi phí mở rộng cache.
    cache = model.new_cache(initial_capacity=prompt.shape[1] + new_tokens) if use_cache else None
    seq, inp = prompt, prompt
    for _ in range(new_tokens):
        sync(device)
        t0 = time.perf_counter()
        logits, _ = model(inp, cache=cache, last_only=True)
        tok = logits[:, -1].argmax(-1, keepdim=True)
        sync(device)
        times.append(time.perf_counter() - t0)
        seq = torch.cat([seq, tok], dim=1)
        inp = tok if use_cache else seq
    return times, (cache.nbytes() if cache is not None else 0)


def measure(model, L, new_tokens, use_cache, repeats, batch, device, seed=0):
    g = torch.Generator().manual_seed(seed + L)
    prompt = torch.randint(0, model.cfg.vocab_size, (batch, L), generator=g).to(device)
    run_once(model, prompt, min(new_tokens, 8), use_cache)            # khởi động (warm-up)
    firsts, nexts, totals, peaks, cache_bytes = [], [], [], [], 0
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        times, cache_bytes = run_once(model, prompt, new_tokens, use_cache)
        if device.type == "cuda":
            peaks.append((torch.cuda.max_memory_allocated() - base) / 2**20)
        firsts.append(times[0] * 1e3)
        nexts.append(statistics.mean(times[1:]) * 1e3)
        totals.append(sum(times))
    return {
        "L": L, "kv_cache": use_cache, "batch": batch, "new_tokens": new_tokens,
        "first_token_ms": statistics.median(firsts),
        "next_token_ms": statistics.median(nexts),
        "tokens_per_s": batch * new_tokens / statistics.median(totals),
        "peak_extra_vram_mb": statistics.median(peaks) if peaks else None,
        "kv_cache_mb": cache_bytes / 2**20,
    }


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    panels = [("tokens_per_s", "Tokens/giây"), ("first_token_ms", "First Token Latency (ms)"),
              ("next_token_ms", "Next Token Latency (ms)"), ("peak_extra_vram_mb", "VRAM thêm lúc cao nhất (MB)")]
    for ax, (key, title) in zip(axes, panels):
        for on, style, label in ((True, "o-", "Bật KV Cache"), (False, "s--", "Tắt KV Cache")):
            pts = [(r["L"], r[key]) for r in rows if r["kv_cache"] == on and r[key] is not None]
            if pts:
                ax.plot(*zip(*pts), style, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted({r["L"] for r in rows}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel("Độ dài ngữ cảnh L (token)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="checkpoint .pt (mặc định: khởi tạo ngẫu nhiên)")
    ap.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024, 2048])
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--out", default="results/profiling")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        model = GPT(ModelConfig(**ck["config"]))
        model.load_state_dict(ck["model"])
    else:
        torch.manual_seed(0)
        model = GPT(ModelConfig())
    dtype = torch.float16 if (args.dtype == "fp16" and device.type == "cuda") else torch.float32
    model = model.to(device=device, dtype=dtype).eval()
    print(f"Thiết bị: {torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'} | {dtype} | "
          f"{model.num_params():,} tham số | batch {args.batch} | sinh {args.new_tokens} token")

    rows = []
    for L in args.lengths:
        for use_cache in (True, False):
            r = measure(model, L, args.new_tokens, use_cache, args.repeats, args.batch, device)
            rows.append(r)
            vram = f"{r['peak_extra_vram_mb']:8.1f}" if r["peak_extra_vram_mb"] is not None else "     n/a"
            print(f"L={L:5d} | KV Cache {'BẬT' if use_cache else 'TẮT'} | first {r['first_token_ms']:8.2f} ms"
                  f" | next {r['next_token_ms']:8.2f} ms | {r['tokens_per_s']:8.1f} token/s"
                  f" | VRAM thêm {vram} MB | cache {r['kv_cache_mb']:6.2f} MB")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    meta = {"device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
            "dtype": str(dtype), "torch": torch.__version__, "params": model.num_params(),
            "config": model.cfg.to_dict(), "args": vars(args)}
    with open(args.out + ".json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows}, f, ensure_ascii=False, indent=2)
    plot(rows, args.out + ".png")
    print(f"Đã lưu {args.out}.json và {args.out}.png")


if __name__ == "__main__":
    main()
