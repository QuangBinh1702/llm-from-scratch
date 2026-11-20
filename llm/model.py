"""Transformer decoder-only kiểu LLaMA, viết bằng PyTorch thuần (torch.nn.Module).

Thành phần (tất cả tự cài đặt, không dùng lớp mô hình dựng sẵn):
  - RMSNorm, chuẩn hóa trước mỗi nhánh (pre-norm) và kết nối residual
  - RoPE: mã hóa vị trí bằng phép quay cặp chiều của q và k
  - Multi-head causal self-attention tự viết, có KV Cache cho sinh tự hồi quy
  - FFN SwiGLU
  - Dùng chung trọng số giữa embedding và LM head
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _upcast(x):
    """Đưa FP16/BF16 lên float32 để tính các bước nhạy số; giữ nguyên float32/float64."""
    return x if x.dtype in (torch.float32, torch.float64) else x.float()


@dataclass
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    ffn_hidden: int = 1024
    block_size: int = 1024      # độ dài chuỗi khi huấn luyện
    rope_max_len: int = 4096    # độ dài tối đa bảng RoPE, đủ cho profiling ở L = 2048
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model phải chia hết cho n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head_dim phải là số chẵn để áp dụng RoPE")

    @property
    def head_dim(self):
        return self.d_model // self.n_heads

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * w. Tính trong float32 để ổn định khi chạy FP16."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = _upcast(x)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.to(xf.dtype)).type_as(x)


def rope_tables(head_dim, max_len, base=10000.0):
    """Bảng cos và sin của RoPE, kích thước (max_len, head_dim / 2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Quay từng cặp chiều (i, i + head_dim/2) của x theo góc của vị trí tương ứng.

    x: (B, H, T, head_dim); cos, sin: (T, head_dim / 2) dùng chung cho cả batch,
    hoặc (B, 1, T, head_dim / 2) khi mỗi chuỗi có vị trí riêng.
    """
    half = x.shape[-1] // 2
    xf = _upcast(x)
    cos, sin = cos.to(xf.dtype), sin.to(xf.dtype)
    x1, x2 = xf[..., :half], xf[..., half:]
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.type_as(x)


class KVCache:
    """Bộ nhớ đệm K và V của mọi lớp attention trong quá trình sinh tự hồi quy.

    Mỗi lớp giữ một cặp tensor (B, H, dung_lượng, head_dim). Đây là tensor động:
    khi đầy, dung lượng tăng gấp đôi và dữ liệu cũ được chép sang. Nhờ vậy mỗi
    bước sinh chỉ ghi thêm một vị trí, thay vì nối lại toàn bộ chuỗi bằng torch.cat.
    """

    def __init__(self, n_layers, initial_capacity=256):
        self.k = [None] * n_layers
        self.v = [None] * n_layers
        self.length = 0                 # số vị trí đã lưu, chung cho mọi lớp
        self.initial_capacity = initial_capacity

    def _ensure_capacity(self, layer, needed, like):
        buf = self.k[layer]
        if buf is not None and needed <= buf.shape[2]:
            return
        cap = max(self.initial_capacity, 1 << math.ceil(math.log2(max(needed, 1))))
        B, H, _, D = like.shape
        new_k = like.new_empty(B, H, cap, D)
        new_v = like.new_empty(B, H, cap, D)
        if buf is not None:
            new_k[:, :, :self.length] = self.k[layer][:, :, :self.length]
            new_v[:, :, :self.length] = self.v[layer][:, :, :self.length]
        self.k[layer], self.v[layer] = new_k, new_v

    def update(self, layer, k_new, v_new):
        """Ghi K, V của các vị trí mới; trả về K, V của toàn bộ chuỗi tính tới giờ."""
        end = self.length + k_new.shape[2]
        self._ensure_capacity(layer, end, k_new)
        self.k[layer][:, :, self.length:end] = k_new
        self.v[layer][:, :, self.length:end] = v_new
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def advance(self, n):
        """Gọi sau khi mọi lớp đã ghi xong n vị trí mới."""
        self.length += n

    def nbytes(self, used_only=True):
        """Dung lượng bộ nhớ của cache (byte): phần đã dùng, hoặc toàn bộ phần đã cấp phát."""
        total = 0
        for buf in self.k + self.v:
            if buf is not None:
                n = buf[:, :, :self.length] if used_only else buf
                total += n.numel() * n.element_size()
        return total


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None, layer_idx=0, attn_mask=None):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        past = 0
        if cache is not None:
            past = cache.length
            k, v = cache.update(layer_idx, k, v)
        Tk = k.shape[2]

        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if attn_mask is not None:
            # Mask tường minh (B, 1, T, Tk), dùng khi các chuỗi trong batch có đệm bên trái.
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        elif T > 1:
            # Truy vấn thứ i (vị trí tuyệt đối past + i) chỉ được nhìn khóa j <= past + i.
            mask = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(diagonal=past)
            scores = scores.masked_fill(~mask, float("-inf"))
        probs = F.softmax(_upcast(scores), dim=-1).type_as(q)
        probs = self.dropout(probs)
        y = (probs @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)


class SwiGLU(nn.Module):
    """FFN(x) = W2 (SiLU(W1 x) * W3 x)."""

    def __init__(self, cfg):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, cache=None, layer_idx=0, attn_mask=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, layer_idx, attn_mask)
        return x + self.ffn(self.ffn_norm(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight          # dùng chung trọng số
        cos, sin = rope_tables(cfg.head_dim, cfg.rope_max_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Thu nhỏ khởi tạo các phép chiếu đổ vào residual (theo GPT-2) để chuỗi
        # cộng dồn qua nhiều lớp không làm phương sai tăng dần.
        for name, p in self.named_parameters():
            if name.endswith("attn.wo.weight") or name.endswith("ffn.w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self):
        """Số tham số (trọng số dùng chung chỉ đếm một lần)."""
        return sum(p.numel() for p in self.parameters())

    def new_cache(self, initial_capacity=256):
        return KVCache(self.cfg.n_layers, initial_capacity)

    def forward(self, idx, targets=None, cache=None, last_only=False, positions=None, attn_mask=None):
        """idx: (B, T) ID token.

        targets: (B, T) ID mục tiêu, -100 ở vị trí không tính loss. Có targets thì
        trả về (logits, loss), không có thì loss = None.
        cache: KVCache để sinh tự hồi quy; idx khi đó chỉ chứa các token mới.
        last_only: chỉ tính logits ở vị trí cuối (tiết kiệm khi sinh).
        positions: (B, T) vị trí RoPE riêng cho từng chuỗi (khi đệm bên trái); mặc định
            là start, start + 1, ... chung cho cả batch.
        attn_mask: (B, 1, T, Tk) bool, True = được nhìn; mặc định là mask nhân quả.
        """
        B, T = idx.shape
        start = cache.length if cache is not None else 0
        if positions is None:
            if start + T > self.cfg.rope_max_len:
                raise ValueError(f"Chuỗi dài {start + T} vượt rope_max_len = {self.cfg.rope_max_len}")
            cos = self.rope_cos[start:start + T]
            sin = self.rope_sin[start:start + T]
        else:
            if int(positions.max()) >= self.cfg.rope_max_len:
                raise ValueError(f"Vị trí {int(positions.max())} vượt rope_max_len = {self.cfg.rope_max_len}")
            cos = self.rope_cos[positions].unsqueeze(1)          # (B, 1, T, head_dim / 2)
            sin = self.rope_sin[positions].unsqueeze(1)

        x = self.drop(self.tok_emb(idx))
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, i, attn_mask)
        if cache is not None:
            cache.advance(T)
        x = self.norm(x)

        if last_only and targets is None:
            return self.lm_head(x[:, -1:, :]), None
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(_upcast(logits).reshape(-1, logits.size(-1)), targets.reshape(-1),
                                   ignore_index=-100)
        return logits, loss
