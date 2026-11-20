"""Hàm dùng chung cho huấn luyện: đọc dữ liệu, lịch learning rate, lưu và nạp checkpoint."""
import math
import os

import numpy as np
import torch

from llm.model import GPT, ModelConfig


class TokenStream:
    """Đọc các cửa sổ ngẫu nhiên dài block_size + 1 từ file token uint16 (memmap)."""

    def __init__(self, path, block_size, seed=0):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if len(self.data) <= block_size + 1:
            raise ValueError(f"{path} chỉ có {len(self.data)} token, ít hơn block_size")
        self.block_size = block_size
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.data)

    def batch(self, batch_size, device):
        starts = self.rng.integers(0, len(self.data) - self.block_size - 1, size=batch_size)
        win = np.stack([self.data[s:s + self.block_size + 1].astype(np.int64) for s in starts])
        win = torch.from_numpy(win)
        x, y = win[:, :-1], win[:, 1:]
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)


def cosine_lr(step, max_lr, min_lr, warmup, total):
    """Tăng tuyến tính trong `warmup` bước đầu, rồi giảm theo cosine về min_lr ở bước `total`."""
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    """AdamW; chỉ áp weight decay cho ma trận trọng số (2 chiều), không cho norm."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    kwargs = {"fused": True} if torch.cuda.is_available() else {}
    return torch.optim.AdamW(groups, lr=lr, betas=betas, **kwargs)


def save_checkpoint(path, model, optimizer=None, scaler=None, **extra):
    tmp = path + ".tmp"
    state = {"model": model.state_dict(), "config": model.cfg.to_dict(), **extra}
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        state["scaler"] = scaler.state_dict()
    torch.save(state, tmp)
    os.replace(tmp, path)        # ghi xong mới đổi tên, tránh hỏng file khi phiên bị ngắt


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(ModelConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device), ck
