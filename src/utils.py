"""Seeding, device, mixed precision, checkpoints, CSV logging, timing."""
from __future__ import annotations

import contextlib
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """torch / numpy / random seeds; cudnn.deterministic=False for speed (spec §5)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, precision: str = "bf16"):
    """bf16 autocast on CUDA (L40S, no GradScaler needed); plain fp32 elsewhere."""
    if device.type == "cuda" and precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def save_checkpoint(path: Path, **state) -> None:
    """Write to <path>.tmp then rename, so an interrupted save never leaves a broken file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)


class CsvLog:
    """Append rows (dicts with fixed columns) to a CSV, writing the header once."""

    def __init__(self, path: Path, columns: list[str]):
        self.path, self.columns = Path(path), columns
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(columns)

    def write(self, row: dict) -> None:
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in self.columns])


class Timer:
    def __init__(self):
        self.start = time.time()

    def seconds(self) -> float:
        return round(time.time() - self.start, 1)


# --------------------------------------------------------------------------------------------------
# Initialisation, optimisers, schedules (TECHNIQUES #3, #4, #5)
# --------------------------------------------------------------------------------------------------

def init_weights(model: torch.nn.Module, scheme: str = "default") -> None:
    """scheme="default": keep PyTorch's initialisation. scheme="custom": Xavier for Linear layers (He/Kaiming
    for a Linear followed by GELU/ReLU), orthogonal recurrent weights + Xavier input weights for LSTM/GRU
    cells, zero biases, LSTM forget-gate bias = 1. Embeddings and LayerNorm keep their defaults."""
    from torch import nn
    if scheme == "default":
        return
    if scheme != "custom":
        raise ValueError("init must be 'default' or 'custom'")
    modules = list(model.modules())
    for i, m in enumerate(modules):
        if isinstance(m, nn.Linear):
            nxt = modules[i + 1] if i + 1 < len(modules) else None
            if isinstance(nxt, (nn.GELU, nn.ReLU)):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
            elif m.weight.dim() == 2 and not getattr(m, "_tied", False):
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.LSTMCell, nn.GRUCell)):
            nn.init.xavier_uniform_(m.weight_ih)
            nn.init.orthogonal_(m.weight_hh)
            nn.init.zeros_(m.bias_ih)
            nn.init.zeros_(m.bias_hh)
            if isinstance(m, nn.LSTMCell):
                h = m.hidden_size
                with torch.no_grad():
                    m.bias_ih[h:2 * h].fill_(1.0)      # gates are ordered input, forget, cell, output


def build_optimizer(groups: list[dict], name: str, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    """adam | adamw | sgd (momentum 0.9) | rmsprop; weight_decay = L2 (Adam/SGD/RMSprop) or decoupled (AdamW)."""
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(groups, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(groups, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(groups, weight_decay=weight_decay)
    raise ValueError("optimizer must be adam, adamw, sgd or rmsprop")


def warmup_cosine(step: int, warmup: int, total: int) -> float:
    """LR multiplier: linear warmup over `warmup` steps, then cosine decay to 0 at `total` steps."""
    import math
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))
