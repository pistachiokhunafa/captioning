"""Multi-head attention written by hand (PROJECT_SPEC.md §4.4, TECHNIQUES #36)."""
from __future__ import annotations

import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """Q/K/V/O projections, split into heads, scaled dot-product, mask, dropout.

    forward(query (B,Tq,D), key (B,Tk,D), value (B,Tk,D), mask (Tq,Tk) or (B,Tq,Tk) bool, True = NOT allowed)
    -> output (B,Tq,D), weights (B,H,Tq,Tk).
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.h, self.d_head = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.h, self.d_head).transpose(1, 2)          # (B,H,T,dh)

    def forward(self, query, key, value, mask: torch.Tensor | None = None):
        q, k, v = self.split(self.q(query)), self.split(self.k(key)), self.split(self.v(value))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)           # (B,H,Tq,Tk)
        if scores.dtype in (torch.float16, torch.bfloat16):
            scores = scores.float()                                           # softmax in >= fp32
        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1).to(v.dtype)
        out = self.dropout(weights) @ v                                     # (B,H,Tq,dh)
        b, _, tq, _ = out.shape
        return self.o(out.transpose(1, 2).reshape(b, tq, self.h * self.d_head)), weights


def causal_mask(t: int, device=None) -> torch.Tensor:
    """(t,t) bool, True above the diagonal: position i may not attend to j > i."""
    return torch.ones(t, t, dtype=torch.bool, device=device).triu(1)
