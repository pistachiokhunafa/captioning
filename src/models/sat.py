"""Model A: Show, Attend and Tell (Xu et al. 2015) with soft attention (PROJECT_SPEC.md §4.3).

Input: grid features a (B,196,2048). Shared decoder interface (also used by the baseline):
    state = model.init_state(feats)                       (h, c)
    logits, alpha, state = model.step(prev_words, state, feats)   one time step
    logits, alphas = model(feats, captions)               teacher forcing over captions[:, :-1]
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from src.data import PAD


class SoftAttention(nn.Module):
    """e_i = w^T tanh(W_a a_i + W_h h);  alpha = softmax(e);  z = sum_i alpha_i a_i."""

    def __init__(self, feat_dim: int, hid_dim: int, att_dim: int = 512):
        super().__init__()
        self.W_a = nn.Linear(feat_dim, att_dim)
        self.W_h = nn.Linear(hid_dim, att_dim)
        self.w = nn.Linear(att_dim, 1)

    def forward(self, feats: torch.Tensor, h: torch.Tensor, feats_proj: torch.Tensor | None = None):
        """feats (B,N,D), h (B,H) -> z (B,D), alpha (B,N). feats_proj = W_a(feats) can be precomputed."""
        if feats_proj is None:
            feats_proj = self.W_a(feats)
        e = self.w(torch.tanh(feats_proj + self.W_h(h).unsqueeze(1))).squeeze(-1)   # (B,N)
        alpha = torch.softmax(e.float(), dim=1).to(feats.dtype)                      # softmax in fp32
        z = (alpha.unsqueeze(-1) * feats).sum(dim=1)                                # (B,D)
        return z, alpha


class ShowAttendTell(nn.Module):
    def __init__(self, vocab_size: int, feat_dim: int = 2048, emb_dim: int = 512, hid_dim: int = 512,
                 att_dim: int = 512, dropout: float = 0.5, use_beta: bool = True, deep_output: bool = False):
        super().__init__()
        self.vocab_size, self.use_beta, self.deep_output = vocab_size, use_beta, deep_output
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.attention = SoftAttention(feat_dim, hid_dim, att_dim)
        self.init_h = nn.Linear(feat_dim, hid_dim)
        self.init_c = nn.Linear(feat_dim, hid_dim)
        self.f_beta = nn.Linear(hid_dim, feat_dim)
        self.lstm = nn.LSTMCell(emb_dim + feat_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)
        if deep_output:   # p(y_t) ~ exp(L_o(E y_{t-1} + L_h h_t + L_z z_t))
            self.L_h = nn.Linear(hid_dim, emb_dim)
            self.L_z = nn.Linear(feat_dim, emb_dim)
            self.out = nn.Linear(emb_dim, vocab_size)
        else:
            self.out = nn.Linear(hid_dim, vocab_size)

    def init_state(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h0 = tanh(W_h0 mean(a)), c0 = tanh(W_c0 mean(a))."""
        mean = feats.mean(dim=1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, prev_words: torch.Tensor, state, feats: torch.Tensor, feats_proj: torch.Tensor | None = None):
        """One step. prev_words (B,) -> logits (B,V), alpha (B,N), new state."""
        h, c = state
        emb = self.embed(prev_words)
        z, alpha = self.attention(feats, h, feats_proj)
        if self.use_beta:
            z = torch.sigmoid(self.f_beta(h)) * z
        h, c = self.lstm(torch.cat([emb, z], dim=1), (h, c))
        if self.deep_output:
            logits = self.out(self.dropout(emb + self.L_h(h) + self.L_z(z)))
        else:
            logits = self.out(self.dropout(h))
        return logits, alpha, (h, c)

    def forward(self, feats: torch.Tensor, captions: torch.Tensor):
        """Teacher forcing: captions (B,T) incl. <start>/<end> -> logits (B,T-1,V), alphas (B,T-1,N)."""
        state = self.init_state(feats)
        feats_proj = self.attention.W_a(feats)      # same every step: compute once
        logits, alphas = [], []
        for t in range(captions.size(1) - 1):
            lg, al, state = self.step(captions[:, t], state, feats, feats_proj)
            logits.append(lg)
            alphas.append(al)
        return torch.stack(logits, dim=1), torch.stack(alphas, dim=1)


def attention_regulariser(alphas: torch.Tensor, targets: torch.Tensor, reduce: str = "sum") -> torch.Tensor:
    """sum_i (1 - sum_t alpha_ti)^2 (reduce="sum", spec) or its mean over the N positions (reduce="mean",
    = sum / N), averaged over the batch; steps whose target is <pad> are masked out."""
    mask = (targets != PAD).unsqueeze(-1).to(alphas.dtype)          # (B,T-1,1)
    coverage = (alphas * mask).sum(dim=1)                           # (B,N)
    per_position = (1.0 - coverage) ** 2
    if reduce == "sum":
        return per_position.sum(dim=1).mean()
    if reduce == "mean":
        return per_position.mean()
    raise ValueError(f"reduce must be 'sum' or 'mean', not {reduce!r}")


def attention_entropy(alphas: list[torch.Tensor]) -> float:
    """Mean entropy of each word's attention divided by log(N): 1.0 = uniform (no focus), lower = focused."""
    import math
    rows = torch.cat([a.float() for a in alphas if a is not None and len(a)], dim=0)
    ent = -(rows.clamp_min(1e-12) * rows.clamp_min(1e-12).log()).sum(-1)
    return round(float(ent.mean() / math.log(rows.shape[1])), 4)


def caption_loss(logits: torch.Tensor, targets: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy over non-<pad> targets. logits (B,T-1,V), targets (B,T-1)."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                           ignore_index=PAD, label_smoothing=label_smoothing)


def sat_loss(logits, alphas, targets, lambda_att: float = 1.0, reduce: str = "sum") -> tuple[torch.Tensor, dict]:
    """CE + lambda * doubly stochastic attention regulariser. Returns (loss, parts for logging)."""
    ce = caption_loss(logits, targets)
    reg = attention_regulariser(alphas.float(), targets, reduce) if lambda_att else torch.zeros((), device=logits.device)
    return ce + lambda_att * reg, {"ce": ce.item(), "att_reg": reg.item()}
