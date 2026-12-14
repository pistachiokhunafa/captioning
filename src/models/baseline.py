"""Baseline: no-attention CNN-LSTM, Show and Tell style (PROJECT_SPEC.md §4.2).

Mean of the 196 feature vectors -> Linear -> h0, c0 of an LSTMCell; input = word embedding only;
logits = Linear(dropout(h)). Same interface as ShowAttendTell; alpha is always None.
"""
from __future__ import annotations

import torch
from torch import nn

from src.data import PAD


class BaselineLSTM(nn.Module):
    def __init__(self, vocab_size: int, feat_dim: int = 2048, emb_dim: int = 512, hid_dim: int = 512,
                 dropout: float = 0.5):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.init_h = nn.Linear(feat_dim, hid_dim)
        self.init_c = nn.Linear(feat_dim, hid_dim)
        self.lstm = nn.LSTMCell(emb_dim, hid_dim)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hid_dim, vocab_size)

    def init_state(self, feats: torch.Tensor):
        mean = feats.mean(dim=1)
        return self.init_h(mean), self.init_c(mean)

    def step(self, prev_words: torch.Tensor, state, feats: torch.Tensor, feats_proj=None):
        h, c = self.lstm(self.embed(prev_words), state)
        return self.out(self.dropout(h)), None, (h, c)

    def forward(self, feats: torch.Tensor, captions: torch.Tensor):
        """Teacher forcing -> logits (B,T-1,V), None."""
        state = self.init_state(feats)
        logits = []
        for t in range(captions.size(1) - 1):
            lg, _, state = self.step(captions[:, t], state, feats)
            logits.append(lg)
        return torch.stack(logits, dim=1), None
