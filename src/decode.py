"""Decoding: features -> word ids. Greedy now; beam search is added in Phase 4 (PROJECT_SPEC.md §6).

Works with any model that has init_state(feats) and step(prev_words, state, feats) -> (logits, alpha, state).
"""
from __future__ import annotations

import torch

from src.data import END, MAX_LEN, START


@torch.no_grad()
def greedy(model, feats: torch.Tensor, max_len: int = MAX_LEN):
    """Batched greedy decoding.

    Returns (words, alphas): words is a list of B id lists without <start>/<end>; alphas is a list of
    B tensors (len, N) with the attention for each emitted word (None if the model has no attention).
    """
    b = feats.size(0)
    state = model.init_state(feats)
    prev = torch.full((b,), START, dtype=torch.long, device=feats.device)
    done = torch.zeros(b, dtype=torch.bool, device=feats.device)
    steps, att = [], []
    for _ in range(max_len + 1):                       # +1 so a 30-word caption can still emit <end>
        logits, alpha, state = model.step(prev, state, feats)
        prev = logits.argmax(-1)
        prev = torch.where(done, torch.full_like(prev, END), prev)
        steps.append(prev)
        att.append(alpha)
        done |= prev == END
        if done.all():
            break
    ids = torch.stack(steps, dim=1).tolist()
    has_att = att[0] is not None
    alphas = torch.stack(att, dim=1).float().cpu() if has_att else None
    words, attn = [], []
    for i, seq in enumerate(ids):
        n = min(seq.index(END) if END in seq else len(seq), max_len)
        words.append(seq[:n])
        attn.append(alphas[i, :n] if has_att else None)
    return words, attn
