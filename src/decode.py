"""Decoding: features -> word ids. Batched greedy and beam search (PROJECT_SPEC.md §6).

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


def _select_state(state, idx: torch.Tensor):
    """Pick beam rows idx from a decoder state (tensor or tuple of tensors)."""
    if isinstance(state, tuple):
        return tuple(_select_state(s, idx) for s in state)
    return state[idx]


@torch.no_grad()
def beam_search(model, feats: torch.Tensor, k: int = 3, max_len: int = MAX_LEN, length_penalty: float = 0.7,
                block_repeat: bool = True):
    """Beam search for ONE image (feats (N,D) or (1,N,D)); the k beams run as one batch.

    Score = sum log p / len^length_penalty, len counting <end>. Immediate word repetition is blocked.
    Returns (word ids without <start>/<end>, attention (len, N) or None).
    """
    if feats.dim() == 2:
        feats = feats.unsqueeze(0)
    device = feats.device
    state = model.init_state(feats)
    prev = torch.full((1,), START, dtype=torch.long, device=device)
    scores = torch.zeros(1, device=device)
    seqs: list[list[int]] = [[]]
    atts: list[list[torch.Tensor]] = [[]]
    finished: list[tuple[float, list[int], list[torch.Tensor]]] = []

    for t in range(max_len + 1):
        live = len(seqs)
        logits, alpha, state = model.step(prev, state, feats.expand(live, -1, -1))
        logp = torch.log_softmax(logits.float(), dim=-1)
        if block_repeat and t > 0:
            logp[torch.arange(live, device=device), prev] = float("-inf")
        if t == max_len:                                   # out of room: only <end> is allowed
            end_only = torch.full_like(logp, float("-inf"))
            end_only[:, END] = logp[:, END].clamp_min(-1e4)
            logp = end_only
        total = (scores.unsqueeze(1) + logp).view(-1)
        top_scores, top_idx = total.topk(min(2 * k, total.numel()))

        new_rows, new_words, new_scores = [], [], []
        for s, flat in zip(top_scores.tolist(), top_idx.tolist()):
            row, word = divmod(flat, logp.size(1))
            if s == float("-inf"):
                break
            if word == END:
                words = seqs[row]
                att = atts[row] + ([alpha[row].float().cpu()] if alpha is not None else [])
                finished.append((s / (len(words) + 1) ** length_penalty, words, att))
            else:
                new_rows.append(row)
                new_words.append(word)
                new_scores.append(s)
            if len(new_rows) + len(finished) >= k:   # each finished caption uses up one of the k beams
                break
        if not new_rows or len(finished) >= k:
            break
        rows = torch.tensor(new_rows, device=device)
        seqs = [seqs[r] + [w] for r, w in zip(new_rows, new_words)]
        atts = [atts[r] + ([alpha[r].float().cpu()] if alpha is not None else []) for r in new_rows]
        state = _select_state(state, rows)
        prev = torch.tensor(new_words, device=device)
        scores = torch.tensor(new_scores, device=device)

    if not finished:                                       # cannot happen with the forced <end>, but be safe
        finished = [(scores[0].item() / (len(seqs[0]) + 1) ** length_penalty, seqs[0], atts[0])]
    _, words, att = max(finished, key=lambda f: f[0])
    # attention rows: one per emitted word (the <end> step's row is dropped)
    alphas = torch.stack(att[: len(words)]) if att and att[0] is not None and words else None
    return words, alphas


@torch.no_grad()
def sample(model, feats: torch.Tensor, max_len: int = MAX_LEN, temperature: float = 1.0) -> list[list[int]]:
    """Batched multinomial sampling (for SCST): word ids without <start>/<end>, at most max_len words."""
    b = feats.size(0)
    state = model.init_state(feats)
    prev = torch.full((b,), START, dtype=torch.long, device=feats.device)
    done = torch.zeros(b, dtype=torch.bool, device=feats.device)
    steps = []
    for _ in range(max_len + 1):
        logits, _, state = model.step(prev, state, feats)
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        prev = torch.multinomial(probs, 1).squeeze(1)
        prev = torch.where(done, torch.full_like(prev, END), prev)
        steps.append(prev)
        done |= prev == END
        if done.all():
            break
    out = []
    for seq in torch.stack(steps, dim=1).tolist():
        n = min(seq.index(END) if END in seq else len(seq), max_len)
        out.append(seq[:n])
    return out
