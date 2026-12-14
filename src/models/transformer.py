"""Model B: Transformer caption decoder over the 196 image tokens (PROJECT_SPEC.md §4.4, TECHNIQUES #36-38, #21).

Same decoder interface as ShowAttendTell (init_state / step / forward), so greedy and beam search work unchanged.
forward returns (logits (B,T-1,V), last-layer cross-attention averaged over heads (B,T-1,196)); that attention
is for heatmaps only (no attention regulariser for this model: uses_att_reg = False).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.data import PAD
from src.models.attention import MultiHeadAttention, causal_mask

MAX_POS = 32   # <start> + 30 words + <end>


def sinusoidal(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class DecoderBlock(nn.Module):
    """pre-LN: x += SA(LN x); x += CA(LN x, img); x += FFN(LN x).  post-LN: x = LN(x + SA(x)) etc."""

    def __init__(self, d: int, heads: int, ffn: int, dropout: float, ln_position: str):
        super().__init__()
        self.pre = ln_position == "pre"
        if ln_position not in ("pre", "post"):
            raise ValueError("ln_position must be 'pre' or 'post'")
        self.self_att = MultiHeadAttention(d, heads, dropout)
        self.cross_att = MultiHeadAttention(d, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.GELU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, img, mask):
        if self.pre:
            h = self.ln1(x)
            x = x + self.drop(self.self_att(h, h, h, mask)[0])
            a, w = self.cross_att(self.ln2(x), img, img)
            x = x + self.drop(a)
            x = x + self.drop(self.ffn(self.ln3(x)))
        else:
            x = self.ln1(x + self.drop(self.self_att(x, x, x, mask)[0]))
            a, w = self.cross_att(x, img, img)
            x = self.ln2(x + self.drop(a))
            x = self.ln3(x + self.drop(self.ffn(x)))
        return x, w


class TransformerCaptioner(nn.Module):
    uses_att_reg = False

    def __init__(self, vocab_size: int, feat_dim: int = 2048, d_model: int = 512, n_layers: int = 3,
                 n_heads: int = 8, ffn: int = 2048, dropout: float = 0.1, n_img: int = 196,
                 pos_enc: str = "learned", ln_position: str = "pre", tie_weights: bool = True,
                 aux_tags: bool = False):
        super().__init__()
        self.vocab_size, self.d = vocab_size, d_model
        self.img_proj = nn.Linear(feat_dim, d_model)
        self.img_pos = nn.Parameter(torch.zeros(1, n_img, d_model))
        nn.init.normal_(self.img_pos, std=0.02)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        if pos_enc == "learned":
            self.word_pos = nn.Parameter(torch.zeros(1, MAX_POS, d_model))
            nn.init.normal_(self.word_pos, std=0.02)
        elif pos_enc == "sinusoidal":
            self.register_buffer("word_pos", sinusoidal(MAX_POS, d_model).unsqueeze(0), persistent=False)
        else:
            raise ValueError("pos_enc must be 'learned' or 'sinusoidal'")
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(DecoderBlock(d_model, n_heads, ffn, dropout, ln_position) for _ in range(n_layers))
        self.final_ln = nn.LayerNorm(d_model) if ln_position == "pre" else nn.Identity()
        self.out = nn.Linear(d_model, vocab_size)
        if tie_weights:
            self.out.weight = self.embed.weight
        self.aux_head = nn.Linear(d_model, vocab_size) if aux_tags else None   # EXTRA-3 multi-task head

    def memory(self, feats: torch.Tensor) -> torch.Tensor:
        """(B,196,feat_dim) -> image tokens (B,196,d)."""
        return self.drop(self.img_proj(feats) + self.img_pos[:, : feats.size(1)])

    def decode(self, tokens: torch.Tensor, memory: torch.Tensor):
        """tokens (B,T) -> hidden (B,T,d), last-layer cross-attention averaged over heads (B,T,N)."""
        t = tokens.size(1)
        x = self.drop(self.embed(tokens) + self.word_pos[:, :t])
        mask = causal_mask(t, tokens.device)
        w = None
        for block in self.blocks:
            x, w = block(x, memory, mask)
        return self.final_ln(x), w.mean(dim=1)

    def aux_logits(self, memory: torch.Tensor) -> torch.Tensor:
        """Multi-label word logits from the mean image token (EXTRA-3)."""
        return self.aux_head(memory.mean(dim=1))

    def forward(self, feats: torch.Tensor, captions: torch.Tensor):
        memory = self.memory(feats)
        h, att = self.decode(captions[:, :-1], memory)
        self._last_memory = memory                     # for the optional aux loss
        return self.out(h), att

    # decoding interface: state = (tokens so far incl. <start>, image memory)
    def init_state(self, feats: torch.Tensor):
        return (torch.zeros(feats.size(0), 0, dtype=torch.long, device=feats.device), self.memory(feats))

    def step(self, prev_words: torch.Tensor, state, feats: torch.Tensor, feats_proj=None):
        tokens, memory = state
        tokens = torch.cat([tokens, prev_words.unsqueeze(1)], dim=1)
        h, att = self.decode(tokens, memory)
        return self.out(h[:, -1]), att[:, -1], (tokens, memory)
