"""TECHNIQUES #2: autograd gradients of the attention layers vs numerical gradients (float64, CPU)."""
import torch

from src.models.attention import MultiHeadAttention, causal_mask
from src.models.sat import SoftAttention


def test_soft_attention_gradcheck():
    torch.manual_seed(0)
    att = SoftAttention(feat_dim=6, hid_dim=5, att_dim=4).double()
    feats = torch.randn(2, 7, 6, dtype=torch.float64, requires_grad=True)
    h = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda f, hh: att(f, hh)[0], (feats, h), eps=1e-6, atol=1e-5)


def test_multi_head_attention_gradcheck_with_causal_mask():
    torch.manual_seed(0)
    mha = MultiHeadAttention(8, 2, dropout=0.0).double().eval()
    x = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    mask = causal_mask(4)
    assert torch.autograd.gradcheck(lambda q: mha(q, q, q, mask)[0], (x,), eps=1e-6, atol=1e-5)
