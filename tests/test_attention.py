import pytest
import torch
import torch.nn.functional as F

from src.models.attention import MultiHeadAttention, causal_mask


def reference(mha: MultiHeadAttention, q_in, k_in, v_in, mask=None):
    """Same projections, PyTorch's fused attention."""
    split = lambda x: x.view(x.size(0), x.size(1), mha.h, mha.d_head).transpose(1, 2)
    q, k, v = split(mha.q(q_in)), split(mha.k(k_in)), split(mha.v(v_in))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else ~mask, dropout_p=0.0)
    return mha.o(out.transpose(1, 2).reshape(q_in.size(0), q_in.size(1), -1))


@pytest.mark.parametrize("causal", [False, True])
def test_matches_scaled_dot_product_attention(causal):
    torch.manual_seed(0)
    mha = MultiHeadAttention(64, 8, dropout=0.0).eval()
    x = torch.randn(3, 7, 64)
    mask = causal_mask(7) if causal else None
    ours, weights = mha(x, x, x, mask)
    assert torch.allclose(ours, reference(mha, x, x, x, mask), atol=1e-5)
    assert weights.shape == (3, 8, 7, 7)
    assert torch.allclose(weights.sum(-1), torch.ones(3, 8, 7), atol=1e-5)
    if causal:
        assert (weights.triu(1) == 0).all()


def test_cross_attention_shapes_and_match():
    torch.manual_seed(1)
    mha = MultiHeadAttention(32, 4).eval()
    q, kv = torch.randn(2, 5, 32), torch.randn(2, 196, 32)
    out, w = mha(q, kv, kv)
    assert out.shape == (2, 5, 32) and w.shape == (2, 4, 5, 196)
    assert torch.allclose(out, reference(mha, q, kv, kv), atol=1e-5)
