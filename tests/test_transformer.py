import pytest
import torch

from src.models.sat import caption_loss
from src.models.transformer import TransformerCaptioner
from tests.test_sat import toy_batch

V, D = 40, 2048


def small(**kw):
    args = dict(d_model=64, n_layers=2, n_heads=4, ffn=128, dropout=0.0)
    args.update(kw)
    return TransformerCaptioner(V, **args)


def test_shapes():
    feats, caps = toy_batch(3)
    logits, att = small().eval()(feats, caps)
    assert logits.shape == (3, caps.size(1) - 1, V) and att.shape == (3, caps.size(1) - 1, 196)
    assert torch.allclose(att.sum(-1), torch.ones(3, caps.size(1) - 1), atol=1e-5)


def test_causal_mask_future_token_never_changes_past_outputs():
    torch.manual_seed(0)
    feats, caps = toy_batch(2)
    model = small().eval()
    base, _ = model(feats, caps)
    for t in range(caps.size(1) - 2):
        changed = caps.clone()
        changed[:, t + 1] = (changed[:, t + 1] + 7) % V        # change the input token at position t+1
        out, _ = model(feats, changed)
        assert torch.allclose(out[:, : t + 1], base[:, : t + 1], atol=1e-5), f"position <= {t} changed"


def test_step_matches_forward():
    feats, caps = toy_batch(2)
    model = small().eval()
    logits, _ = model(feats, caps)
    state = model.init_state(feats)
    for t in range(caps.size(1) - 1):
        lg, _, state = model.step(caps[:, t], state, feats)
        assert torch.allclose(lg, logits[:, t], atol=1e-4)


@pytest.mark.parametrize("flags", [dict(ln_position="post"), dict(pos_enc="sinusoidal"), dict(tie_weights=False),
                                   dict(aux_tags=True), dict(feat_dim=768)])
def test_variants_run_and_backprop(flags):
    feats, caps = toy_batch(2)
    if flags.get("feat_dim") == 768:
        feats = feats[..., :768]
    model = small(**flags)
    logits, _ = model(feats, caps)
    loss = caption_loss(logits, caps[:, 1:])
    if flags.get("aux_tags"):
        loss = loss + model.aux_logits(model._last_memory).sum() * 0
    loss.backward()
    assert torch.isfinite(loss)
    if flags.get("tie_weights") is False:
        assert model.out.weight is not model.embed.weight
    elif "tie_weights" not in flags:
        assert model.out.weight is model.embed.weight


def test_overfits_20_samples():
    torch.manual_seed(0)
    feats, caps = toy_batch(20)
    model = small()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(200):
        loss = caption_loss(model(feats, caps)[0], caps[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(feats, caps)[0].argmax(-1)
    mask = caps[:, 1:] != 0
    acc = float((pred[mask] == caps[:, 1:][mask]).float().mean())
    assert acc > 0.95, acc
