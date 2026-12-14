import pytest
import torch

from src.data import END, PAD, START
from src.models.baseline import BaselineLSTM
from src.models.sat import ShowAttendTell, attention_entropy, attention_regulariser, caption_loss, sat_loss

V, N, D = 40, 196, 2048


def toy_batch(b: int = 20, seed: int = 0):
    """Random features and captions of different lengths (padded), like collate produces."""
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(b, N, D, generator=g)
    lengths = torch.randint(4, 12, (b,), generator=g)
    caps = torch.full((b, int(lengths.max()) + 2), PAD)
    for i, n in enumerate(lengths.tolist()):
        caps[i, 0] = START
        caps[i, 1:n + 1] = torch.randint(4, V, (n,), generator=g)
        caps[i, n + 1] = END
    return feats, caps


def test_shapes_and_alpha_rows_sum_to_one():
    feats, caps = toy_batch(3)
    logits, alphas = ShowAttendTell(V).eval()(feats, caps)
    assert logits.shape == (3, caps.size(1) - 1, V)
    assert alphas.shape == (3, caps.size(1) - 1, N)
    assert torch.allclose(alphas.sum(-1), torch.ones(3, caps.size(1) - 1), atol=1e-5)
    assert (alphas >= 0).all()


def test_step_matches_forward():
    feats, caps = toy_batch(2)
    model = ShowAttendTell(V).eval()
    logits, _ = model(feats, caps)
    state = model.init_state(feats)
    for t in range(caps.size(1) - 1):
        lg, _, state = model.step(caps[:, t], state, feats)
        assert torch.allclose(lg, logits[:, t], atol=1e-5)


def test_regulariser_nonnegative_zero_when_covered_and_masked():
    targets = torch.tensor([[5, 6, END, PAD, PAD]])
    alphas = torch.zeros(1, 5, 4)
    alphas[0, 0, 0] = alphas[0, 1, 1] = alphas[0, 2, 2] = 1.0           # 3 real steps cover 3 of 4 cells
    assert attention_regulariser(alphas, targets) == pytest.approx(1.0)  # cell 3 never attended: (1-0)^2
    changed = alphas.clone()
    changed[0, 3:, :] = torch.rand(2, 4)                                 # padded steps: must not matter
    assert attention_regulariser(changed, targets) == pytest.approx(1.0)
    covered = torch.zeros(1, 4, 4)
    covered[0, torch.arange(4), torch.arange(4)] = 1.0
    assert attention_regulariser(covered, torch.tensor([[5, 6, 7, END]])) == pytest.approx(0.0)
    assert attention_regulariser(torch.softmax(torch.randn(2, 5, 4), -1), torch.full((2, 5), 7)) >= 0


def test_regulariser_mean_is_sum_over_n():
    alphas = torch.softmax(torch.randn(3, 6, N), -1)
    targets = torch.tensor([[5, 6, 7, END, PAD, PAD]] * 3)
    assert attention_regulariser(alphas, targets, "mean") == pytest.approx(
        float(attention_regulariser(alphas, targets, "sum")) / N, rel=1e-5)


def test_attention_entropy_range():
    assert attention_entropy([torch.full((3, N), 1.0 / N)]) == pytest.approx(1.0, abs=1e-4)
    assert attention_entropy([torch.eye(N)[:5]]) == pytest.approx(0.0, abs=1e-4)


def test_caption_loss_ignores_pad():
    logits = torch.randn(1, 3, V)
    a = caption_loss(logits, torch.tensor([[5, END, PAD]]))
    logits2 = logits.clone()
    logits2[0, 2] = torch.randn(V) * 100                                # change only the padded step
    assert torch.allclose(a, caption_loss(logits2, torch.tensor([[5, END, PAD]])))


@pytest.mark.parametrize("flags", [dict(use_beta=False), dict(deep_output=True)])
def test_ablation_flags_run(flags):
    feats, caps = toy_batch(2)
    logits, alphas = ShowAttendTell(V, **flags)(feats, caps)
    loss, parts = sat_loss(logits, alphas, caps[:, 1:], lambda_att=0.0)
    loss.backward()
    assert parts["att_reg"] == 0.0 and torch.isfinite(loss)


def test_baseline_shapes():
    feats, caps = toy_batch(3)
    logits, alphas = BaselineLSTM(V).eval()(feats, caps)
    assert logits.shape == (3, caps.size(1) - 1, V) and alphas is None


def token_accuracy(logits, targets):
    mask = targets != PAD
    return float((logits.argmax(-1)[mask] == targets[mask]).float().mean())


@pytest.mark.parametrize("make", [lambda: ShowAttendTell(V, dropout=0.0), lambda: BaselineLSTM(V, dropout=0.0)],
                         ids=["sat", "baseline"])
def test_overfits_20_samples(make):
    torch.manual_seed(0)
    feats, caps = toy_batch(20)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(150):
        logits, alphas = model(feats, caps)
        loss = sat_loss(logits, alphas, caps[:, 1:])[0] if alphas is not None else caption_loss(logits, caps[:, 1:])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = token_accuracy(model(feats, caps)[0], caps[:, 1:])
    assert acc > 0.95, f"only {acc:.2f} token accuracy after overfitting"
