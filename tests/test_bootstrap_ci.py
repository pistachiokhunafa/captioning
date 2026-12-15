import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import bootstrap_ci as bc  # noqa: E402

REFS = {
    "a": ["a dog runs on the grass", "a brown dog is running", "the dog runs outside", "a dog in a field",
          "a dog running through grass"],
    "b": ["two children play on a beach", "kids playing in the sand", "two kids at the beach",
          "children on the shore", "two young children play near the water"],
    "c": ["a man rides a bike down a hill", "a cyclist on a dirt path", "a man on a mountain bike",
          "a person biking downhill", "a man riding his bicycle"],
    "d": ["a woman sits on a bench", "a lady resting on a park bench", "a woman sitting outside",
          "a woman on a bench in a park", "a person sits on a wooden bench"],
}
HYPS = {"a": "a dog runs through the grass", "b": "two kids play on the beach", "c": "a man rides a bike",
        "d": "a woman is sitting on a bench in the park"}


def test_per_image_scores_reproduce_pycocoevalcap():
    from src.evaluate import compute_metrics
    m = compute_metrics(REFS, {k: [v] for k, v in HYPS.items()}, meteor=False)
    c, b = bc.Scorer(REFS).per_image(HYPS)
    assert c.mean() == pytest.approx(m["cider"], abs=1e-4)
    assert bc.corpus_bleu4(b.sum(0)) == pytest.approx(m["bleu4"], abs=1e-4)
    assert bc.corpus_bleu4_batch(b.sum(0)[None])[0] == pytest.approx(bc.corpus_bleu4(b.sum(0)))


def test_brevity_penalty_applies_to_short_captions():
    short = {k: " ".join(v.split()[:3]) for k, v in HYPS.items()}
    from src.evaluate import compute_metrics
    m = compute_metrics(REFS, {k: [v] for k, v in short.items()}, meteor=False)
    _, b = bc.Scorer(REFS).per_image(short)
    assert bc.corpus_bleu4(b.sum(0)) == pytest.approx(m["bleu4"], abs=1e-4)


def test_paired_bootstrap_identical_and_better_systems():
    rng = np.random.default_rng(0)
    c = rng.random(500)
    b = np.tile(np.array([10, 11, 10, 9, 8, 7, 6, 4, 3, 2], float), (500, 1))
    same = bc.paired_bootstrap(c, b, c, b, 200, rng)
    assert same["cider"]["delta"] == 0 and same["cider"]["p"] == 1.0
    better = bc.paired_bootstrap(c + 0.2, b, c, b, 200, rng)
    assert better["cider"]["lo"] > 0 and better["cider"]["p"] == pytest.approx(1 / 200)


def test_holm_and_seed_ci():
    assert bc.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    mean, half = bc.seed_ci([0.60, 0.62, 0.61])
    assert mean == pytest.approx(0.61) and half == pytest.approx(4.303 * 0.01 / 3 ** 0.5)
    assert bc.seed_ci([0.5]) == (0.5, None)
