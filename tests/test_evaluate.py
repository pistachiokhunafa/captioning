import pytest

from src import evaluate
from src.evaluate import bleu4, compute_metrics

REFS = {
    "a.jpg": ["a black dog runs on the grass", "a dog is running", "a black dog in a field",
              "the dog runs across the lawn", "a black dog running outside"],
    "b.jpg": ["two children play on the beach", "kids playing in the sand", "two kids on a beach",
              "children play near the water", "two young children at the beach"],
}


def test_identical_caption_gives_bleu4_one():
    hyps = {k: [v[0]] for k, v in REFS.items()}
    m = compute_metrics(REFS, hyps, meteor=False)
    assert m["bleu4"] == pytest.approx(1.0, abs=1e-6)
    assert m["bleu1"] == pytest.approx(1.0, abs=1e-6)
    assert m["rouge_l"] > 0.9 and m["cider"] > 1.0
    assert bleu4(REFS, hyps) == pytest.approx(1.0, abs=1e-6)


def test_wrong_caption_scores_lower():
    good = compute_metrics(REFS, {k: [v[0]] for k, v in REFS.items()}, meteor=False)
    bad = compute_metrics(REFS, {"a.jpg": ["two children play on the beach"],
                                 "b.jpg": ["a black dog runs on the grass"]}, meteor=False)
    assert bad["cider"] < good["cider"] and bad["bleu4"] < good["bleu4"]


def test_rejects_mismatched_ids():
    with pytest.raises(ValueError):
        compute_metrics(REFS, {"a.jpg": ["a dog"]}, meteor=False)


def test_java_stub_does_not_hang(monkeypatch, tmp_path):
    fake = tmp_path / "java"
    fake.write_text("#!/bin/sh\necho 'Unable to locate a Java Runtime.' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert evaluate.java_works() is False
    assert compute_metrics(REFS, {k: [v[0]] for k, v in REFS.items()})["meteor"] is None
