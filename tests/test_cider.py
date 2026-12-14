import pytest

from src.cider import CiderD

REFS = {
    "a": ["a black dog runs on the grass", "a dog is running", "a black dog in a field",
          "the dog runs across the lawn", "a black dog running outside"],
    "b": ["two children play on the beach", "kids playing in the sand", "two kids on a beach",
          "children play near the water", "two young children at the beach"],
    "c": ["a man rides a bike down the street", "a cyclist on a road", "a man on a bicycle",
          "a person riding a bike in the city", "a man cycling on the street"],
}
HYPS = {"a": ["a black dog runs in the grass"], "b": ["two kids play on the beach"], "c": ["a dog on the street"]}


def test_matches_pycocoevalcap_when_document_frequencies_are_the_same():
    from pycocoevalcap.cider.cider import Cider
    _, theirs = Cider().compute_score(REFS, HYPS)
    ours = CiderD(REFS).batch([HYPS[k][0] for k in sorted(REFS)], [REFS[k] for k in sorted(REFS)])
    assert ours == pytest.approx(list(theirs), abs=1e-6)


def test_better_caption_scores_higher():
    c = CiderD(REFS)
    assert c.score("a black dog runs on the grass", REFS["a"]) > c.score("two kids on a beach", REFS["a"])
