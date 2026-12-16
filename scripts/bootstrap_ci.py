"""Confidence intervals and paired significance tests (PROJECT_SPEC.md §6, Phase 8).

    python scripts/bootstrap_ci.py [--resamples 1000] [--seed 0]

Inputs: results/runs/<id>/test_captions.json (scripts/decode_test.py) and results/runs/<id>/metrics.json.
Outputs:
    results/seed_ci.csv       mean ± 95 % CI over seeds (t distribution) of the recorded test CIDEr / BLEU-4
    results/paired_tests.csv  paired bootstrap over the 1,000 test images for each "A vs B" comparison:
                              Δ CIDEr and Δ BLEU-4 with 95 % percentile CIs, two-sided p, Holm-adjusted p

Method
- Per-image CIDEr-D with document frequencies from the test references (= pycocoevalcap's Cider; the mean over
  images equals the corpus score). BLEU-4 is corpus-level, so each image keeps its n-gram match counts and
  lengths and every resample recomputes corpus BLEU-4 from the summed counts (= pycocoevalcap's Bleu).
- Both systems are scored on the same resampled images (paired). A system with several seeds contributes the
  per-image CIDEr averaged over its seeds and the BLEU counts summed over its seeds; single-seed ablations are
  paired seed 0 against seed 0 of the reference.
- The image bootstrap measures test-set sampling error only, not seed-to-seed training variance; the seed
  CIs (headline rows) cover that.
- p (two-sided) = 2 × the smaller tail fraction of Δ ≤ 0 / Δ ≥ 0 over resamples, floored at 1/resamples. Holm's
  step-down correction is applied over all comparisons in the file.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}       # Student t, two-sided 95 %
HEADLINE = ["baseline-frozen", "sat-frozen", "sat-ft", "tf3-frozen", "tf3-ft", "tf3-clip"]
# (label, A, B): Δ = A − B. Headline pairs use every seed both systems have.
COMPARISONS = [
    ("attention (Model A vs no-attention baseline)", "sat-frozen", "baseline-frozen"),
    ("fine-tune layer4, Model A", "sat-ft", "sat-frozen"),
    ("fine-tune layer4, Model B", "tf3-ft", "tf3-frozen"),
    ("Transformer vs LSTM, frozen", "tf3-frozen", "sat-frozen"),
    ("Transformer vs LSTM, fine-tuned", "tf3-ft", "sat-ft"),
    ("CLIP vs ResNet-101 features, Model B frozen", "tf3-clip", "tf3-frozen"),
]


# ---------------------------------------------------------------- per-image statistics
def ngram_counts(words: list[str], n: int) -> Counter:
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def bleu_stats(hyp: str, refs: list[str]) -> np.ndarray:
    """[testlen, closest reflen, guess_1..4, correct_1..4] as in pycocoevalcap's BleuScorer ('closest')."""
    h = hyp.split()
    rs = [r.split() for r in refs]
    testlen = len(h)
    reflen = min((abs(len(r) - testlen), len(r)) for r in rs)[1]
    out = [testlen, reflen]
    guess, correct = [], []
    for n in range(1, 5):
        hc = ngram_counts(h, n)
        maxref: Counter = Counter()
        for r in rs:
            for ng, c in ngram_counts(r, n).items():
                maxref[ng] = max(maxref[ng], c)
        guess.append(max(0, testlen - n + 1))
        correct.append(sum(min(c, maxref[ng]) for ng, c in hc.items()))
    return np.array(out + guess + correct, dtype=np.float64)


def corpus_bleu4(stats: np.ndarray) -> float:
    """Corpus BLEU-4 from summed bleu_stats rows (pycocoevalcap: tiny/small smoothing, brevity penalty)."""
    tiny, small = 1e-15, 1e-9
    testlen, reflen = stats[0], stats[1]
    logp = sum(math.log((stats[6 + k] + tiny) / (stats[2 + k] + small)) for k in range(4)) / 4
    bleu = math.exp(logp)
    if testlen < reflen:
        bleu *= math.exp(1 - reflen / (testlen + tiny))
    return bleu


def corpus_bleu4_batch(stats: np.ndarray) -> np.ndarray:
    """Vectorised corpus_bleu4 over rows of already-summed stats, shape (R, 10)."""
    tiny, small = 1e-15, 1e-9
    logp = np.log((stats[:, 6:10] + tiny) / (stats[:, 2:6] + small)).mean(axis=1)
    bp = np.where(stats[:, 0] < stats[:, 1], np.exp(1 - stats[:, 1] / (stats[:, 0] + tiny)), 1.0)
    return np.exp(logp) * bp


class Scorer:
    def __init__(self, refs: dict[str, list[str]]):
        from src.cider import CiderD
        self.names = sorted(refs)
        self.refs = refs
        self.cider = CiderD(refs)          # document frequencies from the evaluated references, as pycocoevalcap

    def per_image(self, captions: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
        """(CIDEr per image (N,), BLEU stats per image (N, 10)) in self.names order."""
        c = np.array([self.cider.score(captions[n], self.refs[n]) for n in self.names])
        b = np.stack([bleu_stats(captions[n], self.refs[n]) for n in self.names])
        return c, b


# ---------------------------------------------------------------- bootstrap
def paired_bootstrap(ca, ba, cb, bb, resamples: int, rng: np.random.Generator) -> dict:
    """Δ = A − B on resampled images. ca/cb (N,) per-image CIDEr; ba/bb (N, 10) per-image BLEU stats."""
    n = len(ca)
    idx = rng.integers(0, n, size=(resamples, n))
    d_cider = ca[idx].mean(1) - cb[idx].mean(1)
    d_bleu = corpus_bleu4_batch(ba[idx].sum(1)) - corpus_bleu4_batch(bb[idx].sum(1))

    def summary(point: float, dist: np.ndarray) -> dict:
        lo, hi = np.percentile(dist, [2.5, 97.5])
        p = min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()))
        return {"delta": point, "lo": float(lo), "hi": float(hi), "p": max(float(p), 1.0 / resamples)}

    return {"cider": summary(float(ca.mean() - cb.mean()), d_cider),
            "bleu4": summary(corpus_bleu4(ba.sum(0)) - corpus_bleu4(bb.sum(0)), d_bleu)}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def seed_ci(values: list[float]) -> tuple[float, float | None]:
    """(mean, half-width of the 95 % t interval) or (value, None) for one seed."""
    if len(values) < 2:
        return values[0], None
    return statistics.mean(values), T975[len(values) - 1] * statistics.stdev(values) / math.sqrt(len(values))


# ---------------------------------------------------------------- main
def load_runs(root: Path) -> dict[str, dict[int, dict]]:
    """{name: {seed: {"captions", "metrics"}}} for runs that have test_captions.json."""
    from build_readme_tables import RUN_ID
    runs: dict[str, dict[int, dict]] = {}
    for d in sorted((root / "results" / "runs").iterdir()):
        m = RUN_ID.match(d.name)
        tc = d / "test_captions.json"
        if not m or not tc.exists():
            continue
        runs.setdefault(m.group(2), {})[int(m.group(3))] = {
            "captions": json.loads(tc.read_text())["captions"],
            "metrics": json.loads((d / "metrics.json").read_text())}
    return runs


def comparisons(runs: dict) -> list[tuple[str, str, str, list[int]]]:
    """(label, A, B, seeds) for every comparison whose runs exist; ablations use seed 0 vs seed 0."""
    from build_readme_tables import ABLATIONS
    out = []
    for label, a, b in COMPARISONS:
        if a in runs and b in runs:
            seeds = sorted(set(runs[a]) & set(runs[b]))
            if seeds:
                out.append((label, a, b, seeds))
    done = {(a, b) for _, a, b, _ in out}
    for aid, change, a, b in ABLATIONS:
        if (a, b) in done:                     # already compared over all shared seeds above
            continue
        if a in runs and b in runs and 0 in runs[a] and 0 in runs[b]:
            out.append((f"{aid}: {change}", a, b, [0]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(ROOT / "data"))
    a = ap.parse_args()
    from src.data import load_flickr8k, references
    refs = references(load_flickr8k(Path(a.data)), "test")
    scorer = Scorer(refs)
    runs = load_runs(ROOT)
    if not runs:
        print("no test_captions.json found: run scripts/decode_test.py first")
        return 1

    cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}

    def scores(name: str, seed: int):
        if (name, seed) not in cache:
            cache[(name, seed)] = scorer.per_image(runs[name][seed]["captions"])
        return cache[(name, seed)]

    # sanity: per-image scores reproduce pycocoevalcap's corpus scores on the decoded captions
    from src.evaluate import compute_metrics
    name0, seed0 = next(iter(runs.items()))[0], sorted(next(iter(runs.values())))[0]
    caps0 = runs[name0][seed0]["captions"]
    ref_m = compute_metrics(refs, {k: [v] for k, v in caps0.items()}, meteor=False)
    c0, b0 = scores(name0, seed0)
    assert abs(c0.mean() - ref_m["cider"]) < 1e-3, (c0.mean(), ref_m["cider"])
    assert abs(corpus_bleu4(b0.sum(0)) - ref_m["bleu4"]) < 1e-3, (corpus_bleu4(b0.sum(0)), ref_m["bleu4"])

    # 1. seed CIs of the recorded test scores
    rows = []
    for name in [n for n in HEADLINE if n in runs] + sorted(n for n in runs if n not in HEADLINE):
        seeds = sorted(runs[name])
        for metric in ("cider", "bleu4"):
            mean, half = seed_ci([runs[name][s]["metrics"][metric] for s in seeds])
            rows.append({"run": name, "metric": metric, "seeds": " ".join(map(str, seeds)), "n": len(seeds),
                         "mean": round(mean, 4), "ci95_half": "" if half is None else round(half, 4)})
    with (ROOT / "results" / "seed_ci.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # 2. paired bootstrap
    rng = np.random.default_rng(a.seed)
    results = []
    for label, ra, rb, seeds in comparisons(runs):
        ca = np.mean([scores(ra, s)[0] for s in seeds], axis=0)
        cb = np.mean([scores(rb, s)[0] for s in seeds], axis=0)
        ba = np.sum([scores(ra, s)[1] for s in seeds], axis=0)
        bb = np.sum([scores(rb, s)[1] for s in seeds], axis=0)
        r = paired_bootstrap(ca, ba, cb, bb, a.resamples, rng)
        results.append({"comparison": label, "a": ra, "b": rb, "seeds": " ".join(map(str, seeds)), **{
            f"{m}_{k}": round(v, 4) for m in ("cider", "bleu4") for k, v in r[m].items()}})
    for m in ("cider", "bleu4"):
        for row, p in zip(results, holm([row[f"{m}_p"] for row in results])):
            row[f"{m}_p_holm"] = round(p, 4)
    with (ROOT / "results" / "paired_tests.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    sig = sum(r["cider_p_holm"] < 0.05 for r in results)
    print(f"{len(rows) // 2} systems -> results/seed_ci.csv; {len(results)} comparisons -> results/paired_tests.csv; "
          f"{sig} of {len(results)} significant on CIDEr after Holm (alpha 0.05)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
