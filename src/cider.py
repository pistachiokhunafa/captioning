"""CIDEr-D with fixed document frequencies (used as the SCST reward, TECHNIQUES #41).

pycocoevalcap's Cider recomputes document frequencies from the references it is given, which is fine for
evaluating a test set but not for scoring sampled captions batch by batch. Here the document frequencies are
computed once from a reference corpus (the training captions). Same formula as pycocoevalcap's CIDEr-D:
n = 1..4, tf-idf vectors, clipped cosine, Gaussian length penalty (sigma 6), x10, averaged over n.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


def ngrams(words: list[str], n_max: int = 4) -> Counter:
    return Counter(tuple(words[i:i + n]) for n in range(1, n_max + 1) for i in range(len(words) - n + 1))


class CiderD:
    def __init__(self, corpus_refs: dict[str, list[str]], n: int = 4, sigma: float = 6.0):
        """corpus_refs: {image_id: [reference strings]}; each image's reference set is one document."""
        self.n, self.sigma = n, sigma
        self.df: defaultdict[tuple, float] = defaultdict(float)
        for refs in corpus_refs.values():
            for ng in set(ng for r in refs for ng in ngrams(r.split(), n)):
                self.df[ng] += 1
        self.log_n_docs = math.log(float(len(corpus_refs)))

    def _vec(self, counts: Counter):
        vec = [defaultdict(float) for _ in range(self.n)]
        norm = [0.0] * self.n
        length = 0
        for ng, tf in counts.items():
            k = len(ng) - 1
            df = math.log(max(1.0, self.df.get(ng, 0.0)))
            vec[k][ng] = float(tf) * (self.log_n_docs - df)
            norm[k] += vec[k][ng] ** 2
            if k == 1:
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def _sim(self, vh, vr, nh, nr, lh, lr) -> np.ndarray:
        delta = float(lh - lr)
        val = np.zeros(self.n)
        for k in range(self.n):
            for ng, w in vh[k].items():
                val[k] += min(w, vr[k].get(ng, 0.0)) * vr[k].get(ng, 0.0)
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= nh[k] * nr[k]
            val[k] *= math.e ** (-(delta ** 2) / (2 * self.sigma ** 2))
        return val

    def score(self, hyp: str, refs: list[str]) -> float:
        vh, nh, lh = self._vec(ngrams(hyp.split(), self.n))
        total = np.zeros(self.n)
        for r in refs:
            vr, nr, lr = self._vec(ngrams(r.split(), self.n))
            total += self._sim(vh, vr, nh, nr, lh, lr)
        return float(np.mean(total) / len(refs) * 10.0)

    def batch(self, hyps: list[str], refs: list[list[str]]) -> np.ndarray:
        return np.array([self.score(h, r) for h, r in zip(hyps, refs)])
