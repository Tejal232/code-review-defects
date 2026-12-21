"""Dependency-free Okapi BM25 over tokenised code chunks.

Deliberately pure Python + dicts so the retrieval core is unit-testable and
runs anywhere; an ANN/vector layer is a separate optional component.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._term_freqs: dict[str, Counter[str]] = {}
        self._lengths: dict[str, int] = {}
        self._doc_freq: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self._term_freqs)

    def add(self, doc_id: str, tokens: Iterable[str]) -> None:
        tf = Counter(tokens)
        self._term_freqs[doc_id] = tf
        self._lengths[doc_id] = sum(tf.values())
        for term in tf:
            self._doc_freq[term] += 1

    def scores(self, query: Sequence[str]) -> dict[str, float]:
        if not self._term_freqs:
            return {}
        n_docs = len(self._term_freqs)
        avgdl = sum(self._lengths.values()) / n_docs
        query_tf = Counter(query)
        out: defaultdict[str, float] = defaultdict(float)
        for term, query_weight in query_tf.items():
            df = self._doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for doc_id, tf in self._term_freqs.items():
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                norm = freq + self.k1 * (1.0 - self.b + self.b * self._lengths[doc_id] / avgdl)
                out[doc_id] += idf * query_weight * freq * (self.k1 + 1.0) / norm
        return dict(out)

    def search(self, query: Sequence[str], k: int = 10) -> list[tuple[str, float]]:
        """Top-k (doc_id, score), deterministic: score desc, then doc_id asc."""
        scored = self.scores(query)
        ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]
