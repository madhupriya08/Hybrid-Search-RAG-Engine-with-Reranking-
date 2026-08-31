"""Okapi BM25 ranking over pre-analyzed documents."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


class BM25Index:
    """Okapi BM25 with the standard probabilistic IDF.

    BM25 complements TF-IDF cosine in the hybrid: term frequency saturates via
    ``k1`` instead of growing logarithmically forever, and ``b`` controls how
    hard short passages are favoured over long ones. That different shape is
    exactly why fusing the two beats either alone.
    """

    def __init__(
        self,
        documents: Sequence[Sequence[str]],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ):
        if k1 < 0:
            raise ValueError("k1 must be non-negative")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        self.num_docs = len(documents)
        self.doc_lengths: List[int] = [len(tokens) for tokens in documents]
        self.avg_doc_length: float = (
            sum(self.doc_lengths) / self.num_docs if self.num_docs else 0.0
        )
        self.term_freqs: List[Counter[str]] = [Counter(tokens) for tokens in documents]
        self.doc_freq: Counter[str] = Counter()
        for counts in self.term_freqs:
            self.doc_freq.update(counts.keys())
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freq.items()
        }
        # Postings let scoring touch only documents that share a query term.
        self.postings: Dict[str, List[int]] = {}
        for index, counts in enumerate(self.term_freqs):
            for term in counts:
                self.postings.setdefault(term, []).append(index)

    def score(self, query_tokens: Sequence[str], doc_index: int) -> float:
        """BM25 score of one document against the query."""
        counts = self.term_freqs[doc_index]
        length = self.doc_lengths[doc_index]
        norm = (
            self.k1 * (1 - self.b + self.b * length / self.avg_doc_length)
            if self.avg_doc_length
            else self.k1
        )
        total = 0.0
        for term in set(query_tokens):
            freq = counts.get(term, 0)
            if not freq:
                continue
            total += self.idf[term] * (freq * (self.k1 + 1.0)) / (freq + norm)
        return total

    def search(
        self, query_tokens: Sequence[str], *, top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Return ``(doc_index, bm25_score)`` for the best matches."""
        candidates: set[int] = set()
        for term in set(query_tokens):
            candidates.update(self.postings.get(term, ()))
        hits = [(index, self.score(query_tokens, index)) for index in sorted(candidates)]
        hits = [(index, score) for index, score in hits if score > 0.0]
        hits.sort(key=lambda pair: (-pair[1], pair[0]))
        return hits[:top_k]
