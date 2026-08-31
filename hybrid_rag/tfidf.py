"""TF-IDF vector space index with cosine similarity scoring."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple


class TfidfIndex:
    """Sparse TF-IDF index over pre-analyzed documents.

    Documents are stored as L2-normalized sparse vectors with sublinear term
    frequency (``1 + log tf``) and smoothed inverse document frequency, so a
    dot product against a normalized query vector *is* the cosine similarity
    and every score lands in ``[0, 1]``.
    """

    def __init__(self, documents: Sequence[Sequence[str]]):
        self.num_docs = len(documents)
        self.doc_freq: Counter[str] = Counter()
        for tokens in documents:
            self.doc_freq.update(set(tokens))
        self.idf: Dict[str, float] = {
            term: math.log((1 + self.num_docs) / (1 + df)) + 1.0
            for term, df in self.doc_freq.items()
        }
        self.doc_vectors: List[Dict[str, float]] = [
            self._vectorize(tokens) for tokens in documents
        ]
        self.doc_lengths: List[int] = [len(tokens) for tokens in documents]

    @property
    def vocabulary(self) -> List[str]:
        return sorted(self.doc_freq)

    def _vectorize(self, tokens: Sequence[str], *, unseen_idf: bool = False) -> Dict[str, float]:
        """Build one L2-normalized sublinear TF-IDF vector."""
        counts = Counter(tokens)
        vector: Dict[str, float] = {}
        for term, count in counts.items():
            idf = self.idf.get(term)
            if idf is None:
                if not unseen_idf:
                    continue  # Out-of-vocabulary terms cannot match anything.
                idf = math.log((1 + self.num_docs) / 1) + 1.0
            vector[term] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(weight * weight for weight in vector.values()))
        if norm:
            for term in vector:
                vector[term] /= norm
        return vector

    def transform(self, tokens: Sequence[str]) -> Dict[str, float]:
        """Public hook for embedding an arbitrary token stream."""
        return self._vectorize(tokens)

    def score(self, query_tokens: Sequence[str], doc_index: int) -> float:
        """Cosine similarity between a query and one indexed document."""
        return self._cosine(self._vectorize(query_tokens), doc_index)

    def _cosine(self, query_vector: Dict[str, float], doc_index: int) -> float:
        doc_vector = self.doc_vectors[doc_index]
        if len(query_vector) > len(doc_vector):
            query_vector, doc_vector = doc_vector, query_vector
        return sum(
            weight * doc_vector.get(term, 0.0) for term, weight in query_vector.items()
        )

    def search(
        self, query_tokens: Sequence[str], *, top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """Return ``(doc_index, cosine_score)`` for the best matches."""
        query_vector = self._vectorize(query_tokens)
        if not query_vector:
            return []
        scored = [
            (index, self._cosine(query_vector, index)) for index in range(self.num_docs)
        ]
        hits = [(index, score) for index, score in scored if score > 0.0]
        hits.sort(key=lambda pair: (-pair[1], pair[0]))
        return hits[:top_k]
