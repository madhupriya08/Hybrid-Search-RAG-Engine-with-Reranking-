"""Stage-two lexical reranker.

Stage one (hybrid retrieval) treats every passage as a bag of words, which is
fast but blind to *where* the query terms landed. The reranker re-reads the much
smaller candidate set with order-aware features -- phrase match, proximity,
IDF-weighted coverage -- and mixes that evidence with the stage-one score.

Every feature is bounded in ``[0, 1]`` and reported alongside the result, so a
ranking decision can always be explained rather than just asserted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .fusion import min_max_normalize

DEFAULT_WEIGHTS: Dict[str, float] = {
    "coverage": 0.30,
    "idf_coverage": 0.25,
    "phrase": 0.20,
    "proximity": 0.15,
    "density": 0.05,
    "position": 0.05,
}

# Blend between stage-two evidence and the stage-one retrieval score. Keeping a
# share of stage one stops a short, keyword-stuffed passage from beating a
# genuinely relevant one on surface features alone, but the share is small: the
# stage-two features already encode coverage and term rarity, so stage one is
# effectively a tiebreaker. See scripts/evaluate.py for the sweep behind this
# value -- reranking only beats plain fusion on the sample corpus above ~0.8.
DEFAULT_ALPHA = 0.85

# Match density saturates quickly; beyond a few percent it says little.
_DENSITY_SATURATION = 0.08


@dataclass
class RerankedHit:
    """One candidate after stage-two scoring."""

    index: int
    score: float
    retrieval_score: float
    rerank_score: float
    features: Dict[str, float] = field(default_factory=dict)


class LexicalReranker:
    """Feature-based reranker over ``(query, passage)`` token streams."""

    def __init__(
        self,
        *,
        idf: Optional[Mapping[str, float]] = None,
        weights: Optional[Mapping[str, float]] = None,
        alpha: float = DEFAULT_ALPHA,
    ):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.idf = dict(idf or {})
        self.alpha = alpha
        merged = dict(DEFAULT_WEIGHTS)
        if weights:
            unknown = set(weights) - set(DEFAULT_WEIGHTS)
            if unknown:
                raise ValueError(f"unknown rerank features: {sorted(unknown)}")
            merged.update(weights)
        total = sum(merged.values())
        if total <= 0:
            raise ValueError("rerank weights must sum to a positive value")
        self.weights = {name: value / total for name, value in merged.items()}

    def _term_idf(self, term: str) -> float:
        # Unknown terms are treated as rare, which is the safe assumption for a
        # query word the corpus has never seen.
        return self.idf.get(term, math.log(len(self.idf) + 1.0) + 1.0 if self.idf else 1.0)

    def features(
        self, query_tokens: Sequence[str], doc_tokens: Sequence[str]
    ) -> Dict[str, float]:
        """Compute every stage-two feature for one candidate passage."""
        blank = {name: 0.0 for name in DEFAULT_WEIGHTS}
        if not query_tokens or not doc_tokens:
            return blank

        unique_query = list(dict.fromkeys(query_tokens))
        positions: Dict[str, List[int]] = {}
        for position, token in enumerate(doc_tokens):
            if token in unique_query:
                positions.setdefault(token, []).append(position)

        matched = [term for term in unique_query if term in positions]
        if not matched:
            return blank

        coverage = len(matched) / len(unique_query)

        total_idf = sum(self._term_idf(term) for term in unique_query)
        matched_idf = sum(self._term_idf(term) for term in matched)
        idf_coverage = matched_idf / total_idf if total_idf else 0.0

        phrase = self._longest_phrase(query_tokens, doc_tokens) / len(query_tokens)
        proximity = self._proximity(positions, matched)

        hit_count = sum(len(hits) for hits in positions.values())
        density = hit_count / len(doc_tokens)
        density = density / (density + _DENSITY_SATURATION)

        first_hit = min(hits[0] for hits in positions.values())
        position_score = 1.0 - (first_hit / len(doc_tokens))

        return {
            "coverage": coverage,
            "idf_coverage": idf_coverage,
            "phrase": phrase,
            "proximity": proximity,
            "density": density,
            "position": position_score,
        }

    @staticmethod
    def _longest_phrase(query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> int:
        """Length of the longest contiguous query run appearing in the passage."""
        best = 0
        doc_len = len(doc_tokens)
        for start in range(len(query_tokens)):
            for end in range(len(query_tokens), start + best, -1):
                window = list(query_tokens[start:end])
                span = len(window)
                if span <= best or span > doc_len:
                    continue
                for offset in range(doc_len - span + 1):
                    if list(doc_tokens[offset : offset + span]) == window:
                        best = span
                        break
                if best >= span:
                    break
        return best

    @staticmethod
    def _proximity(positions: Mapping[str, Sequence[int]], matched: Sequence[str]) -> float:
        """1.0 when the matched terms are adjacent, decaying as they spread out."""
        if len(matched) < 2:
            return 1.0 if matched else 0.0
        # Smallest window in the passage that contains one hit of every matched
        # term, found by sweeping the merged, sorted postings.
        merged: List[Tuple[int, str]] = sorted(
            (position, term) for term in matched for position in positions[term]
        )
        needed = len(matched)
        seen: Dict[str, int] = {}
        best_span = None
        left = 0
        for right, (position, term) in enumerate(merged):
            seen[term] = seen.get(term, 0) + 1
            while len(seen) == needed:
                span = position - merged[left][0] + 1
                if best_span is None or span < best_span:
                    best_span = span
                left_term = merged[left][1]
                seen[left_term] -= 1
                if not seen[left_term]:
                    del seen[left_term]
                left += 1
        if not best_span:
            return 0.0
        # A perfectly tight window equals the number of matched terms.
        return needed / best_span

    def score(self, query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> float:
        """Weighted sum of the stage-two features, in ``[0, 1]``."""
        features = self.features(query_tokens, doc_tokens)
        return sum(self.weights[name] * value for name, value in features.items())

    def rerank(
        self,
        query_tokens: Sequence[str],
        candidates: Sequence[Tuple[int, float]],
        doc_tokens: Sequence[Sequence[str]],
        *,
        top_k: Optional[int] = None,
    ) -> List[RerankedHit]:
        """Rescore stage-one candidates and return them in the new order."""
        if not candidates:
            return []

        normalized = min_max_normalize(dict(candidates))
        hits: List[RerankedHit] = []
        for index, retrieval_score in candidates:
            features = self.features(query_tokens, doc_tokens[index])
            rerank_score = sum(
                self.weights[name] * value for name, value in features.items()
            )
            blended = (
                self.alpha * rerank_score
                + (1.0 - self.alpha) * normalized.get(index, 0.0)
            )
            hits.append(
                RerankedHit(
                    index=index,
                    score=blended,
                    retrieval_score=retrieval_score,
                    rerank_score=rerank_score,
                    features=features,
                )
            )
        hits.sort(key=lambda hit: (-hit.score, hit.index))
        return hits[:top_k] if top_k else hits
