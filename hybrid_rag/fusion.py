"""Score fusion strategies for combining lexical retrievers.

Two retrievers with different score scales cannot simply be added: BM25 is
unbounded and corpus-dependent, cosine lives in ``[0, 1]``. The two strategies
here take opposite approaches -- ``weighted_fusion`` normalizes the scores and
keeps their magnitudes, ``reciprocal_rank_fusion`` throws the magnitudes away
and trusts only the ordering.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

Ranking = Sequence[Tuple[int, float]]

DEFAULT_RRF_K = 60


def min_max_normalize(scores: Mapping[int, float]) -> Dict[int, float]:
    """Rescale scores into ``[0, 1]``; a flat ranking normalizes to all ones."""
    if not scores:
        return {}
    values = list(scores.values())
    lowest, highest = min(values), max(values)
    if highest - lowest < 1e-12:
        return {key: 1.0 for key in scores}
    span = highest - lowest
    return {key: (value - lowest) / span for key, value in scores.items()}


def weighted_fusion(
    rankings: Iterable[Ranking],
    *,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> List[Tuple[int, float]]:
    """Normalize each ranking, then combine with per-retriever weights.

    A document missing from one retriever's list contributes 0 from that
    retriever rather than being dropped, so a strong single-retriever hit can
    still surface.
    """
    rankings = [list(ranking) for ranking in rankings]
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must have one entry per ranking")
    total_weight = sum(weights)
    if total_weight <= 0:
        raise ValueError("weights must sum to a positive value")

    fused: Dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        normalized = min_max_normalize(dict(ranking))
        for key, value in normalized.items():
            fused[key] = fused.get(key, 0.0) + weight * value

    combined = [(key, value / total_weight) for key, value in fused.items()]
    combined.sort(key=lambda pair: (-pair[1], pair[0]))
    return combined[:top_k] if top_k else combined


def reciprocal_rank_fusion(
    rankings: Iterable[Ranking],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
    top_k: int | None = None,
) -> List[Tuple[int, float]]:
    """Rank-only fusion: each list contributes ``weight / (k + rank)``.

    Scale-free, so it is the safer default when the two retrievers disagree
    wildly in magnitude.
    """
    rankings = [list(ranking) for ranking in rankings]
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must have one entry per ranking")

    fused: Dict[int, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, (key, _score) in enumerate(ranking, start=1):
            fused[key] = fused.get(key, 0.0) + weight / (k + rank)

    combined = sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))
    return combined[:top_k] if top_k else combined


FUSION_STRATEGIES = {
    "weighted": weighted_fusion,
    "rrf": reciprocal_rank_fusion,
}


def fuse(
    rankings: Iterable[Ranking],
    *,
    strategy: str = "weighted",
    **kwargs,
) -> List[Tuple[int, float]]:
    """Dispatch to a named fusion strategy."""
    try:
        fuser = FUSION_STRATEGIES[strategy]
    except KeyError:
        raise ValueError(
            f"unknown fusion strategy {strategy!r}; expected one of {sorted(FUSION_STRATEGIES)}"
        ) from None
    return fuser(rankings, **kwargs)
