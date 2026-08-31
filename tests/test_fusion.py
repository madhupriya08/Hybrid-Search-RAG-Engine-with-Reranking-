"""Fusion is where two incompatible score scales are reconciled."""

import pytest

from hybrid_rag.fusion import (
    fuse,
    min_max_normalize,
    reciprocal_rank_fusion,
    weighted_fusion,
)


def test_weighted_fusion_normalizes_then_applies_weights():
    # Normalization is what makes two retrievers comparable at all.
    assert min_max_normalize({0: 5.0, 1: 3.0, 2: 1.0}) == {0: 1.0, 1: 0.5, 2: 0.0}
    assert min_max_normalize({}) == {}
    # A ranking with no spread would divide by zero; every entry is equally
    # good, so all of them normalize to 1.0 rather than collapsing to NaN.
    assert min_max_normalize({4: 2.0, 5: 2.0}) == {4: 1.0, 5: 1.0}

    lexical = [(0, 5.0), (1, 3.0), (2, 1.0)]
    semantic = [(2, 0.9), (0, 0.5)]

    balanced = dict(weighted_fusion([lexical, semantic]))
    lexical_heavy = dict(weighted_fusion([lexical, semantic], weights=[0.9, 0.1]))

    # Document 2 is last for the first retriever and first for the second, so
    # leaning on the first retriever must demote it.
    assert lexical_heavy[2] < balanced[2]
    # A document only one retriever returned still survives fusion.
    assert 1 in balanced
    assert all(0.0 <= score <= 1.0 for score in balanced.values())

    with pytest.raises(ValueError):
        weighted_fusion([lexical, semantic], weights=[1.0])
    with pytest.raises(ValueError):
        weighted_fusion([lexical, semantic], weights=[0.0, 0.0])


def test_reciprocal_rank_fusion_ignores_score_magnitude():
    # Same order, very different spread between the second and third results.
    modest = [(0, 1.0), (1, 0.9), (2, 0.0)]
    runaway = [(0, 1.0), (1, 0.1), (2, 0.0)]

    # RRF reads only the ranks, so the two are indistinguishable to it -- that
    # is what makes it safe across retrievers with incompatible units.
    assert reciprocal_rank_fusion([modest]) == reciprocal_rank_fusion([runaway])

    # Weighted fusion keeps the magnitudes and therefore tells them apart.
    assert dict(weighted_fusion([modest]))[1] > dict(weighted_fusion([runaway]))[1]

    fused = dict(reciprocal_rank_fusion([[(0, 1.0), (1, 1.0)], [(1, 1.0)]], k=60))
    assert fused[1] > fused[0]  # ranked by both retrievers beats one
    assert reciprocal_rank_fusion([[(0, 1.0), (1, 1.0)]], top_k=1) == [
        (0, pytest.approx(1 / 61))
    ]


def test_fuse_dispatches_by_name_and_rejects_unknown_strategies():
    rankings = [[(0, 1.0), (1, 0.5)], [(1, 2.0)]]

    assert fuse(rankings, strategy="weighted") == weighted_fusion(rankings)
    assert fuse(rankings, strategy="rrf") == reciprocal_rank_fusion(rankings)

    with pytest.raises(ValueError, match="unknown fusion strategy"):
        fuse(rankings, strategy="magic")
