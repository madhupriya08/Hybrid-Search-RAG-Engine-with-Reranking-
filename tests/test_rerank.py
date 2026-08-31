"""Stage two exists to see what a bag of words cannot: order, distance, and
which matched terms actually carry information."""

import pytest

from hybrid_rag.analyzer import analyze
from hybrid_rag.rerank import DEFAULT_WEIGHTS, LexicalReranker

QUERY = analyze("overlapping chunk windows")


def test_features_are_bounded_and_reward_a_verbatim_phrase():
    reranker = LexicalReranker()
    exact = analyze("overlapping chunk windows keep an answer whole")
    reordered = analyze("windows and chunk sizes were overlapping")

    exact_features = reranker.features(QUERY, exact)
    reordered_features = reranker.features(QUERY, reordered)

    for features in (exact_features, reordered_features):
        assert set(features) == set(DEFAULT_WEIGHTS)
        assert all(0.0 <= value <= 1.0 for value in features.values())

    # Both passages contain every query term, so bag-of-words features tie...
    assert exact_features["coverage"] == reordered_features["coverage"] == 1.0
    # ...and only the phrase feature separates them.
    assert exact_features["phrase"] == 1.0
    assert reordered_features["phrase"] < 1.0
    assert reranker.score(QUERY, exact) > reranker.score(QUERY, reordered)

    # A passage or query with nothing to match scores a flat zero.
    assert reranker.score(QUERY, analyze("unrelated prose about gardening")) == 0.0
    assert reranker.score([], exact) == 0.0
    assert reranker.score(QUERY, []) == 0.0


def test_proximity_penalizes_terms_scattered_across_a_passage():
    reranker = LexicalReranker()
    tight = analyze("the overlapping chunk windows section")
    scattered = analyze(
        "overlapping schedules were discussed at length before the budget review, "
        "and a chunk of it was deferred, with the meeting ending near the windows"
    )

    tight_features = reranker.features(QUERY, tight)
    scattered_features = reranker.features(QUERY, scattered)

    assert tight_features["coverage"] == scattered_features["coverage"] == 1.0
    assert tight_features["proximity"] == 1.0  # adjacent terms
    assert scattered_features["proximity"] < 0.3
    assert reranker.score(QUERY, tight) > reranker.score(QUERY, scattered)


def test_idf_coverage_prefers_matching_the_rarer_query_term():
    # "the" is dropped as a stopword, so give the reranker a real IDF table.
    idf = {"bm25": 3.0, "document": 0.2}
    reranker = LexicalReranker(idf=idf)
    query = analyze("bm25 documents")

    rare_match = reranker.features(query, analyze("bm25 explained"))
    common_match = reranker.features(query, analyze("documents explained"))

    assert rare_match["coverage"] == common_match["coverage"] == 0.5
    # Same coverage, but matching the rare term carries far more evidence.
    assert rare_match["idf_coverage"] > common_match["idf_coverage"]
    assert rare_match["idf_coverage"] == pytest.approx(3.0 / 3.2)


def test_rerank_blends_stage_one_and_reports_its_reasoning():
    reranker = LexicalReranker(alpha=1.0)  # stage two decides outright
    passages = [
        analyze("windows and chunk items were overlapping in the appendix index"),
        analyze("overlapping chunk windows keep an answer whole"),
    ]
    candidates = [(0, 10.0), (1, 1.0)]  # stage one prefers the wrong passage

    hits = reranker.rerank(QUERY, candidates, passages)

    assert [hit.index for hit in hits] == [1, 0]
    assert hits[0].retrieval_score == 1.0  # original score is preserved
    assert hits[0].features["phrase"] == 1.0  # and the reasoning is reported

    # With alpha = 0 the reranker defers entirely to normalized stage one.
    deferring = LexicalReranker(alpha=0.0)
    assert [hit.index for hit in deferring.rerank(QUERY, candidates, passages)] == [0, 1]

    assert reranker.rerank(QUERY, [], passages) == []
    with pytest.raises(ValueError):
        LexicalReranker(alpha=1.5)
    with pytest.raises(ValueError, match="unknown rerank features"):
        LexicalReranker(weights={"vibes": 1.0})
