"""End-to-end behaviour of the two-stage pipeline."""

import pytest

from hybrid_rag.chunking import Document
from hybrid_rag.engine import HybridSearchEngine, build_engine

QUERY = "overlapping chunk windows"


def test_reranking_promotes_the_passage_with_tight_query_terms(scattered_engine):
    """The headline claim: stage two fixes a ranking stage one gets wrong."""
    stage_one = scattered_engine.search(QUERY, top_k=4, rerank=False)
    two_stage = scattered_engine.search(QUERY, top_k=4)

    # Stage one is fooled by a keyword-dense passage that scatters the terms.
    assert stage_one[0].doc_id == "decoy"
    # Stage two reads position and order, and promotes the real answer.
    assert two_stage[0].doc_id == "target"
    assert [result.rank for result in two_stage] == [1, 2, 3, 4]

    target = two_stage[0]
    assert target.features["phrase"] == 1.0
    assert target.features["proximity"] == 1.0
    # The decoy's terms are scattered, and stage two can say so.
    decoy = next(result for result in two_stage if result.doc_id == "decoy")
    assert decoy.features["proximity"] < target.features["proximity"]
    assert decoy.retrieval_score > target.retrieval_score  # stage one disagreed


def test_search_returns_ranked_chunks_with_traceable_scores(engine, ir_texts):
    results = engine.search("how does bm25 normalize document length?", top_k=2)

    assert len(results) == 2
    assert results[0].doc_id == "bm25"
    assert results[0].score >= results[1].score
    assert results[0].text in ir_texts["bm25"]
    assert results[0].chunk.chunk_id.startswith("bm25::")
    # Every result carries both stages' scores, so a ranking is explainable.
    assert 0.0 <= results[0].score <= 1.0
    assert results[0].rerank_score > 0.0
    assert set(results[0].features) >= {"coverage", "phrase", "proximity"}

    assert engine.num_documents == 4
    assert engine.num_chunks == 4
    # A query of nothing but stopwords has no terms to match.
    assert engine.search("the and of", top_k=3) == []
    assert engine.search("", top_k=3) == []


def test_engine_validates_configuration_and_rebuilds_after_new_documents():
    with pytest.raises(ValueError):
        HybridSearchEngine(candidate_pool=0)
    with pytest.raises(ValueError):
        HybridSearchEngine(tfidf_weight=0.0, bm25_weight=0.0)
    with pytest.raises(ValueError, match="no documents"):
        HybridSearchEngine().build()

    engine = build_engine([Document("first", "Cosine similarity is bounded by one.")])
    assert engine.search("cosine similarity", top_k=1)[0].doc_id == "first"

    with pytest.raises(ValueError):
        engine.search("cosine", top_k=0)
    with pytest.raises(ValueError):
        engine.add_texts(["a", "b"], doc_ids=["only-one"])

    # Adding documents invalidates the indexes; the next search rebuilds them.
    engine.add_documents([Document("second", "BM25 saturates term frequency.")])
    assert engine.search("bm25 saturation", top_k=1)[0].doc_id == "second"
    assert engine.num_documents == 2
