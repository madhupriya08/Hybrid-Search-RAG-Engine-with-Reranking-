"""BM25 is the unbounded half of the hybrid; k1 and b are what give it a
different failure mode from cosine."""

import pytest

from hybrid_rag.analyzer import analyze, analyze_all
from hybrid_rag.bm25 import BM25Index

DOCS = [
    "the lexical reranker rescores the candidate pool",
    "bm25 saturates term frequency and normalizes document length",
    "chunking splits documents on sentence boundaries",
    "the candidate pool is produced by fusing two retrievers",
]


def test_ranks_passages_by_shared_query_terms():
    index = BM25Index(analyze_all(DOCS))

    hits = index.search(analyze("candidate pool reranker"), top_k=4)
    ranked = [position for position, _score in hits]

    assert ranked[0] == 0  # matches all three query terms
    assert 3 in ranked  # matches "candidate pool" only
    assert 2 not in ranked  # shares nothing, so it is never scored
    assert all(score > 0 for _position, score in hits)
    # Postings keep scoring off documents that cannot match at all.
    assert index.search(analyze("photosynthesis")) == []


def test_term_frequency_saturates_with_k1():
    tokens = analyze_all(["signal " * 1 + "filler", "signal " * 8 + "filler"])
    index = BM25Index(tokens, b=0.0)  # isolate saturation from length effects

    once = index.score(analyze("signal"), 0)
    eight_times = index.score(analyze("signal"), 1)

    assert eight_times > once
    # Eight occurrences are worth far less than eight times one occurrence --
    # that saturation is the whole point of k1.
    assert eight_times < 8 * once

    flat = BM25Index(tokens, k1=0.0, b=0.0)
    # With k1 = 0 the term frequency contribution collapses entirely to IDF.
    assert flat.score(analyze("signal"), 0) == pytest.approx(
        flat.score(analyze("signal"), 1)
    )


def test_b_controls_document_length_normalization():
    short = "reranking improves precision"
    long = short + " " + " ".join(f"padding{i}" for i in range(60))
    tokens = analyze_all([short, long])

    normalized = BM25Index(tokens, b=1.0)
    unnormalized = BM25Index(tokens, b=0.0)

    query = analyze("reranking precision")
    # At b = 1 the short passage is strongly preferred...
    assert normalized.score(query, 0) > normalized.score(query, 1)
    # ...and at b = 0 length is ignored, so both score identically.
    assert unnormalized.score(query, 0) == pytest.approx(unnormalized.score(query, 1))
    assert normalized.avg_doc_length == unnormalized.avg_doc_length


def test_rejects_out_of_range_parameters():
    tokens = analyze_all(DOCS)

    with pytest.raises(ValueError):
        BM25Index(tokens, k1=-0.5)
    with pytest.raises(ValueError):
        BM25Index(tokens, b=1.5)
    with pytest.raises(ValueError):
        BM25Index(tokens, b=-0.1)

    empty = BM25Index([])
    assert empty.num_docs == 0
    assert empty.avg_doc_length == 0.0
    assert empty.search(analyze("anything")) == []
