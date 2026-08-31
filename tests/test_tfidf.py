"""TF-IDF cosine is the bounded half of the hybrid; its scores must stay
comparable across queries."""

from hybrid_rag.analyzer import analyze, analyze_all
from hybrid_rag.tfidf import TfidfIndex

DOCS = [
    "the reranker reorders the stage one candidates",
    "bm25 saturates term frequency for every query term",
    "cosine similarity compares normalized sparse vectors",
    "the reranker reorders candidates using proximity",
]


def test_cosine_scores_are_bounded_and_self_similarity_is_one():
    tokens = analyze_all(DOCS)
    index = TfidfIndex(tokens)

    for position, doc_tokens in enumerate(tokens):
        self_score = index.score(doc_tokens, position)
        assert self_score == \
            max(index.score(doc_tokens, other) for other in range(len(tokens)))
        assert self_score > 0.99  # unit vectors, so a document matches itself

    for hit_index, score in index.search(analyze("reranker candidates"), top_k=4):
        assert 0.0 < score <= 1.0 + 1e-9
        assert 0 <= hit_index < len(DOCS)


def test_rare_terms_outweigh_common_terms():
    index = TfidfIndex(analyze_all(DOCS))

    # Vocabulary keys are analyzed, so "reranker" is indexed as "rerank": it
    # appears in 2 of 4 documents, "bm25" in exactly 1.
    assert index.doc_freq["rerank"] == 2
    assert index.doc_freq["bm25"] == 1
    assert index.idf["bm25"] > index.idf["rerank"]

    # Isolate IDF from length normalization: one document carries both a term
    # unique to it and a term every document shares, at the same frequency.
    corpus = ["photon shared topic", "shared topic", "shared topic", "shared topic"]
    isolated = TfidfIndex(analyze_all(corpus))
    rare_contribution = isolated.score(analyze("photon"), 0)
    common_contribution = isolated.score(analyze("shared"), 0)
    assert rare_contribution > common_contribution

    # The shared term cannot discriminate between the three identical
    # documents, and L2 normalization scores the longer document lower on it.
    shared = dict(isolated.search(analyze("shared")))
    assert shared[1] == shared[2] == shared[3]
    assert shared[0] < shared[1]


def test_search_ignores_unseen_terms_and_honours_top_k():
    index = TfidfIndex(analyze_all(DOCS))

    assert index.search(analyze("photosynthesis chlorophyll")) == []
    assert index.search([]) == []

    hits = index.search(analyze("reranker candidates proximity"), top_k=2)
    assert len(hits) == 2
    assert [score for _index, score in hits] == sorted(
        (score for _index, score in hits), reverse=True
    )
    # An unseen term contributes nothing rather than corrupting the vector.
    with_noise = index.search(analyze("reranker candidates proximity zzzz"), top_k=2)
    assert [i for i, _ in with_noise] == [i for i, _ in hits]
