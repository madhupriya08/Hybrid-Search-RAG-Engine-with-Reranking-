"""Shared fixtures for the retrieval test-suite."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hybrid_rag.engine import HybridSearchEngine  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(REPO_ROOT, "data", "corpus")

QUERY = "overlapping chunk windows"

# Keyword-dense, but the query terms are scattered across unrelated clauses --
# exactly the failure mode bag-of-words stage-one retrieval cannot see.
SCATTERED_DECOY = (
    "Windows in the north wing were replaced last spring. The caterer served lunch "
    "in small portions. A chunk of the budget went unspent. The minutes close with "
    "an overlapping footnote about parking."
)
# States the answer as a verbatim phrase, diluted by surrounding prose.
PHRASE_TARGET = (
    "Retrieval quality depends on how a document is divided before indexing. "
    "Overlapping chunk windows keep an answer whole when it straddles a boundary. "
    "Otherwise the passage holding the answer is split across two neighbours."
)


@pytest.fixture
def ir_texts():
    """A small, topically distinct corpus about retrieval itself."""
    return {
        "bm25": (
            "BM25 saturates term frequency with the k1 parameter. "
            "The b parameter controls document length normalization."
        ),
        "tfidf": (
            "TF-IDF builds L2 normalized sparse vectors. "
            "Cosine similarity between unit vectors is bounded by one."
        ),
        "rerank": (
            "The lexical reranker scores phrase matches and proximity. "
            "It only rescores the stage one candidate pool."
        ),
        "chunking": (
            "Chunking splits a document on sentence boundaries. "
            "Consecutive chunks overlap so an answer is never cut in half."
        ),
    }


@pytest.fixture
def engine(ir_texts):
    """A built engine over ``ir_texts``, one chunk per document."""
    built = HybridSearchEngine(candidate_pool=10, chunk_chars=2000)
    built.add_texts(list(ir_texts.values()), doc_ids=list(ir_texts))
    return built.build()


@pytest.fixture
def scattered_engine():
    """An engine where stage one prefers the wrong passage."""
    built = HybridSearchEngine(candidate_pool=10, chunk_chars=2000)
    built.add_texts(
        [
            SCATTERED_DECOY,
            PHRASE_TARGET,
            "A chunk is a passage of text. Chunk size is measured in characters.",
            "Sliding windows are common in stream processing and in retrieval systems.",
        ],
        doc_ids=["decoy", "target", "near-chunk", "near-windows"],
    )
    return built.build()


@pytest.fixture
def corpus_dir():
    """Path to the sample corpus shipped with the repository."""
    return CORPUS_DIR
