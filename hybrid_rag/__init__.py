"""Hybrid-search RAG engine: TF-IDF + BM25 retrieval with lexical reranking.

Quick start::

    from hybrid_rag import HybridSearchEngine, answer

    engine = HybridSearchEngine()
    engine.add_texts(["...", "..."])
    engine.build()

    engine.search("how does bm25 normalize length?", top_k=3)
    answer(engine, "how does bm25 normalize length?").format()
"""

from .analyzer import analyze, split_sentences, tokenize
from .bm25 import BM25Index
from .chunking import Chunk, Document, chunk_document, chunk_text, load_corpus
from .engine import HybridSearchEngine, SearchResult, build_engine
from .fusion import fuse, reciprocal_rank_fusion, weighted_fusion
from .qa import Answer, Citation, answer
from .rerank import LexicalReranker, RerankedHit
from .tfidf import TfidfIndex

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "BM25Index",
    "Chunk",
    "Citation",
    "Document",
    "HybridSearchEngine",
    "LexicalReranker",
    "RerankedHit",
    "SearchResult",
    "TfidfIndex",
    "analyze",
    "answer",
    "build_engine",
    "chunk_document",
    "chunk_text",
    "fuse",
    "load_corpus",
    "reciprocal_rank_fusion",
    "split_sentences",
    "tokenize",
    "weighted_fusion",
]
