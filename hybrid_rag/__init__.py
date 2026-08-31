"""Hybrid-search RAG engine: TF-IDF + BM25 retrieval with lexical reranking."""

from .analyzer import analyze, split_sentences, tokenize
from .chunking import Chunk, Document, chunk_document, chunk_text, load_corpus
from .bm25 import BM25Index
from .tfidf import TfidfIndex
from .fusion import fuse, reciprocal_rank_fusion, weighted_fusion
from .rerank import LexicalReranker, RerankedHit

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "Chunk",
    "Document",
    "LexicalReranker",
    "RerankedHit",
    "TfidfIndex",
    "analyze",
    "chunk_document",
    "chunk_text",
    "fuse",
    "load_corpus",
    "reciprocal_rank_fusion",
    "split_sentences",
    "tokenize",
    "weighted_fusion",
]
