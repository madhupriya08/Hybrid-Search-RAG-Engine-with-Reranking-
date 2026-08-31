"""Hybrid-search RAG engine: TF-IDF + BM25 retrieval with lexical reranking."""

from .analyzer import analyze, split_sentences, tokenize
from .chunking import Chunk, Document, chunk_document, chunk_text, load_corpus
from .bm25 import BM25Index
from .tfidf import TfidfIndex

__version__ = "0.1.0"

__all__ = [
    "BM25Index",
    "Chunk",
    "Document",
    "TfidfIndex",
    "analyze",
    "chunk_document",
    "chunk_text",
    "load_corpus",
    "split_sentences",
    "tokenize",
]
