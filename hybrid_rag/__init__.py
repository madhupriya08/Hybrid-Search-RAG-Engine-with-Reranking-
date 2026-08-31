"""Hybrid-search RAG engine: TF-IDF + BM25 retrieval with lexical reranking."""

from .analyzer import analyze, split_sentences, tokenize
from .chunking import Chunk, Document, chunk_document, chunk_text, load_corpus

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "Document",
    "analyze",
    "chunk_document",
    "chunk_text",
    "load_corpus",
    "split_sentences",
    "tokenize",
]
