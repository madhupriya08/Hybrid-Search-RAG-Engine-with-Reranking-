"""The two-stage hybrid retrieval engine.

Stage 1 -- recall. TF-IDF cosine and BM25 each rank the whole corpus; their
rankings are fused into a single candidate pool that is deliberately wider than
what the caller asked for.

Stage 2 -- precision. The :class:`~hybrid_rag.rerank.LexicalReranker` re-reads
only that pool with order-aware features and produces the final top-k.

Splitting the work this way keeps the expensive, order-aware scoring off the
long tail of the corpus while still letting it decide the answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

from .analyzer import analyze
from .bm25 import BM25Index
from .chunking import Chunk, Document, chunk_documents
from .fusion import fuse
from .rerank import DEFAULT_ALPHA, LexicalReranker
from .tfidf import TfidfIndex

DEFAULT_TOP_K = 5
# Stage one hands stage two roughly an order of magnitude more candidates than
# the caller wants back; reranking a wider pool is what buys the precision.
DEFAULT_CANDIDATE_POOL = 50


@dataclass
class SearchResult:
    """A ranked passage with the scores that produced its position."""

    rank: int
    chunk: Chunk
    score: float
    retrieval_score: float
    rerank_score: float
    features: Dict[str, float] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id


class HybridSearchEngine:
    """Hybrid (TF-IDF + BM25) retrieval with a lexical reranking stage."""

    def __init__(
        self,
        *,
        fusion_strategy: str = "weighted",
        tfidf_weight: float = 0.4,
        bm25_weight: float = 0.6,
        candidate_pool: int = DEFAULT_CANDIDATE_POOL,
        rerank_alpha: float = DEFAULT_ALPHA,
        rerank_weights: Optional[Dict[str, float]] = None,
        chunk_chars: int = 600,
        chunk_overlap: int = 120,
    ):
        if candidate_pool <= 0:
            raise ValueError("candidate_pool must be positive")
        if tfidf_weight < 0 or bm25_weight < 0:
            raise ValueError("retriever weights must be non-negative")
        if tfidf_weight + bm25_weight <= 0:
            raise ValueError("at least one retriever weight must be positive")
        self.fusion_strategy = fusion_strategy
        self.tfidf_weight = tfidf_weight
        self.bm25_weight = bm25_weight
        self.candidate_pool = candidate_pool
        self.rerank_alpha = rerank_alpha
        self.rerank_weights = rerank_weights
        self.chunk_chars = chunk_chars
        self.chunk_overlap = chunk_overlap

        self.chunks: List[Chunk] = []
        self.chunk_tokens: List[List[str]] = []
        self.tfidf: Optional[TfidfIndex] = None
        self.bm25: Optional[BM25Index] = None
        self.reranker: Optional[LexicalReranker] = None
        self._dirty = False

    # ------------------------------------------------------------------ build

    def add_documents(self, documents: Iterable[Document]) -> "HybridSearchEngine":
        """Chunk and stage documents for the next :meth:`build`."""
        new_chunks = chunk_documents(
            documents, max_chars=self.chunk_chars, overlap_chars=self.chunk_overlap
        )
        self.chunks.extend(new_chunks)
        self._dirty = True
        return self

    def add_texts(
        self, texts: Sequence[str], *, doc_ids: Optional[Sequence[str]] = None
    ) -> "HybridSearchEngine":
        """Convenience wrapper for indexing raw strings."""
        if doc_ids is not None and len(doc_ids) != len(texts):
            raise ValueError("doc_ids must have one entry per text")
        documents = [
            Document(doc_id=doc_ids[i] if doc_ids else f"doc-{i}", text=text)
            for i, text in enumerate(texts)
        ]
        return self.add_documents(documents)

    def build(self) -> "HybridSearchEngine":
        """(Re)build both indexes and the reranker over the staged chunks."""
        if not self.chunks:
            raise ValueError("cannot build an index with no documents")
        self.chunk_tokens = [analyze(chunk.text) for chunk in self.chunks]
        self.tfidf = TfidfIndex(self.chunk_tokens)
        self.bm25 = BM25Index(self.chunk_tokens)
        self.reranker = LexicalReranker(
            idf=self.bm25.idf, alpha=self.rerank_alpha, weights=self.rerank_weights
        )
        self._dirty = False
        return self

    def _ensure_built(self) -> None:
        if self.tfidf is None or self.bm25 is None or self._dirty:
            self.build()

    # ----------------------------------------------------------------- search

    def retrieve(self, query: str, *, top_k: Optional[int] = None):
        """Run stage one only: fused TF-IDF + BM25 candidates."""
        self._ensure_built()
        assert self.tfidf is not None and self.bm25 is not None
        query_tokens = analyze(query)
        if not query_tokens:
            return []
        pool = top_k or self.candidate_pool
        # Each retriever sees a wider slice than the pool so fusion has room to
        # promote a document that only one of them ranked highly.
        depth = max(pool * 2, pool)
        tfidf_hits = self.tfidf.search(query_tokens, top_k=depth)
        bm25_hits = self.bm25.search(query_tokens, top_k=depth)
        return fuse(
            [tfidf_hits, bm25_hits],
            strategy=self.fusion_strategy,
            weights=[self.tfidf_weight, self.bm25_weight],
            top_k=pool,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        rerank: bool = True,
        candidate_pool: Optional[int] = None,
    ) -> List[SearchResult]:
        """Retrieve, rerank, and return the final ranked passages."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        self._ensure_built()
        query_tokens = analyze(query)
        if not query_tokens:
            return []

        pool = max(candidate_pool or self.candidate_pool, top_k)
        candidates = self.retrieve(query, top_k=pool)
        if not candidates:
            return []

        if not rerank:
            return [
                SearchResult(
                    rank=rank,
                    chunk=self.chunks[index],
                    score=score,
                    retrieval_score=score,
                    rerank_score=0.0,
                    features={},
                )
                for rank, (index, score) in enumerate(candidates[:top_k], start=1)
            ]

        assert self.reranker is not None
        hits = self.reranker.rerank(
            query_tokens, candidates, self.chunk_tokens, top_k=top_k
        )
        return [
            SearchResult(
                rank=rank,
                chunk=self.chunks[hit.index],
                score=hit.score,
                retrieval_score=hit.retrieval_score,
                rerank_score=hit.rerank_score,
                features=hit.features,
            )
            for rank, hit in enumerate(hits, start=1)
        ]

    # ------------------------------------------------------------------ misc

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)

    @property
    def num_documents(self) -> int:
        return len({chunk.doc_id for chunk in self.chunks})

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"HybridSearchEngine(documents={self.num_documents}, "
            f"chunks={self.num_chunks}, strategy={self.fusion_strategy!r})"
        )


def build_engine(documents: Iterable[Document], **kwargs) -> HybridSearchEngine:
    """Build a ready-to-query engine from a document iterable."""
    engine = HybridSearchEngine(**kwargs)
    engine.add_documents(documents)
    return engine.build()
