"""Measure what each stage of the pipeline is actually worth.

Runs a small labelled query set over ``data/corpus`` and reports Hit@1 and MRR@5
for four configurations: each retriever alone, the fusion of both, and the full
two-stage pipeline with reranking.

Evaluation is at the *passage* level, not the document level. Picking the right
document out of five topically distinct files is trivial for any lexical
retriever; picking the right passage inside that document is the job the
reranker exists to do, so that is what is scored here. A query counts as
answered at rank ``r`` if the passage at that rank contains the labelled answer
phrase.

    python scripts/evaluate.py
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hybrid_rag.chunking import load_corpus  # noqa: E402
from hybrid_rag.engine import HybridSearchEngine  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS_DIR = os.path.join(REPO_ROOT, "data", "corpus")

# (question, phrase that must appear in the retrieved passage)
LABELLED_QUERIES: Sequence[Tuple[str, str]] = (
    # Straightforward: the question's keywords sit in the answer passage.
    ("what does the k1 parameter control", "term frequency saturation"),
    ("what is sublinear term frequency", "sublinear term frequency"),
    ("how is inverse document frequency smoothed", "smoothed by"),
    ("which fusion strategy ignores score magnitude", "Reciprocal rank fusion"),
    ("which features does the lexical reranker score", "six bounded features"),
    ("what does the proximity feature measure", "smallest window"),
    ("where are documents split", "sentence boundaries"),
    ("what is a postings list", "postings list"),
    ("what does mean reciprocal rank reward", "rewards position"),
    # Contested vocabulary: the query's terms appear in several documents, so
    # the ranking, not the matching, decides whether the answer comes first.
    ("how does b normalize document length in bm25", "fully normalized by the ratio"),
    ("does chunk size interact with length normalization", "systematically prefer small chunks"),
    ("why is cosine similarity bounded between zero and one", "dot product"),
    ("how does a dense retriever compare a query to a passage", "learned rather"),
    ("why do consecutive chunks overlap", "straddles a boundary"),
    ("what does overlap cost you", "duplicate results"),
    ("why use the same analyzer for queries and documents", "identical analyzer"),
    ("what happens to a query term the corpus has never seen", "out-of-vocabulary query term"),
    ("what happens to a document only one retriever returned", "is not discarded"),
    ("how does weighted fusion combine two retrievers", "min-max normalizes"),
    ("why keep part of the stage one score when reranking", "keyword-stuffed"),
    ("which metric suits the first stage of a pipeline", "ignores position"),
    ("why measure at the passage level instead of the document level", "hides reranking gains"),
    ("why can a lexical retriever beat an embedding model", "rare identifiers"),
    ("why does retrieval quality cap answer quality", "hard ceiling"),
    ("when should the system refuse to answer", "below a floor"),
)

CONFIGURATIONS: Dict[str, Dict[str, object]] = {
    "TF-IDF only": {"tfidf_weight": 1.0, "bm25_weight": 0.0, "rerank": False},
    "BM25 only": {"tfidf_weight": 0.0, "bm25_weight": 1.0, "rerank": False},
    "Hybrid fusion": {"tfidf_weight": 0.4, "bm25_weight": 0.6, "rerank": False},
    "Hybrid + rerank": {"tfidf_weight": 0.4, "bm25_weight": 0.6, "rerank": True},
}

TOP_K = 5


def validate_labels(documents) -> None:
    """Fail loudly if a label no longer identifies exactly one document.

    Answer phrases are copied out of the corpus, so an edit to a source document
    can silently turn a label into an unfindable or ambiguous one and quietly
    deflate every score. Checking is cheap; a wrong benchmark is not.
    """
    flattened = {doc.doc_id: " ".join(doc.text.split()).lower() for doc in documents}
    for query, phrase in LABELLED_QUERIES:
        owners = [doc_id for doc_id, text in flattened.items() if phrase.lower() in text]
        if len(owners) != 1:
            raise SystemExit(
                f"label {phrase!r} for query {query!r} matches {len(owners)} documents "
                f"({owners}); labels must identify exactly one"
            )


def evaluate(config: Dict[str, object]) -> Tuple[float, float]:
    """Return ``(hit_at_1, mrr_at_5)`` for one configuration."""
    engine = HybridSearchEngine(
        tfidf_weight=float(config["tfidf_weight"]),
        bm25_weight=float(config["bm25_weight"]),
    )
    engine.add_documents(load_corpus(CORPUS_DIR))
    engine.build()
    return score(engine, rerank=bool(config["rerank"]))


def score(engine: HybridSearchEngine, *, rerank: bool) -> Tuple[float, float]:
    """Run the labelled query set against a built engine."""
    hits_at_1 = 0
    reciprocal_ranks: List[float] = []

    for query, answer_phrase in LABELLED_QUERIES:
        results = engine.search(query, top_k=TOP_K, rerank=rerank)
        relevant = [
            rank
            for rank, result in enumerate(results, start=1)
            if answer_phrase.lower() in " ".join(result.text.split()).lower()
        ]
        if relevant and relevant[0] == 1:
            hits_at_1 += 1
        reciprocal_ranks.append(1.0 / relevant[0] if relevant else 0.0)

    total = len(LABELLED_QUERIES)
    return hits_at_1 / total, sum(reciprocal_ranks) / total


def alpha_sweep(values: Sequence[float]) -> List[Tuple[float, float, float]]:
    """Hit@1 and MRR@5 across rerank blend weights.

    Reported because a single tuned number on 25 queries would be misleading:
    one query is worth 0.04, so the shape of the curve is the finding, not its
    peak.
    """
    sweep: List[Tuple[float, float, float]] = []
    for alpha in values:
        engine = HybridSearchEngine(tfidf_weight=0.4, bm25_weight=0.6, rerank_alpha=alpha)
        engine.add_documents(load_corpus(CORPUS_DIR))
        engine.build()
        sweep.append((alpha, *score(engine, rerank=True)))
    return sweep


def main() -> int:
    validate_labels(load_corpus(CORPUS_DIR))
    print(f"{len(LABELLED_QUERIES)} labelled queries over {os.path.relpath(CORPUS_DIR, REPO_ROOT)}")
    print(f"passage-level, top_k={TOP_K}\n")
    print(f"{'configuration':<20}{'Hit@1':>10}{'MRR@5':>10}")
    print("-" * 40)
    for name, config in CONFIGURATIONS.items():
        hit, mrr = evaluate(config)
        print(f"{name:<20}{hit:>10.3f}{mrr:>10.3f}")

    print("\nrerank blend weight (alpha) sensitivity, hybrid retrieval throughout:")
    print(f"{'alpha':<20}{'Hit@1':>10}{'MRR@5':>10}")
    print("-" * 40)
    for alpha, hit, mrr in alpha_sweep((0.0, 0.25, 0.5, 0.7, 0.8, 0.85, 0.9, 1.0)):
        print(f"{alpha:<20.2f}{hit:>10.3f}{mrr:>10.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
