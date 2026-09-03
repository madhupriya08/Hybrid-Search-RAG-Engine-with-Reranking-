"""Command line interface for the hybrid search engine.

Examples::

    python -m hybrid_rag.cli ask   "how does bm25 handle document length?"
    python -m hybrid_rag.cli search "reranking" --top-k 3 --explain
    python -m hybrid_rag.cli search "reranking" --no-rerank   # stage one only
    python -m hybrid_rag.cli stats
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence

from .chunking import load_corpus
from .engine import DEFAULT_CANDIDATE_POOL, HybridSearchEngine
from .qa import DEFAULT_MAX_SENTENCES, answer

DEFAULT_CORPUS = os.path.join("data", "corpus")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="Two-stage hybrid (TF-IDF + BM25) retrieval with lexical reranking.",
    )
    parser.add_argument(
        "--corpus",
        default=DEFAULT_CORPUS,
        help=f"file or directory of text documents (default: {DEFAULT_CORPUS})",
    )
    parser.add_argument(
        "--strategy",
        choices=("weighted", "rrf"),
        default="weighted",
        help="stage-one fusion strategy (default: weighted)",
    )
    parser.add_argument(
        "--candidate-pool",
        type=int,
        default=DEFAULT_CANDIDATE_POOL,
        help="how many stage-one candidates the reranker sees",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")

    # Accept --json on either side of the subcommand; SUPPRESS keeps the
    # subparser from resetting a flag that was already given globally.
    json_flag = argparse.ArgumentParser(add_help=False)
    json_flag.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="emit JSON instead of text",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    search = subparsers.add_parser(
        "search", help="rank passages for a query", parents=[json_flag]
    )
    search.add_argument("query")
    search.add_argument("--top-k", type=int, default=5)
    search.add_argument(
        "--no-rerank", action="store_true", help="skip stage two (retrieval only)"
    )
    search.add_argument(
        "--explain", action="store_true", help="show the stage-two feature breakdown"
    )

    ask = subparsers.add_parser(
        "ask", help="answer a question from the corpus", parents=[json_flag]
    )
    ask.add_argument("query")
    ask.add_argument("--top-k", type=int, default=4)
    # Follow the library default rather than restating a number here; two
    # copies of it drift, and the CLI was already padding answers by one
    # sentence relative to the API.
    ask.add_argument("--max-sentences", type=int, default=DEFAULT_MAX_SENTENCES)

    subparsers.add_parser(
        "stats", help="describe the indexed corpus", parents=[json_flag]
    )
    return parser


def _load_engine(args: argparse.Namespace) -> HybridSearchEngine:
    documents = load_corpus(args.corpus)
    if not documents:
        raise SystemExit(f"no documents found under {args.corpus!r}")
    engine = HybridSearchEngine(
        fusion_strategy=args.strategy, candidate_pool=args.candidate_pool
    )
    engine.add_documents(documents)
    return engine.build()


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    engine = _load_engine(args)

    if args.command == "stats":
        payload = {
            "corpus": args.corpus,
            "documents": engine.num_documents,
            "chunks": engine.num_chunks,
            "vocabulary": len(engine.bm25.doc_freq) if engine.bm25 else 0,
            "avg_chunk_tokens": round(engine.bm25.avg_doc_length, 2) if engine.bm25 else 0.0,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            for key, value in payload.items():
                print(f"{key:>18}: {value}")
        return 0

    if args.command == "search":
        results = engine.search(
            args.query, top_k=args.top_k, rerank=not args.no_rerank
        )
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "rank": r.rank,
                            "doc_id": r.doc_id,
                            "chunk_id": r.chunk.chunk_id,
                            "score": round(r.score, 6),
                            "retrieval_score": round(r.retrieval_score, 6),
                            "rerank_score": round(r.rerank_score, 6),
                            "features": {k: round(v, 6) for k, v in r.features.items()},
                            "text": r.text,
                        }
                        for r in results
                    ],
                    indent=2,
                )
            )
            return 0
        if not results:
            print("no matching passages")
            return 0
        for result in results:
            print(f"#{result.rank}  {result.score:.4f}  {result.doc_id} ({result.chunk.chunk_id})")
            print(f"    {_preview(result.text)}")
            if args.explain and result.features:
                breakdown = "  ".join(
                    f"{name}={value:.2f}" for name, value in sorted(result.features.items())
                )
                print(f"    stage1={result.retrieval_score:.4f}  stage2={result.rerank_score:.4f}")
                print(f"    {breakdown}")
        return 0

    result = answer(
        engine, args.query, top_k=args.top_k, max_sentences=args.max_sentences
    )
    if args.json:
        print(
            json.dumps(
                {
                    "query": result.query,
                    "answer": result.text,
                    "answered": result.is_answered,
                    "citations": [
                        {
                            "doc_id": c.doc_id,
                            "chunk_id": c.chunk_id,
                            "score": round(c.score, 6),
                            "snippet": c.snippet,
                        }
                        for c in result.citations
                    ],
                },
                indent=2,
            )
        )
    else:
        print(result.format())
    return 0


def _preview(text: str, limit: int = 160) -> str:
    flattened = " ".join(text.split())
    return flattened if len(flattened) <= limit else flattened[: limit - 1] + "…"


if __name__ == "__main__":  # pragma: no cover - entry point
    sys.exit(main())
