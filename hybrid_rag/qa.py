"""Extractive document Q&A built on top of the two-stage engine.

This is the "agent" end of the pipeline. It does not hallucinate prose: it
selects the sentences from the reranked passages that best answer the question
and returns them with citations, which keeps every answer traceable to a source
document. Swapping in a generative reader means replacing :func:`answer` only --
retrieval and reranking stay exactly as they are.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .analyzer import analyze, split_sentences
from .engine import HybridSearchEngine, SearchResult
from .fusion import min_max_normalize

DEFAULT_MAX_SENTENCES = 2
# Below this the passage is weak enough that claiming an answer is worse than
# admitting there isn't one.
DEFAULT_MIN_SCORE = 0.15
# A sentence must hold its own against the best sentence we found; without this
# the answer pads itself out to ``max_sentences`` with near-irrelevant filler.
DEFAULT_SENTENCE_RATIO = 0.75
# Floor for the passage-rank discount: a sentence from the weakest retained
# passage keeps this share of its own score.
PASSAGE_ANCHOR = 0.5

# A heading labels a passage, it does not state anything, yet it is short and
# keyword-dense enough to out-score the prose that does. Markdown marks one with
# "#"; a plain text file just puts a short line carrying no terminal punctuation
# on its own ("Annual Leave Policy"), which is the general shape of the thing.
HEADING_MAX_CHARS = 60
_SENTENCE_ENDINGS = ".!?"

NO_ANSWER = "No relevant passage found in the indexed corpus."


@dataclass
class Citation:
    """A pointer back to the passage a sentence came from."""

    doc_id: str
    chunk_id: str
    score: float
    snippet: str


@dataclass
class Answer:
    """An extractive answer plus the evidence behind it."""

    query: str
    text: str
    citations: List[Citation] = field(default_factory=list)
    results: List[SearchResult] = field(default_factory=list)

    @property
    def is_answered(self) -> bool:
        return bool(self.citations)

    def format(self) -> str:
        """Render the answer with numbered sources for terminal output."""
        if not self.is_answered:
            return self.text
        lines = [self.text, "", "Sources:"]
        for number, citation in enumerate(self.citations, start=1):
            lines.append(f"  [{number}] {citation.doc_id} ({citation.chunk_id}) score={citation.score:.3f}")
        return "\n".join(lines)


def is_heading(sentence: str) -> bool:
    """True when a line labels a passage rather than stating something."""
    if sentence.startswith("#"):
        return True
    return len(sentence) <= HEADING_MAX_CHARS and sentence[-1] not in _SENTENCE_ENDINGS


def answer(
    engine: HybridSearchEngine,
    query: str,
    *,
    top_k: int = 4,
    max_sentences: int = DEFAULT_MAX_SENTENCES,
    min_score: float = DEFAULT_MIN_SCORE,
    sentence_ratio: float = DEFAULT_SENTENCE_RATIO,
) -> Answer:
    """Answer ``query`` from the indexed corpus, or say that we cannot."""
    results = engine.search(query, top_k=top_k)
    strong = [result for result in results if result.score >= min_score]
    if not strong:
        return Answer(query=query, text=NO_ANSWER, results=results)

    query_tokens = analyze(query)
    reranker = engine.reranker
    scored: List[tuple[float, str, SearchResult]] = []
    headings: List[tuple[float, str, SearchResult]] = []
    seen: set[str] = set()

    # Discount sentences drawn from weaker passages. Sentence scoring is lexical,
    # so a long sentence that merely repeats a query word can out-score the one
    # that answers the question; anchoring it to the passage's own rank keeps the
    # answer from wandering into a neighbouring document.
    passage_weight = min_max_normalize({id(r): r.score for r in strong})

    for result in strong:
        for raw_sentence in split_sentences(result.chunk.text):
            sentence = " ".join(raw_sentence.split())
            key = " ".join(analyze(sentence))
            if not key or key in seen:
                continue
            seen.add(key)
            sentence_score = (
                reranker.score(query_tokens, analyze(sentence)) if reranker else 0.0
            )
            anchored = sentence_score * (
                PASSAGE_ANCHOR + (1.0 - PASSAGE_ANCHOR) * passage_weight[id(result)]
            )
            # Headings are held back rather than dropped, so a document that is
            # nothing but headings can still answer something.
            bucket = headings if is_heading(sentence) else scored
            bucket.append((anchored, sentence, result))

    scored = scored or headings
    scored.sort(key=lambda item: -item[0])
    if not scored:
        return Answer(query=query, text=NO_ANSWER, results=results)
    cutoff = max(scored[0][0] * sentence_ratio, 1e-9)
    chosen = [item for item in scored[:max_sentences] if item[0] >= cutoff]
    if not chosen:
        return Answer(query=query, text=NO_ANSWER, results=results)

    citations: List[Citation] = []
    citation_index: Dict[str, int] = {}
    sentences: List[str] = []
    for _score, sentence, result in chosen:
        if result.chunk.chunk_id not in citation_index:
            citation_index[result.chunk.chunk_id] = len(citations) + 1
            citations.append(
                Citation(
                    doc_id=result.doc_id,
                    chunk_id=result.chunk.chunk_id,
                    score=result.score,
                    snippet=sentence,
                )
            )
        sentences.append(f"{sentence} [{citation_index[result.chunk.chunk_id]}]")

    return Answer(
        query=query,
        text=" ".join(sentences),
        citations=citations,
        results=results,
    )


def answer_many(
    engine: HybridSearchEngine, queries: Sequence[str], **kwargs
) -> List[Answer]:
    """Answer a batch of questions against the same engine."""
    return [answer(engine, query, **kwargs) for query in queries]
