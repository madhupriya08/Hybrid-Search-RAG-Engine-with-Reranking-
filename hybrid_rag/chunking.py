"""Documents, chunks, and the loader that turns a folder into a corpus."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from .analyzer import split_sentences

DEFAULT_CHUNK_CHARS = 600
DEFAULT_OVERLAP_CHARS = 120
TEXT_EXTENSIONS = (".txt", ".md", ".markdown", ".rst")


@dataclass
class Document:
    """A source document before it is split for retrieval."""

    doc_id: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass
class Chunk:
    """A retrievable passage carved out of a :class:`Document`."""

    chunk_id: str
    doc_id: str
    text: str
    ordinal: int
    start: int
    end: int
    metadata: Dict[str, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.text)


def chunk_text(
    text: str,
    *,
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> List[tuple[str, int, int]]:
    """Split ``text`` into overlapping windows that respect sentence bounds.

    Returns ``(chunk_text, start_offset, end_offset)`` triples. Sentences are
    packed greedily up to ``max_chars``; the tail of the previous chunk is
    repeated at the head of the next one so an answer that straddles a boundary
    still lands whole inside at least one chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and < max_chars")

    text = text.strip()
    if not text:
        return []

    sentences = split_sentences(text)
    if not sentences:
        return []

    # Locate every sentence in the original string so offsets stay meaningful.
    spans: List[tuple[str, int, int]] = []
    cursor = 0
    for sentence in sentences:
        start = text.find(sentence, cursor)
        if start == -1:  # pragma: no cover - split_sentences preserves content
            start = cursor
        end = start + len(sentence)
        spans.append((sentence, start, end))
        cursor = end

    chunks: List[tuple[str, int, int]] = []
    current: List[tuple[str, int, int]] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        start = current[0][1]
        end = current[-1][2]
        chunks.append((text[start:end].strip(), start, end))
        if overlap_chars:
            # Keep trailing sentences until they fill the overlap budget.
            carry: List[tuple[str, int, int]] = []
            carried = 0
            for sentence, s_start, s_end in reversed(current):
                if carried >= overlap_chars:
                    break
                carry.insert(0, (sentence, s_start, s_end))
                carried += len(sentence) + 1
            # A single oversized sentence must not become the entire next chunk.
            if len(carry) == len(current):
                carry = carry[1:] if len(carry) > 1 else []
            current = carry
            current_len = sum(len(s) + 1 for s, _, _ in carry)
        else:
            current = []
            current_len = 0

    for sentence, start, end in spans:
        sentence_len = len(sentence) + 1
        if current and current_len + sentence_len > max_chars:
            flush()
        if sentence_len > max_chars and not current:
            # Hard-wrap a sentence longer than the whole window.
            for offset in range(0, len(sentence), max_chars):
                piece = sentence[offset : offset + max_chars]
                chunks.append((piece.strip(), start + offset, start + offset + len(piece)))
            continue
        current.append((sentence, start, end))
        current_len += sentence_len

    if current:
        start = current[0][1]
        end = current[-1][2]
        candidate = (text[start:end].strip(), start, end)
        if not chunks or chunks[-1] != candidate:
            chunks.append(candidate)

    return [c for c in chunks if c[0]]


def chunk_document(
    document: Document,
    *,
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> List[Chunk]:
    """Split one :class:`Document` into :class:`Chunk` objects."""
    pieces = chunk_text(document.text, max_chars=max_chars, overlap_chars=overlap_chars)
    return [
        Chunk(
            chunk_id=f"{document.doc_id}::{ordinal}",
            doc_id=document.doc_id,
            text=piece,
            ordinal=ordinal,
            start=start,
            end=end,
            metadata=dict(document.metadata),
        )
        for ordinal, (piece, start, end) in enumerate(pieces)
    ]


def chunk_documents(documents: Iterable[Document], **kwargs) -> List[Chunk]:
    """Chunk a corpus, flattening the result into one list."""
    chunks: List[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, **kwargs))
    return chunks


def load_corpus(path: str, *, extensions: Optional[Iterable[str]] = None) -> List[Document]:
    """Read every text file under ``path`` into a list of documents."""
    allowed = tuple(extensions) if extensions else TEXT_EXTENSIONS
    if os.path.isfile(path):
        return [_read_document(path, os.path.basename(path))]

    documents: List[Document] = []
    for root, _dirs, files in os.walk(path):
        for name in sorted(files):
            if not name.lower().endswith(allowed):
                continue
            full = os.path.join(root, name)
            doc_id = os.path.relpath(full, path)
            documents.append(_read_document(full, doc_id))
    return documents


def _read_document(full_path: str, doc_id: str) -> Document:
    with open(full_path, "r", encoding="utf-8") as handle:
        text = handle.read()
    title = os.path.splitext(os.path.basename(full_path))[0].replace("_", " ").replace("-", " ")
    return Document(
        doc_id=doc_id,
        text=text,
        metadata={"source": full_path, "title": title},
    )
