"""Chunking decides what retrieval can even see, so boundaries and offsets
have to be exact."""

import pytest

from hybrid_rag.chunking import Document, chunk_document, chunk_text, load_corpus

PASSAGE = (
    "Alpha sentence one. Beta sentence two. Gamma sentence three. "
    "Delta sentence four. Epsilon sentence five."
)


def test_chunk_text_respects_budget_and_sentence_boundaries():
    chunks = chunk_text(PASSAGE, max_chars=45, overlap_chars=0)

    assert len(chunks) > 1
    for text, _start, _end in chunks:
        assert len(text) <= 45
        # A chunk never starts mid-clause or ends mid-sentence.
        assert text[0].isupper()
        assert text.endswith(".")

    with pytest.raises(ValueError):
        chunk_text(PASSAGE, max_chars=0)
    with pytest.raises(ValueError):
        chunk_text(PASSAGE, max_chars=50, overlap_chars=50)


def test_overlapping_chunks_share_context_and_offsets_are_exact():
    chunks = chunk_text(PASSAGE, max_chars=45, overlap_chars=20)

    for text, start, end in chunks:
        # Offsets must index back into the original document verbatim.
        assert PASSAGE[start:end].strip() == text

    # Consecutive chunks repeat the tail of their predecessor, which is what
    # keeps an answer that straddles a boundary whole inside one chunk.
    first_words = set(chunks[0][0].split())
    second_words = set(chunks[1][0].split())
    assert first_words & second_words

    # Every sentence survives somewhere in the output.
    covered = " ".join(text for text, _s, _e in chunks)
    for sentence in ("Alpha", "Gamma", "Epsilon"):
        assert sentence in covered


def test_chunk_document_assigns_ordered_ids_and_copies_metadata():
    document = Document("guide.md", PASSAGE, {"title": "guide"})
    chunks = chunk_document(document, max_chars=45, overlap_chars=10)

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert [chunk.chunk_id for chunk in chunks] == [
        f"guide.md::{i}" for i in range(len(chunks))
    ]
    assert all(chunk.doc_id == "guide.md" for chunk in chunks)
    assert all(chunk.metadata["title"] == "guide" for chunk in chunks)
    # Metadata is copied, not shared, so mutating one chunk cannot leak.
    chunks[0].metadata["title"] = "changed"
    assert document.metadata["title"] == "guide"

    assert chunk_document(Document("empty.md", "   ")) == []


def test_load_corpus_reads_text_files_and_derives_ids(tmp_path):
    (tmp_path / "one.md").write_text("First document body.", encoding="utf-8")
    (tmp_path / "two.txt").write_text("Second document body.", encoding="utf-8")
    (tmp_path / "ignored.pdf").write_bytes(b"%PDF-1.4")

    documents = load_corpus(str(tmp_path))

    assert [doc.doc_id for doc in documents] == ["one.md", "two.txt"]
    assert documents[0].metadata["title"] == "one"
    assert documents[0].text.startswith("First")

    single = load_corpus(str(tmp_path / "one.md"))
    assert len(single) == 1 and single[0].doc_id == "one.md"
