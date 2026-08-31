"""The Q&A layer must stay traceable: every sentence points at a source."""

from hybrid_rag.qa import NO_ANSWER, answer, answer_many


def test_answer_extracts_the_relevant_sentence_with_a_citation(engine):
    result = answer(engine, "what does the b parameter control?", max_sentences=1)

    assert result.is_answered
    assert "length normalization" in result.text
    # The sentence about k1 lives in the same chunk but does not answer this.
    assert "k1" not in result.text
    # Every sentence is tagged with the citation it came from.
    assert result.text.rstrip().endswith("[1]")

    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.doc_id == "bm25"
    assert citation.chunk_id.startswith("bm25::")
    assert citation.snippet in result.text

    rendered = result.format()
    assert "Sources:" in rendered
    assert "[1] bm25" in rendered


def test_unanswerable_question_declines_instead_of_guessing(engine):
    result = answer(engine, "what is the boiling point of mercury?")

    assert not result.is_answered
    assert result.text == NO_ANSWER
    assert result.citations == []
    assert result.format() == NO_ANSWER

    # A high floor makes even an on-topic question decline rather than reach.
    strict = answer(engine, "reranker", min_score=0.99)
    assert not strict.is_answered

    batch = answer_many(engine, ["what does k1 control?", "who won the 1998 final?"])
    assert [item.is_answered for item in batch] == [True, False]
