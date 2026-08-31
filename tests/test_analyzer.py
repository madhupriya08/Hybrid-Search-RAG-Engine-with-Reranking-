"""The analyzer is shared by queries and documents, so its output is the
contract every index in the package depends on."""

from hybrid_rag.analyzer import STOPWORDS, analyze, split_sentences, stem, tokenize


def test_analyze_lowercases_drops_stopwords_and_stems():
    tokens = analyze("The Retrieval Systems are ranking Documents quickly.")

    assert tokens == ["retrieval", "system", "rank", "document", "quickly"]
    assert not STOPWORDS.intersection(tokens)
    # Punctuation never survives tokenization.
    assert all(token.isalnum() for token in tokens)
    # Analysis must be idempotent on its own output, or query/document token
    # streams would drift apart when text is re-analyzed.
    assert analyze(" ".join(tokens)) == tokens


def test_stemmer_collapses_inflections_without_mangling_short_words():
    assert stem("documents") == stem("document") == "document"
    assert stem("queries") == stem("query") == "query"
    assert stem("shipped") == stem("shipping") == "ship"

    # Words too short to trim, and "-ss" endings that are not plurals.
    for word in ("bus", "is", "less", "process", "access"):
        assert stem(word) == word


def test_split_sentences_handles_terminal_punctuation_and_blank_lines():
    text = "First one. Second one!\n\nThird one?\n\n   "

    assert split_sentences(text) == ["First one.", "Second one!", "Third one?"]
    assert split_sentences("   ") == []
    # Tokenization keeps digits and intra-word apostrophes.
    assert tokenize("BM25 doesn't drop k1") == ["bm25", "doesn't", "drop", "k1"]
