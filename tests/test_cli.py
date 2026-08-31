"""The CLI is the demo surface; it has to work against the shipped corpus."""

import glob
import json
import os

from hybrid_rag.cli import main


def test_cli_indexes_the_shipped_corpus_and_answers_in_json(corpus_dir, capsys):
    assert main(["--corpus", corpus_dir, "stats", "--json"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["documents"] == len(glob.glob(os.path.join(corpus_dir, "*.md")))
    assert stats["chunks"] >= stats["documents"]
    assert stats["vocabulary"] > 100

    assert main(
        ["--corpus", corpus_dir, "--json", "search", "how does b normalize length", "--top-k", "3"]
    ) == 0
    results = json.loads(capsys.readouterr().out)
    assert [hit["rank"] for hit in results] == [1, 2, 3]
    assert results[0]["doc_id"] == "bm25.md"
    assert results[0]["features"]["coverage"] > 0

    assert main(
        ["--corpus", corpus_dir, "--json", "ask", "what does the k1 parameter control?"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["answered"]
    assert "saturation" in payload["answer"] or "saturates" in payload["answer"]
    assert payload["citations"][0]["doc_id"] == "bm25.md"

    # The human-readable paths render too, including the feature breakdown.
    assert main(["--corpus", corpus_dir, "search", "reranking", "--explain"]) == 0
    text = capsys.readouterr().out
    assert "#1" in text and "coverage=" in text and "stage1=" in text
