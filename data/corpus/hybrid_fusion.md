# Hybrid Retrieval and Score Fusion

Hybrid retrieval runs more than one retriever over the same corpus and merges
their rankings. TF-IDF cosine and BM25 make different mistakes: cosine rewards
whole-document similarity, while BM25 rewards concentrated matches on rare
terms. Fusing them recovers documents that either retriever alone would miss.

Weighted fusion min-max normalizes each retriever's scores into a common range
and then adds them with per-retriever weights. It preserves the magnitude of a
result, so a runaway top hit stays a runaway top hit.

Reciprocal rank fusion ignores scores completely and gives each document a
contribution of one over a constant plus its rank. Because it never compares raw
scores, it is immune to scale mismatch between retrievers, which makes it the
safer default when the retrievers disagree wildly in magnitude.

A document missing from one retriever's list is not discarded during fusion. It
simply contributes nothing from that retriever, so a strong single-retriever hit
can still reach the final candidate pool.
