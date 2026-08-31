# TF-IDF and Cosine Similarity

TF-IDF represents each document as a sparse vector whose entries weight a term
by how often it appears in that document and how rare it is across the corpus.

This implementation uses sublinear term frequency, meaning the raw count is
replaced by one plus its logarithm. Inverse document frequency is smoothed by
adding one to both the corpus size and the document frequency, which keeps a
term that appears in every document from collapsing to a weight of zero.

Every vector is L2 normalized at index time. Because both the document vectors
and the query vector are unit length, their dot product is exactly the cosine
similarity, and every score falls between zero and one. That bounded range is
what makes TF-IDF scores comparable across queries, unlike raw BM25 scores.

Cosine similarity rewards documents whose overall term distribution matches the
query, which makes it more forgiving of long documents than BM25 is.
