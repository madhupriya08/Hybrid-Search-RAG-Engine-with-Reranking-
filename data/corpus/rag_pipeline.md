# Retrieval-Augmented Generation

A RAG pipeline answers a question by retrieving passages first and generating
from them second. The generator never sees the corpus, only the passages the
retriever selected, so retrieval quality sets a hard ceiling on answer quality:
a passage that was never retrieved cannot be quoted, and no amount of prompting
recovers it.

Citation is the practical reason to keep retrieval separate from generation.
Because every sentence in the answer can be traced back to the chunk it came
from, a reader can check the claim rather than trusting it.

An extractive reader is the conservative choice. It selects sentences from the
retrieved passages verbatim instead of writing new prose, which makes
hallucination structurally impossible at the cost of fluency.

Declining to answer is a feature, not a failure. When the best retrieved passage
scores below a floor, reporting that nothing relevant was found is more useful
than assembling a confident answer out of the closest unrelated text.
