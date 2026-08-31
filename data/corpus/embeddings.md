# Dense Retrieval and Where Lexical Search Still Wins

Dense retrieval encodes a query and a passage into vectors from a trained model
and compares them with cosine similarity. Because the vectors are learned rather
than counted, a passage can match a question that shares none of its words.

That is precisely what lexical retrieval cannot do. BM25 and TF-IDF match terms,
so a question phrased entirely in synonyms scores zero against the passage that
answers it.

Lexical search wins elsewhere. It needs no model, no training data, and no
inference at query time; it is exactly reproducible; it handles rare identifiers,
product codes, and error strings that an embedding model has never seen; and its
scores can be explained term by term rather than asserted by a black box.

The two are usually combined for this reason. A hybrid of a dense retriever and
a lexical retriever, fused by rank, is the standard production arrangement, and
the fusion code does not care which retrievers produced the rankings it merges.
