# Choosing a Chunk Size

Chunk size is a recall and precision trade-off in disguise. Large chunks almost
always contain the answer, so recall is high, but they dilute the score with
unrelated surrounding text and give a reader far more to wade through. Small
chunks are precise and easy to read, but an answer that needs two sentences of
context is more likely to be cut in half.

Length normalization interacts with this directly. A scorer that penalizes long
documents will systematically prefer small chunks, so raising the chunk size
without revisiting the normalization parameter quietly changes the ranking.

Overlap is the usual mitigation for a boundary that lands badly. The cost is
index size and duplicate results: the same sentence now lives in two chunks, and
both can be retrieved for the same query.

There is no universal answer. Passage retrieval for question answering tends to
favour smaller chunks with generous overlap, while summarization over long
reports favours larger ones.
