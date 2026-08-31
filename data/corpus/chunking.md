# Chunking and Analysis

Documents are split into overlapping windows before indexing. Splitting happens
on sentence boundaries so a chunk never starts mid-clause, and sentences are
packed greedily until the character budget is reached.

Consecutive chunks overlap by a configurable number of characters. The overlap
matters because an answer that straddles a boundary would otherwise be cut in
half and lose to a passage that merely mentions the topic; with overlap, at least
one chunk contains the whole answer.

The analyzer lowercases text, drops English stopwords, and applies a
conservative suffix stemmer so that plural and tense variants collide. Queries
and documents pass through the identical analyzer, which is what makes their
token streams comparable at scoring time.
