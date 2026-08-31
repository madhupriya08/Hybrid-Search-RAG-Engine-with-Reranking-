# Two-Stage Retrieval and Reranking

A two-stage pipeline separates recall from precision. Stage one retrieves a wide
candidate pool cheaply. Stage two rescores only that pool with a more expensive
model and decides the final order.

Stage one is bag-of-words, so it cannot tell whether the query terms landed next
to each other or scattered across unrelated paragraphs. The lexical reranker
adds exactly that missing signal.

The reranker scores six bounded features. Coverage is the fraction of distinct
query terms present. IDF coverage weights that same coverage by term rarity, so
matching a rare term counts for more than matching a common one. Phrase is the
length of the longest contiguous run of query terms found verbatim in the
passage. Proximity shrinks as the matched terms spread apart, computed from the
smallest window containing all of them. Density saturates the ratio of matches
to passage length, and position rewards a match that appears early.

The final score blends the stage-two feature score with the normalized stage-one
score. Keeping a share of stage one prevents a short, keyword-stuffed passage
from beating a genuinely relevant one on surface features alone.
