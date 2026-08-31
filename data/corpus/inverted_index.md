# Inverted Indexes and Postings

An inverted index maps every term to the list of documents that contain it.
That list is called a postings list, and it is what makes lexical retrieval
fast: scoring touches only the documents that share at least one term with the
query, instead of every document in the collection.

Document frequency is simply the length of a term's postings list. It is
computed once at index time and reused by every scoring function that needs to
know how rare a term is.

Postings are the reason a query for a term the corpus has never seen costs
almost nothing. There is no postings list to walk, so the term contributes no
candidates at all rather than forcing a full scan.

The trade-off is memory. A postings list per term is larger than the raw text
for small collections, which is why the structure only pays for itself once the
collection is big enough that a linear scan would dominate query latency.
