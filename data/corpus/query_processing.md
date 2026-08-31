# Query Processing

A query passes through exactly the same analyzer as the documents it will be
matched against. If the query were lowercased but the documents were not, or if
one side were stemmed and the other were not, the two token streams would never
line up and matches would be lost silently.

Stopwords are removed from the query for the same reason they are removed from
documents: they appear nearly everywhere, so they carry almost no information
about which passage is relevant, while still costing score mass.

Query length changes what the scorer sees. A one-word query has a single term to
concentrate on, so document frequency decides everything. A long query spreads
its evidence across many terms, and coverage of those terms starts to matter
more than the weight of any single one.

An out-of-vocabulary query term is not an error. It contributes nothing to the
score, and the remaining terms decide the ranking on their own.
