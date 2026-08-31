# Retrieval Evaluation Metrics

Recall at k asks whether a relevant result appeared anywhere in the top k. It
ignores position entirely, which makes it the right metric for the first stage
of a pipeline: stage one only has to put the answer somewhere in the candidate
pool for stage two to find it.

Mean reciprocal rank rewards position directly. Each query contributes one over
the rank of its first relevant result, so moving an answer from rank three to
rank one is worth far more than moving it from rank ten to rank eight. That
makes it the natural metric for a reranker, whose entire job is reordering
results that were already retrieved.

Hit at one is the strictest of the three. It counts a query as answered only if
the very first result is relevant, which is what actually matters when a single
passage is handed to a downstream reader.

Measuring at the document level hides reranking gains on a corpus of topically
distinct files, because picking the right file is easy. Measuring at the passage
level is what exposes the difference between the two stages.
