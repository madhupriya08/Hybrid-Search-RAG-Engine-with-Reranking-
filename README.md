# Hybrid-Search RAG Engine with Reranking

A two-stage retrieval pipeline for document Q&A: **TF-IDF + BM25 hybrid search**
for recall, then a **lexical reranker** for precision. Pure Python standard
library — no models to download, no services to run, no dependencies to install.

```
                      ┌──────────── stage 1: recall ────────────┐
  query ──► analyzer ─┤  TF-IDF cosine  ─┐                       │
                      │                  ├─► score fusion ─► candidate pool (50)
                      │  Okapi BM25     ─┘   (weighted | RRF)    │
                      └──────────────────────────────────────────┘
                                                    │
                      ┌──────── stage 2: precision ─┴────────────┐
                      │  lexical reranker: coverage · IDF ·      │
                      │  phrase · proximity · density · position │
                      └──────────────────────────────────────────┘
                                                    │
                                       top-k passages ─► extractive answer + citations
```

## Why two stages

Stage one is bag-of-words. It is fast and it finds the right neighbourhood, but
it cannot tell whether the query terms landed next to each other or were
scattered across unrelated paragraphs. Stage two re-reads only the ~50 surviving
candidates with order-aware features and decides the final ranking.

The `search --explain` output makes this visible. For *"why do consecutive
chunks overlap"*, the winning passage is not just asserted — every feature
behind it is reported:

```
$ python -m hybrid_rag.cli search "why do consecutive chunks overlap" --top-k 2 --explain
#1  0.9873  chunking.md (chunking.md::0)
    # Chunking and Analysis Documents are split into overlapping windows before…
    stage1=1.0000  stage2=0.9850
    coverage=1.00  density=0.70  idf_coverage=1.00  phrase=1.00  position=1.00  proximity=1.00
#2  0.5429  chunk_sizing.md (chunk_sizing.md::2)
    The cost is index size and duplicate results: the same sentence now lives in…
    stage1=0.4453  stage2=0.5602
    coverage=0.67  density=0.56  idf_coverage=0.52  phrase=0.33  position=0.70  proximity=0.67
```

## Quick start

```bash
git clone https://github.com/madhupriya08/Hybrid-Search-RAG-Engine-with-Reranking-.git
cd Hybrid-Search-RAG-Engine-with-Reranking-

python -m hybrid_rag.cli stats
python -m hybrid_rag.cli search "how does b normalize document length" --top-k 3 --explain
python -m hybrid_rag.cli ask "when should the system refuse to answer?"
python scripts/evaluate.py
```

Nothing to install — the engine is stdlib-only. `pytest` is needed only to run
the test suite (`pip install -r requirements-dev.txt`).

As a library:

```python
from hybrid_rag import HybridSearchEngine, answer

engine = HybridSearchEngine()
engine.add_texts(["...", "..."], doc_ids=["a.md", "b.md"])
engine.build()

for hit in engine.search("how does bm25 normalize length?", top_k=3):
    print(hit.rank, hit.score, hit.doc_id, hit.features)

print(answer(engine, "how does bm25 normalize length?").format())
```

## How it works

**Analyzer** (`analyzer.py`) — lowercase, stopword removal, and a conservative
inflectional stemmer. Queries and documents pass through the identical analyzer,
or their token streams would not line up. The stemmer applies its rules to a
fixpoint, which makes it idempotent (`stem(stem(w)) == stem(w)`); without that,
`rankings → ranking → rank` would split one term across the two sides of the
index.

**Chunking** (`chunking.py`) — sentence-boundary splitting into overlapping
windows, with character offsets that index back into the source document
verbatim. Overlap is what keeps an answer that straddles a boundary whole inside
at least one chunk.

**TF-IDF** (`tfidf.py`) — sublinear term frequency, smoothed IDF, L2-normalized
sparse vectors. Both sides are unit length, so the dot product *is* the cosine
similarity and every score lands in `[0, 1]`.

**BM25** (`bm25.py`) — Okapi BM25 with probabilistic IDF, `k1` saturation and `b`
length normalization, over postings lists so scoring touches only documents that
share a query term.

**Fusion** (`fusion.py`) — two strategies, because BM25 is unbounded and cosine
is not. `weighted` min-max normalizes each ranking and keeps the magnitudes;
`rrf` reads only the ranks and is therefore immune to scale mismatch. A document
returned by only one retriever is never dropped.

**Reranker** (`rerank.py`) — six bounded features, each reported with the result:

| feature | what it measures |
| --- | --- |
| `coverage` | fraction of distinct query terms present |
| `idf_coverage` | that coverage, weighted by term rarity |
| `phrase` | longest contiguous run of query terms found verbatim |
| `proximity` | tightness of the smallest window containing all matched terms |
| `density` | saturating ratio of matches to passage length |
| `position` | how early the first match appears |

The final score blends stage two with the normalized stage-one score
(`alpha = 0.85`). Keeping a share of stage one stops a short, keyword-stuffed
passage from beating a genuinely relevant one on surface features alone.

**Q&A** (`qa.py`) — extractive, not generative. It selects sentences from the
reranked passages and tags each with a citation, so every claim traces back to a
source chunk. When the best passage scores below a floor it declines to answer
rather than assembling something confident out of unrelated text.

## Evaluation

`scripts/evaluate.py` runs 25 labelled queries over the sample corpus and scores
at the **passage** level — picking the right file out of eleven is easy, picking
the right passage inside it is the job the reranker exists to do.

| configuration | Hit@1 | MRR@5 |
| --- | --- | --- |
| TF-IDF only | 0.880 | 0.920 |
| BM25 only | 0.880 | 0.920 |
| Hybrid fusion | 0.880 | 0.920 |
| **Hybrid + rerank** | **0.920** | **0.948** |

Read that honestly: 25 queries means one query is worth 0.04, so the reranker's
margin here is a single query, and the sample corpus is 11 short documents. The
script also prints an `alpha` sweep for exactly that reason — reranking only
beats plain fusion above ~0.8, peaks at 0.90 (Hit@1 0.960), and dips again at
1.0. The shipped default of 0.85 sits inside that region rather than on its
peak, since tuning to a 25-query optimum would be fitting noise.

The harness is the reusable part; point `CORPUS_DIR` and `LABELLED_QUERIES` at a
real corpus to get numbers that mean more. Labels are validated at startup —
every answer phrase must occur in exactly one document, so an edit to the corpus
fails loudly instead of quietly deflating every score.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

**27 passing tests**, covering the properties that matter rather than the
happy path:

| file | what it pins down |
| --- | --- |
| `test_analyzer.py` | stopwords, idempotent stemming, sentence splitting |
| `test_chunking.py` | budget and boundary rules, overlap, exact offsets, corpus loading |
| `test_tfidf.py` | bounded cosine, self-similarity, IDF isolated from length |
| `test_bm25.py` | `k1` saturation, `b` length normalization, parameter validation |
| `test_fusion.py` | normalization, weighting, RRF's scale invariance |
| `test_rerank.py` | phrase and proximity behaviour, IDF weighting, the stage blend |
| `test_engine.py` | **stage two rescuing a ranking stage one gets wrong**, validation |
| `test_qa.py` | citation integrity, and declining an unanswerable question |
| `test_cli.py` | the CLI end-to-end against the shipped corpus |

The engine test is the one that pins the project's central claim: a decoy
passage that scatters every query term across unrelated clauses wins stage one,
and stage two demotes it below the passage that states the answer as a phrase.

## Layout

```
hybrid_rag/
  analyzer.py   tokenization, stopwords, idempotent stemming
  chunking.py   documents, chunks, corpus loading
  tfidf.py      TF-IDF index, cosine scoring
  bm25.py       Okapi BM25 index
  fusion.py     weighted and reciprocal-rank fusion
  rerank.py     stage-two lexical reranker
  engine.py     the two-stage pipeline
  qa.py         extractive answers with citations
  cli.py        search / ask / stats
data/corpus/    11 sample documents on retrieval itself
scripts/        evaluation harness
tests/          27 tests
```

## Limitations

- **Lexical only.** A question phrased entirely in synonyms scores zero against
  the passage that answers it. The fusion layer is retriever-agnostic, so adding
  a dense retriever means adding a third ranking to `fuse()` — but that is not
  done here.
- **Extractive answers.** The reader selects sentences; it does not compose
  them. Answers can read as a list of quotes rather than prose.
- **In-memory indexes.** Everything is rebuilt on startup, which is fine for a
  corpus of this size and not for millions of documents.
- **Small evaluation set.** See the caveats above.

## License

MIT
