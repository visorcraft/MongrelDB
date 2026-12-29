# Changelog

## Unreleased

- Local Rust search supports weighted population z-scores, managed learned
  sparse retrieval, cross-encoder reranking and BM25 adjacent-pair scoring.
  The new modes use one authorized snapshot and reject masked scoring inputs.
  See [Embeddings and retrieval](docs/22-embeddings-and-retrieval.md).
- Large decoded text pages can now use the full bounded decoded cache.
  Repeated projections and reranking reuse the same pages until eviction.

- SQL `AS OF EPOCH` evaluates current row policies against historical values,
  applies column masks, and filters authorized candidates before ANN top-k.
  Unsupported ranked prefilters return a planning error.
- BM25 tracks document lengths and term frequencies across retained versions.
  Filtered and policy-protected queries continue until they fill the requested
  result count or exhaust the matches. Reopening and compacting rebuild the
  index from retained data without changing the storage format.
- Historical bitmap queries narrow the rows that need version checks. Readers
  reuse decoded embedding pages in a bounded memory cache.
- Managed embedding writes reject caller-supplied vectors. Legacy declarations
  without source mappings report how to migrate to `GeneratedColumnSpec`.
- Database transactions merge sealed HNSW deltas during write preparation.

## 0.71.0

Retrieval contract fixes for concurrent ANN maintenance, built-in BM25,
managed embedding identity, and historical reads.

### ANN maintenance under concurrent reads

HNSW seal no longer rebuilds the whole graph when frozen layers reach the
shared generation cap. Reader pins seal cheap delta layers and keep layered
search. Writer commits incrementally merge delta entries into a clone of the
base graph. Search stays snapshot consistent, and deleted rows remain
filtered by visibility.

### Built-in BM25

`IndexKind::Bm25` adds corpus IDF, `k1` saturation, `b` length normalization,
and a configurable analyzer with lowercase, English stopwords, and Porter
stemming. The index is maintained incrementally and participates in hybrid
RRF under the same eligibility and row-level security filters as dense
retrieval.

### Model identity

Generated and declared model columns reject raw vector writes and raw ANN
queries with a typed `EmbeddingIdentity` error. Unmanaged vector columns are
unchanged. `retrieve_text` still checks model identity and then searches.

### Historical reads

SQL `AS OF EPOCH` now pushes index filters and ANN or sparse conditions
through the snapshot-aware query path instead of always materializing a full
visible scan. Historical ANN, BM25, and filtered reads keep exact snapshot
semantics.

### Compatibility

The re-embedding coordinator remains unwired to storage. MongrelDB Kit schema
clients need a matching `bm25` index kind before they can declare the new
index through Kit.
