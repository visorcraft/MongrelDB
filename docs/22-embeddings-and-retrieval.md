# Embeddings and retrieval policy

MongrelDB treats embedding **generation** as an optional pluggable layer. Core
storage and ANN indexes never hard-code an external embedding vendor.

## Sources

```rust
pub enum EmbeddingSource {
    SuppliedByApplication,
    // Legacy Kit compatibility shapes:
    LocalModel { model_id: String, model_path: PathBuf },
    GeneratedColumn { provider: String },
    // Portable provider identity:
    ConfiguredModel {
        provider_id: String,
        model_id: String,
        model_version: String,
    },
    // Transactional generated writes:
    GeneratedColumnSpec {
        spec: GeneratedEmbeddingSpec,
    },
    GeneratedSparse {
        source_column: u16,
        provider: EmbeddingProviderRef,
        max_terms_doc: usize,
        max_terms_query: usize,
    },
}
```

| Source | Who produces vectors | Needs registry provider? |
|--------|----------------------|---------------------------|
| `SuppliedByApplication` (default) | Client / application | No |
| `LocalModel` / `GeneratedColumn` | Legacy explicit Kit helper | Yes |
| `ConfiguredModel` | Named provider/model identity for explicit embedding calls | Yes (`provider_id`) |
| `GeneratedColumnSpec` | Server-registered synchronous provider | Yes (`spec.provider_id`) |
| `GeneratedSparse` | Local Rust database via a registered sparse provider | Yes (`provider.provider_id`) |

Column catalog metadata may record an optional `embedding_source` on
`ColumnDef`. `GeneratedColumnSpec` stores provider/model identity, model
version, source columns, input template, dimension, normalization, and failure
policy. It never stores a node-local model path. MongrelDB-Kit exposes this
schema in Rust, TypeScript, and Python.

For managed dense writes, omit the vector from the transaction. An update may carry
the unchanged stored vector. The database rejects supplied raw vectors and
caller-built `GeneratedEmbedding` values, including values with copied identity
metadata. Use a database transaction for generation. Direct table writes
cannot invoke a registered provider.

Legacy `ConfiguredModel`, `GeneratedColumn`, and `LocalModel` declarations
lack the input mapping needed for automatic generation. To migrate, register
the provider, declare a `GeneratedColumnSpec` with explicit `source_columns`
and matching model identity, and write the source cells through transactions.
Application-managed columns still accept raw vectors.

During insert or update, the commit path expands triggers and constraint
actions, applies write permissions and row-level security, builds canonical
provider input from the final source cells, reserves AI memory, validates the
provider result, and stages the vector before any WAL append. Provider failure,
cancellation, timeout, count mismatch, dimension mismatch, non-finite output,
or normalization mismatch aborts the complete source write. Replication carries
the materialized vector and its provenance, so followers do not invoke the
provider.

Each generated dense cell is stored as `Value::GeneratedEmbedding`. Its durable
metadata records provider ID, model ID/version, preprocessing version, a
SHA-256 source fingerprint, generation status, last error category, and
attempt count. The metadata survives WAL replay, replication, sorted-run
flush, and reopen.

Only synchronous `AbortWrite` generation is currently exposed, so committed
generated cells have `Ready`, no last error, and attempt count `1`. No pending
background job is implied.

## Local hybrid search

Use `Database::search_for_current_principal` or
`Database::search_for_principal_with_context`. A retained snapshot can be
passed to `Database::search_for_principal_at_snapshot_with_context`. Keep its
pin alive for the call. All legs, reranking and projection use the same read
generation. Bitmap filters, visibility, expiry and row policies apply before
each leg contributes candidates. Search requires select access to scoring
inputs, including source text omitted from the projection. A non-exempt mask
on such an input rejects the request. Projection masks still apply to other
cells. A policy change during inference invalidates the result.

### Managed sparse vectors

Create a new table with a non-null UTF-8 `Bytes` source, a separate non-null
`Bytes` target with no flags or default, and a full `IndexKind::Sparse` index
on the target. Bind its `ColumnDef.embedding_source` to
`EmbeddingSource::GeneratedSparse`. Register an `Arc<dyn SparseEmbeddingProvider>`
with `db.embedding_providers().register_sparse(...)`. Register again after
opening the database. The schema stores the identity and term limits. The
row stores the ordinary sparse encoding. Existing databases need no migration.
Changing a managed binding requires a new table.

Omit the target in transaction puts, updates and `Database::bulk_load`.
Source writes call `embed_sparse` with `SparseRole::Document`. Unrelated
updates retain existing terms. The engine checks every token ID and weight
before keeping the highest weights, breaking ties by ascending token ID.
It stores the survivors in token order in the same committed version as the
text. Empty vectors, duplicates, out-of-vocabulary IDs, nonpositive weights
and nonfinite values abort the operation. Recovery uses stored bytes.
Direct table inserts, columnar loads, distributed puts and cluster imports
cannot generate these values.

Use `Retriever::LearnedSparse { column_id, query, k }` for the target.
The engine invokes the same provider with `SparseRole::Query` and applies
the query cap. Raw sparse requests and `Condition::SparseMatch` on the
managed target are rejected. Ordinary sparse columns continue to accept
application-defined tokens and weights.

### Fusion and reranking

Set `SearchRequest.fusion` to `Fusion::WeightedZScore`. Give each
`NamedRetriever` a distinct name and a positive finite weight. Use full
indexes on non-null columns with any combination of dense cosine ANN,
BM25, ordinary sparse and learned sparse legs. The engine scores every row
in the authorized top-k union on every leg. Missing term overlap scores
zero. Cosine similarity is one minus the distance. For each leg, subtract
the union mean, divide by the population standard deviation and multiply
by that leg's share of total weight. A standard deviation at or below
`1e-12` contributes zero. Components retain raw distances or scores and
one-based ranks within the completed union. Ties use ascending row ID.

For example, given a request with one leg of each indicated name and a
registered scalar provider identity, the following selects a three-leg
profile with a reranked prefix.

```rust,ignore
for leg in &mut request.retrievers {
    leg.weight = match leg.name.as_str() {
        "dense" => 0.50,
        "bm25" | "learned" => 0.25,
        _ => unreachable!(),
    };
}
request.limit = 10;
request.fusion = Fusion::WeightedZScore;
request.rerank = Some(Rerank::CrossEncoder {
    text_column: 2,
    query: query.to_owned(),
    provider: reranker_identity,
    candidate_limit: 20,
    weight: 0.25,
});
let hits = db.search_for_current_principal("docs", &request)?;
```

- `Rerank::CrossEncoder` passes the ordered fused prefix to a
  `RerankProvider` registered with `register_rerank`. It scales fused scores
  and raw logits separately to the unit interval using a range floor of
  `1e-12`. The logit weight is between zero and one. The fused weight is
  its complement. Ties preserve fused order.
- `Rerank::AdjacentPairs { candidate_limit: 50, weight: 0.30 }` requires
  one BM25 leg with at least that depth. It divides BM25 by the best score
  and adds the weighted fraction of distinct ordered adjacent query pairs
  found in the document. Both use the index analyzer. No pairs means zero
  bonus. Ties use ascending row ID.

Only the selected prefix competes. Its configured size must cover the final
limit and may be at most 255 documents. Both modes retain `fused_score`
and set `final_score`. Existing RRF and exact-vector defaults are unchanged.

### Provider contract and limits

Register only trusted synchronous implementations. They must honor
`ExecutionControl` and return one result per input in order. A reranker
returns finite raw logits. The engine checks counts and values, and relies
on the provider for positional correspondence. Each `EmbeddingProviderRef`
pins provider and model versions, artifact, tokenizer and preprocessing
digests, and uses `EmbeddingNormalization::None`. Set `dimension` to the
vocabulary size for sparse encoding and one for reranking. The registry
checks identity before and after invocation. A provider error fails the
whole operation. Calls are limited to 64 KiB per text, 1 MiB total input
and 16 MiB output. `QueryTrace.provider_nanos` records time in the callbacks.

These variants are local Rust features. SQL, distributed search, Kit, FFI,
Node and search-after pagination do not support them. Existing serialized
variants retain their tags. Downstream exhaustive Rust matches must handle
the appended variants.

## Recommended behavior

1. **Users may supply vectors directly.** This is the default path for dense
   ANN. Dimension and finiteness checks still apply at the write edge.
2. **MongrelDB-Kit may offer bundled local models.** Register them under a
   stable provider ID via `EmbeddingProviderRegistry::register_new`.
3. **The server may register local or remote providers.** Process-local
   registry only; nothing is implied about a specific cloud vendor. Async
   runtime callers use `embed_async_controlled`; providers marked `Blocking`
   run on a bounded Tokio blocking pool, while `Remote` providers implement
   the async transport hook. Both paths honor execution cancellation and
   deadlines.
4. **Core storage remains independent of any embedding vendor.** There is no
   built-in OpenAI/Anthropic/etc. client in `mongreldb-core`.
5. **ANN indexes operate only on committed vectors.** Provider/model metadata
   is available through `EmbeddingModelMeta`; the graph itself is built from
   stored `Value::Embedding` or `Value::GeneratedEmbedding` cells.
6. **Sparse retrieval remains available with no embedding model.** The sparse
   inverted index is model-agnostic (SPLADE-style weights or any tokenizer).

## HTTP schema contract

Dense ANN and embedding generation are separate choices. `quantization:
"dense"` tells the ANN index to retain full `f32` vectors and use cosine
distance. `embedding_source` tells MongrelDB where those vectors come from.
Every HTTP language client forwards both fields through `/kit/create_table`.
Native RPC create and schema-read messages also carry the complete engine
schema, preserving the same index options and embedding-source metadata.

```json
{
  "name": "documents",
  "columns": [
    {"id": 1, "name": "id", "ty": "int64", "primary_key": true},
    {"id": 2, "name": "body", "ty": "bytes"},
    {
      "id": 3,
      "name": "embedding",
      "ty": "embedding(384)",
      "embedding_source": {
        "kind": "generated_column_spec",
        "spec": {
          "provider_id": "documents",
          "model_id": "text-embedding-model",
          "model_version": "2026-07",
          "source_columns": [2],
          "input_template": "{body}",
          "dimension": 384,
          "normalization": "l2",
          "failure_policy": "abort_write"
        }
      }
    }
  ],
  "indexes": [{
    "name": "documents_embedding_ann",
    "column_id": 3,
    "kind": "ann",
    "predicate": "embedding IS NOT NULL",
    "options": {"ann": {
      "m": 16,
      "ef_construction": 64,
      "ef_search": 64,
      "quantization": "dense"
    }}
  }]
}
```

The same `indexes` array accepts all public secondary-index kinds:
`bitmap`, `fm_index`, `ann`, `learned_range`, `minhash`, and `sparse`.
Kind-specific options live under `options.ann`, `options.learned_range`, or
`options.minhash`. Query conditions use the externally tagged `/kit/query`
forms `bitmap_eq`, `bitmap_in`, `range`, `range_f64`, `fm_contains`,
`fm_contains_all`, `ann`, `sparse_match`, `minhash_similar`, and
`minhash_similar_members`.

For application-generated vectors, omit `embedding_source` or use
`{"kind":"supplied_by_application"}`. This permits any model in any client
without server model configuration.

Columns bound to a managed embedding model (`generated_column_spec`,
`configured_model`, `generated_column`, or `local_model`) reject raw
`Value::Embedding` writes and raw ANN queries. Those paths return a typed
`EmbeddingIdentity` error. Writes must go through generated-column
materialization, and queries must use `retrieve_text` or another identity
checked managed path. Unmanaged application-supplied vector columns keep the
previous raw write and query behavior.

The re-embedding coordinator still enforces identity, generation, fence, and
resume invariants, but it is not wired to table storage. Hidden vector
generations, batch materialization, and atomic ANN publish remain future
storage work.

## Server provider registration

`mongreldb-server` accepts repeatable `--embedding-provider <path>` options.
Each file registers one named HTTPS provider. The file contains an environment
variable name, never the secret itself:

```json
{
  "provider_id": "documents",
  "model_id": "text-embedding-model",
  "model_version": "2026-07",
  "preprocessing_version": "1",
  "dimension": 384,
  "normalization": "l2",
  "endpoint": "https://embeddings.example.com/v1/embeddings",
  "allowed_hosts": ["embeddings.example.com"],
  "secret_reference": "MONGRELDB_EMBEDDING_TOKEN",
  "tenant": "production",
  "timeout_ms": 30000,
  "max_retries": 2,
  "max_response_bytes": 16777216
}
```

The provider receives `{"model":"...","input":["..."]}` with a bearer
token and may return either `{"vectors":[[...]]}` or an OpenAI-compatible
`{"data":[{"embedding":[...]}]}` body. Endpoints must use HTTPS, redirects
are disabled, and the endpoint host must appear in `allowed_hosts`.

Rust embedders can implement `mongreldb_core::EmbeddingProvider` and register
it with `Database::embedding_providers()`. Arbitrary client code is never
loaded into the server.

## Do not invent dense vectors

**Do not invent arbitrary dense vectors merely to claim Dense ANN is being
used.** A weak hashed or random pseudo-embedding can perform worse than
MongrelDB’s native Sparse index while consuming more storage and creating
misleading “semantic search” expectations.

If no real model is available:

- Prefer **sparse** (or hybrid sparse + lexical) retrieval.
- Or require the application to supply real embeddings.

## APIs

- `mongreldb_core::EmbeddingSource`
- `mongreldb_core::GeneratedEmbeddingSpec`
- `mongreldb_core::GeneratedEmbeddingMetadata`
- `mongreldb_core::GeneratedEmbeddingValue`
- `mongreldb_core::EmbeddingProvider` / `EmbeddingProviderRegistry`
- `Database::embedding_providers()`
- Server: `SHOW RESOURCE GROUPS` includes registered `embedding_providers`
- Server CLI: `--embedding-provider <path>`

## See also

Recommended single-node production recipe (HNSW Dense + auth):
[Production: single-node HNSW Dense + auth](24-production-single-node-hnsw-auth.md).
