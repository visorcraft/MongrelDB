//! Wave 1 regression & correctness gates for 32M `.sr` / `global.idx` read-path,
//! bounded ANN eligibility / streaming fallback, exact DenseHnsw rerank reuse,
//! table-local historical snapshot checks, page-cache admission / zero-copy reads,
//! trimmed projection hydration, and persisted FM/Sparse base preservation.

use mongreldb_core::database::StagedTxnWrite;
use mongreldb_core::embedding::{
    EmbeddingGenerationStatus, EmbeddingProviderRef, GeneratedEmbeddingMetadata,
    GeneratedEmbeddingValue,
};
use mongreldb_core::global_idx;
use mongreldb_core::index::ann::AnnIndex;
use mongreldb_core::index::hnsw::DenseHnsw;
use mongreldb_core::memtable::Row;
use mongreldb_core::query::{
    AiExecutionContext, Condition, Fusion, NamedRetriever, Query, Rerank, Retriever, SearchRequest,
    SetMember, VectorMetric,
};
use mongreldb_core::rowid::RowId;
use mongreldb_core::schema::{
    AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema,
    TypeId,
};
use mongreldb_core::security::{
    CandidateAuthorization, PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr,
};
use mongreldb_core::sorted_run::RunReader;
use mongreldb_core::trace::{OpenProfile, QueryTrace};
use mongreldb_core::{
    CheckpointOptions, Database, EmbeddingFailurePolicy, EmbeddingNormalization, EmbeddingSource,
    Epoch, GeneratedEmbeddingSpec, MongrelError, OpenOptions, Permission, Principal,
    RunCompression, Snapshot, Table, Value,
};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Barrier};
use tempfile::tempdir;

fn pk_flags() -> ColumnFlags {
    ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
}

fn collect_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

fn encode_sparse_pairs(pairs: &[(u32, f32)]) -> Value {
    Value::Bytes(bincode::serialize(&pairs.to_vec()).unwrap())
}

fn ref_exact_score(query: &[f32], vector: &[f32], metric: VectorMetric) -> f32 {
    let score = match metric {
        VectorMetric::DotProduct => query
            .iter()
            .zip(vector)
            .map(|(l, r)| f64::from(*l) * f64::from(*r))
            .sum::<f64>(),
        VectorMetric::Cosine => {
            let qn = query
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt();
            let vn = vector
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt();
            if qn == 0.0 || vn == 0.0 {
                0.0
            } else {
                let dot = query
                    .iter()
                    .zip(vector)
                    .map(|(l, r)| f64::from(*l) * f64::from(*r))
                    .sum::<f64>();
                dot / (qn * vn)
            }
        }
        VectorMetric::Euclidean => query
            .iter()
            .zip(vector)
            .map(|(l, r)| (f64::from(*l) - f64::from(*r)).powi(2))
            .sum::<f64>()
            .sqrt(),
    };
    score as f32
}

fn dense_hybrid_schema(
    dim: u32,
    clustered: bool,
    ann_quantization: AnnQuantization,
    ann_predicate: Option<&str>,
) -> Schema {
    Schema {
        schema_id: 1,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk_flags(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "tag".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "deleted_at".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "vec".into(),
                ty: TypeId::Embedding { dim },
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "sparse".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 6,
                name: "body".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 7,
                name: "owner".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "tag_bm".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "vec_ann".into(),
                column_id: 4,
                kind: IndexKind::Ann,
                predicate: ann_predicate.map(str::to_string),
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        m: 16,
                        ef_construction: 64,
                        ef_search: 64,
                        quantization: ann_quantization,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
            IndexDef {
                name: "sparse_idx".into(),
                column_id: 5,
                kind: IndexKind::Sparse,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "body_fm".into(),
                column_id: 6,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered,
    }
}

fn install_legacy_trapped_33_plus_33_checkpoint(
    dir: &std::path::Path,
    table_id: u64,
    schema: &Schema,
    ann_col_id: u16,
) {
    let mut loaded = mongreldb_core::global_idx::read(dir, table_id, schema, None)
        .unwrap()
        .expect("checkpoint must exist after force_flush");
    let mut vectors = Vec::with_capacity(66);
    let mut row_ids = Vec::with_capacity(66);
    let mut graph: Vec<Vec<Vec<usize>>> = Vec::with_capacity(66);
    for i in 0..33usize {
        vectors.push(vec![1.0f32, 0.0]);
        row_ids.push(i as u64);
        let l0: Vec<usize> = (0..33).filter(|&j| j != i).collect();
        if i == 0 {
            graph.push(vec![l0, vec![33]]);
        } else {
            graph.push(vec![l0]);
        }
    }
    for i in 33..66usize {
        vectors.push(vec![0.0f32, 1.0]);
        row_ids.push(i as u64);
        let l0: Vec<usize> = (33..66).filter(|&j| j != i).collect();
        if i == 33 {
            graph.push(vec![l0, vec![]]);
        } else {
            graph.push(vec![l0]);
        }
    }
    let trapped: DenseHnsw = serde_json::from_value(serde_json::json!({
        "dim": 2,
        "m": 16,
        "ef_construction": 64,
        "entry": 0,
        "max_level": 1,
        "vectors": vectors,
        "row_ids": row_ids,
        "graph": graph,
        "rng_state": 1,
    }))
    .expect("valid legacy pre-P2.1 trapped DenseHnsw");
    assert_eq!(
        trapped
            .search_with_context(&[0.0, 1.0], 50, 50, None)
            .unwrap()
            .len(),
        33,
        "legacy fixture must genuinely trap layer-0 HNSW search at 33 nodes"
    );
    loaded
        .ann
        .insert(ann_col_id, AnnIndex::from_dense_graph(trapped, 64));
    let snap = mongreldb_core::global_idx::IndexSnapshot {
        hot: &loaded.hot,
        bitmap: &loaded.bitmap,
        ann: &loaded.ann,
        fm: &loaded.fm,
        sparse: &loaded.sparse,
        minhash: &loaded.minhash,
        learned_range: &loaded.learned_range,
    };
    mongreldb_core::global_idx::write_atomic_with_schema(
        dir,
        table_id,
        schema.schema_id,
        loaded.epoch_built,
        snap,
        None,
    )
    .unwrap();
}

/// P0.3 + P2.1: 33+33 orthogonal duplicate-vector counterexample.
/// Verifies BOTH:
/// 1. Wave 3 P2.1 eliminates the absorbing component at construction time
///    (fresh graph escapes directly with zero fallback and is strongly connected).
/// 2. Legacy pre-P2.1 trapped checkpoints loaded from disk are still rescued
///    by Wave 1's plateau-detection + bounded-memory streaming exact fallback.
#[test]
fn absorbing_component_33_plus_33_recovers_full_k_via_streaming_fallback() {
    // 1. Wave 3 P2.1: Malkov-Yashunin diversity selection + directed outgoing
    //    repair eliminates the 33+33 absorbing sink at graph construction time:
    //    raw DenseHnsw search now escapes group B directly, returns all 50
    //    hits, and layer 0 is strongly connected with zero <N upper-layer traps!
    let mut raw_graph = DenseHnsw::new(2, 16, 64);
    for i in 1..=33u64 {
        raw_graph.insert(vec![1.0, 0.0], RowId(i));
    }
    for i in 34..=66u64 {
        raw_graph.insert(vec![0.0, 1.0], RowId(i));
    }
    let raw_hits = raw_graph
        .search_with_context(&[0.0, 1.0], 50, 50, None)
        .unwrap();
    assert_eq!(
        raw_hits.len(),
        50,
        "P2.1 diversity + outgoing repair must recover all 50 hits directly on 33+33 graph"
    );
    assert!(
        raw_graph.layer0_strongly_connected(),
        "P2.1 33+33 graph must be strongly connected at layer 0"
    );
    assert_eq!(
        raw_graph.min_reachable_from_upper_layers(),
        66,
        "every upper-layer descent endpoint must reach all 66 layer-0 nodes"
    );

    // 2. Through Table::search, plateau detection + streaming exact fallback must
    //    return all 50 hits (33 from group B + 17 from group A), AND when group B
    //    is filtered out, must still recover all 10 hits from group A!
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();
    for i in 1..=33i64 {
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(format!("group_a_{i}").into_bytes())),
                (7, Value::Bytes(b"alice".to_vec())),
            ])
            .unwrap();
    }
    for i in 34..=66i64 {
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(2)),
                (3, Value::Null),
                (4, Value::Embedding(vec![0.0, 1.0])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(format!("group_b_{i}").into_bytes())),
                (7, Value::Bytes(b"bob".to_vec())),
            ])
            .unwrap();
    }
    table.commit().unwrap();

    let req_50 = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![0.0, 1.0],
                k: 50,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 50,
    };
    let (hits, trace) = QueryTrace::capture(|| table.search(&req_50).unwrap());
    assert_eq!(hits.len(), 50, "P2.1 HNSW must fill all 50 hits directly");
    assert_eq!(
        trace.ann_exact_fallback_invocations, 0,
        "P2.1 diversity + outgoing repair must not need streaming fallback on fresh 33+33 graph"
    );
    let ids: HashSet<i64> = hits
        .iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(v) => v,
            _ => panic!("expected Int64 id"),
        })
        .collect();
    assert_eq!(ids.len(), 50);
    // All 33 group-B rows (dist 0.0) plus 17 group-A rows (dist 1.0).
    assert!((34..=66).all(|id| ids.contains(&id)));
    assert!(ids.iter().filter(|&&id| id <= 33).count() == 17);

    // 3. Legacy pre-P2.1 trapped checkpoint on disk must STILL trigger
    //    plateau detection + streaming exact fallback and recover all 50 hits.
    let schema = table.schema().clone();
    table.force_flush().unwrap();
    drop(table);
    install_legacy_trapped_33_plus_33_checkpoint(dir.path(), 1, &schema, 4);
    let mut legacy_table = Table::open(dir.path()).unwrap();
    let (legacy_hits, legacy_trace) = QueryTrace::capture(|| legacy_table.search(&req_50).unwrap());
    assert_eq!(
        legacy_hits.len(),
        50,
        "legacy trapped checkpoint streaming fallback must fill all 50 hits"
    );
    assert!(
        legacy_trace.ann_exact_fallback_invocations >= 1,
        "legacy trapped plateau must trigger bounded-memory streaming exact fallback"
    );
}

/// P0.3 / P2-01 bounded-memory exact fallback on the mandatory 68,730-row
/// broad-filter overlay workload:
/// - 68,730 live overlay rows matching `tag = 1` (68,697 in group A + 33 in an
///   absorbing orthogonal component B),
/// - proves HNSW hits a plateau and invokes streaming exact fallback
///   (`ann_exact_fallback_invocations >= 1`),
/// - proves `hits.len() == 64` and `peak_overlay_candidates_retained <= 320`
///   (never retaining 68,730 full `Row`s!),
/// - proves exact brute-force ranking parity against the global reference.
#[test]
fn broad_filter_large_overlay_bounds_retained_rows() {
    let dir = tempdir().unwrap();
    let mut schema = dense_hybrid_schema(4, false, AnnQuantization::Dense, None);
    for idx in &mut schema.indexes {
        if idx.kind == IndexKind::Ann {
            idx.options.ann = Some(AnnOptions {
                m: 4,
                ef_construction: 8,
                ef_search: 8,
                quantization: AnnQuantization::Dense,
                ..AnnOptions::default()
            });
        }
    }
    let mut table = Table::create(dir.path(), schema, 1).unwrap();

    // 68,730 rows in overlay (memtable / mutable run — no flush), all matching
    // `tag = 1`. First 68,697 cluster around [1, angle, 0, 0] with strictly
    // increasing `angle`, last 33 form an absorbing orthogonal component
    // [0, 1, 0, 0] (cosine distance 0.0 to query [0, 1, 0, 0]).
    const TOTAL_ROWS: i64 = 68_730;
    const GROUP_B_COUNT: i64 = 33;
    const GROUP_A_COUNT: i64 = TOTAL_ROWS - GROUP_B_COUNT;

    let payload = vec![b'x'; 64];
    for chunk_start in (1..=GROUP_A_COUNT).step_by(5000) {
        let chunk_end = (chunk_start + 4999).min(GROUP_A_COUNT);
        let mut batch = Vec::with_capacity((chunk_end - chunk_start + 1) as usize);
        for i in chunk_start..=chunk_end {
            let angle = (i as f32) * 1e-5;
            batch.push(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, angle, 0.0, 0.0])),
                (5, Value::Null),
                (6, Value::Bytes(payload.clone())),
                (7, Value::Bytes(b"tenant".to_vec())),
            ]);
        }
        table.put_batch(batch).unwrap();
    }
    let mut group_b = Vec::with_capacity(GROUP_B_COUNT as usize);
    for i in (GROUP_A_COUNT + 1)..=TOTAL_ROWS {
        group_b.push(vec![
            (1, Value::Int64(i)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
            (5, Value::Null),
            (6, Value::Bytes(payload.clone())),
            (7, Value::Bytes(b"tenant".to_vec())),
        ]);
    }
    table.put_batch(group_b).unwrap();
    table.commit().unwrap();

    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(1).encode_key(),
        }],
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![0.0, 1.0, 0.0, 0.0],
                k: 64,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 64,
    };
    let (hits, trace) = QueryTrace::capture(|| table.search(&req).unwrap());
    assert_eq!(hits.len(), 64);
    assert!(
        trace.peak_overlay_candidates_retained <= 320,
        "overlay retention must stay bounded by batch + effective_k, got {}",
        trace.peak_overlay_candidates_retained
    );

    // First 33 hits are ALL 33 group-B rows (dist 0.0, sorted by RowId);
    // remaining 31 hits are all distinct group-A rows (escaping the 33-node
    // group-B cluster cleanly via P2.1 diversity + outgoing repair without
    // retaining 68,730 overlay rows!).
    let ids: Vec<i64> = hits
        .iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(v) => v,
            _ => panic!("expected Int64 id"),
        })
        .collect();
    let expected_b: Vec<i64> = ((GROUP_A_COUNT + 1)..=TOTAL_ROWS).collect();
    assert_eq!(
        &ids[..33],
        &expected_b[..],
        "first 33 hits must be all 33 group-B rows in exact RowId tie-break order"
    );
    let group_a_slice = &ids[33..64];
    let group_a_hits: HashSet<i64> = group_a_slice.iter().copied().collect();
    assert_eq!(group_a_hits.len(), 31);
    assert!(
        group_a_hits
            .iter()
            .all(|&id| (1..=GROUP_A_COUNT).contains(&id)),
        "remaining 31 hits must come from group A"
    );
    // P2-04: larger group-A `id` has strictly larger y-component (`id * 1e-5`)
    // and therefore strictly smaller cosine distance to `[0, 1, 0, 0]`. Assert
    // exact monotonic distance ordering AND high recall within the true nearest
    // group-A neighborhood (never arbitrary far rows!).
    assert!(
        group_a_slice.windows(2).all(|w| w[0] > w[1]),
        "group-A hits must be strictly ordered by increasing cosine distance (descending id), got {group_a_slice:?}"
    );
    let expected_top_a: HashSet<i64> = ((GROUP_A_COUNT - 30)..=GROUP_A_COUNT).collect();
    let recall_top_a = group_a_slice
        .iter()
        .filter(|id| expected_top_a.contains(id))
        .count();
    assert!(
        group_a_slice.iter().all(|&id| id >= GROUP_A_COUNT - 200),
        "every returned group-A hit must lie within the top-200 nearest neighborhood of {GROUP_A_COUNT}, got min={:?}",
        group_a_slice.iter().min()
    );
    assert!(
        recall_top_a >= 25,
        "group-A HNSW recall@31 must be >= 25/31 after escaping group B, got {recall_top_a}/31 ({group_a_slice:?})"
    );
}

/// P0.3 RLS cluster denial: when the entire nearest cluster (600 rows) is
/// denied by RLS, widening + streaming fallback must continue until `k`
/// authorized hits are found, leak ZERO unauthorized rows, and bound retained
/// overlay memory by evicting RLS-denied overlays after each batch.
#[test]
fn entire_nearest_cluster_denied_by_rls_bounds_memory_and_leaks_zero_rows() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(4, false, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();

    let mut batch = Vec::with_capacity(640);
    // Nearest 600 rows belong to "alice" (denied for "bob").
    for i in 1..=600i64 {
        batch.push(vec![
            (1, Value::Int64(i)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (
                4,
                Value::Embedding(vec![1.0, 0.0001 * (i as f32), 0.0, 0.0]),
            ),
            (5, encode_sparse_pairs(&[(1, 1.0)])),
            (6, Value::Bytes(format!("alice_secret_{i}").into_bytes())),
            (7, Value::Bytes(b"alice".to_vec())),
        ]);
    }
    // Farther 40 rows belong to "bob".
    for i in 601..=640i64 {
        batch.push(vec![
            (1, Value::Int64(i)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (
                4,
                Value::Embedding(vec![0.0, 1.0, 0.001 * ((i - 600) as f32), 0.0]),
            ),
            (5, encode_sparse_pairs(&[(1, 1.0)])),
            (6, Value::Bytes(format!("bob_doc_{i}").into_bytes())),
            (7, Value::Bytes(b"bob".to_vec())),
        ]);
    }
    table.put_batch(batch).unwrap();
    table.commit().unwrap();

    let security = SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "owner_only".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 7 }),
            with_check: None,
        }],
        masks: Vec::new(),
    };
    let bob = Principal {
        user_id: 2,
        created_epoch: 0,
        username: "bob".into(),
        is_admin: false,
        roles: Vec::new(),
        permissions: vec![Permission::Select {
            table: "docs".into(),
        }],
    };
    let auth = CandidateAuthorization {
        table: "docs",
        security: &security,
        principal: &bob,
    };
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 10,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 10,
            weight: 1.0,
        }),
        projection: Some(vec![1, 7]),
        limit: 10,
    };
    let snap = table.snapshot();
    let (hits, trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(&req, snap, Some(&auth), None)
            .unwrap()
    });
    assert_eq!(hits.len(), 10, "must recover all 10 authorized bob rows");
    for hit in &hits {
        let id = match hit.cells[0].1 {
            Value::Int64(v) => v,
            _ => panic!("expected id"),
        };
        assert!(id >= 601, "unauthorized alice row {id} leaked!");
        assert_eq!(hit.cells[1].1, Value::Bytes(b"bob".to_vec()));
    }
    assert!(
        trace.peak_overlay_candidates_retained <= 300,
        "RLS-rejected overlay rows must be evicted after each batch, peak was {}",
        trace.peak_overlay_candidates_retained
    );

    // Exhaustion case: principal with zero matching rows gets 0 hits cleanly.
    let nobody = Principal {
        username: "nobody".into(),
        ..bob
    };
    let nobody_auth = CandidateAuthorization {
        table: "docs",
        security: &security,
        principal: &nobody,
    };
    let (empty_hits, empty_trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(
                &req,
                snap,
                Some(&nobody_auth),
                None,
            )
            .unwrap()
    });
    assert!(empty_hits.is_empty());
    assert!(empty_trace.peak_overlay_candidates_retained <= 300);
}

/// P0.2 strict contract:
/// 1. Partial ANN predicate falls back to storage gather so Sparse-only
///    candidates outside the partial ANN index STILL receive valid exact scores.
/// 2. Full DenseHnsw + Sparse-only row with NULL embedding reuses DenseHnsw
///    for indexed hits, falls back ONLY for the missing row, sees NULL, and
///    retains its fused score (`exact_rerank_score == None`).
#[test]
fn partial_ann_predicate_and_sparse_only_candidates_preserve_exact_rerank_scores() {
    // Part 1: Partial ANN (`deleted_at IS NULL`) + Sparse-only row with non-null deleted_at.
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "partial_docs",
        dense_hybrid_schema(4, false, AnnQuantization::Dense, Some("deleted_at IS NULL")),
    )
    .unwrap();
    let vec_in_ann = vec![0.6f32, 0.8, 0.0, 0.0];
    let vec_sparse_only = vec![1.0f32, 0.0, 0.0, 0.0]; // closer to query [1,0,0,0]!
    db.transaction(|tx| {
        tx.put(
            "partial_docs",
            vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec_in_ann.clone())),
                (5, encode_sparse_pairs(&[(42, 1.0)])),
                (6, Value::Bytes(b"in_ann".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )?;
        tx.put(
            "partial_docs",
            vec![
                (1, Value::Int64(2)),
                (2, Value::Int64(1)),
                (3, Value::Int64(12345)), // excluded from partial ANN predicate!
                (4, Value::Embedding(vec_sparse_only.clone())),
                (5, encode_sparse_pairs(&[(42, 1.0)])),
                (6, Value::Bytes(b"sparse_only_valid_vec".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )?;
        Ok(())
    })
    .unwrap();
    db.checkpoint().unwrap();

    let query = vec![1.0f32, 0.0, 0.0, 0.0];
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: query.clone(),
                    k: 10,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(42, 1.0)],
                    k: 10,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: query.clone(),
            metric: VectorMetric::Cosine,
            candidate_limit: 10,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 10,
    };
    let (hits, trace) = QueryTrace::capture(|| {
        db.search_for_current_principal("partial_docs", &req)
            .unwrap()
    });
    assert_eq!(
        trace.exact_vector_ann_reused, 0,
        "partial ANN predicate must disable DenseHnsw rerank fast path"
    );
    assert_eq!(trace.exact_vector_storage_gathered, 2);
    let hit2 = hits
        .iter()
        .find(|h| h.cells[0].1 == Value::Int64(2))
        .expect("sparse-only row must be present");
    assert_eq!(
        hit2.exact_rerank_score.map(f32::to_bits),
        Some(ref_exact_score(&query, &vec_sparse_only, VectorMetric::Cosine).to_bits()),
        "sparse-only candidate outside partial ANN must retain exact storage score"
    );

    // Part 2: Non-partial DenseHnsw + Sparse-only row whose embedding is NULL.
    db.create_table(
        "full_docs",
        dense_hybrid_schema(4, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    db.transaction(|tx| {
        tx.put(
            "full_docs",
            vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec_in_ann.clone())),
                (5, encode_sparse_pairs(&[(42, 1.0)])),
                (6, Value::Bytes(b"has_vec".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )?;
        tx.put(
            "full_docs",
            vec![
                (1, Value::Int64(2)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Null),
                (5, encode_sparse_pairs(&[(42, 2.0)])),
                (6, Value::Bytes(b"null_vec".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )?;
        Ok(())
    })
    .unwrap();
    db.checkpoint().unwrap();

    let (hits, trace) =
        QueryTrace::capture(|| db.search_for_current_principal("full_docs", &req).unwrap());
    assert_eq!(trace.exact_vector_ann_reused, 1);
    assert_eq!(trace.exact_vector_storage_gathered, 1);
    let hit1 = hits
        .iter()
        .find(|h| h.cells[0].1 == Value::Int64(1))
        .unwrap();
    let hit2 = hits
        .iter()
        .find(|h| h.cells[0].1 == Value::Int64(2))
        .unwrap();
    assert_eq!(
        hit1.exact_rerank_score.map(f32::to_bits),
        Some(ref_exact_score(&query, &vec_in_ann, VectorMetric::Cosine).to_bits())
    );
    assert_eq!(
        hit2.exact_rerank_score, None,
        "NULL embedding row must not receive a rerank score"
    );
    assert_eq!(hit2.final_score.to_bits(), hit2.fused_score.to_bits());
}

/// P0.2 vector -> NULL update safety on BOTH nonclustered AND clustered tables:
/// updating a row's embedding to NULL must NEVER return a stale indexed score.
#[test]
fn vector_updated_to_null_never_returns_stale_exact_score() {
    for clustered in [false, true] {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table(
            "docs",
            dense_hybrid_schema(4, clustered, AnnQuantization::Dense, None),
        )
        .unwrap();
        db.transaction(|tx| {
            tx.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Int64(1)),
                    (3, Value::Null),
                    (4, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
                    (5, encode_sparse_pairs(&[(7, 1.0)])),
                    (6, Value::Bytes(b"doc1".to_vec())),
                    (7, Value::Bytes(b"u".to_vec())),
                ],
            )?;
            tx.put(
                "docs",
                vec![
                    (1, Value::Int64(2)),
                    (2, Value::Int64(1)),
                    (3, Value::Null),
                    (4, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
                    (5, encode_sparse_pairs(&[(7, 1.0)])),
                    (6, Value::Bytes(b"doc2".to_vec())),
                    (7, Value::Bytes(b"u".to_vec())),
                ],
            )?;
            Ok(())
        })
        .unwrap();
        db.checkpoint().unwrap();

        // Update PK 1's embedding from [1,0,0,0] -> NULL while keeping sparse token 7.
        let rid1 = {
            let h = db.table("docs").unwrap();
            let mut t = h.lock();
            t.query(&Query::new().and(Condition::Pk(Value::Int64(1).encode_key())))
                .unwrap()[0]
                .row_id
        };
        db.transaction(|tx| {
            tx.update_many(
                "docs",
                vec![(
                    rid1,
                    vec![
                        (1, Value::Int64(1)),
                        (2, Value::Int64(1)),
                        (3, Value::Null),
                        (4, Value::Null),
                        (5, encode_sparse_pairs(&[(7, 5.0)])),
                        (6, Value::Bytes(b"doc1_null_vec".to_vec())),
                        (7, Value::Bytes(b"u".to_vec())),
                    ],
                )],
            )?;
            Ok(())
        })
        .unwrap();

        let req = SearchRequest {
            must: Vec::new(),
            retrievers: vec![
                NamedRetriever {
                    name: "ann".into(),
                    weight: 1.0,
                    retriever: Retriever::Ann {
                        column_id: 4,
                        query: vec![1.0, 0.0, 0.0, 0.0],
                        k: 10,
                    },
                },
                NamedRetriever {
                    name: "sparse".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 5,
                        query: vec![(7, 1.0)],
                        k: 10,
                    },
                },
            ],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: Some(Rerank::ExactVector {
                embedding_column: 4,
                query: vec![1.0, 0.0, 0.0, 0.0],
                metric: VectorMetric::Cosine,
                candidate_limit: 10,
                weight: 1.0,
            }),
            projection: Some(vec![1]),
            limit: 10,
        };
        let (hits, trace) =
            QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
        if clustered {
            assert_eq!(
                trace.exact_vector_ann_reused, 0,
                "clustered table must fall back to storage gather"
            );
        }
        let hit1 = hits
            .iter()
            .find(|h| h.cells[0].1 == Value::Int64(1))
            .expect("updated PK 1 must still surface via sparse");
        assert_eq!(
            hit1.exact_rerank_score, None,
            "clustered={clustered}: vector->NULL update must NEVER return a stale score"
        );
        assert_eq!(hit1.final_score.to_bits(), hit1.fused_score.to_bits());
    }
}

/// P0.2 exact f64 parity (zero-norm, ties, Cosine / DotProduct / Euclidean) +
/// fallback verification for BinarySign & GeneratedEmbedding columns.
#[test]
fn dense_hnsw_rerank_f64_parity_zero_norm_ties_and_backend_fallbacks() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "dense_docs",
        dense_hybrid_schema(4, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    db.create_table(
        "binary_docs",
        dense_hybrid_schema(4, false, AnnQuantization::BinarySign, None),
    )
    .unwrap();

    let test_vectors: Vec<(i64, Vec<f32>)> = vec![
        (1, vec![0.0, 0.0, 0.0, 0.0]),       // zero vector
        (2, vec![1.0, 1e-4, 0.0, 0.0]),      // near-tie pair A
        (3, vec![1.0, 1.0001e-4, 0.0, 0.0]), // near-tie pair B (f64 discriminates)
        (4, vec![-0.5, 0.5, -0.5, 0.5]),     // negative components
        (5, vec![3.0, 4.0, 0.0, 0.0]),       // non-unit norm
        (6, vec![3.0, 4.0, 0.0, 0.0]),       // exact tie with id 5
        (7, vec![0.1234567, -0.7654321, 0.5, 2.0]),
    ];

    for table_name in ["dense_docs", "binary_docs"] {
        let rows: Vec<Vec<(u16, Value)>> = test_vectors
            .iter()
            .map(|(id, vec)| {
                vec![
                    (1, Value::Int64(*id)),
                    (2, Value::Int64(1)),
                    (3, Value::Null),
                    (4, Value::Embedding(vec.clone())),
                    (5, encode_sparse_pairs(&[(1, 1.0)])),
                    (6, Value::Bytes(format!("doc_{id}").into_bytes())),
                    (7, Value::Bytes(b"u".to_vec())),
                ]
            })
            .collect();
        db.bulk_load(table_name, rows).unwrap();
    }
    db.checkpoint().unwrap();
    drop(db);

    let db = Database::open(dir.path()).unwrap();
    let queries = [
        vec![1.0f32, 0.0, 0.0, 0.0],
        vec![0.0f32, 0.0, 0.0, 0.0], // zero-norm query!
        vec![0.3f32, 0.4, -0.5, 0.2],
    ];
    for query in &queries {
        for metric in [
            VectorMetric::Cosine,
            VectorMetric::DotProduct,
            VectorMetric::Euclidean,
        ] {
            let req = SearchRequest {
                must: Vec::new(),
                retrievers: vec![NamedRetriever {
                    name: "sparse".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 5,
                        query: vec![(1, 1.0)],
                        k: 10,
                    },
                }],
                fusion: Fusion::ReciprocalRank { constant: 60 },
                rerank: Some(Rerank::ExactVector {
                    embedding_column: 4,
                    query: query.clone(),
                    metric,
                    candidate_limit: 10,
                    weight: 1.0,
                }),
                projection: Some(vec![1]),
                limit: 10,
            };
            let (dense_hits, dense_trace) = QueryTrace::capture(|| {
                db.search_for_current_principal("dense_docs", &req).unwrap()
            });
            let (bin_hits, bin_trace) = QueryTrace::capture(|| {
                db.search_for_current_principal("binary_docs", &req)
                    .unwrap()
            });
            assert_eq!(
                dense_trace.exact_vector_ann_reused,
                test_vectors.len(),
                "DenseHnsw must reuse all {} resident vectors with zero storage gather",
                test_vectors.len()
            );
            assert_eq!(dense_trace.exact_vector_storage_gathered, 0);
            assert_eq!(
                bin_trace.exact_vector_ann_reused, 0,
                "BinarySign must NEVER reuse quantized vectors for ExactVector"
            );
            assert_eq!(bin_trace.exact_vector_storage_gathered, test_vectors.len());

            // Bit-for-bit identical ordering and scores against storage-gather path.
            assert_eq!(dense_hits.len(), bin_hits.len());
            for (d, b) in dense_hits.iter().zip(bin_hits.iter()) {
                assert_eq!(d.cells, b.cells);
                assert_eq!(
                    d.exact_rerank_score.map(f32::to_bits),
                    b.exact_rerank_score.map(f32::to_bits),
                    "metric={metric:?} query={query:?}: DenseHnsw score must match storage gather bit-for-bit"
                );
                assert_eq!(d.final_score.to_bits(), b.final_score.to_bits());
            }
        }
    }

    // P2-05: Full generated-embedding eligibility matrix:
    // Ready, Pending, Failed, Stale/mismatched semantic identity, and superseded
    // generated embedding across sealed layers.
    let gen_dir = tempdir().unwrap();
    let gen_schema = Schema {
        schema_id: 2,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk_flags(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "text".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "vec".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: Some(EmbeddingSource::GeneratedColumnSpec {
                    spec: GeneratedEmbeddingSpec {
                        provider_id: "p".into(),
                        model_id: "m".into(),
                        model_version: "1".into(),
                        source_columns: vec![2],
                        input_template: "{text}".into(),
                        dimension: 2,
                        normalization: EmbeddingNormalization::None,
                        failure_policy: EmbeddingFailurePolicy::AbortWrite,
                    },
                }),
            },
            ColumnDef {
                id: 4,
                name: "sparse".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "ann".into(),
                column_id: 3,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        quantization: AnnQuantization::Dense,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
            IndexDef {
                name: "sp".into(),
                column_id: 4,
                kind: IndexKind::Sparse,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    };

    let make_id = |prov_ver: &str, hash_byte: u8| EmbeddingProviderRef {
        provider_id: "p".into(),
        provider_version: prov_ver.into(),
        model_id: "m".into(),
        model_version: "1".into(),
        model_artifact_sha256: [hash_byte; 32],
        tokenizer_sha256: [hash_byte; 32],
        preprocessing_sha256: [hash_byte; 32],
        dimension: 2,
        normalization: EmbeddingNormalization::None,
    };
    let id_v1 = make_id("1", 0x11);
    let id_stale = make_id("0-stale", 0x22);
    let gen_val =
        |vec: Vec<f32>, status: EmbeddingGenerationStatus, sem_id: &EmbeddingProviderRef| {
            Value::GeneratedEmbedding(Box::new(GeneratedEmbeddingValue {
                vector: vec,
                metadata: GeneratedEmbeddingMetadata {
                    provider_id: sem_id.provider_id.clone(),
                    model_id: sem_id.model_id.clone(),
                    model_version: sem_id.model_version.clone(),
                    preprocessing_version: "v1".into(),
                    source_fingerprint: [0xAB; 32],
                    status,
                    last_error_category: None,
                    attempt_count: 1,
                    semantic_identity: sem_id.clone(),
                    provider_registry_generation: 1,
                },
            }))
        };

    let gen_db = Database::create(gen_dir.path()).unwrap();
    gen_db.create_table("gen_docs", gen_schema).unwrap();
    let gen_table_id = gen_db.table("gen_docs").unwrap().lock().table_id();
    let make_gen_row = |row_id: u64, id: i64, text: &[u8], val: Value, sp: f32| Row {
        row_id: RowId(row_id),
        committed_epoch: Epoch(0),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Bytes(text.to_vec())),
            (3, val),
            (4, encode_sparse_pairs(&[(1, sp)])),
        ]),
        deleted: false,
        commit_ts: None,
    };
    let initial_gen_rows = vec![
        // Row 1: Ready with bound identity v1 -> exact score = cos([1,0], [0.6, 0.8]) = 0.6.
        make_gen_row(
            1,
            1,
            b"ready",
            gen_val(vec![0.6, 0.8], EmbeddingGenerationStatus::Ready, &id_v1),
            1.0,
        ),
        // Row 2: Pending -> NOT ANN-eligible, exact_rerank_score MUST be None (fused score preserved).
        make_gen_row(
            2,
            2,
            b"pending",
            gen_val(vec![1.0, 0.0], EmbeddingGenerationStatus::Pending, &id_v1),
            2.0,
        ),
        // Row 3: Failed -> NOT ANN-eligible, exact_rerank_score MUST be None.
        make_gen_row(
            3,
            3,
            b"failed",
            gen_val(vec![1.0, 0.0], EmbeddingGenerationStatus::Failed, &id_v1),
            3.0,
        ),
        // Row 4: Ready with stale/mismatched semantic identity (excluded from bound
        // ANN index v1, so ANN leg must omit it while storage gather scores exact rerank).
        make_gen_row(
            4,
            4,
            b"stale_id",
            gen_val(vec![0.8, 0.6], EmbeddingGenerationStatus::Ready, &id_stale),
            4.0,
        ),
        // Row 5: Ready initially [1.0, 0.0], then sealed and superseded to [0.0, 1.0] in a newer layer.
        make_gen_row(
            5,
            5,
            b"superseded_v1",
            gen_val(vec![1.0, 0.0], EmbeddingGenerationStatus::Ready, &id_v1),
            5.0,
        ),
    ];
    let p1 = StagedTxnWrite::Put {
        table_id: gen_table_id,
        rows: bincode::serialize(&initial_gen_rows).unwrap(),
    }
    .encode()
    .unwrap();
    gen_db
        .apply_staged_txn_writes(
            1,
            &[p1],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
    // Seal layer 0 before superseding row 5 with a fresh RowId(6) + same PK 5.
    let _ = gen_db
        .table("gen_docs")
        .unwrap()
        .lock()
        .publish_read_generation()
        .unwrap();
    let p2 = StagedTxnWrite::Put {
        table_id: gen_table_id,
        rows: bincode::serialize(&vec![make_gen_row(
            6,
            5,
            b"superseded_v2",
            gen_val(vec![0.0, 1.0], EmbeddingGenerationStatus::Ready, &id_v1),
            5.0,
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    gen_db
        .apply_staged_txn_writes(
            2,
            &[p2],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();

    // 1. Sparse + ExactVector rerank: must disable DenseHnsw reuse and gather from storage.
    let gen_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 4,
                query: vec![(1, 1.0)],
                k: 10,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 3,
            query: vec![1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 10,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 10,
    };
    let (gen_hits, gen_trace) = QueryTrace::capture(|| {
        gen_db
            .search_for_current_principal("gen_docs", &gen_req)
            .unwrap()
    });
    assert_eq!(gen_hits.len(), 5);
    assert_eq!(
        gen_trace.exact_vector_ann_reused, 0,
        "generated embeddings must never use borrowed DenseHnsw fast rerank"
    );
    assert_eq!(gen_trace.exact_vector_storage_gathered, 5);
    let by_id: HashMap<i64, (Option<f32>, f64, f64)> = gen_hits
        .iter()
        .map(|h| {
            let Value::Int64(id) = h.cells[0].1 else {
                panic!("expected Int64 id");
            };
            (id, (h.exact_rerank_score, h.fused_score, h.final_score))
        })
        .collect();
    // Row 1 (Ready [0.6, 0.8]): exact cosine = 0.6.
    assert_eq!(
        by_id[&1].0.map(f32::to_bits),
        Some(ref_exact_score(&[1.0, 0.0], &[0.6, 0.8], VectorMetric::Cosine).to_bits())
    );
    // Row 2 (Pending) and Row 3 (Failed): NO exact score, final_score == fused_score.
    assert_eq!(
        by_id[&2].0, None,
        "Pending generated embedding must not be rerank-scored"
    );
    assert_eq!(by_id[&2].2.to_bits(), by_id[&2].1.to_bits());
    assert_eq!(
        by_id[&3].0, None,
        "Failed generated embedding must not be rerank-scored"
    );
    assert_eq!(by_id[&3].2.to_bits(), by_id[&3].1.to_bits());
    // Row 4 (Ready stale identity [0.8, 0.6]): exact rerank scores visible Ready vector = 0.8.
    assert_eq!(
        by_id[&4].0.map(f32::to_bits),
        Some(ref_exact_score(&[1.0, 0.0], &[0.8, 0.6], VectorMetric::Cosine).to_bits())
    );
    // Row 5 (Superseded [1,0] -> [0,1] across layers): exact rerank scores ONLY newest [0,1] = 0.0.
    assert_eq!(
        by_id[&5].0.map(f32::to_bits),
        Some(ref_exact_score(&[1.0, 0.0], &[0.0, 1.0], VectorMetric::Cosine).to_bits())
    );

    // 2. ANN index itself MUST bind `id_v1` and exclude Pending (RowId 2),
    //    Failed (RowId 3), and mismatched semantic identity (RowId 4),
    //    retaining only bound Ready rows (RowId 1 and superseded RowId 6).
    {
        let tbl = gen_db.table("gen_docs").unwrap();
        let guard = tbl.lock();
        let ann = guard.ann_index(3).expect("ANN index on col 3");
        assert_eq!(ann.semantic_identity(), Some(&id_v1));
        assert!(ann.contains_row(RowId(1)));
        assert!(
            !ann.contains_row(RowId(2)),
            "Pending row must not be indexed in ANN"
        );
        assert!(
            !ann.contains_row(RowId(3)),
            "Failed row must not be indexed in ANN"
        );
        assert!(
            !ann.contains_row(RowId(4)),
            "mismatched semantic_identity row must not be indexed in ANN"
        );
        assert!(ann.contains_row(RowId(6)));
        let raw_ann_ids: HashSet<RowId> = ann
            .search(&[1.0, 0.0], 10)
            .unwrap()
            .into_iter()
            .map(|(rid, _)| rid)
            .collect();
        assert!(!raw_ann_ids.contains(&RowId(2)));
        assert!(!raw_ann_ids.contains(&RowId(3)));
        assert!(!raw_ann_ids.contains(&RowId(4)));
        assert!(raw_ann_ids.contains(&RowId(1)));
        assert!(raw_ann_ids.contains(&RowId(6)));
    }
}

/// P0.6 table-local historical snapshot check & single-pass historical ANN gather:
/// - Committing to an unrelated table (`stats`) must keep pinned snapshots on
///   `docs` non-historical for ANN, Sparse, and DenseHnsw rerank reuse.
/// - Committing a mutation (or bulk_load) to `docs` itself MUST trigger
///   historical execution for the old snapshot and return exact pre-mutation rows.
#[test]
fn unrelated_table_commit_non_historical_and_same_table_commit_historical() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(4, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    db.create_table(
        "stats",
        Schema {
            schema_id: 2,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "k".into(),
                    ty: TypeId::Int64,
                    flags: pk_flags(),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "v".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            ..Schema::default()
        },
    )
    .unwrap();

    let rows: Vec<Vec<(u16, Value)>> = (1..=20i64)
        .map(|i| {
            vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (
                    4,
                    Value::Embedding(vec![
                        if i == 1 { 1.0 } else { 0.1 },
                        (i as f32) * 0.05,
                        0.0,
                        0.0,
                    ]),
                ),
                (5, encode_sparse_pairs(&[(10, (21 - i) as f32)])),
                (6, Value::Bytes(format!("doc_{i}").into_bytes())),
                (7, Value::Bytes(b"u".to_vec())),
            ]
        })
        .collect();
    db.bulk_load("docs", rows).unwrap();
    db.checkpoint().unwrap();

    // Pin snapshot s1 on `docs`.
    let (s1, _guard) = db.snapshot_owned();

    // Commit writes ONLY to unrelated table `stats` (advances global epoch!).
    for i in 1..=5i64 {
        db.transaction(|tx| {
            tx.put(
                "stats",
                vec![(1, Value::Int64(i)), (2, Value::Int64(i * 10))],
            )
        })
        .unwrap();
    }

    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(1).encode_key(),
        }],
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.0, 0.0, 0.0],
                    k: 5,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(10, 1.0)],
                    k: 5,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };

    // Pinned s1 MUST remain non-historical after unrelated `stats` commits!
    let (hits_before, trace_unrelated) = QueryTrace::capture(|| {
        db.search_for_current_principal_at_snapshot("docs", &req, s1)
            .unwrap()
    });
    assert!(
        !trace_unrelated.ann_historical_fallback_used,
        "unrelated table commits must not force ANN into historical scan"
    );
    assert!(
        !trace_unrelated.sparse_historical_fallback_used,
        "unrelated table commits must not force Sparse into historical scan"
    );
    assert!(
        trace_unrelated.exact_vector_ann_reused > 0
            && trace_unrelated.exact_vector_storage_gathered == 0,
        "unrelated table commits must keep DenseHnsw exact rerank fast path active"
    );
    assert_eq!(hits_before[0].cells[0].1, Value::Int64(1));

    // Now delete PK 1 and insert a closer PK 100 into `docs` itself.
    let rid1 = {
        let h = db.table("docs").unwrap();
        let mut t = h.lock();
        t.query(&Query::new().and(Condition::Pk(Value::Int64(1).encode_key())))
            .unwrap()[0]
            .row_id
    };
    db.transaction(|tx| {
        tx.delete("docs", rid1)?;
        tx.put(
            "docs",
            vec![
                (1, Value::Int64(100)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
                (5, encode_sparse_pairs(&[(10, 999.0)])),
                (6, Value::Bytes(b"new_doc_100".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )
    })
    .unwrap();

    // Historical query at s1 MUST use historical path and still see PK 1, NOT PK 100!
    // Under Wave 3 P2.3, small deltas safely reuse DenseHnsw for unchanged candidates
    // while gathering changed rows (including deleted row 1) from storage.
    let (hits_hist, trace_hist) = QueryTrace::capture(|| {
        db.search_for_current_principal_at_snapshot("docs", &req, s1)
            .unwrap()
    });
    assert!(
        trace_hist.ann_historical_fallback_used,
        "same-table commit must force ANN historical fallback for s1"
    );
    assert!(
        trace_hist.sparse_historical_fallback_used,
        "same-table commit must force Sparse historical fallback for s1"
    );
    assert!(
        trace_hist.exact_vector_storage_gathered >= 1,
        "deleted/changed candidate row 1 must be gathered from storage, not DenseHnsw"
    );
    assert_eq!(hits_hist[0].cells[0].1, Value::Int64(1));
    assert!(
        hits_hist.iter().all(|h| h.cells[0].1 != Value::Int64(100)),
        "post-snapshot row 100 must not leak into historical snapshot s1"
    );

    // Flush + 2-run compact resets the P2.3 delta floor past s1 so conservative
    // full historical fallback MUST disable DenseHnsw rerank fast path completely!
    db.table("docs").unwrap().lock().force_flush().unwrap();
    db.transaction(|tx| {
        tx.put(
            "docs",
            vec![
                (1, Value::Int64(101)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
                (5, encode_sparse_pairs(&[(10, 1.0)])),
                (6, Value::Bytes(b"doc_101".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )
    })
    .unwrap();
    db.table("docs").unwrap().lock().force_flush().unwrap();
    db.table("docs").unwrap().lock().compact().unwrap();
    let (hits_hist_cons, trace_hist_cons) = QueryTrace::capture(|| {
        db.search_for_current_principal_at_snapshot("docs", &req, s1)
            .unwrap()
    });
    assert_eq!(
        trace_hist_cons.exact_vector_ann_reused, 0,
        "conservative historical snapshot must disable DenseHnsw rerank fast path"
    );
    assert_eq!(hits_hist_cons[0].cells[0].1, Value::Int64(1));

    // Also verify bulk_load advances table-local `last_committed_epoch`:
    // pin s2, then bulk_load PK 200 into `docs`, and verify s2 goes historical!
    let (s2, _guard2) = db.snapshot_owned();
    db.bulk_load(
        "docs",
        vec![vec![
            (1, Value::Int64(200)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
            (5, encode_sparse_pairs(&[(10, 5000.0)])),
            (6, Value::Bytes(b"bulk_doc_200".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ]],
    )
    .unwrap();
    let (hits_s2, trace_s2) = QueryTrace::capture(|| {
        db.search_for_current_principal_at_snapshot("docs", &req, s2)
            .unwrap()
    });
    assert!(
        trace_s2.ann_historical_fallback_used && trace_s2.sparse_historical_fallback_used,
        "same-table bulk_load must advance last_committed_epoch so s2 goes historical"
    );
    assert!(
        hits_s2.iter().all(|h| h.cells[0].1 != Value::Int64(200)),
        "post-s2 bulk_load row 200 must not leak into s2"
    );
}

/// P0.6 + security: security_version revocation blocks unauthorized scored reads.
#[test]
fn security_version_revocation_blocks_unauthorized_scored_retrieval() {
    let dir = tempdir().unwrap();
    let db = Database::create_with_credentials(dir.path(), "admin", "AdminPass!123").unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(4, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    db.transaction(|tx| {
        tx.put(
            "docs",
            vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(b"alice_row".to_vec())),
                (7, Value::Bytes(b"alice".to_vec())),
            ],
        )?;
        tx.put(
            "docs",
            vec![
                (1, Value::Int64(2)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![0.99, 0.1, 0.0, 0.0])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(b"bob_row".to_vec())),
                (7, Value::Bytes(b"bob".to_vec())),
            ],
        )
    })
    .unwrap();
    db.checkpoint().unwrap();

    db.create_user("bob", "StrongPass!123").unwrap();
    db.create_role("reader").unwrap();
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    db.grant_role("bob", "reader").unwrap();
    db.set_security_catalog(SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "owner_only".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 7 }),
            with_check: None,
        }],
        masks: Vec::new(),
    })
    .unwrap();

    let bob = db.authenticate_principal("bob", "StrongPass!123").unwrap();
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1, 7]),
        limit: 5,
    };

    let hits = db
        .search_for_principal_with_context("docs", &req, bob.as_ref(), None)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].cells[0].1, Value::Int64(2));
    assert_eq!(hits[0].cells[1].1, Value::Bytes(b"bob".to_vec()));

    // Now revoke SELECT permission from bob's role and verify scored search fails closed.
    db.revoke_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    let bob_revoked = db.authenticate_principal("bob", "StrongPass!123").unwrap();
    let err = db
        .search_for_principal_with_context("docs", &req, bob_revoked.as_ref(), None)
        .unwrap_err();
    assert!(
        matches!(err, mongreldb_core::MongrelError::PermissionDenied { .. }),
        "revoked principal must be rejected with PermissionDenied, got {err:?}"
    );
    // Also verify RLS policy tightening (`security_version` bump) hides bob's row.
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    db.set_security_catalog(SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "deny_all".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::Not {
                expression: Box::new(SecurityExpr::True),
            }),
            with_check: None,
        }],
        masks: Vec::new(),
    })
    .unwrap();
    let bob_regranted = db.authenticate_principal("bob", "StrongPass!123").unwrap();
    let denied_hits = db
        .search_for_principal_with_context("docs", &req, bob_regranted.as_ref(), None)
        .unwrap();
    assert!(
        denied_hits.is_empty(),
        "tightened RLS policy must return zero rows even on DenseHnsw rerank path"
    );
}

/// P0.5 / P2-06 storage & codec matrix gate:
/// Plaintext and encrypted DBs across Zstd / LZ4 / Plain compression, covering
/// BOTH compressible f16-expanded embeddings (13 zero trailing mantissa bits,
/// at least 64 KiB page so Zstd/LZ4 are genuinely selected) AND incompressible
/// high-entropy random f32 embeddings (at least 64 KiB page so `ALGO_PLAIN`
/// fallback is genuinely selected), inspecting actual on-disk `.sr` algo
/// prefixes, directly projecting & decoding the embedding column (non-bypassed!),
/// verifying encrypted page flags + zero plaintext persistence, AND verifying
/// corrupt `.sr` page/ciphertext tampering fails closed!
#[test]
fn zero_copy_page_reads_encrypted_and_plaintext_with_24_concurrent_readers() {
    const DIM: usize = 128;
    const ROWS: usize = 160; // 160 * 128 * 4 = 81,920 bytes >= 64 KiB incompressibility probe!

    fn make_f16_expanded_vec(seed: usize) -> Vec<f32> {
        (0..DIM)
            .map(|d| {
                // Exact f16-representable values (13 zero low mantissa bits)
                // with low-entropy structure that compresses >20% under Zstd/LZ4.
                let raw = ((seed % 17) as f32 * 0.125) + ((d % 8) as f32 * 0.0625);
                f32::from_bits(raw.to_bits() & 0xFFFF_E000)
            })
            .collect()
    }

    fn make_high_entropy_f32_vec(seed: usize) -> Vec<f32> {
        let mut s = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
        (0..DIM)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let bits = 0x3F80_0000u32 | ((s >> 41) as u32 & 0x007F_FFFF);
                let val = f32::from_bits(bits) - 1.5;
                if (s & 1) == 0 {
                    val
                } else {
                    -val
                }
            })
            .collect()
    }

    for high_entropy in [false, true] {
        for encrypted in [false, true] {
            for compression in [
                RunCompression::Zstd(3),
                RunCompression::Lz4,
                RunCompression::Plain,
            ] {
                let dir = tempdir().unwrap();
                let db = if encrypted {
                    Database::create_encrypted(dir.path(), "correct-horse-battery-staple").unwrap()
                } else {
                    Database::create(dir.path()).unwrap()
                };
                let mut schema =
                    dense_hybrid_schema(DIM as u32, false, AnnQuantization::Dense, None);
                if encrypted {
                    for col in &mut schema.columns {
                        if col.id == 4 || col.id == 6 {
                            col.flags = col.flags.with(ColumnFlags::ENCRYPTED);
                        }
                    }
                }
                db.create_table("docs", schema.clone()).unwrap();
                let secret_marker = b"TOP_SECRET_PLAINTEXT_SENTINEL_99887766";
                let mut expected_vecs: HashMap<i64, Vec<f32>> = HashMap::with_capacity(ROWS);
                let rows: Vec<Vec<(u16, Value)>> = (1..=(ROWS as i64))
                    .map(|i| {
                        let v = if high_entropy {
                            make_high_entropy_f32_vec(i as usize)
                        } else {
                            make_f16_expanded_vec(i as usize)
                        };
                        expected_vecs.insert(i, v.clone());
                        let mut body = secret_marker.to_vec();
                        body.extend_from_slice(format!("_row_{i:03}_").as_bytes());
                        body.extend(std::iter::repeat_n(b'A' + (i % 26) as u8, 512));
                        vec![
                            (1, Value::Int64(i)),
                            (2, Value::Int64(1)),
                            (3, Value::Null),
                            (4, Value::Embedding(v)),
                            (5, encode_sparse_pairs(&[(1, i as f32)])),
                            (6, Value::Bytes(body)),
                            (7, Value::Bytes(b"u".to_vec())),
                        ]
                    })
                    .collect();
                db.bulk_load("docs", rows).unwrap();
                db.checkpoint_with_options(CheckpointOptions { compression })
                    .unwrap();
                drop(db);

                // Inspect the actual on-disk `.sr` file to verify the selected
                // embedding codec byte (ALGO_PLAIN=0, ALGO_ZSTD_PLAIN=1,
                // ALGO_LZ4_PLAIN=4 after stripping ALGO_LE_FLAG=0x08).
                let mut sr_files = Vec::new();
                collect_files(dir.path(), &mut sr_files);
                sr_files.retain(|p| p.extension().and_then(|e| e.to_str()) == Some("sr"));
                assert_eq!(sr_files.len(), 1, "expected 1 compacted .sr file");
                if !encrypted {
                    let mut reader = RunReader::open(&sr_files[0], schema.clone(), None).unwrap();
                    let prefixes = reader.page_algo_prefixes().unwrap();
                    let emb_prefixes: Vec<u8> = prefixes
                        .into_iter()
                        .filter(|(cid, _, _)| *cid == 4)
                        .map(|(_, _, p)| p & !0x08)
                        .collect();
                    assert!(!emb_prefixes.is_empty());
                    let expected_algo = if high_entropy {
                        0u8 // ALGO_PLAIN automatic fallback for incompressible f32
                    } else {
                        match compression {
                            RunCompression::Zstd(_) => 1u8, // ALGO_ZSTD_PLAIN
                            RunCompression::Lz4 => 4u8,     // ALGO_LZ4_PLAIN
                            RunCompression::Plain | RunCompression::Default => 0u8,
                        }
                    };
                    assert!(
                        emb_prefixes.iter().all(|&p| p == expected_algo),
                        "high_entropy={high_entropy} compression={compression:?}: expected embedding algo {expected_algo}, got {emb_prefixes:?}"
                    );
                }

                // Reopen fresh (cold caches), project BOTH embedding column 4
                // AND body column 6 so the embedding page is genuinely read and
                // decoded (not bypassed by DenseHnsw rerank!), with 24 threads.
                let db = Arc::new(if encrypted {
                    Database::open_encrypted_with_options(
                        dir.path(),
                        "correct-horse-battery-staple",
                        OpenOptions::default(),
                    )
                    .unwrap()
                } else {
                    Database::open(dir.path()).unwrap()
                });

                let req = SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "sparse".into(),
                        weight: 1.0,
                        retriever: Retriever::Sparse {
                            column_id: 5,
                            query: vec![(1, 1.0)],
                            k: 10,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1, 4, 6]),
                    limit: 5,
                };
                let expected_arc = Arc::new(expected_vecs);
                let barrier = Arc::new(Barrier::new(24));
                let mut handles = Vec::with_capacity(24);
                for _ in 0..24 {
                    let db_ref = Arc::clone(&db);
                    let b = Arc::clone(&barrier);
                    let req_c = req.clone();
                    let exp_ref = Arc::clone(&expected_arc);
                    handles.push(std::thread::spawn(move || {
                        b.wait();
                        let hits = db_ref.search_for_current_principal("docs", &req_c).unwrap();
                        assert_eq!(hits.len(), 5);
                        for hit in &hits {
                            let Value::Int64(id) = hit.cells[0].1 else {
                                panic!("expected id");
                            };
                            let Value::Embedding(vec) = &hit.cells[1].1 else {
                                panic!("expected projected embedding column 4");
                            };
                            assert_eq!(
                                vec,
                                exp_ref.get(&id).unwrap(),
                                "projected embedding mismatch for id={id}"
                            );
                            let Value::Bytes(body) = &hit.cells[2].1 else {
                                panic!("expected body bytes");
                            };
                            assert!(body.starts_with(secret_marker));
                        }
                        hits.into_iter()
                            .map(|h| (h.cells[0].1.clone(), h.final_score.to_bits()))
                            .collect::<Vec<_>>()
                    }));
                }
                let first = handles.remove(0).join().unwrap();
                for handle in handles {
                    assert_eq!(handle.join().unwrap(), first);
                }

                // If encrypted, verify NO file leaks plaintext sentinel.
                if encrypted {
                    let mut files = Vec::new();
                    collect_files(dir.path(), &mut files);
                    for path in files {
                        let bytes = std::fs::read(&path).unwrap();
                        assert!(
                            !bytes
                                .windows(secret_marker.len())
                                .any(|w| w == secret_marker),
                            "encrypted DB leaked plaintext sentinel in {path:?}"
                        );
                    }
                }
                drop(db);

                // Corrupt 1 byte inside the `.sr` data body and confirm reopen /
                // integrity check fails closed on BOTH encrypted and plaintext DBs!
                let mut raw_sr = std::fs::read(&sr_files[0]).unwrap();
                let mid = raw_sr.len() / 2;
                raw_sr[mid] ^= 0xFF;
                std::fs::write(&sr_files[0], &raw_sr).unwrap();
                let reopen_res = if encrypted {
                    Database::open_encrypted_with_options(
                        dir.path(),
                        "correct-horse-battery-staple",
                        OpenOptions::default(),
                    )
                } else {
                    Database::open(dir.path())
                };
                match reopen_res {
                    Err(err) => {
                        assert!(
                            matches!(
                                err,
                                MongrelError::ChecksumMismatch { .. }
                                    | MongrelError::Encryption(_)
                                    | MongrelError::Decryption(_)
                                    | MongrelError::InvalidArgument(_)
                                    | MongrelError::MagicMismatch { .. }
                                    | MongrelError::Io(_)
                            ),
                            "corrupted .sr page returned unexpected error variant: {err:?}"
                        );
                    }
                    Ok(reopened) => {
                        let issues = reopened.check();
                        assert!(
                            issues.iter().any(|issue| {
                                let d = issue.description.to_ascii_lowercase();
                                issue.severity == "error"
                                    && (d.contains("checksum")
                                        || d.contains("mac")
                                        || d.contains("aead")
                                        || d.contains("decrypt")
                                        || d.contains("encrypt")
                                        || d.contains("corrupt")
                                        || d.contains("magic")
                                        || d.contains("decompress")
                                        || d.contains("zstd")
                                        || d.contains("lz4")
                                        || d.contains("invalid")
                                        || d.contains("footer"))
                            }),
                            "corrupted .sr page must fail check() with an error-severity integrity issue (encrypted={encrypted} compression={compression:?}), got {issues:?}"
                        );
                    }
                }
            }
        }
    }
}

/// P0.1 + P0.2 + P0.4 + P0.7 end-to-end mixed read/write gate:
/// Reopen a checkpointed v8 DB lazily, run 1,000 alternating hybrid reads
/// (`limit = 5`, `ExactVector` rerank) and 1-row committed writes, and assert:
/// - ZERO persisted FM base inverse-LF validation / BWT document recovery during all 1,000 loops
/// - `projection_rows == 5` (trimmed hydration, NOT 13!)
/// - `exact_vector_ann_reused > 0` and `exact_vector_storage_gathered == 0`
/// - Final FM query locates both base docs and all 1,000 new delta docs
/// - Re-checkpoint + reopen + `db.check()` passes cleanly!
#[test]
fn alternating_1000_reads_and_tiny_writes_zero_fm_depersistence_and_trimmed_hydration() {
    let dir = tempdir().unwrap();
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table(
            "docs",
            dense_hybrid_schema(8, false, AnnQuantization::Dense, None),
        )
        .unwrap();
        let rows: Vec<Vec<(u16, Value)>> = (1..=120i64)
            .map(|i| {
                let mut v = vec![0.0f32; 8];
                v[(i as usize) % 8] = 1.0;
                v[0] += 0.2;
                vec![
                    (1, Value::Int64(i)),
                    (2, Value::Int64(1)),
                    (3, Value::Null),
                    (4, Value::Embedding(v)),
                    (5, encode_sparse_pairs(&[(1, 1.0), (100 + (i as u32), 2.0)])),
                    (
                        6,
                        Value::Bytes(format!("base_corpus_doc_{i:04}_shared_needle").into_bytes()),
                    ),
                    (7, Value::Bytes(b"u".to_vec())),
                ]
            })
            .collect();
        db.bulk_load("docs", rows).unwrap();
        db.checkpoint().unwrap();
    }

    let (db, open_prof) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(open_prof.fm_inverse_lf_validation_ns, 0);
    assert_eq!(open_prof.fm_build_inner_calls, 0);
    assert_eq!(open_prof.sparse_posting_blocks_read, 0);

    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(1).encode_key(),
        }],
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    k: 16,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 16,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 16,
            weight: 1.0,
        }),
        projection: Some(vec![1, 6]),
        limit: 5,
    };

    let ((), loop_profile) = OpenProfile::capture(|| {
        for step in 1..=1000i64 {
            // 1 tiny committed write
            let mut v = vec![0.0f32; 8];
            v[(step as usize) % 8] = 1.0;
            v[1] += 0.1;
            db.transaction(|tx| {
                tx.put(
                    "docs",
                    vec![
                        (1, Value::Int64(10_000 + step)),
                        (2, Value::Int64(1)),
                        (3, Value::Null),
                        (4, Value::Embedding(v)),
                        (
                            5,
                            encode_sparse_pairs(&[(1, 0.5), (5000 + (step as u32 % 40), 1.0)]),
                        ),
                        (
                            6,
                            Value::Bytes(
                                format!("mixed_delta_doc_{step:04}_shared_needle").into_bytes(),
                            ),
                        ),
                        (7, Value::Bytes(b"u".to_vec())),
                    ],
                )
            })
            .unwrap();

            // 1 hybrid read (triggers read-generation seal on every step!)
            let (hits, trace) =
                QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
            assert_eq!(hits.len(), 5);
            assert_eq!(
                trace.projection_rows, 5,
                "P0.7: limit=5 must hydrate exactly 5 validated rows, not 13 (step {step})"
            );
            assert!(
                trace.exact_vector_ann_reused > 0 && trace.exact_vector_storage_gathered == 0,
                "P0.2: current DenseHnsw rerank must reuse resident vectors with zero storage gather (step {step})"
            );
        }
    });

    assert_eq!(
        loop_profile.fm_inverse_lf_validation_ns, 0,
        "P0.1: 1,000 alternating read/write seals must NEVER decode or inverse-LF-validate persisted FM base"
    );
    assert_eq!(
        loop_profile.fm_build_inner_calls, 0,
        "P0.1: 1,000 alternating read/write seals must NEVER rebuild persisted FM base"
    );

    // Verify single-retriever path also trims hydration to `limit = 5`.
    let single_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                k: 16,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let (single_hits, single_trace) = QueryTrace::capture(|| {
        db.search_for_current_principal("docs", &single_req)
            .unwrap()
    });
    assert_eq!(single_hits.len(), 5);
    assert_eq!(single_trace.projection_rows, 5);

    // Now query FM index and confirm BOTH all 120 base docs AND all 1,000 delta docs are found.
    let fm_rows = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"_shared_needle".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(fm_rows.len(), 1120);

    // Re-checkpoint, reopen, and run full offline integrity check.
    db.checkpoint().unwrap();
    drop(db);
    let reopened = Database::open(dir.path()).unwrap();
    let issues = reopened.check();
    assert!(issues.is_empty(), "check issues: {issues:?}");
    let after_reopen = reopened
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"_shared_needle".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(after_reopen.len(), 1120);
}

/// P0.3 / P1-01 deadline / work-budget / candidate-cap preservation in streaming fallback.
#[test]
fn streaming_fallback_preserves_candidate_cap_and_work_budget() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();
    // Exact 33+33 absorbing component (66 rows total > cap 50): ordinary HNSW
    // widening plateaus at 33 rows (consuming 33 of 50 evaluation budget),
    // entering streaming exact fallback with `remaining_eval_budget == 17`.
    for i in 1..=33i64 {
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(format!("a_{i}").into_bytes())),
                (7, Value::Bytes(b"alice".to_vec())),
            ])
            .unwrap();
    }
    for i in 34..=66i64 {
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![0.0, 1.0])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(format!("b_{i}").into_bytes())),
                (7, Value::Bytes(b"alice".to_vec())),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    // Install a legacy pre-P2.1 trapped 33+33 checkpoint so ordinary HNSW
    // widening deterministically hits the 33-node plateau and enters
    // `streaming_exact_ann_fallback` with `remaining_eval_budget == 17`.
    let schema = table.schema().clone();
    table.force_flush().unwrap();
    drop(table);
    install_legacy_trapped_33_plus_33_checkpoint(dir.path(), 1, &schema, 4);
    let mut table = Table::open(dir.path()).unwrap();

    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![0.0, 1.0],
                k: 60,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 60,
    };

    // Strict candidate cap of 50: 33 rows evaluated in ordinary widening
    // (absorbing component) leaves remaining_eval_budget = 17. Streaming
    // fallback MUST bound newly admitted raw scan candidates strictly <= 17
    // (P1-01, never 64!) and set `ann_candidate_cap_hit`.
    let cap_ctx =
        AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, 50);
    let snap = table.snapshot();
    let (hits, trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(&req, snap, None, Some(&cap_ctx))
            .unwrap()
    });
    assert_eq!(hits.len(), 50);
    assert!(trace.ann_candidate_cap_hit);
    assert!(trace.ann_exact_fallback_invocations >= 1);
    assert!(
        trace.ann_streaming_raw_candidates <= 17,
        "P1-01: streaming fallback raw candidates must be <= remaining_eval_budget (17), got {}",
        trace.ann_streaming_raw_candidates
    );

    // Tiny work budget must fail closed with WorkBudgetExceeded.
    let tiny_ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(30), 5, 100);
    let err = table
        .search_at_with_candidate_authorization_and_context(&req, snap, None, Some(&tiny_ctx))
        .unwrap_err();
    assert!(matches!(
        err,
        mongreldb_core::MongrelError::WorkBudgetExceeded
    ));
}

/// P0.6 HLC watermark ordering disagreement: same epoch with older HLC `commit_ts`
/// must still trigger historical fallback cleanly.
#[test]
fn hlc_older_watermark_same_epoch_triggers_historical_fallback() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(4, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    db.transaction(|tx| {
        tx.put(
            "docs",
            vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(b"first".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )
    })
    .unwrap();

    let (current_snap, _guard) = db.snapshot_owned();
    // Construct a snapshot at the SAME epoch as current, but with HLC timestamp 0
    // (older than the committed row's HLC timestamp).
    let older_hlc_snap = Snapshot::at_hlc(
        current_snap.epoch,
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1,
            logical: 0,
            node_tiebreaker: 0,
        },
    );
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.0, 0.0, 0.0],
                    k: 5,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 5,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };
    let (hits, trace) = QueryTrace::capture(|| {
        db.search_for_current_principal_at_snapshot("docs", &req, older_hlc_snap)
            .unwrap()
    });
    assert!(
        trace.ann_historical_fallback_used && trace.sparse_historical_fallback_used,
        "older HLC watermark at same epoch must trigger historical fallback"
    );
    assert!(
        hits.is_empty(),
        "row committed after older HLC must be invisible"
    );
}

/// P0-01 release blocker regression:
/// A non-clustered table receives a committed row with `RowId(42)` + embedding
/// `[1,0]` + FM `"secret_alice"` + tenant `"alice"`, seals/checkpoints its ANN
/// and FM/Sparse generations, and then receives a staged/replicated `Put` with
/// the SAME `RowId(42)` changing the embedding to `NULL` (and later `[0,1]`)
/// and changing tenant ownership to `"bob"`.
///
/// Must NEVER reuse the stale frozen `[1,0]` vector (no scoring of NULL, no
/// cross-tenant RLS leakage through exact scores, no stale FM/Sparse matches),
/// both live AND across WAL-replay reopen AND checkpoint+reopen!
#[test]
fn replicated_staged_same_rowid_overwrite_null_vector_and_rls_tenant_change() {
    let dir = tempdir().unwrap();
    let db = Database::create_with_credentials(dir.path(), "admin", "StrongAdmin!123").unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    let table_id = db.table("docs").unwrap().lock().table_id();

    db.create_role("reader").unwrap();
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    db.create_user("bob", "StrongBob!123").unwrap();
    db.grant_role("bob", "reader").unwrap();
    db.set_security_catalog(SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "tenant_iso".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 7 }),
            with_check: None,
        }],
        masks: Vec::new(),
    })
    .unwrap();

    let bob = db.authenticate_principal("bob", "StrongBob!123").unwrap();
    let make_row = |row_id: u64,
                    id: i64,
                    vec_val: Value,
                    sparse_pairs: &[(u32, f32)],
                    body: &[u8],
                    tenant: &[u8]| {
        Row {
            row_id: RowId(row_id),
            committed_epoch: Epoch(0),
            columns: HashMap::from([
                (1, Value::Int64(id)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, vec_val),
                (5, encode_sparse_pairs(sparse_pairs)),
                (6, Value::Bytes(body.to_vec())),
                (7, Value::Bytes(tenant.to_vec())),
            ]),
            deleted: false,
            commit_ts: None,
        }
    };

    // 1. Apply committed RowId(42) owned by alice with vector [1.0, 0.0], then
    //    flush + checkpoint so [1.0, 0.0] lives in a frozen ANN layer and
    //    persisted FM/Sparse base.
    let v1_payload = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(
            42,
            100,
            Value::Embedding(vec![1.0, 0.0]),
            &[(1, 1.0), (10, 1.0)],
            b"secret_alice_only_needle",
            b"alice",
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        1,
        &[v1_payload],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.checkpoint().unwrap();

    // 2. Overwrite the EXACT SAME RowId(42) via staged replicated apply with
    //    NULL embedding, new FM text, new sparse term, and tenant = "bob".
    let v2_null_payload = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(
            42,
            100,
            Value::Null,
            &[(1, 1.0)],
            b"public_bob_needle",
            b"bob",
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        2,
        &[v2_null_payload],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 2_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();

    let rerank_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1, 7]),
        limit: 5,
    };

    // Live check: bob sees RowId(42) with NULL embedding -> NO exact score
    // (alice's historical [1.0, 0.0] MUST NOT leak into scoring!), and FM/Sparse
    // must NOT match alice's old text or old sparse token 10.
    let (hits_null, trace_null) = QueryTrace::capture(|| {
        db.search_for_principal_with_context("docs", &rerank_req, bob.as_ref(), None)
            .unwrap()
    });
    assert_eq!(hits_null.len(), 1);
    assert_eq!(trace_null.exact_vector_ann_reused, 0);
    assert_eq!(
        hits_null[0].exact_rerank_score, None,
        "P0-01: NULL replacement on reused RowId(42) must not score stale frozen vector"
    );
    assert_eq!(
        hits_null[0].final_score.to_bits(),
        hits_null[0].fused_score.to_bits()
    );
    // Old FM needle from alice must return 0 rows; new FM needle returns bob's row.
    let old_fm = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"secret_alice_only_needle".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert!(
        old_fm.is_empty(),
        "old FM text on reused RowId(42) must not match"
    );
    let old_sp_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(10, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let old_sp_hits = db
        .search_for_principal_with_context("docs", &old_sp_req, bob.as_ref(), None)
        .unwrap();
    assert!(
        old_sp_hits.is_empty(),
        "old Sparse term 10 on reused RowId(42) must not match after overwrite"
    );

    // 3. Reopen WITHOUT checkpointing the overwrite (WAL replay on top of
    //    checkpointed v1 where RowId(42) had [1,0]!).
    drop(db);
    let reopened_wal =
        Database::open_with_credentials(dir.path(), "admin", "StrongAdmin!123").unwrap();
    let bob_wal = reopened_wal
        .authenticate_principal("bob", "StrongBob!123")
        .unwrap();
    let (hits_wal, trace_wal) = QueryTrace::capture(|| {
        reopened_wal
            .search_for_principal_with_context("docs", &rerank_req, bob_wal.as_ref(), None)
            .unwrap()
    });
    assert_eq!(hits_wal.len(), 1);
    assert_eq!(trace_wal.exact_vector_ann_reused, 0);
    assert_eq!(
        hits_wal[0].exact_rerank_score, None,
        "P0-01 WAL replay over persisted checkpoint must not resurrect stale vector for NULL"
    );

    // 4. Now overwrite RowId(42) with a DIFFERENT vector [0.0, 1.0], check live,
    //    then checkpoint + reopen and verify exact score 0.0 (not old 1.0) + check().
    let v3_vec_payload = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(
            42,
            100,
            Value::Embedding(vec![0.0, 1.0]),
            &[(1, 1.0)],
            b"public_bob_v3",
            b"bob",
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    reopened_wal
        .apply_staged_txn_writes(
            3,
            &[v3_vec_payload],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 3_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
    let hits_v3 = reopened_wal
        .search_for_principal_with_context("docs", &rerank_req, bob_wal.as_ref(), None)
        .unwrap();
    assert_eq!(hits_v3.len(), 1);
    assert_eq!(
        hits_v3[0].exact_rerank_score.map(f32::to_bits),
        Some(0.0f32.to_bits()),
        "reused RowId(42) vector replacement must score new [0,1] (0.0), not old [1,0] (1.0)"
    );

    reopened_wal.checkpoint().unwrap();
    drop(reopened_wal);
    let reopened_ckpt =
        Database::open_with_credentials(dir.path(), "admin", "StrongAdmin!123").unwrap();
    assert!(reopened_ckpt.check().is_empty());
    let bob_ckpt = reopened_ckpt
        .authenticate_principal("bob", "StrongBob!123")
        .unwrap();
    let hits_ckpt = reopened_ckpt
        .search_for_principal_with_context("docs", &rerank_req, bob_ckpt.as_ref(), None)
        .unwrap();
    assert_eq!(hits_ckpt.len(), 1);
    assert_eq!(
        hits_ckpt[0].exact_rerank_score.map(f32::to_bits),
        Some(0.0f32.to_bits())
    );
    let old_fm_ckpt = reopened_ckpt
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"secret_alice_only_needle".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert!(
        old_fm_ckpt.is_empty(),
        "checkpoint after reused nonclustered RowId must purge stale FM postings"
    );
}

/// P1-02 + P2-07 regression:
/// 1. Under RLS + tombstones + widening hitting `cap`, ordinary widening MUST
///    keep previously validated `Some(true)` candidates (never discarding them
///    when `remaining_eval == 0`).
/// 2. `QueryTrace` MUST separate `visibility_rejected` (tombstones) from
///    `authorization_rejected` (RLS-denied live rows).
/// 3. Current clustered queries MUST NOT set `ann_historical_fallback_used` or
///    `sparse_historical_fallback_used` (only actual historical snapshots do).
#[test]
fn ordinary_widening_preserves_validated_hits_and_trace_counters_stay_accurate() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();

    // 10 live rows owned by alice very close to [1,0], 10 deleted (tombstoned)
    // rows owned by alice, and 80 live rows owned by bob (RLS-denied to alice)
    // interleaved across angles so widening discovers more denied rows as
    // breadth grows until eval cap hits.
    for i in 1..=100i64 {
        let angle = (i as f32) * 0.01;
        let owner = if i % 10 == 0 || (i <= 20 && i % 2 == 0) {
            b"alice".as_slice()
        } else {
            b"bob".as_slice()
        };
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![angle.cos(), angle.sin()])),
                (5, encode_sparse_pairs(&[(1, 1.0)])),
                (6, Value::Bytes(format!("row_{i}").into_bytes())),
                (7, Value::Bytes(owner.to_vec())),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    // Delete 8 even rows <= 20 (keeping i = 10 and i = 20 alive!) so in 1..=45
    // there are tombstones (8), RLS-denied bob rows (33), AND 4 live alice rows
    // (10, 20, 30, 40).
    for i in (2..=18i64).step_by(2).filter(|&i| i != 10) {
        let key = Value::Int64(i).encode_key();
        let rid = table.query(&Query::new().and(Condition::Pk(key))).unwrap()[0].row_id;
        table.delete(rid).unwrap();
    }
    table.commit().unwrap();

    let security = SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "alice_only".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 7 }),
            with_check: None,
        }],
        masks: Vec::new(),
    };
    let alice = Principal {
        user_id: 2,
        created_epoch: 0,
        username: "alice".into(),
        is_admin: false,
        roles: Vec::new(),
        permissions: vec![Permission::Select {
            table: "docs".into(),
        }],
    };
    let auth = CandidateAuthorization {
        table: "docs",
        security: &security,
        principal: &alice,
    };
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0],
                k: 20,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1, 7]),
        limit: 20,
    };
    // Cap = 45: enough to evaluate the closest ~45 rows (including tombstones +
    // RLS-denied bob rows + live alice rows 10, 20? 20 was deleted, 30, 40) and
    // hit cap before finding 20 alice rows. Must preserve ALL validated alice
    // hits and report BOTH `visibility_rejected > 0` AND `authorization_rejected > 0`.
    let cap_ctx =
        AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, 45);
    let snap = table.snapshot();
    let (hits, trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(
                &req,
                snap,
                Some(&auth),
                Some(&cap_ctx),
            )
            .unwrap()
    });
    let hit_ids: Vec<i64> = hits
        .iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(id) => id,
            _ => panic!("expected Int64 id"),
        })
        .collect();
    assert_eq!(
        hit_ids,
        vec![10, 20, 30, 40],
        "P2-01: ordinary widening must preserve the exact closest validated alice RowIds in distance order"
    );
    for hit in &hits {
        assert_eq!(hit.cells[1].1, Value::Bytes(b"alice".to_vec()));
    }
    assert!(trace.ann_candidate_cap_hit);
    assert!(
        trace.visibility_rejected > 0,
        "P2-07: tombstoned candidates must increment visibility_rejected even when RLS is enabled"
    );
    assert!(
        trace.authorization_rejected > 0,
        "P2-07: RLS-denied live candidates must increment authorization_rejected"
    );

    // P2-07: current clustered table must NOT set `ann_historical_fallback_used`
    // or `sparse_historical_fallback_used`.
    let cl_dir = tempdir().unwrap();
    let mut cl_table = Table::create(
        cl_dir.path(),
        dense_hybrid_schema(2, true, AnnQuantization::Dense, None),
        2,
    )
    .unwrap();
    cl_table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(vec![1.0, 0.0])),
            (5, encode_sparse_pairs(&[(1, 1.0)])),
            (6, Value::Bytes(b"clustered".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ])
        .unwrap();
    cl_table.commit().unwrap();
    let cl_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.0],
                    k: 5,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 5,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let (cl_hits, cl_trace) = QueryTrace::capture(|| cl_table.search(&cl_req).unwrap());
    assert_eq!(cl_hits.len(), 1);
    assert!(
        !cl_trace.ann_historical_fallback_used,
        "P2-07: current clustered table must not falsely report ann_historical_fallback_used"
    );
    assert!(
        !cl_trace.sparse_historical_fallback_used,
        "P2-07: current clustered table must not falsely report sparse_historical_fallback_used"
    );
}

/// P1-04 regression:
/// Historical filtered ANN over a broad 2,500-row overlay MUST:
/// 1. Gather embeddings ONLY ONCE (`ann_visible_vectors_gathered == 2500`, NOT 5000),
/// 2. Keep peak overlay retention strictly bounded (`<= score_k + 256`),
/// 3. Return exact historical brute-force parity,
/// 4. Charge vector work BEFORE gathering (insufficient work budget fails with
///    `WorkBudgetExceeded` and `ann_visible_vectors_gathered == 0`!).
#[test]
fn historical_filtered_ann_single_gather_pre_gather_budget_and_bounded_overlay() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(8, false, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();

    const N: i64 = 2500;
    let mut batch = Vec::with_capacity(N as usize);
    for i in 1..=N {
        // P2-05: reverse angles so the 32 closest historical winners live in
        // the VERY LAST 256-row chunk (`2469..=2500`), ensuring premature
        // chunk termination fails immediately.
        let angle = ((N + 1 - i) as f32) * 0.0002;
        batch.push(vec![
            (1, Value::Int64(i)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (
                4,
                Value::Embedding(vec![angle.cos(), angle.sin(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ),
            (5, Value::Null),
            (6, Value::Bytes(vec![b'h'; 64])),
            (7, Value::Bytes(b"u".to_vec())),
        ]);
    }
    table.put_batch(batch).unwrap();
    table.commit().unwrap();
    table.force_flush().unwrap();

    let hist_snap = table.pin_snapshot();
    // Mutate the closest historical winner (`id = 2500`) after `hist_snap` so
    // `hist_snap` becomes historical AND its rank reverses at current snapshot.
    table
        .put(vec![
            (1, Value::Int64(N)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (
                4,
                Value::Embedding(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ),
            (5, Value::Null),
            (6, Value::Bytes(b"mutated".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(1).encode_key(),
        }],
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                k: 32,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 32,
    };

    // Wave 3 P2.3 fast path: before compaction resets the delta floor, exact
    // historical parity is achieved while gathering ONLY the 1 changed vector!
    let expected: Vec<i64> = ((N - 31)..=N).rev().collect();
    let (delta_hits, delta_trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(&req, hist_snap, None, None)
            .unwrap()
    });
    assert!(delta_trace.ann_historical_fallback_used);
    assert!(delta_trace.historical_delta_ann_used);
    assert!(
        delta_trace.ann_visible_vectors_gathered <= 2,
        "P2.3 delta path must gather only changed rows, got {}",
        delta_trace.ann_visible_vectors_gathered
    );
    let delta_ids: Vec<i64> = delta_hits
        .iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(v) => v,
            _ => panic!("expected Int64 id"),
        })
        .collect();
    assert_eq!(delta_ids, expected);

    // Now flush + 2-run compact (with `hist_snap` pinned!) so the conservative
    // full-scan Wave 1 path runs and proves exact 1x gather (2500, not 2x) +
    // bounded overlay retention <= 288.
    table.force_flush().unwrap();
    table.compact().unwrap();

    let (hits, trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(&req, hist_snap, None, None)
            .unwrap()
    });
    assert_eq!(hits.len(), 32);
    assert!(trace.ann_historical_fallback_used);
    assert!(!trace.historical_delta_ann_used);
    assert_eq!(
        trace.ann_visible_vectors_gathered, N as usize,
        "P1-04 / P0.6: historical filtered ANN must gather each candidate embedding exactly 1x, not 2x"
    );
    assert!(
        trace.peak_overlay_candidates_retained <= 32 + 256,
        "P1-04: historical filtered ANN overlay retention must stay bounded <= 288, got {}",
        trace.peak_overlay_candidates_retained
    );
    let ids: Vec<i64> = hits
        .iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(v) => v,
            _ => panic!("expected Int64 id"),
        })
        .collect();
    assert_eq!(ids, expected);

    // Pre-gather work budget check: allow enough work to pass bitmap filter
    // setup + first 256-row eligibility (2500 + 2500 + 256 = ~5300), but NOT
    // enough for vector work units on a 64-dim table or tight budget on chunk 0.
    // Let's use a 512-dim table so 1 chunk of 256 rows costs 256 * 32 = 8192 units,
    // while filter + eligibility costs ~270 units!
    let budget_dir = tempdir().unwrap();
    let mut btable = Table::create(
        budget_dir.path(),
        dense_hybrid_schema(512, false, AnnQuantization::Dense, None),
        2,
    )
    .unwrap();
    let mut bbatch = Vec::with_capacity(64);
    for i in 1..=64i64 {
        let mut v = vec![0.0f32; 512];
        v[0] = 1.0;
        bbatch.push(vec![
            (1, Value::Int64(i)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(v)),
            (5, Value::Null),
            (6, Value::Bytes(b"b".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ]);
    }
    btable.put_batch(bbatch).unwrap();
    btable.commit().unwrap();
    let bsnap = btable.snapshot();
    btable
        .put(vec![
            (1, Value::Int64(999)),
            (2, Value::Int64(2)),
            (3, Value::Null),
            (4, Value::Embedding(vec![0.0f32; 512])),
            (5, Value::Null),
            (6, Value::Bytes(b"extra".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ])
        .unwrap();
    btable.commit().unwrap();

    let breq = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(1).encode_key(),
        }],
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: {
                    let mut q = vec![0.0f32; 512];
                    q[0] = 1.0;
                    q
                },
                k: 10,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 10,
    };
    // Budget 400 passes filter + eligibility (~200 units) but is strictly less
    // than 64 * work_units(512, 16) = 2048 vector scoring units.
    let tight_ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(30), 400, 1000);
    let (res, btrace) = QueryTrace::capture(|| {
        btable.search_at_with_candidate_authorization_and_context(
            &breq,
            bsnap,
            None,
            Some(&tight_ctx),
        )
    });
    assert!(
        matches!(res, Err(mongreldb_core::MongrelError::WorkBudgetExceeded)),
        "expected WorkBudgetExceeded, got {res:?}"
    );
    assert_eq!(
        btrace.ann_visible_vectors_gathered, 0,
        "P1-04: vector work budget must reject BEFORE gathering embeddings from storage"
    );
}

/// P2-03 regression:
/// Full persisted-base deletion + update overshadowing lifecycle across
/// multiple delta consolidation thresholds, pinned historical + current queries,
/// checkpoint + reopen, and post-checkpoint WAL replay!
#[test]
fn persisted_fm_and_sparse_delete_and_update_overshadowing_full_lifecycle() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(4, false, AnnQuantization::Dense, None),
    )
    .unwrap();

    // 1. Seed persisted base (100 rows), flush + checkpoint.
    let base_rows: Vec<Vec<(u16, Value)>> = (1..=100i64)
        .map(|i| {
            vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, (i as f32) * 0.01, 0.0, 0.0])),
                (5, encode_sparse_pairs(&[(1, 1.0), (100 + i as u32, 2.0)])),
                (
                    6,
                    Value::Bytes(format!("base_row_{i:03}_common_base_tok").into_bytes()),
                ),
                (7, Value::Bytes(b"u".to_vec())),
            ]
        })
        .collect();
    db.bulk_load("docs", base_rows).unwrap();
    db.checkpoint().unwrap();
    drop(db);

    // 2. Reopen lazily and verify zero eager FM validation.
    let (db, open_prof) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(open_prof.fm_inverse_lf_validation_ns, 0);

    // 3. Pin historical snapshot BEFORE delete & update.
    let (snap_base, _snap_guard) = db.snapshot_owned();

    // 4. Delete base row id=1.
    let rid1 = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Pk(Value::Int64(1).encode_key())),
            None,
        )
        .unwrap()[0]
        .row_id;
    db.transaction(|tx| tx.delete("docs", rid1)).unwrap();

    // 5. Update base row id=2 to completely different FM text, Sparse term, and vector.
    let rid2 = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Pk(Value::Int64(2).encode_key())),
            None,
        )
        .unwrap()[0]
        .row_id;
    db.transaction(|tx| {
        tx.update_many(
            "docs",
            vec![(
                rid2,
                vec![
                    (1, Value::Int64(2)),
                    (2, Value::Int64(1)),
                    (3, Value::Null),
                    (4, Value::Embedding(vec![0.0, 0.0, 1.0, 0.0])),
                    (5, encode_sparse_pairs(&[(999, 5.0)])),
                    (6, Value::Bytes(b"updated_row_002_new_tok".to_vec())),
                    (7, Value::Bytes(b"u".to_vec())),
                ],
            )],
        )
    })
    .unwrap();

    // 6. Cross multiple delta consolidation thresholds (40 tiny writes + reads)
    //    while keeping persisted FM base lazy & un-decoded.
    let probe_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(999, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![0.0, 0.0, 1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };
    let ((), loop_prof) = OpenProfile::capture(|| {
        for i in 1..=40i64 {
            db.transaction(|tx| {
                tx.put(
                    "docs",
                    vec![
                        (1, Value::Int64(1000 + i)),
                        (2, Value::Int64(1)),
                        (3, Value::Null),
                        (4, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
                        (5, encode_sparse_pairs(&[(500, 1.0)])),
                        (
                            6,
                            Value::Bytes(format!("delta_row_{i:02}_delta_tok").into_bytes()),
                        ),
                        (7, Value::Bytes(b"u".to_vec())),
                    ],
                )
            })
            .unwrap();
            let hits = db.search_for_current_principal("docs", &probe_req).unwrap();
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].cells[0].1, Value::Int64(2));
            assert_eq!(hits[0].exact_rerank_score, Some(1.0));
        }
    });
    assert_eq!(loop_prof.fm_inverse_lf_validation_ns, 0);

    // 7. Query BOTH current snapshot AND historical `snap_base`!
    // Current: id=1 deleted, id=2 updated away from `common_base_tok`, so 98 base rows match.
    let cur_fm_base = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"common_base_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(cur_fm_base.len(), 98);
    assert!(cur_fm_base
        .iter()
        .all(|r| r.columns[&1] != Value::Int64(1) && r.columns[&1] != Value::Int64(2)));
    let cur_fm_updated = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"updated_row_002_new_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(cur_fm_updated.len(), 1);
    assert_eq!(cur_fm_updated[0].columns[&1], Value::Int64(2));
    // Historical `snap_base`: id=1 AND old id=2 are BOTH visible, all 100 base rows match!
    let hist_fm_base = db
        .query_for_current_principal_at_snapshot(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"common_base_tok".to_vec(),
            }),
            None,
            snap_base,
        )
        .unwrap();
    assert_eq!(hist_fm_base.len(), 100);
    // Historical Sparse for token 102 (old id=2) matches id=2 at `snap_base`,
    // and returns 0 rows at current snapshot!
    let tok102_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(102, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let cur_tok102 = db
        .search_for_current_principal("docs", &tok102_req)
        .unwrap();
    assert!(cur_tok102.is_empty());
    let hist_tok102 = db
        .search_for_current_principal_at_snapshot("docs", &tok102_req, snap_base)
        .unwrap();
    assert_eq!(hist_tok102.len(), 1);
    assert_eq!(hist_tok102[0].cells[0].1, Value::Int64(2));

    // 8. Checkpoint + reopen, then apply additional WAL mutations WITHOUT
    //    checkpointing, close + reopen (WAL replay!).
    drop(_snap_guard);
    db.checkpoint().unwrap();
    drop(db);

    let db2 = Database::open(dir.path()).unwrap();
    let rid3 = db2
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Pk(Value::Int64(3).encode_key())),
            None,
        )
        .unwrap()[0]
        .row_id;
    db2.transaction(|tx| {
        tx.delete("docs", rid3)?;
        tx.put(
            "docs",
            vec![
                (1, Value::Int64(2001)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![0.0, 0.0, 0.0, 1.0])),
                (5, encode_sparse_pairs(&[(999, 10.0)])),
                (6, Value::Bytes(b"post_ckpt_wal_row_tok".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ],
        )
    })
    .unwrap();
    drop(db2); // Close WITHOUT checkpointing -> WAL replay on reopen!

    let db3 = Database::open(dir.path()).unwrap();
    assert!(db3.check().is_empty());
    // id=1, id=2 (updated), id=3 (WAL-deleted) absent from `common_base_tok` -> 97 rows.
    let final_base = db3
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"common_base_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(final_base.len(), 97);
    let final_wal = db3
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"post_ckpt_wal_row_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(final_wal.len(), 1);
    assert_eq!(final_wal[0].columns[&1], Value::Int64(2001));
    // Sparse token 999 now hits BOTH id=2001 (score 10.0, vec [0,0,0,1]) and
    // id=2 (score 5.0, vec [0,0,1,0]) with exact rerank parity!
    let final_sp = db3
        .search_for_current_principal("docs", &probe_req)
        .unwrap();
    assert_eq!(final_sp.len(), 2);
    let final_by_id: HashMap<i64, Option<f32>> = final_sp
        .iter()
        .map(|h| {
            let Value::Int64(id) = h.cells[0].1 else {
                panic!("expected Int64 id");
            };
            (id, h.exact_rerank_score)
        })
        .collect();
    assert_eq!(final_by_id[&2], Some(1.0));
    assert_eq!(final_by_id[&2001], Some(0.0));
}

/// P0-01 upgrade regression: opening a contaminated legacy v8 checkpoint
/// (lacking `V8_FLAG_CLEAN_SECONDARY_INDEXES`) with an EMPTY WAL after a
/// staged same-RowId cross-tenant overwrite (Alice vec/FM -> Bob NULL) MUST
/// fail closed on reopen (Bob gets `exact_rerank_score == None`, 0 Alice FM
/// matches, 0 DenseHnsw reuse) and cleanly upgrade on the next `checkpoint()`.
#[test]
fn legacy_contaminated_checkpoint_with_empty_wal_fails_closed_and_upgrades() {
    let dir = tempdir().unwrap();
    let db = Database::create_with_credentials(dir.path(), "admin", "StrongAdmin!123").unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    let (table_id, table_schema) = {
        let h = db.table("docs").unwrap();
        let g = h.lock();
        (g.table_id(), g.schema().clone())
    };
    db.create_role("reader").unwrap();
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    db.create_user("bob", "StrongBob!123").unwrap();
    db.grant_role("bob", "reader").unwrap();
    db.set_security_catalog(SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "owner_only".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 7 }),
            with_check: None,
        }],
        masks: Vec::new(),
    })
    .unwrap();

    let make_row =
        |rid: u64, id: i64, emb: Value, sparse: &[(u32, f32)], body: &[u8], owner: &[u8]| Row {
            row_id: RowId(rid),
            committed_epoch: Epoch(1),
            columns: HashMap::from([
                (1, Value::Int64(id)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, emb),
                (5, encode_sparse_pairs(sparse)),
                (6, Value::Bytes(body.to_vec())),
                (7, Value::Bytes(owner.to_vec())),
            ]),
            deleted: false,
            commit_ts: None,
        };

    // 1. Alice owns RowId(42) with vector [1, 0] and private FM needle; checkpoint it
    //    and capture Alice's secondary indexes before Bob overwrites RowId(42).
    let p1 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(
            42,
            100,
            Value::Embedding(vec![1.0, 0.0]),
            &[(1, 1.0)],
            b"secret_alice_legacy_needle",
            b"alice",
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        1,
        &[p1],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.checkpoint().unwrap();

    let table_dir = dir.path().join("tables").join(table_id.to_string());
    let alice_stale_idx = global_idx::read(&table_dir, table_id, &table_schema, None)
        .unwrap()
        .expect("alice v8 checkpoint must exist");

    // 2. Bob replaces RowId(42) with NULL embedding + public text, then
    //    checkpoint flushes Bob's row to runs AND drains the WAL to empty!
    let p2 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(
            42,
            100,
            Value::Null,
            &[(1, 1.0)],
            b"public_bob_only_text",
            b"bob",
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        2,
        &[p2],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 2_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.checkpoint().unwrap();
    let bob_ckpt = global_idx::read(&table_dir, table_id, &table_schema, None)
        .unwrap()
        .expect("bob checkpoint must exist");
    drop(db);

    // 3. Simulate a v1/legacy contaminated checkpoint written WITHOUT
    //    `V8_FLAG_CLEAN_SECONDARY_INDEXES` at `bob_ckpt.epoch_built` carrying
    //    Alice's stale ANN/FM/Sparse indexes while the WAL is completely empty!
    global_idx::write_atomic_v8_legacy_for_test(
        &table_dir,
        table_id,
        table_schema.schema_id,
        bob_ckpt.epoch_built,
        global_idx::IndexSnapshot {
            hot: &bob_ckpt.hot,
            bitmap: &bob_ckpt.bitmap,
            ann: &alice_stale_idx.ann,
            fm: &alice_stale_idx.fm,
            sparse: &alice_stale_idx.sparse,
            minhash: &alice_stale_idx.minhash,
            learned_range: &bob_ckpt.learned_range,
        },
        None,
    )
    .unwrap();

    // 4. Reopen with ZERO WAL overlay: MUST fail closed and leak ZERO Alice data!
    let reopened = Database::open_with_credentials(dir.path(), "admin", "StrongAdmin!123").unwrap();
    let bob = reopened
        .authenticate_principal("bob", "StrongBob!123")
        .unwrap();
    let rerank_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1, 6]),
        limit: 5,
    };
    let (hits, trace) = QueryTrace::capture(|| {
        reopened
            .search_for_principal_with_context("docs", &rerank_req, bob.as_ref(), None)
            .unwrap()
    });
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].cells[0].1, Value::Int64(100));
    assert_eq!(
        trace.exact_vector_ann_reused, 0,
        "legacy checkpoint lacking V8_FLAG_CLEAN_SECONDARY_INDEXES must disable DenseHnsw reuse"
    );
    assert_eq!(
        hits[0].exact_rerank_score, None,
        "P0-01: Bob's NULL row must never receive Alice's stale vector score from a legacy checkpoint"
    );
    let fm_leak = reopened
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"secret_alice_legacy_needle".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert!(
        fm_leak.is_empty(),
        "P0-01: Bob must not match Alice's stale FM text from a legacy checkpoint"
    );

    // 5. Upgrade via `checkpoint()`, add a clean Bob row with a vector, reopen,
    //    and verify the upgraded checkpoint restores fast DenseHnsw reuse while
    //    Alice's stale vector & FM postings stay permanently purged!
    reopened.checkpoint().unwrap();
    reopened
        .transaction(|tx| {
            tx.put(
                "docs",
                vec![
                    (1, Value::Int64(200)),
                    (2, Value::Int64(1)),
                    (3, Value::Null),
                    (4, Value::Embedding(vec![0.0, 1.0])),
                    (5, encode_sparse_pairs(&[(1, 2.0)])),
                    (6, Value::Bytes(b"clean_bob_vector_row".to_vec())),
                    (7, Value::Bytes(b"bob".to_vec())),
                ],
            )
        })
        .unwrap();
    reopened.checkpoint().unwrap();
    drop(reopened);

    let upgraded = Database::open_with_credentials(dir.path(), "admin", "StrongAdmin!123").unwrap();
    assert!(upgraded.check().is_empty());
    let bob_up = upgraded
        .authenticate_principal("bob", "StrongBob!123")
        .unwrap();
    let (hits_up, trace_up) = QueryTrace::capture(|| {
        upgraded
            .search_for_principal_with_context("docs", &rerank_req, bob_up.as_ref(), None)
            .unwrap()
    });
    assert_eq!(hits_up.len(), 2);
    assert_eq!(
        trace_up.exact_vector_ann_reused, 1,
        "upgraded checkpoint with V8_FLAG_CLEAN_SECONDARY_INDEXES must re-enable DenseHnsw reuse for clean rows"
    );
    let by_id: HashMap<i64, Option<f32>> = hits_up
        .iter()
        .map(|h| {
            let Value::Int64(id) = h.cells[0].1 else {
                panic!("expected Int64 id");
            };
            (id, h.exact_rerank_score)
        })
        .collect();
    assert_eq!(by_id[&100], None);
    assert_eq!(by_id[&200].map(f32::to_bits), Some(0.0f32.to_bits()));
    assert!(upgraded
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"secret_alice_legacy_needle".to_vec(),
            }),
            None,
        )
        .unwrap()
        .is_empty());
}

/// P1-02 regression: unfiltered historical ANN with reversed rankings on
/// overwritten vectors MUST return the true snapshot-visible nearest neighbor
/// (both same-graph in-place overwrites AND cross-layer overwrites).
#[test]
fn historical_unfiltered_ann_rank_reversal_same_graph_and_cross_layer() {
    let ann_k1 = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0],
                k: 1,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 1,
    };

    // Case A: same-graph in-place overwrite (clustered PK, NO seal between writes).
    // At `hist_snap`: A (id=1) has dist 0.0 ([1,0]) and B (id=2) has dist ~0.2 ([0.8, 0.6]).
    // Later A is overwritten in the SAME graph to dist 1.0 ([0,1]).
    // Pinned historical k=1 MUST return A (id=1); current k=1 MUST return B (id=2).
    {
        let dir = tempdir().unwrap();
        let mut table = Table::create(
            dir.path(),
            dense_hybrid_schema(2, true, AnnQuantization::Dense, None),
            1,
        )
        .unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0])),
                (5, Value::Null),
                (6, Value::Bytes(b"A_v1".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        table
            .put(vec![
                (1, Value::Int64(2)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![0.8, 0.6])),
                (5, Value::Null),
                (6, Value::Bytes(b"B".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        let hist_snap = table.snapshot();

        // Overwrite A in-place in the exact same HNSW graph to dist 1.0 ([0, 1]).
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![0.0, 1.0])),
                (5, Value::Null),
                (6, Value::Bytes(b"A_v2".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();

        let hist_hits = table
            .search_at_with_candidate_authorization_and_context(&ann_k1, hist_snap, None, None)
            .unwrap();
        assert_eq!(hist_hits.len(), 1);
        assert_eq!(
            hist_hits[0].cells[0].1,
            Value::Int64(1),
            "P1-02 same-graph overwrite: historical unfiltered ANN k=1 must return A (id=1)"
        );

        let cur_snap = table.snapshot();
        let cur_hits = table
            .search_at_with_candidate_authorization_and_context(&ann_k1, cur_snap, None, None)
            .unwrap();
        assert_eq!(cur_hits.len(), 1);
        assert_eq!(
            cur_hits[0].cells[0].1,
            Value::Int64(2),
            "P1-02 same-graph overwrite: current unfiltered ANN k=1 must return B (id=2)"
        );
    }

    // Case B: cross-layer overwrite (layer seal between writes) + non-clustered
    // staged RowId reuse with reversed ranking across layers.
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table(
            "docs",
            dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
        )
        .unwrap();
        let table_id = db.table("docs").unwrap().lock().table_id();
        let make_row = |rid: u64, id: i64, emb: Vec<f32>| Row {
            row_id: RowId(rid),
            committed_epoch: Epoch(1),
            columns: HashMap::from([
                (1, Value::Int64(id)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(emb)),
                (5, Value::Null),
                (6, Value::Bytes(b"x".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ]),
            deleted: false,
            commit_ts: None,
        };
        let p1 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![
                make_row(10, 1, vec![1.0, 0.0]),
                make_row(20, 2, vec![0.8, 0.6]),
            ])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        let (hist_snap, _hist_guard) = db.snapshot();
        // Seal layer 0 before overwriting RowId(10) in layer 1!
        let _ = db
            .table("docs")
            .unwrap()
            .lock()
            .publish_read_generation()
            .unwrap();
        let p2 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![make_row(10, 1, vec![0.0, 1.0])]).unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[p2],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();

        let (cur_snap, _cur_guard) = db.snapshot();
        let tbl = db.table("docs").unwrap();
        let mut guard = tbl.lock();
        let hist_hits = guard
            .search_at_with_candidate_authorization_and_context(&ann_k1, hist_snap, None, None)
            .unwrap();
        assert_eq!(hist_hits.len(), 1);
        assert_eq!(
            hist_hits[0].cells[0].1,
            Value::Int64(1),
            "P1-02 cross-layer overwrite: historical unfiltered ANN k=1 must return A (id=1)"
        );
        let cur_hits = guard
            .search_at_with_candidate_authorization_and_context(&ann_k1, cur_snap, None, None)
            .unwrap();
        assert_eq!(cur_hits.len(), 1);
        assert_eq!(
            cur_hits[0].cells[0].1,
            Value::Int64(2),
            "P1-02 cross-layer overwrite: current unfiltered ANN k=1 must return B (id=2)"
        );
    }
}

/// P1-05 regression: historical/PQ filtered ANN MUST charge vector work for the
/// EXACT sub-batch slice length passed to storage gather — exercising chunk-1
/// `remaining_cap` values of `0` (`cap = 256`), `1` (`cap = 257`), and `255`
/// (`cap = 511`) on a 520-row 2048-dim table.
#[test]
fn historical_filtered_ann_pre_gather_charge_matches_remaining_cap() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(2048, false, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();

    const N: i64 = 520;
    let mut batch = Vec::with_capacity(N as usize);
    for i in 1..=N {
        let mut v = vec![0.0f32; 2048];
        let angle = (i as f32) * 0.001;
        v[0] = angle.cos();
        v[1] = angle.sin();
        batch.push(vec![
            (1, Value::Int64(i)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(v)),
            (5, Value::Null),
            (6, Value::Bytes(b"p1_05".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ]);
    }
    table.put_batch(batch).unwrap();
    table.commit().unwrap();
    table.force_flush().unwrap();
    let hist_snap = table.pin_snapshot();

    // Mutate one unrelated row so `hist_snap` is genuinely historical, then
    // flush + compact so the conservative full-scan path exercises the exact
    // chunk-1 pre-gather charge (`257`, `258`, `512`).
    table
        .put(vec![
            (1, Value::Int64(9999)),
            (2, Value::Int64(2)),
            (3, Value::Null),
            (4, Value::Embedding(vec![0.0; 2048])),
            (5, Value::Null),
            (6, Value::Bytes(b"mut".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.force_flush().unwrap();
    table.compact().unwrap();

    let mut q = vec![0.0f32; 2048];
    q[0] = 1.0;
    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(1).encode_key(),
        }],
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: q,
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };

    // Exercise chunk-1 `remaining_cap` = 0 (cap=256), 1 (cap=257), and 255 (cap=511):
    // chunk 0 gathers 256 vectors; chunk 1 MUST gather ONLY `remaining_cap + 1`
    // (1, 2, and 256 respectively — NEVER an uncharged 256-row over-gather!).
    for (cap, expected_gathered) in [
        (256usize, 257usize),
        (257usize, 258usize),
        (511usize, 512usize),
    ] {
        let ctx =
            AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, cap);
        let (hits, trace) = QueryTrace::capture(|| {
            table
                .search_at_with_candidate_authorization_and_context(
                    &req,
                    hist_snap,
                    None,
                    Some(&ctx),
                )
                .unwrap()
        });
        assert_eq!(hits.len(), 5);
        assert!(trace.ann_candidate_cap_hit);
        assert_eq!(
            trace.ann_visible_vectors_gathered, expected_gathered,
            "P1-05: cap={cap} must gather exactly {expected_gathered} vectors, got {}",
            trace.ann_visible_vectors_gathered
        );
    }

    // Tight budget verification: each 2048-dim vector costs 128 work units
    // (far exceeding 5-row Int64 projection hydration of ~5 units). Subtracting
    // 64 units from `total_work_257_vecs` lands strictly after chunk-1
    // eligibility and strictly BEFORE chunk-1's 1-vector charge, so the query
    // MUST reject BEFORE gathering the 257th vector!
    let probe_ctx =
        AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, 256);
    let _ = table
        .search_at_with_candidate_authorization_and_context(&req, hist_snap, None, Some(&probe_ctx))
        .unwrap();
    let total_work_257_vecs = probe_ctx.consumed_work();
    let tight_ctx = AiExecutionContext::with_limits(
        std::time::Duration::from_secs(30),
        total_work_257_vecs.saturating_sub(64),
        256,
    );
    let (tight_res, tight_trace) = QueryTrace::capture(|| {
        table.search_at_with_candidate_authorization_and_context(
            &req,
            hist_snap,
            None,
            Some(&tight_ctx),
        )
    });
    assert!(
        matches!(tight_res, Err(MongrelError::WorkBudgetExceeded)),
        "expected WorkBudgetExceeded right before chunk-1 gather, got {tight_res:?}"
    );
    assert_eq!(
        tight_trace.ann_visible_vectors_gathered, 256,
        "P1-05: rejected chunk-1 reservation must NOT have gathered beyond 256, got {}",
        tight_trace.ann_visible_vectors_gathered
    );
}

/// P1-06 regression: reuse-triggered checkpoint rebuild MUST preserve the
/// established ANN `semantic_identity` even when a mismatched-identity row has
/// a LOWER `RowId` than the bound rows, and membership MUST remain identical
/// after checkpoint and reopen.
#[test]
fn generated_embedding_semantic_identity_preserved_across_reuse_checkpoint_rebuild_and_reopen() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let id_v1 = EmbeddingProviderRef {
        provider_id: "local-onnx".into(),
        provider_version: "1.0".into(),
        model_id: "bge-small".into(),
        model_version: "v1".into(),
        model_artifact_sha256: [0x11; 32],
        tokenizer_sha256: [0x22; 32],
        preprocessing_sha256: [0x33; 32],
        dimension: 2,
        normalization: EmbeddingNormalization::None,
    };
    let id_stale = EmbeddingProviderRef {
        provider_version: "0-stale".into(),
        model_artifact_sha256: [0x99; 32],
        ..id_v1.clone()
    };
    let schema = Schema {
        schema_id: 61,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk_flags(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "body".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: Some(EmbeddingSource::GeneratedColumnSpec {
                    spec: GeneratedEmbeddingSpec {
                        provider_id: id_v1.provider_id.clone(),
                        model_id: id_v1.model_id.clone(),
                        model_version: id_v1.model_version.clone(),
                        source_columns: vec![2],
                        input_template: "{body}".into(),
                        dimension: 2,
                        normalization: EmbeddingNormalization::None,
                        failure_policy: EmbeddingFailurePolicy::AbortWrite,
                    },
                }),
            },
        ],
        indexes: vec![IndexDef {
            name: "ann_emb".into(),
            column_id: 3,
            kind: IndexKind::Ann,
            predicate: None,
            options: IndexOptions {
                ann: Some(AnnOptions {
                    quantization: AnnQuantization::Dense,
                    ..AnnOptions::default()
                }),
                ..IndexOptions::default()
            },
        }],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    };
    db.create_table("gen_docs", schema).unwrap();
    let table_id = db.table("gen_docs").unwrap().lock().table_id();

    let gen_val = |vec2: Vec<f32>, identity: &EmbeddingProviderRef| {
        Value::GeneratedEmbedding(Box::new(GeneratedEmbeddingValue {
            vector: vec2,
            metadata: GeneratedEmbeddingMetadata {
                provider_id: identity.provider_id.clone(),
                model_id: identity.model_id.clone(),
                model_version: identity.model_version.clone(),
                preprocessing_version: "v1".into(),
                source_fingerprint: [0x55; 32],
                status: EmbeddingGenerationStatus::Ready,
                last_error_category: None,
                attempt_count: 1,
                semantic_identity: identity.clone(),
                provider_registry_generation: 1,
            },
        }))
    };
    let make_row = |rid: u64, id: i64, emb: Value| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(1),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Bytes(format!("doc_{id}").into_bytes())),
            (3, emb),
        ]),
        deleted: false,
        commit_ts: None,
    };

    // 1. Insert RowId(10) with `id_v1` FIRST so ANN binds `id_v1`!
    let p1 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(10, 10, gen_val(vec![1.0, 0.0], &id_v1))]).unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        1,
        &[p1],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();

    // 2. Insert RowId(1) (LOWER RowId!) with `id_stale` (MUST be excluded!) and
    //    RowId(20) with `id_v1` (MUST be included!).
    let p2 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![
            make_row(1, 1, gen_val(vec![1.0, 0.0], &id_stale)),
            make_row(20, 20, gen_val(vec![0.8, 0.6], &id_v1)),
        ])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        2,
        &[p2],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 2_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();

    // 3. Reuse RowId(20) in-place with a new `id_v1` vector so `checkpoint()`
    //    triggers `rebuild_indexes_from_runs()` (which visits RowId(1) BEFORE
    //    RowId(10) and RowId(20)!).
    let p3 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(20, 20, gen_val(vec![0.0, 1.0], &id_v1))]).unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        3,
        &[p3],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 3_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();

    db.checkpoint().unwrap();
    drop(db);

    // 4. Reopen and verify `id_v1` stayed bound (did NOT flip to `id_stale` on
    //    RowId(1)!) and exact ANN membership is `{10, 20}` excluding `{1}`.
    let reopened = Database::open(dir.path()).unwrap();
    assert!(reopened.check().is_empty());
    let tbl = reopened.table("gen_docs").unwrap();
    let guard = tbl.lock();
    let ann = guard.ann_index(3).expect("ANN index on col 3");
    assert_eq!(
        ann.semantic_identity(),
        Some(&id_v1),
        "P1-06: reuse-triggered checkpoint rebuild must preserve bound semantic_identity"
    );
    assert!(ann.contains_row(RowId(10)));
    assert!(ann.contains_row(RowId(20)));
    assert!(
        !ann.contains_row(RowId(1)),
        "P1-06: mismatched-identity RowId(1) must stay excluded after rebuild + reopen"
    );
}

/// P2-02 regression: centralized non-clustered `RowId` reuse detection across
/// delete+reinsert (`recent_delete_preimages`), changed-PK reuse, and no-PK
/// table reuse.
#[test]
fn nonclustered_reuse_detection_covers_delete_reinsert_changed_pk_and_no_pk() {
    let rerank_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };

    let make_row = |rid: u64, id: i64, emb: Value, body: &[u8]| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(1),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, emb),
            (5, encode_sparse_pairs(&[(1, 1.0)])),
            (6, Value::Bytes(body.to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ]),
        deleted: false,
        commit_ts: None,
    };

    // Subcase A: delete + reinsert same RowId (hits `recent_delete_preimages`).
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table(
            "docs",
            dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
        )
        .unwrap();
        let tid = db.table("docs").unwrap().lock().table_id();
        let p1 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(
                42,
                1,
                Value::Embedding(vec![1.0, 0.0]),
                b"old_deleted_fm_tok",
            )])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        // Delete RowId(42) (populates `recent_delete_preimages`), then reinsert
        // RowId(42) with NULL embedding + new FM text!
        let del = StagedTxnWrite::Delete {
            table_id: tid,
            row_ids: vec![42],
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[del],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        let p2 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(42, 1, Value::Null, b"new_reinserted_tok")])
                .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            3,
            &[p2],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 3_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();

        let (hits, trace) = QueryTrace::capture(|| {
            db.search_for_current_principal("docs", &rerank_req)
                .unwrap()
        });
        assert_eq!(hits.len(), 1);
        assert_eq!(trace.exact_vector_ann_reused, 0);
        assert_eq!(hits[0].exact_rerank_score, None);
        assert!(db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 6,
                    pattern: b"old_deleted_fm_tok".to_vec(),
                }),
                None,
            )
            .unwrap()
            .is_empty());
    }

    // Subcase B: changed-PK reuse of RowId(42) (PK 1 -> PK 2 with same RowId(42)).
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table(
            "docs",
            dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
        )
        .unwrap();
        let tid = db.table("docs").unwrap().lock().table_id();
        let p1 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(
                42,
                1,
                Value::Embedding(vec![1.0, 0.0]),
                b"old_pk1_fm_tok",
            )])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        let p2 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(42, 2, Value::Null, b"new_pk2_fm_tok")])
                .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[p2],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();

        let (hits, trace) = QueryTrace::capture(|| {
            db.search_for_current_principal("docs", &rerank_req)
                .unwrap()
        });
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].cells[0].1, Value::Int64(2));
        assert_eq!(trace.exact_vector_ann_reused, 0);
        assert_eq!(hits[0].exact_rerank_score, None);
        assert!(db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 6,
                    pattern: b"old_pk1_fm_tok".to_vec(),
                }),
                None,
            )
            .unwrap()
            .is_empty());
    }

    // Subcase C: no-PK table reusing RowId(42).
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        let mut no_pk_schema = dense_hybrid_schema(2, false, AnnQuantization::Dense, None);
        no_pk_schema.columns[0].flags = ColumnFlags::empty();
        db.create_table("docs", no_pk_schema).unwrap();
        let tid = db.table("docs").unwrap().lock().table_id();
        let p1 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(
                42,
                1,
                Value::Embedding(vec![1.0, 0.0]),
                b"old_nopk_fm_tok",
            )])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        let p2 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(42, 2, Value::Null, b"new_nopk_fm_tok")])
                .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[p2],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();

        let (hits, trace) = QueryTrace::capture(|| {
            db.search_for_current_principal("docs", &rerank_req)
                .unwrap()
        });
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].cells[0].1, Value::Int64(2));
        assert_eq!(trace.exact_vector_ann_reused, 0);
        assert_eq!(hits[0].exact_rerank_score, None);
        assert!(db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 6,
                    pattern: b"old_nopk_fm_tok".to_vec(),
                }),
                None,
            )
            .unwrap()
            .is_empty());
    }
}

/// P2-03 regression: hybrid ANN + Sparse + MinHash trace accounting maintains
/// `raw_candidates == unique_candidates + duplicate_candidates`, and historical
/// MinHash separates `visibility_rejected` (tombstones) from
/// `authorization_rejected` (RLS-denied live rows).
#[test]
fn hybrid_ann_sparse_minhash_trace_accounting_and_historical_minhash_rls_separation() {
    let dir = tempdir().unwrap();
    let schema = Schema {
        schema_id: 77,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk_flags(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "sparse".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "tags".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "owner".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "ann_emb".into(),
                column_id: 2,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        quantization: AnnQuantization::Dense,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
            IndexDef {
                name: "sp_col".into(),
                column_id: 3,
                kind: IndexKind::Sparse,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "mh_tags".into(),
                column_id: 4,
                kind: IndexKind::MinHash,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    };
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    let tags_json = serde_json::to_vec(&vec!["alpha", "beta", "gamma"]).unwrap();
    for i in 1..=12i64 {
        let owner = if i <= 4 {
            b"alice".as_slice()
        } else {
            b"bob".as_slice()
        };
        let angle = (i as f32) * 0.05;
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Embedding(vec![angle.cos(), angle.sin()])),
                (3, encode_sparse_pairs(&[(1, (20 - i) as f32)])),
                (4, Value::Bytes(tags_json.clone())),
                (5, Value::Bytes(owner.to_vec())),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    // Delete rows 1 and 2 (tombstones visible as dead even at `hist_snap`).
    for id in [1i64, 2] {
        let rid = table
            .query(&Query::new().and(Condition::Pk(Value::Int64(id).encode_key())))
            .unwrap()[0]
            .row_id;
        table.delete(rid).unwrap();
    }
    table.commit().unwrap();
    let hist_snap = table.snapshot();
    // Add one more commit so `hist_snap` is genuinely historical.
    table
        .put(vec![
            (1, Value::Int64(99)),
            (2, Value::Embedding(vec![0.0, 1.0])),
            (3, encode_sparse_pairs(&[(99, 1.0)])),
            (4, Value::Bytes(serde_json::to_vec(&vec!["other"]).unwrap())),
            (5, Value::Bytes(b"bob".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let security = SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "owner_only".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 5 }),
            with_check: None,
        }],
        masks: Vec::new(),
    };
    let alice = Principal {
        user_id: 2,
        created_epoch: 0,
        username: "alice".into(),
        is_admin: false,
        roles: Vec::new(),
        permissions: Vec::new(),
    };
    let auth = CandidateAuthorization {
        table: "docs",
        security: &security,
        principal: &alice,
    };

    let hybrid_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 2,
                    query: vec![1.0, 0.0],
                    k: 4,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 3,
                    query: vec![(1, 1.0)],
                    k: 4,
                },
            },
            NamedRetriever {
                name: "minhash".into(),
                weight: 1.0,
                retriever: Retriever::MinHash {
                    column_id: 4,
                    members: vec![
                        SetMember::String("alpha".into()),
                        SetMember::String("beta".into()),
                        SetMember::String("gamma".into()),
                    ],
                    k: 4,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 4,
    };

    // Current hybrid query: verify raw == unique + duplicate across all 3 retrievers.
    let cur_snap = table.snapshot();
    let (cur_hits, cur_trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(
                &hybrid_req,
                cur_snap,
                Some(&auth),
                None,
            )
            .unwrap()
    });
    assert_eq!(cur_hits.len(), 2); // live alice rows 3 and 4
    assert!(cur_trace.unique_candidates > 0);
    assert_eq!(
        cur_trace.raw_candidates,
        cur_trace.unique_candidates + cur_trace.duplicate_candidates,
        "P2-03: hybrid current trace must satisfy raw == unique + duplicate"
    );
    assert!(cur_trace.visibility_rejected > 0);
    assert!(cur_trace.authorization_rejected > 0);

    // Historical MinHash-only query: verify BOTH tombstones (`visibility_rejected == 2`)
    // AND RLS-denied live bob rows (`authorization_rejected == 8`) are separated!
    let mh_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "minhash".into(),
            weight: 1.0,
            retriever: Retriever::MinHash {
                column_id: 4,
                members: vec![
                    SetMember::String("alpha".into()),
                    SetMember::String("beta".into()),
                    SetMember::String("gamma".into()),
                ],
                k: 4,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 4,
    };
    let (mh_hits, mh_trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(
                &mh_req,
                hist_snap,
                Some(&auth),
                None,
            )
            .unwrap()
    });
    assert_eq!(mh_hits.len(), 2);
    assert_eq!(
        mh_trace.raw_candidates,
        mh_trace.unique_candidates + mh_trace.duplicate_candidates
    );
    assert_eq!(
        mh_trace.visibility_rejected, 2,
        "P2-03: historical MinHash must count ONLY dead tombstones in visibility_rejected"
    );
    assert_eq!(
        mh_trace.authorization_rejected, 8,
        "P2-03: historical MinHash must count RLS-denied live bob rows in authorization_rejected"
    );

    // Historical hybrid query: verify raw == unique + duplicate across all 3 retrievers.
    let (hist_hits, hist_trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(
                &hybrid_req,
                hist_snap,
                Some(&auth),
                None,
            )
            .unwrap()
    });
    assert_eq!(hist_hits.len(), 2);
    assert_eq!(
        hist_trace.raw_candidates,
        hist_trace.unique_candidates + hist_trace.duplicate_candidates,
        "P2-03: hybrid historical trace must satisfy raw == unique + duplicate"
    );
}

/// P0-01 Site B regression: Alice inserts RowId(42) + flush + checkpoint,
/// deletes RowId(42) + flush + checkpoint (leaving a flushed tombstone in runs
/// and Alice's stale FM/Sparse postings inside a `V8_FLAG_CLEAN_SECONDARY_INDEXES`
/// checkpoint), then Bob writes RowId(42) in WAL without checkpointing and the
/// DB/Table reopens. Tombstone-aware reopen replay MUST detect reuse and block
/// ALL cross-tenant FM/Sparse/DenseHnsw leakage!
#[test]
fn flushed_tombstone_then_wal_reinsert_reopen_detects_nonclustered_reuse() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    let tid = db.table("docs").unwrap().lock().table_id();
    let make_row = |rid: u64, id: i64, emb: Value, sparse: &[(u32, f32)], body: &[u8]| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(1),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, emb),
            (5, encode_sparse_pairs(sparse)),
            (6, Value::Bytes(body.to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ]),
        deleted: false,
        commit_ts: None,
    };

    // 1. Alice inserts RowId(42) + checkpoint (clean flag set, Alice FM/Sparse persisted).
    let p1 = StagedTxnWrite::Put {
        table_id: tid,
        rows: bincode::serialize(&vec![make_row(
            42,
            100,
            Value::Embedding(vec![1.0, 0.0]),
            &[(1, 1.0), (77, 5.0)],
            b"secret_alice_flushed_tombstone_tok",
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        1,
        &[p1],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.checkpoint().unwrap();

    // 2. Delete RowId(42) + flush + checkpoint (flushed tombstone in run 2,
    //    `reused_nonclustered_row_ids` still false so checkpoint carries
    //    `V8_FLAG_CLEAN_SECONDARY_INDEXES` while retaining Alice's FM/Sparse).
    let del = StagedTxnWrite::Delete {
        table_id: tid,
        row_ids: vec![42],
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        2,
        &[del],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 2_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.checkpoint().unwrap();

    // 3. Bob commits RowId(42) with NULL embedding + public text in WAL and
    //    closes WITHOUT checkpointing!
    let p3 = StagedTxnWrite::Put {
        table_id: tid,
        rows: bincode::serialize(&vec![make_row(
            42,
            200,
            Value::Null,
            &[(1, 1.0)],
            b"public_bob_after_tombstone_tok",
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        3,
        &[p3],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 3_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    drop(db);

    // 4. Reopen (WAL replay over flushed tombstone + clean checkpoint):
    //    MUST detect RowId(42) reuse from the flushed tombstone and prevent
    //    stale Alice FM/Sparse/DenseHnsw leakage!
    let reopened = Database::open(dir.path()).unwrap();
    let rerank_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };
    let (hits, trace) = QueryTrace::capture(|| {
        reopened
            .search_for_current_principal("docs", &rerank_req)
            .unwrap()
    });
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].cells[0].1, Value::Int64(200));
    assert_eq!(trace.exact_vector_ann_reused, 0);
    assert_eq!(hits[0].exact_rerank_score, None);

    let fm_leak = reopened
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"secret_alice_flushed_tombstone_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert!(
        fm_leak.is_empty(),
        "P0-01 Site B: flushed tombstone + WAL reinsert must NOT leak Alice's stale FM posting"
    );
    let sp_leak = reopened
        .search_for_current_principal(
            "docs",
            &SearchRequest {
                must: Vec::new(),
                retrievers: vec![NamedRetriever {
                    name: "sparse".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 5,
                        query: vec![(77, 1.0)],
                        k: 5,
                    },
                }],
                fusion: Fusion::ReciprocalRank { constant: 60 },
                rerank: None,
                projection: Some(vec![1]),
                limit: 5,
            },
        )
        .unwrap();
    assert!(
        sp_leak.is_empty(),
        "P0-01 Site B: flushed tombstone + WAL reinsert must NOT leak Alice's stale Sparse posting"
    );

    // Part B: standalone `Table::open` private-WAL replay (`Table::open_in:4788`)!
    // Alice inserts RowId(1) + flush+checkpoint, deletes RowId(1) + flush+checkpoint
    // (flushed tombstone + clean checkpoint flag), then Bob appends a committed
    // private WAL Put reusing RowId(1) and `Table::open` replays it!
    let tdir = tempdir().unwrap();
    let schema = dense_hybrid_schema(2, false, AnnQuantization::Dense, None);
    let mut table = Table::create(tdir.path(), schema, 1).unwrap();
    let alice_rid = table
        .put(vec![
            (1, Value::Int64(100)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(vec![1.0, 0.0])),
            (5, encode_sparse_pairs(&[(1, 1.0), (88, 5.0)])),
            (
                6,
                Value::Bytes(b"secret_alice_private_wal_tombstone_tok".to_vec()),
            ),
            (7, Value::Bytes(b"u".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.force_flush().unwrap();
    table.delete(alice_rid).unwrap();
    table.commit().unwrap();
    table.force_flush().unwrap();
    let next_epoch = Epoch(table.current_epoch().0 + 1);
    drop(table);

    let bob_row = Row {
        row_id: alice_rid,
        committed_epoch: next_epoch,
        columns: HashMap::from([
            (1, Value::Int64(200)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Null),
            (5, encode_sparse_pairs(&[(1, 1.0)])),
            (
                6,
                Value::Bytes(b"public_bob_private_wal_reinsert_tok".to_vec()),
            ),
            (7, Value::Bytes(b"u".to_vec())),
        ]),
        deleted: false,
        commit_ts: None,
    };
    let wal_path = tdir.path().join("_wal").join("seg-000099.wal");
    let mut wal = mongreldb_core::wal::Wal::create(&wal_path, next_epoch).unwrap();
    wal.append_txn(
        99,
        mongreldb_core::wal::Op::Put {
            table_id: 1,
            rows: bincode::serialize(&vec![bob_row]).unwrap(),
        },
    )
    .unwrap();
    wal.append_txn(
        99,
        mongreldb_core::wal::Op::TxnCommit {
            epoch: next_epoch.0,
            added_runs: Vec::new(),
        },
    )
    .unwrap();
    wal.sync().unwrap();
    drop(wal);

    let mut reopened_table = Table::open(tdir.path()).unwrap();
    let snap = reopened_table.snapshot();
    let (tbl_hits, tbl_trace) =
        QueryTrace::capture(|| reopened_table.search_at(&rerank_req, snap, None).unwrap());
    assert_eq!(tbl_hits.len(), 1);
    assert_eq!(tbl_hits[0].cells[0].1, Value::Int64(200));
    assert_eq!(tbl_trace.exact_vector_ann_reused, 0);
    assert_eq!(tbl_hits[0].exact_rerank_score, None);

    let tbl_fm_leak = reopened_table
        .query(&Query::new().and(Condition::FmContains {
            column_id: 6,
            pattern: b"secret_alice_private_wal_tombstone_tok".to_vec(),
        }))
        .unwrap();
    assert!(
        tbl_fm_leak.is_empty(),
        "P0-01 Site B (Table::open private WAL): must NOT leak Alice's stale FM posting"
    );
    let tbl_sp_leak = reopened_table
        .search_at(
            &SearchRequest {
                must: Vec::new(),
                retrievers: vec![NamedRetriever {
                    name: "sparse".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 5,
                        query: vec![(88, 1.0)],
                        k: 5,
                    },
                }],
                fusion: Fusion::ReciprocalRank { constant: 60 },
                rerank: None,
                projection: Some(vec![1]),
                limit: 5,
            },
            snap,
            None,
        )
        .unwrap();
    assert!(
        tbl_sp_leak.is_empty(),
        "P0-01 Site B (Table::open private WAL): must NOT leak Alice's stale Sparse posting"
    );
}

/// P1-02 / Issue #2 regression: unfiltered `needs_visible` ANN (clustered table
/// flushed into `.sr` runs) MUST stream candidates in bounded chunks without
/// full-table materialization, stop immediately when `candidate_cap` is hit,
/// pre-charge work budget before run page reads, and observe cancellation.
#[test]
fn unfiltered_needs_visible_ann_streams_bounded_respects_cap_and_cancellation() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(128, true, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();
    const N: i64 = 2000;
    let mut batch = Vec::with_capacity(N as usize);
    for i in 1..=N {
        let mut v = vec![0.0f32; 128];
        let angle = (i as f32) * 0.0005;
        v[0] = angle.cos();
        v[1] = angle.sin();
        batch.push(vec![
            (1, Value::Int64(i)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(v)),
            (5, Value::Null),
            (6, Value::Bytes(b"clustered_stream".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ]);
    }
    table.put_batch(batch).unwrap();
    table.commit().unwrap();
    table.force_flush().unwrap();

    let mut q = vec![0.0f32; 128];
    q[0] = 1.0;
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: q,
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let snap = table.snapshot();

    // 1. Small candidate_cap = 10 on a 2,000-row clustered table MUST stop on
    //    the very first streamed batch, gathering ONLY 11 vectors (10 + 1
    //    cap-limit proof) instead of scanning/gathering all 2,000 rows!
    let cap_ctx =
        AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, 10);
    let (hits, trace) = QueryTrace::capture(|| {
        table
            .search_at_with_candidate_authorization_and_context(&req, snap, None, Some(&cap_ctx))
            .unwrap()
    });
    assert_eq!(hits.len(), 5);
    assert!(trace.ann_candidate_cap_hit);
    assert_eq!(trace.candidate_cap, 10);
    assert_eq!(
        trace.ann_visible_vectors_gathered, 11,
        "streaming unfiltered needs_visible ANN must gather only cap+1 = 11 vectors, got {}",
        trace.ann_visible_vectors_gathered
    );
    assert!(
        trace.raw_candidates <= 11,
        "streaming unfiltered needs_visible ANN must bound batch size to cap+1 (<= 11), got {}",
        trace.raw_candidates
    );
    assert!(trace.peak_overlay_candidates_retained <= 11 + 10);

    // 2. Tight work budget MUST fail BEFORE reading run pages or gathering vectors.
    let tight_ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(30), 5, 100);
    let (err, err_trace) = QueryTrace::capture(|| {
        table.search_at_with_candidate_authorization_and_context(&req, snap, None, Some(&tight_ctx))
    });
    assert!(
        matches!(err, Err(MongrelError::WorkBudgetExceeded)),
        "expected WorkBudgetExceeded pre-scan, got {err:?}"
    );
    assert_eq!(err_trace.ann_visible_vectors_gathered, 0);

    // 3. Pre-cancelled ExecutionControl MUST fail with Cancelled before gathering.
    let cancel_ctx =
        AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, 100);
    cancel_ctx.cancel();
    let (cancel_res, cancel_trace) = QueryTrace::capture(|| {
        table.search_at_with_candidate_authorization_and_context(
            &req,
            snap,
            None,
            Some(&cancel_ctx),
        )
    });
    assert!(
        matches!(cancel_res, Err(MongrelError::Cancelled)),
        "expected Cancelled, got {cancel_res:?}"
    );
    assert_eq!(cancel_trace.ann_visible_vectors_gathered, 0);
}

/// P1-06 / Issue #3 regression:
/// (a) Cold reopen with NO `_idx/global.idx` checkpoint (unbound `self.ann`)
///     MUST deterministically bind to the earliest committed `Ready` generated
///     embedding (`id_v1` at `RowId(10)` committed at t=1) rather than a lower
///     `RowId(1)` (`id_stale` committed later at t=2).
/// (b) Online ANN DDL (`create_index` + `replace_index`) MUST enforce
///     `embedding_status_is_ann_eligible` and `bind_or_check_semantic_identity`,
///     excluding `Pending`, `Failed`, and mismatched-identity rows.
#[test]
fn generated_embedding_cold_reopen_without_checkpoint_and_online_ann_ddl_preserve_identity() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let id_v1 = EmbeddingProviderRef {
        provider_id: "local-onnx".into(),
        provider_version: "1.0".into(),
        model_id: "bge-small".into(),
        model_version: "v1".into(),
        model_artifact_sha256: [0x11; 32],
        tokenizer_sha256: [0x22; 32],
        preprocessing_sha256: [0x33; 32],
        dimension: 2,
        normalization: EmbeddingNormalization::None,
    };
    let id_stale = EmbeddingProviderRef {
        provider_version: "0-stale".into(),
        model_artifact_sha256: [0x99; 32],
        ..id_v1.clone()
    };
    // Create table WITHOUT an ANN index initially so we can exercise online
    // `create_index` + `replace_index` first, then cold reopen without checkpoint!
    let schema = Schema {
        schema_id: 62,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk_flags(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "body".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: Some(EmbeddingSource::GeneratedColumnSpec {
                    spec: GeneratedEmbeddingSpec {
                        provider_id: id_v1.provider_id.clone(),
                        model_id: id_v1.model_id.clone(),
                        model_version: id_v1.model_version.clone(),
                        source_columns: vec![2],
                        input_template: "{body}".into(),
                        dimension: 2,
                        normalization: EmbeddingNormalization::None,
                        failure_policy: EmbeddingFailurePolicy::AbortWrite,
                    },
                }),
            },
        ],
        indexes: Vec::new(),
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    };
    db.create_table("gen_ddl", schema).unwrap();
    let table_id = db.table("gen_ddl").unwrap().lock().table_id();

    let gen_val =
        |vec2: Vec<f32>, status: EmbeddingGenerationStatus, identity: &EmbeddingProviderRef| {
            Value::GeneratedEmbedding(Box::new(GeneratedEmbeddingValue {
                vector: vec2,
                metadata: GeneratedEmbeddingMetadata {
                    provider_id: identity.provider_id.clone(),
                    model_id: identity.model_id.clone(),
                    model_version: identity.model_version.clone(),
                    preprocessing_version: "v1".into(),
                    source_fingerprint: [0x55; 32],
                    status,
                    last_error_category: None,
                    attempt_count: 1,
                    semantic_identity: identity.clone(),
                    provider_registry_generation: 1,
                },
            }))
        };
    let make_row = |rid: u64, id: i64, emb: Value| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(1),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Bytes(format!("doc_{id}").into_bytes())),
            (3, emb),
        ]),
        deleted: false,
        commit_ts: None,
    };

    // Commit RowId(10) with `id_v1` FIRST (earliest timestamp = 1_000_000).
    let p1 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(
            10,
            10,
            gen_val(vec![1.0, 0.0], EmbeddingGenerationStatus::Ready, &id_v1),
        )])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        1,
        &[p1],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();

    // Commit LATER (timestamp = 2_000_000): lower RowId(1) with `id_stale`,
    // RowId(2) Pending, RowId(3) Failed, and RowId(20) Ready `id_v1`.
    let p2 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![
            make_row(
                1,
                1,
                gen_val(vec![1.0, 0.0], EmbeddingGenerationStatus::Ready, &id_stale),
            ),
            make_row(
                2,
                2,
                gen_val(vec![1.0, 0.0], EmbeddingGenerationStatus::Pending, &id_v1),
            ),
            make_row(
                3,
                3,
                gen_val(vec![1.0, 0.0], EmbeddingGenerationStatus::Failed, &id_v1),
            ),
            make_row(
                20,
                20,
                gen_val(vec![0.8, 0.6], EmbeddingGenerationStatus::Ready, &id_v1),
            ),
        ])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        2,
        &[p2],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 2_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();

    // (b) Online `create_index` MUST bind `id_v1` and exclude Pending (2),
    //     Failed (3), and mismatched `id_stale` (1)!
    let ann_def = IndexDef {
        name: "ann_emb".into(),
        column_id: 3,
        kind: IndexKind::Ann,
        predicate: None,
        options: IndexOptions {
            ann: Some(AnnOptions {
                quantization: AnnQuantization::Dense,
                ..AnnOptions::default()
            }),
            ..IndexOptions::default()
        },
    };
    db.create_index("gen_ddl", ann_def.clone()).unwrap();
    {
        let tbl = db.table("gen_ddl").unwrap();
        let guard = tbl.lock();
        let ann = guard.ann_index(3).expect("online ANN index created");
        assert_eq!(ann.semantic_identity(), Some(&id_v1));
        assert!(ann.contains_row(RowId(10)));
        assert!(ann.contains_row(RowId(20)));
        assert!(!ann.contains_row(RowId(1)));
        assert!(!ann.contains_row(RowId(2)));
        assert!(!ann.contains_row(RowId(3)));
    }

    // Online `replace_index` MUST preserve `id_v1` and identical membership!
    let ann_def2 = IndexDef {
        name: "ann_emb_v2".into(),
        ..ann_def
    };
    db.replace_index("gen_ddl", "ann_emb", ann_def2).unwrap();
    {
        let tbl = db.table("gen_ddl").unwrap();
        let guard = tbl.lock();
        let ann = guard.ann_index(3).expect("replaced ANN index");
        assert_eq!(ann.semantic_identity(), Some(&id_v1));
        assert!(ann.contains_row(RowId(10)));
        assert!(ann.contains_row(RowId(20)));
        assert!(!ann.contains_row(RowId(1)));
        assert!(!ann.contains_row(RowId(2)));
        assert!(!ann.contains_row(RowId(3)));
    }

    // (a) Checkpoint to flush runs, then DELETE `_idx/global.idx` completely to
    //     force a cold reopen rebuild from runs with unbound `self.ann`!
    db.checkpoint().unwrap();
    drop(db);
    let idx_path = dir
        .path()
        .join("tables")
        .join(table_id.to_string())
        .join("_idx")
        .join("global.idx");
    assert!(
        idx_path.exists(),
        "expected global.idx checkpoint at {}",
        idx_path.display()
    );
    std::fs::remove_file(&idx_path).unwrap();

    let cold = Database::open(dir.path()).unwrap();
    let tbl = cold.table("gen_ddl").unwrap();
    let guard = tbl.lock();
    let ann = guard.ann_index(3).expect("cold-rebuilt ANN index");
    assert_eq!(
        ann.semantic_identity(),
        Some(&id_v1),
        "P1-06: cold reopen without checkpoint must bind earliest committed Ready identity `id_v1`"
    );
    assert!(ann.contains_row(RowId(10)));
    assert!(ann.contains_row(RowId(20)));
    assert!(!ann.contains_row(RowId(1)));
    assert!(!ann.contains_row(RowId(2)));
    assert!(!ann.contains_row(RowId(3)));
}

/// Issue #6 regression: `candidate_cap == 0` early returns on ordinary
/// widening, filtered exact, and unfiltered `needs_visible` ANN MUST record
/// `candidate_cap == 0`, `candidate_cap_hit == true`, `ann_candidate_cap_hit == true`,
/// and `underfill_reason == Some("candidate_cap")` (NOT `"eligible_candidates_exhausted"`).
#[test]
fn ann_candidate_cap_zero_reports_candidate_cap_hit_and_underfill_reason() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
        1,
    )
    .unwrap();
    let mut cat1_rids = HashSet::new();
    for i in 1..=10i64 {
        let rid = table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, (i as f32) * 0.05])),
                (5, Value::Null),
                (6, Value::Bytes(b"cap0".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        cat1_rids.insert(rid);
    }
    table.commit().unwrap();
    let hist_snap = table.snapshot();
    let cat2_rid = table
        .put(vec![
            (1, Value::Int64(11)),
            (2, Value::Int64(2)),
            (3, Value::Null),
            (4, Value::Embedding(vec![0.0, 1.0])),
            (5, Value::Null),
            (6, Value::Bytes(b"extra".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    let cur_snap = table.snapshot();

    let unfiltered_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let mut filtered_req = unfiltered_req.clone();
    filtered_req.must = vec![Condition::BitmapEq {
        column_id: 2,
        value: Value::Int64(1).encode_key(),
    }];

    let cap0 = AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, 0);
    for (label, req, snap) in [
        ("ordinary_unfiltered", &unfiltered_req, cur_snap),
        ("ordinary_filtered", &filtered_req, cur_snap),
        ("historical_unfiltered", &unfiltered_req, hist_snap),
        ("historical_filtered", &filtered_req, hist_snap),
    ] {
        let (hits, trace) = QueryTrace::capture(|| {
            table
                .search_at_with_candidate_authorization_and_context(req, snap, None, Some(&cap0))
                .unwrap()
        });
        assert!(hits.is_empty(), "{label} with cap=0 must return 0 hits");
        assert_eq!(trace.candidate_cap, 0, "{label}");
        assert!(
            trace.candidate_cap_hit,
            "{label} must set candidate_cap_hit"
        );
        assert!(
            trace.ann_candidate_cap_hit,
            "{label} must set ann_candidate_cap_hit"
        );
        assert_eq!(
            trace.underfill_reason,
            Some("candidate_cap"),
            "{label} must report underfill_reason = candidate_cap, got {:?}",
            trace.underfill_reason
        );
    }

    // Disjoint non-empty `hard_filter` and `allowed` with cap=0 MUST report
    // `eligible_candidates_exhausted`, NOT `candidate_cap` — tested in BOTH
    // orientations (`allowed.len() <= filter.len()` AND `allowed.len() > filter.len()`
    // so `RowIdSet::try_any` is directly covered!).
    let disjoint_allowed_small: HashSet<RowId> = [cat2_rid].into_iter().collect();
    let mut filter_small_req = unfiltered_req.clone();
    filter_small_req.must = vec![Condition::BitmapEq {
        column_id: 2,
        value: Value::Int64(2).encode_key(), // 1 row: cat2_rid
    }];
    let disjoint_allowed_large: HashSet<RowId> = cat1_rids; // 10 rows > 1!
    for (label, req, snap, allowed_set) in [
        (
            "disjoint_ordinary_filtered_small_allowed",
            &filtered_req,
            cur_snap,
            &disjoint_allowed_small,
        ),
        (
            "disjoint_ordinary_filtered_large_allowed",
            &filter_small_req,
            cur_snap,
            &disjoint_allowed_large,
        ),
        (
            "disjoint_historical_filtered",
            &filtered_req,
            hist_snap,
            &disjoint_allowed_small,
        ),
    ] {
        let (hits, trace) = QueryTrace::capture(|| {
            table
                .search_at_with_allowed_and_context(req, snap, Some(allowed_set), Some(&cap0))
                .unwrap()
        });
        assert!(hits.is_empty(), "{label}");
        assert_eq!(trace.candidate_cap, 0, "{label}");
        assert!(
            !trace.candidate_cap_hit,
            "{label} disjoint filter must NOT report candidate_cap_hit"
        );
        assert!(
            !trace.ann_candidate_cap_hit,
            "{label} disjoint filter must NOT report ann_candidate_cap_hit"
        );
        assert_eq!(
            trace.underfill_reason,
            Some("eligible_candidates_exhausted"),
            "{label} must report eligible_candidates_exhausted, got {:?}",
            trace.underfill_reason
        );
    }

    // Historical empty snapshot (rows were all deleted at `deleted_snap`, then
    // new rows inserted later so storage is non-empty!) with cap=0 MUST report
    // `eligible_candidates_exhausted`, NOT `candidate_cap`!
    {
        let hdir = tempdir().unwrap();
        let mut htbl = Table::create(
            hdir.path(),
            dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
            1,
        )
        .unwrap();
        let rid1 = htbl
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0])),
                (5, Value::Null),
                (6, Value::Bytes(b"a".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        htbl.commit().unwrap();
        htbl.delete(rid1).unwrap();
        htbl.commit().unwrap();
        let empty_hist_snap = htbl.snapshot(); // epoch 2: 0 live rows visible!
        htbl.put(vec![
            (1, Value::Int64(2)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(vec![0.0, 1.0])),
            (5, Value::Null),
            (6, Value::Bytes(b"b".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ])
        .unwrap();
        htbl.commit().unwrap();
        htbl.force_flush().unwrap();

        let (hits, trace) = QueryTrace::capture(|| {
            htbl.search_at_with_candidate_authorization_and_context(
                &unfiltered_req,
                empty_hist_snap,
                None,
                Some(&cap0),
            )
            .unwrap()
        });
        assert!(hits.is_empty());
        assert!(!trace.candidate_cap_hit);
        assert!(!trace.ann_candidate_cap_hit);
        assert_eq!(
            trace.underfill_reason,
            Some("eligible_candidates_exhausted"),
            "empty historical snapshot with newer storage rows must report eligible_candidates_exhausted"
        );

        // Historical snapshot with ONLY NULL-embedding live rows + cap == 0
        // MUST report `eligible_candidates_exhausted` (NOT `candidate_cap`),
        // because no eligible ANN vector exists at that snapshot!
        let ndir = tempdir().unwrap();
        let mut ntbl = Table::create(
            ndir.path(),
            dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
            1,
        )
        .unwrap();
        for i in 1..=5i64 {
            ntbl.put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Null), // NULL embedding!
                (5, Value::Null),
                (6, Value::Bytes(b"null_vec".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        }
        ntbl.commit().unwrap();
        let null_hist_snap = ntbl.snapshot();
        // Add 200 newer rows AFTER `null_hist_snap` and flush to `.sr` so
        // `null_hist_snap` is historical and has many invisible versions!
        for i in 6..=205i64 {
            ntbl.put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0])),
                (5, Value::Null),
                (6, Value::Bytes(b"newer".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        }
        ntbl.commit().unwrap();
        ntbl.force_flush().unwrap();

        let (null_hits, null_trace) = QueryTrace::capture(|| {
            ntbl.search_at_with_candidate_authorization_and_context(
                &unfiltered_req,
                null_hist_snap,
                None,
                Some(&cap0),
            )
            .unwrap()
        });
        assert!(null_hits.is_empty());
        assert!(
            !null_trace.candidate_cap_hit,
            "NULL-vector-only historical snapshot must NOT report candidate_cap_hit"
        );
        assert!(
            !null_trace.ann_candidate_cap_hit,
            "NULL-vector-only historical snapshot must NOT report ann_candidate_cap_hit"
        );
        assert_eq!(
            null_trace.underfill_reason,
            Some("eligible_candidates_exhausted"),
            "NULL-vector-only historical snapshot must report eligible_candidates_exhausted, got {:?}",
            null_trace.underfill_reason
        );

        // Tight work budget (`max_work_units = 5`) with `cap == 0` over 200
        // invisible versions in `.sr` MUST fail with `WorkBudgetExceeded`
        // instead of scanning unbounded invisible versions!
        let tight_cap0 = AiExecutionContext::with_limits(std::time::Duration::from_secs(30), 5, 0);
        let budget_res = ntbl.search_at_with_candidate_authorization_and_context(
            &unfiltered_req,
            null_hist_snap,
            None,
            Some(&tight_cap0),
        );
        assert!(
            matches!(budget_res, Err(MongrelError::WorkBudgetExceeded)),
            "cap == 0 streaming visibility probe must honor AiExecutionContext work budget, got {budget_res:?}"
        );

        // Ordinary (`!needs_visible`) filtered `cap == 0` where every row
        // matching the hard filter has a NULL embedding MUST report
        // `eligible_candidates_exhausted` (NOT `candidate_cap`), while another
        // category has indexed vectors (`index.len() > 0`).
        let odir = tempdir().unwrap();
        let mut otbl = Table::create(
            odir.path(),
            dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
            1,
        )
        .unwrap();
        otbl.put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(vec![1.0, 0.0])),
            (5, Value::Null),
            (6, Value::Bytes(b"vec".to_vec())),
            (7, Value::Bytes(b"alice".to_vec())),
        ])
        .unwrap();
        otbl.put(vec![
            (1, Value::Int64(2)),
            (2, Value::Int64(99)),
            (3, Value::Null),
            (4, Value::Null), // NULL embedding in cat=99!
            (5, Value::Null),
            (6, Value::Bytes(b"null".to_vec())),
            (7, Value::Bytes(b"alice".to_vec())),
        ])
        .unwrap();
        otbl.commit().unwrap();
        let osnap = otbl.snapshot();
        let mut null_cat_req = unfiltered_req.clone();
        null_cat_req.must = vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(99).encode_key(),
        }];
        let (o_hits, o_trace) = QueryTrace::capture(|| {
            otbl.search_at_with_candidate_authorization_and_context(
                &null_cat_req,
                osnap,
                None,
                Some(&cap0),
            )
            .unwrap()
        });
        assert!(o_hits.is_empty());
        assert!(!o_trace.candidate_cap_hit);
        assert!(!o_trace.ann_candidate_cap_hit);
        assert_eq!(
            o_trace.underfill_reason,
            Some("eligible_candidates_exhausted"),
            "ordinary filtered NULL-vector cap=0 must report eligible_candidates_exhausted"
        );

        // Ordinary unfiltered `cap == 0` with non-admin RLS denying ALL rows
        // MUST report `eligible_candidates_exhausted` (NOT `candidate_cap`).
        let rls_dir = tempdir().unwrap();
        let rls_db = Database::create(rls_dir.path()).unwrap();
        rls_db
            .create_table(
                "docs",
                dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
            )
            .unwrap();
        rls_db
            .bulk_load(
                "docs",
                vec![vec![
                    (1, Value::Int64(1)),
                    (2, Value::Int64(1)),
                    (3, Value::Null),
                    (4, Value::Embedding(vec![1.0, 0.0])),
                    (5, Value::Null),
                    (6, Value::Bytes(b"secret".to_vec())),
                    (7, Value::Bytes(b"alice".to_vec())),
                ]],
            )
            .unwrap();
        rls_db.create_user("bob", "StrongPass!123").unwrap();
        rls_db.create_role("reader").unwrap();
        rls_db
            .grant_permission(
                "reader",
                Permission::Select {
                    table: "docs".into(),
                },
            )
            .unwrap();
        rls_db.grant_role("bob", "reader").unwrap();
        rls_db
            .set_security_catalog(SecurityCatalog {
                rls_tables: vec!["docs".into()],
                policies: vec![RowPolicy {
                    name: "owner_only".into(),
                    table: "docs".into(),
                    command: PolicyCommand::Select,
                    subjects: vec!["public".into()],
                    permissive: true,
                    using: Some(SecurityExpr::ColumnEqCurrentUser { column: 7 }),
                    with_check: None,
                }],
                masks: Vec::new(),
            })
            .unwrap();
        let bob = rls_db
            .authenticate_principal("bob", "StrongPass!123")
            .unwrap();
        let (rls_hits, rls_trace) = QueryTrace::capture(|| {
            rls_db
                .search_for_principal_with_context(
                    "docs",
                    &unfiltered_req,
                    bob.as_ref(),
                    Some(&cap0),
                )
                .unwrap()
        });
        assert!(rls_hits.is_empty());
        assert!(!rls_trace.candidate_cap_hit);
        assert!(!rls_trace.ann_candidate_cap_hit);
        assert_eq!(
            rls_trace.underfill_reason,
            Some("eligible_candidates_exhausted"),
            "ordinary unfiltered RLS-denied cap=0 must report eligible_candidates_exhausted"
        );

        // Ordinary unfiltered `cap == 0` when ALL rows are TTL-expired MUST
        // report `eligible_candidates_exhausted` (NOT `candidate_cap`).
        let ttl_dir = tempdir().unwrap();
        let mut ttl_schema = dense_hybrid_schema(2, false, AnnQuantization::Dense, None);
        ttl_schema.columns[2].ty = TypeId::TimestampNanos;
        let mut ttl_tbl = Table::create(ttl_dir.path(), ttl_schema, 1).unwrap();
        ttl_tbl
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Int64(1)), // epoch 1970 + 1ns: immediately expired!
                (4, Value::Embedding(vec![1.0, 0.0])),
                (5, Value::Null),
                (6, Value::Bytes(b"expired".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ])
            .unwrap();
        ttl_tbl.commit().unwrap();
        ttl_tbl.set_ttl("deleted_at", 1).unwrap();
        let ttl_snap = ttl_tbl.snapshot();
        let (ttl_hits, ttl_trace) = QueryTrace::capture(|| {
            ttl_tbl
                .search_at_with_candidate_authorization_and_context(
                    &unfiltered_req,
                    ttl_snap,
                    None,
                    Some(&cap0),
                )
                .unwrap()
        });
        assert!(ttl_hits.is_empty());
        assert!(!ttl_trace.candidate_cap_hit);
        assert!(!ttl_trace.ann_candidate_cap_hit);
        assert_eq!(
            ttl_trace.underfill_reason,
            Some("eligible_candidates_exhausted"),
            "ordinary unfiltered TTL-expired cap=0 must report eligible_candidates_exhausted"
        );

        // HLC-pinned historical snapshot at `Epoch(0)` (`Snapshot::at_hlc(Epoch(0), T)`)
        // observes HLC-stamped rows with `commit_ts <= T`, so `cap == 0` MUST
        // report `candidate_cap` (NOT wrongly short-circuited by `provably_empty`)!
        let hlc_dir = tempdir().unwrap();
        let hlc_db = Database::create(hlc_dir.path()).unwrap();
        hlc_db
            .create_table(
                "docs",
                dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
            )
            .unwrap();
        let hlc_tid = hlc_db.table("docs").unwrap().lock().table_id();
        let ts1 = mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1_000_000,
            logical: 0,
            node_tiebreaker: 1,
        };
        let ts2 = mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 2_000_000,
            logical: 0,
            node_tiebreaker: 1,
        };
        let mk = |rid: u64, id: i64| Row {
            row_id: RowId(rid),
            committed_epoch: Epoch(1),
            columns: HashMap::from([
                (1, Value::Int64(id)),
                (2, Value::Int64(1)),
                (3, Value::Null),
                (4, Value::Embedding(vec![1.0, 0.0])),
                (5, Value::Null),
                (6, Value::Bytes(b"hlc".to_vec())),
                (7, Value::Bytes(b"u".to_vec())),
            ]),
            deleted: false,
            commit_ts: None,
        };
        for (tag, rid, ts) in [(1u64, 1u64, ts1), (2, 2, ts2)] {
            let p = StagedTxnWrite::Put {
                table_id: hlc_tid,
                rows: bincode::serialize(&vec![mk(rid, rid as i64)]).unwrap(),
            }
            .encode()
            .unwrap();
            hlc_db.apply_staged_txn_writes(tag, &[p], ts).unwrap();
        }
        let hlc_epoch0_snap = Snapshot::at_hlc(Epoch(0), ts1);
        let (hlc_hits, hlc_trace) = QueryTrace::capture(|| {
            hlc_db
                .table("docs")
                .unwrap()
                .lock()
                .search_at_with_candidate_authorization_and_context(
                    &unfiltered_req,
                    hlc_epoch0_snap,
                    None,
                    Some(&cap0),
                )
                .unwrap()
        });
        assert!(hlc_hits.is_empty());
        assert!(
            hlc_trace.candidate_cap_hit,
            "Snapshot::at_hlc(Epoch(0), ts1) sees HLC-stamped RowId(1) so cap=0 must set candidate_cap_hit"
        );
        assert!(hlc_trace.ann_candidate_cap_hit);
        assert_eq!(hlc_trace.underfill_reason, Some("candidate_cap"));

        // Cold-reopened IVF ANN index with `cap == 0` and a tight work budget
        // MUST call `index.warm_lookups(context)?` before `index.contains_row`
        // and fail closed with `WorkBudgetExceeded` instead of bypassing budget!
        let ivf_dir = tempdir().unwrap();
        let mut ivf_schema = dense_hybrid_schema(2, false, AnnQuantization::Dense, None);
        for idx in &mut ivf_schema.indexes {
            if idx.kind == IndexKind::Ann {
                idx.options.ann = Some(AnnOptions {
                    algorithm: mongreldb_core::schema::AnnAlgorithm::Ivf,
                    quantization: AnnQuantization::Dense,
                    ..AnnOptions::default()
                });
            }
        }
        {
            let mut ivf_tbl = Table::create(ivf_dir.path(), ivf_schema, 1).unwrap();
            // Only row `i == 1` has `tag = 1` (hard-filter size = 1, consuming
            // 1 work unit in `resolve_condition_at`), while 199 other rows live
            // in the IVF index so `warm_lookups` exceeds `max_work_units = 10`.
            for i in 1..=200i64 {
                let angle = (i as f32) * 0.03;
                let tag = if i == 1 { 1 } else { 2 };
                ivf_tbl
                    .put(vec![
                        (1, Value::Int64(i)),
                        (2, Value::Int64(tag)),
                        (3, Value::Null),
                        (4, Value::Embedding(vec![angle.cos(), angle.sin()])),
                        (5, Value::Null),
                        (6, Value::Bytes(b"ivf".to_vec())),
                        (7, Value::Bytes(b"u".to_vec())),
                    ])
                    .unwrap();
            }
            ivf_tbl.commit().unwrap();
            ivf_tbl.force_flush().unwrap();
        }
        let mut ivf_reopened = Table::open(ivf_dir.path()).unwrap();
        let ivf_snap = ivf_reopened.snapshot();
        let ivf_tight_cap0 =
            AiExecutionContext::with_limits(std::time::Duration::from_secs(30), 10, 0);
        let (ivf_err, ivf_trace) = QueryTrace::capture(|| {
            ivf_reopened.search_at_with_candidate_authorization_and_context(
                &filtered_req,
                ivf_snap,
                None,
                Some(&ivf_tight_cap0),
            )
        });
        assert!(
            matches!(ivf_err, Err(MongrelError::WorkBudgetExceeded)),
            "cold-reopened IVF ordinary filtered cap=0 must charge warm_lookups against work budget, got {ivf_err:?}"
        );
        assert_eq!(
            ivf_trace.candidate_cap, 0,
            "query must have passed resolve_condition_at and reached retrieve_filtered_with_ctx's cap=0 branch before tripping in warm_lookups"
        );
        // Follow-up ample-budget query on the same reopened table succeeds and
        // reports `candidate_cap_hit == true` + `underfill_reason == Some("candidate_cap")`.
        let (ivf_ok_hits, ivf_ok_trace) = QueryTrace::capture(|| {
            ivf_reopened
                .search_at_with_candidate_authorization_and_context(
                    &filtered_req,
                    ivf_snap,
                    None,
                    Some(&cap0),
                )
                .unwrap()
        });
        assert!(ivf_ok_hits.is_empty());
        assert!(ivf_ok_trace.candidate_cap_hit);
        assert!(ivf_ok_trace.ann_candidate_cap_hit);
        assert_eq!(ivf_ok_trace.underfill_reason, Some("candidate_cap"));
        // Once IVF lookup maps are warmed, the IDENTICAL tight budget (10 units)
        // SUCCEEDS — proving mathematically that the cold failure above tripped
        // inside `index.warm_lookups(context)?`, NOT in hard-filter resolution!
        let ivf_warm_tight_cap0 =
            AiExecutionContext::with_limits(std::time::Duration::from_secs(30), 10, 0);
        let (ivf_warm_hits, ivf_warm_trace) = QueryTrace::capture(|| {
            ivf_reopened
                .search_at_with_candidate_authorization_and_context(
                    &filtered_req,
                    ivf_snap,
                    None,
                    Some(&ivf_warm_tight_cap0),
                )
                .unwrap()
        });
        assert!(ivf_warm_hits.is_empty());
        assert!(ivf_warm_trace.candidate_cap_hit);
        assert_eq!(ivf_warm_trace.underfill_reason, Some("candidate_cap"));
    }

    // Empty table (both non-clustered ordinary AND clustered `needs_visible`)
    // with cap=0 MUST report `eligible_candidates_exhausted`, NOT `candidate_cap`!
    for clustered in [false, true] {
        let empty_dir = tempdir().unwrap();
        let mut empty_tbl = Table::create(
            empty_dir.path(),
            dense_hybrid_schema(2, clustered, AnnQuantization::Dense, None),
            1,
        )
        .unwrap();
        let empty_snap = empty_tbl.snapshot();
        let (hits, trace) = QueryTrace::capture(|| {
            empty_tbl
                .search_at_with_candidate_authorization_and_context(
                    &unfiltered_req,
                    empty_snap,
                    None,
                    Some(&cap0),
                )
                .unwrap()
        });
        assert!(hits.is_empty(), "clustered={clustered} empty table");
        assert!(
            !trace.candidate_cap_hit,
            "clustered={clustered} empty table must NOT report candidate_cap_hit"
        );
        assert!(
            !trace.ann_candidate_cap_hit,
            "clustered={clustered} empty table must NOT report ann_candidate_cap_hit"
        );
        assert_eq!(
            trace.underfill_reason,
            Some("eligible_candidates_exhausted"),
            "clustered={clustered} empty table must report eligible_candidates_exhausted, got {:?}",
            trace.underfill_reason
        );
    }
}

/// Wave 1 v5 P0 regression (`MutableRunVisibleVersionCursor::next` missing loop):
/// When `mutable_run` holds an invisible lower `RowId(1)` (newer than snapshot
/// `S`) ahead of visible live `RowId(10)` and visible tombstone `RowId(12)`
/// (suppressing run 1's live `RowId(12)`), unfiltered historical ANN streaming
/// at `S` MUST NOT truncate at `RowId(1)`, MUST return `RowId(10)`, and MUST
/// NOT resurrect deleted `RowId(12)`!
#[test]
fn mutable_run_invisible_lower_rowid_does_not_truncate_historical_ann_or_resurrect_tombstone() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "docs",
        dense_hybrid_schema(2, false, AnnQuantization::Dense, None),
    )
    .unwrap();
    let table_id = db.table("docs").unwrap().lock().table_id();
    let make_row = |rid: u64, id: i64, emb: Vec<f32>| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(1),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Int64(1)),
            (3, Value::Null),
            (4, Value::Embedding(emb)),
            (5, Value::Null),
            (6, Value::Bytes(b"mrun".to_vec())),
            (7, Value::Bytes(b"u".to_vec())),
        ]),
        deleted: false,
        commit_ts: None,
    };

    // 1. Seed RowId(10) and RowId(12) into a flushed `.sr` run 1.
    let p1 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![
            make_row(10, 10, vec![0.0, 1.0]),
            make_row(12, 12, vec![1.0, 0.0]),
        ])
        .unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        1,
        &[p1],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 1_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.checkpoint().unwrap();

    // 2. Update RowId(10) to `[1.0, 0.0]` and delete RowId(12) at t=2, then
    //    `flush()` (NOT force_flush!) so both land in `mutable_run` (not `.sr`).
    let p2 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(10, 10, vec![1.0, 0.0])]).unwrap(),
    }
    .encode()
    .unwrap();
    let d2 = StagedTxnWrite::Delete {
        table_id,
        row_ids: vec![12],
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        2,
        &[p2, d2],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 2_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.table("docs").unwrap().lock().flush().unwrap();

    // Pin historical snapshot S at t=2: RowId(10) live `[1,0]`, RowId(12) deleted!
    let (snap_s, _guard_s) = db.snapshot();

    // 3. Insert LOWER RowId(1) at t=3 (newer than S) and `flush()` into
    //    `mutable_run` so `RowId(1)` sits at the head of `mutable_run` ahead of
    //    visible `RowId(10)` and visible tombstone `RowId(12)`!
    let p3 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(1, 1, vec![1.0, 0.0])]).unwrap(),
    }
    .encode()
    .unwrap();
    db.apply_staged_txn_writes(
        3,
        &[p3],
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: 3_000_000,
            logical: 0,
            node_tiebreaker: 1,
        },
    )
    .unwrap();
    db.table("docs").unwrap().lock().flush().unwrap();

    // 4. Query unfiltered historical ANN at S: MUST return ONLY RowId(10)
    //    (NOT dropped by RowId(1), NOT resurrecting deleted RowId(12), NOT
    //    leaking future RowId(1))!
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let hits = db
        .table("docs")
        .unwrap()
        .lock()
        .search_at(&req, snap_s, None)
        .unwrap();
    let hit_ids: Vec<i64> = hits
        .iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(v) => v,
            ref other => panic!("expected Int64 id, got {other:?}"),
        })
        .collect();
    assert_eq!(
        hit_ids,
        vec![10],
        "invisible lower RowId(1) in mutable_run must NOT truncate RowId(10) or resurrect deleted RowId(12)"
    );
}

/// Wave 1 v5 P1 regression (durable manifest v5 `ann_semantic_identities`):
/// Cold reopen with deleted `_idx/global.idx` MUST preserve the exact live
/// `AnnIndex` semantic-identity binding across ALL 3 adversarial cases:
/// (a) Update of original binding row (`RowId(10)` updated AFTER `RowId(1)` `id_stale`),
/// (b) Same-stamp batch (`[RowId(10) id_v1, RowId(1) id_stale]` in one commit),
/// (c) Deletion of sole binding row (`RowId(10)` deleted -> reopened index stays
///     bound to `id_v1` and rejects later `id_stale` writes!).
#[test]
fn generated_embedding_durable_manifest_identity_survives_update_same_stamp_and_delete_cold_reopen()
{
    let id_v1 = EmbeddingProviderRef {
        provider_id: "local-onnx".into(),
        provider_version: "1.0".into(),
        model_id: "bge-small".into(),
        model_version: "v1".into(),
        model_artifact_sha256: [0x11; 32],
        tokenizer_sha256: [0x22; 32],
        preprocessing_sha256: [0x33; 32],
        dimension: 2,
        normalization: EmbeddingNormalization::None,
    };
    let id_stale = EmbeddingProviderRef {
        provider_version: "0-stale".into(),
        model_artifact_sha256: [0x99; 32],
        ..id_v1.clone()
    };
    let schema = || Schema {
        schema_id: 63,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk_flags(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "body".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: Some(EmbeddingSource::GeneratedColumnSpec {
                    spec: GeneratedEmbeddingSpec {
                        provider_id: id_v1.provider_id.clone(),
                        model_id: id_v1.model_id.clone(),
                        model_version: id_v1.model_version.clone(),
                        source_columns: vec![2],
                        input_template: "{body}".into(),
                        dimension: 2,
                        normalization: EmbeddingNormalization::None,
                        failure_policy: EmbeddingFailurePolicy::AbortWrite,
                    },
                }),
            },
        ],
        indexes: vec![IndexDef {
            name: "ann_emb".into(),
            column_id: 3,
            kind: IndexKind::Ann,
            predicate: None,
            options: IndexOptions {
                ann: Some(AnnOptions {
                    quantization: AnnQuantization::Dense,
                    ..AnnOptions::default()
                }),
                ..IndexOptions::default()
            },
        }],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    };
    let gen_val = |vec2: Vec<f32>, identity: &EmbeddingProviderRef| {
        Value::GeneratedEmbedding(Box::new(GeneratedEmbeddingValue {
            vector: vec2,
            metadata: GeneratedEmbeddingMetadata {
                provider_id: identity.provider_id.clone(),
                model_id: identity.model_id.clone(),
                model_version: identity.model_version.clone(),
                preprocessing_version: "v1".into(),
                source_fingerprint: [0x55; 32],
                status: EmbeddingGenerationStatus::Ready,
                last_error_category: None,
                attempt_count: 1,
                semantic_identity: identity.clone(),
                provider_registry_generation: 1,
            },
        }))
    };
    let make_row = |rid: u64, id: i64, emb: Value| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(1),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Bytes(format!("doc_{id}").into_bytes())),
            (3, emb),
        ]),
        deleted: false,
        commit_ts: None,
    };
    let delete_global_idx = |root: &std::path::Path, table_id: u64| {
        let p = root
            .join("tables")
            .join(table_id.to_string())
            .join("_idx")
            .join("global.idx");
        assert!(p.exists(), "expected checkpoint at {}", p.display());
        std::fs::remove_file(&p).unwrap();
    };

    // (a) Update of binding row after a mismatched row commits:
    //     t=1: RowId(10) id_v1 (binds id_v1)
    //     t=2: RowId(1) id_stale (rejected)
    //     t=3: RowId(10) updated (still id_v1, now newer than RowId(1)!)
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("gen_upd", schema()).unwrap();
        let tid = db.table("gen_upd").unwrap().lock().table_id();
        for (tag, ts_us, rows) in [
            (
                1u64,
                1_000_000u64,
                vec![make_row(10, 10, gen_val(vec![1.0, 0.0], &id_v1))],
            ),
            (
                2,
                2_000_000,
                vec![make_row(1, 1, gen_val(vec![1.0, 0.0], &id_stale))],
            ),
            (
                3,
                3_000_000,
                vec![make_row(10, 10, gen_val(vec![0.8, 0.6], &id_v1))],
            ),
        ] {
            let p = StagedTxnWrite::Put {
                table_id: tid,
                rows: bincode::serialize(&rows).unwrap(),
            }
            .encode()
            .unwrap();
            db.apply_staged_txn_writes(
                tag,
                &[p],
                mongreldb_types::hlc::HlcTimestamp {
                    physical_micros: ts_us,
                    logical: 0,
                    node_tiebreaker: 1,
                },
            )
            .unwrap();
        }
        db.checkpoint().unwrap();
        drop(db);
        delete_global_idx(dir.path(), tid);

        let cold = Database::open(dir.path()).unwrap();
        let tbl = cold.table("gen_upd").unwrap();
        let guard = tbl.lock();
        let ann = guard.ann_index(3).unwrap();
        assert_eq!(ann.semantic_identity(), Some(&id_v1), "(a) update case");
        assert!(ann.contains_row(RowId(10)), "(a) RowId(10) must be indexed");
        assert!(
            !ann.contains_row(RowId(1)),
            "(a) mismatched RowId(1) must stay excluded"
        );
    }

    // (b) Same-stamp batch `[RowId(10) id_v1, RowId(1) id_stale]` in ONE commit:
    //     live WAL order binds `id_v1` (RowId(10) first); cold reopen without
    //     checkpoint MUST NOT flip to `id_stale` by lower RowId(1)!
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("gen_batch", schema()).unwrap();
        let tid = db.table("gen_batch").unwrap().lock().table_id();
        let p = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![
                make_row(10, 10, gen_val(vec![1.0, 0.0], &id_v1)),
                make_row(1, 1, gen_val(vec![1.0, 0.0], &id_stale)),
            ])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        db.checkpoint().unwrap();
        drop(db);
        delete_global_idx(dir.path(), tid);

        let cold = Database::open(dir.path()).unwrap();
        let tbl = cold.table("gen_batch").unwrap();
        let guard = tbl.lock();
        let ann = guard.ann_index(3).unwrap();
        assert_eq!(ann.semantic_identity(), Some(&id_v1), "(b) same-stamp case");
        assert!(ann.contains_row(RowId(10)));
        assert!(!ann.contains_row(RowId(1)));
    }

    // (c) Delete of sole binding row (`RowId(10)`): cold reopen without
    //     checkpoint MUST remain bound to `id_v1` and reject a subsequent
    //     `id_stale` write!
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("gen_del", schema()).unwrap();
        let tid = db.table("gen_del").unwrap().lock().table_id();
        let p1 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(10, 10, gen_val(vec![1.0, 0.0], &id_v1))])
                .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        let d2 = StagedTxnWrite::Delete {
            table_id: tid,
            row_ids: vec![10],
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[d2],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        db.checkpoint().unwrap();
        drop(db);
        delete_global_idx(dir.path(), tid);

        let cold = Database::open(dir.path()).unwrap();
        {
            let tbl = cold.table("gen_del").unwrap();
            let guard = tbl.lock();
            let ann = guard.ann_index(3).unwrap();
            assert_eq!(
                ann.semantic_identity(),
                Some(&id_v1),
                "(c) delete of sole binding row must keep durable manifest binding id_v1"
            );
        }
        // Now write a mismatched `id_stale` row after cold reopen — MUST be rejected!
        let p3 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(1, 1, gen_val(vec![1.0, 0.0], &id_stale))])
                .unwrap(),
        }
        .encode()
        .unwrap();
        cold.apply_staged_txn_writes(
            3,
            &[p3],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 3_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        let tbl = cold.table("gen_del").unwrap();
        let guard = tbl.lock();
        let ann = guard.ann_index(3).unwrap();
        assert_eq!(ann.semantic_identity(), Some(&id_v1));
        assert!(
            !ann.contains_row(RowId(1)),
            "(c) post-reopen id_stale write must be rejected under durable id_v1 binding"
        );
    }

    // (d) Private-WAL `TRUNCATE` replay clears `manifest.ann_semantic_identities`
    //     on crash before manifest persist, allowing a fresh `id_stale` binding
    //     after truncate reopen!
    {
        let tdir = tempdir().unwrap();
        let tbl = Table::create(tdir.path(), schema(), 1).unwrap();
        let e1 = Epoch(tbl.current_epoch().0 + 1);
        drop(tbl);

        // Seed RowId(10) with `id_v1` via private WAL, reopen + force_flush so
        // `_mf` durably records `ann_semantic_identities[3] = id_v1`.
        let wal1_path = tdir.path().join("_wal").join("seg-000010.wal");
        let mut wal1 = mongreldb_core::wal::Wal::create(&wal1_path, e1).unwrap();
        let mut r10 = make_row(10, 10, gen_val(vec![1.0, 0.0], &id_v1));
        r10.committed_epoch = e1;
        wal1.append_txn(
            10,
            mongreldb_core::wal::Op::Put {
                table_id: 1,
                rows: bincode::serialize(&vec![r10]).unwrap(),
            },
        )
        .unwrap();
        wal1.append_txn(
            10,
            mongreldb_core::wal::Op::TxnCommit {
                epoch: e1.0,
                added_runs: Vec::new(),
            },
        )
        .unwrap();
        wal1.sync().unwrap();
        drop(wal1);

        let mut seeded = Table::open(tdir.path()).unwrap();
        seeded.force_flush().unwrap();
        assert_eq!(
            seeded.ann_index(3).unwrap().semantic_identity(),
            Some(&id_v1)
        );
        let trunc_epoch = Epoch(seeded.current_epoch().0 + 1);
        drop(seeded);

        // Simulate crash after private-WAL TruncateTable + TxnCommit sync
        // BEFORE `apply_truncate` / `persist_manifest`:
        let wal_path = tdir.path().join("_wal").join("seg-000099.wal");
        let mut wal = mongreldb_core::wal::Wal::create(&wal_path, trunc_epoch).unwrap();
        wal.append_txn(99, mongreldb_core::wal::Op::TruncateTable { table_id: 1 })
            .unwrap();
        wal.append_txn(
            99,
            mongreldb_core::wal::Op::TxnCommit {
                epoch: trunc_epoch.0,
                added_runs: Vec::new(),
            },
        )
        .unwrap();
        wal.sync().unwrap();
        drop(wal);

        let reopened = Table::open(tdir.path()).unwrap();
        assert_eq!(
            reopened.ann_index(3).unwrap().semantic_identity(),
            None,
            "(d) private-WAL truncate replay must clear stale manifest ann_semantic_identities"
        );
        let e3 = Epoch(reopened.current_epoch().0 + 1);
        drop(reopened);

        // Confirm a subsequent `id_stale` commit binds cleanly post-truncate!
        let wal3_path = tdir.path().join("_wal").join("seg-000199.wal");
        let mut wal3 = mongreldb_core::wal::Wal::create(&wal3_path, e3).unwrap();
        let mut r2 = make_row(2, 2, gen_val(vec![0.0, 1.0], &id_stale));
        r2.committed_epoch = e3;
        wal3.append_txn(
            199,
            mongreldb_core::wal::Op::Put {
                table_id: 1,
                rows: bincode::serialize(&vec![r2]).unwrap(),
            },
        )
        .unwrap();
        wal3.append_txn(
            199,
            mongreldb_core::wal::Op::TxnCommit {
                epoch: e3.0,
                added_runs: Vec::new(),
            },
        )
        .unwrap();
        wal3.sync().unwrap();
        drop(wal3);

        let post = Table::open(tdir.path()).unwrap();
        assert_eq!(
            post.ann_index(3).unwrap().semantic_identity(),
            Some(&id_stale),
            "(d) post-truncate table must accept fresh semantic identity"
        );
        assert!(post.ann_index(3).unwrap().contains_row(RowId(2)));
    }

    // (e) `Table::open_in` prunes dropped ANN column identities when `schema.json`
    //     drops the ANN index before `persist_manifest` (simulated by rewriting
    //     manifest with stale identity after drop_index + reopen).
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("gen_drop", schema()).unwrap();
        let tid = db.table("gen_drop").unwrap().lock().table_id();
        let p1 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(10, 10, gen_val(vec![1.0, 0.0], &id_v1))])
                .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        db.checkpoint().unwrap();
        // Drop the ANN index, delete RowId(10), insert RowId(20) with `id_stale`.
        db.drop_index("gen_drop", "ann_emb").unwrap();
        let d2 = StagedTxnWrite::Delete {
            table_id: tid,
            row_ids: vec![10],
        }
        .encode()
        .unwrap();
        let p3 = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![make_row(20, 20, gen_val(vec![0.0, 1.0], &id_stale))])
                .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[d2, p3],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        db.checkpoint().unwrap();
        drop(db);

        // Simulate crash between schema drop and manifest persist by injecting
        // stale `id_v1` back into `_mf` for column 3 while schema has no ANN!
        let tdir = dir.path().join("tables").join(tid.to_string());
        let mut mf = mongreldb_core::manifest::read(&tdir, None).unwrap();
        mf.ann_semantic_identities.insert(3, id_v1.clone());
        mongreldb_core::manifest::write_atomic(&tdir, &mut mf, None).unwrap();

        let reopened = Database::open(dir.path()).unwrap();
        reopened
            .create_index(
                "gen_drop",
                IndexDef {
                    name: "ann_emb_fresh".into(),
                    column_id: 3,
                    kind: IndexKind::Ann,
                    predicate: None,
                    options: IndexOptions {
                        ann: Some(AnnOptions {
                            quantization: AnnQuantization::Dense,
                            ..AnnOptions::default()
                        }),
                        ..IndexOptions::default()
                    },
                },
            )
            .unwrap();
        let tbl = reopened.table("gen_drop").unwrap();
        let guard = tbl.lock();
        let ann = guard.ann_index(3).unwrap();
        assert_eq!(
            ann.semantic_identity(),
            Some(&id_stale),
            "(e) Table::open_in must prune stale dropped-ANN manifest identity so fresh CREATE INDEX binds id_stale"
        );
        assert!(ann.contains_row(RowId(20)));
    }
}
