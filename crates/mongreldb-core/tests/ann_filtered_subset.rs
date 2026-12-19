//! Selective filtered ANN must exact-score a small candidate subset instead of
//! widening HNSW until a full-graph scan.

use mongreldb_core::query::{
    AiExecutionContext, Condition, Fusion, NamedRetriever, Retriever, SearchRequest,
};
use mongreldb_core::schema::{
    AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema,
    TypeId,
};
use mongreldb_core::security::CandidateAuthorization;
use mongreldb_core::{
    MongrelError, PolicyCommand, Principal, RowPolicy, SecurityCatalog, SecurityExpr, Table, Value,
};
use std::collections::HashSet;
use std::time::{Duration, Instant};
use tempfile::tempdir;

const DIM: usize = 384;
const ROWS: i64 = 20_000;
const FILTER_MOD: i64 = 167; // 120 matches in 20_000 rows

fn schema() -> Schema {
    schema_with(DIM, AnnQuantization::Dense, false)
}

fn schema_with(dim: usize, quantization: AnnQuantization, clustered: bool) -> Schema {
    Schema {
        schema_id: 1,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "embedding".into(),
                ty: TypeId::Embedding { dim: dim as u32 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "bucket".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "created_at".into(),
                ty: TypeId::TimestampNanos,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "ann".into(),
                column_id: 2,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        quantization,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
            IndexDef {
                name: "bucket".into(),
                column_id: 3,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: Default::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered,
    }
}

fn embedding(id: i64, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|i| (((id as usize + 1) * (i + 3)) % 97) as f32 / 97.0)
        .collect()
}

fn cosine_distance(query: &[f32], vector: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut qn = 0.0f64;
    let mut vn = 0.0f64;
    for (q, v) in query.iter().zip(vector.iter()) {
        let q = f64::from(*q);
        let v = f64::from(*v);
        dot += q * v;
        qn += q * q;
        vn += v * v;
    }
    if qn == 0.0 || vn == 0.0 {
        return 1.0;
    }
    (1.0 - (dot / (qn.sqrt() * vn.sqrt()))) as f32
}

fn seed(table: &mut Table, rows: i64, dim: usize) {
    let batch: Vec<_> = (1..=rows)
        .map(|id| {
            vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(embedding(id, dim))),
                (3, Value::Int64(id % FILTER_MOD)),
                (4, Value::Int64(1_700_000_000_000_000_000)),
            ]
        })
        .collect();
    table.bulk_load(batch).unwrap();
}

fn filtered_request(k: usize, limit: usize, dim: usize) -> SearchRequest {
    SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 3,
            value: Value::Int64(1).encode_key(),
        }],
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 2,
                query: embedding(1, dim),
                k,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit,
        projection: Some(vec![1, 3]),
    }
}

fn oracle(rows: i64, query: &[f32], dim: usize) -> Vec<(i64, f32)> {
    let mut scored: Vec<_> = (1..=rows)
        .filter(|id| id % FILTER_MOD == 1)
        .map(|id| (id, cosine_distance(query, &embedding(id, dim))))
        .collect();
    scored.sort_by(|left, right| {
        left.1
            .total_cmp(&right.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    scored
}

fn hit_ids(hits: &[mongreldb_core::query::SearchHit]) -> Vec<i64> {
    hits.iter()
        .map(|hit| match hit.cells.iter().find(|(id, _)| *id == 1) {
            Some((_, Value::Int64(id))) => *id,
            other => panic!("missing id cell: {other:?}"),
        })
        .collect()
}

#[test]
fn ann_filtered_subset_smaller_than_k_no_full_scan_and_exact_recall() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), schema(), 1).unwrap();
    seed(&mut table, ROWS, DIM);
    table.force_flush().unwrap();
    let request = filtered_request(200, 200, DIM);
    let _ = table.search(&request).unwrap();
    let started = Instant::now();
    let (hits, trace) = mongreldb_core::trace::QueryTrace::capture(|| table.search(&request));
    let hits = hits.unwrap();
    let elapsed = started.elapsed();
    let expected = oracle(ROWS, &embedding(1, DIM), DIM);
    assert_eq!(expected.len(), 120);
    assert_eq!(hits.len(), expected.len());
    assert_eq!(
        hit_ids(&hits),
        expected.iter().map(|(id, _)| *id).collect::<Vec<_>>()
    );
    assert!(!trace.ann_candidate_cap_hit);
    assert!(!trace.candidate_cap_hit);
    // Exact subset scoring considers only the filtered rows. A widened HNSW
    // walk or a full-index scan would record a larger candidate set.
    assert_eq!(trace.unique_candidates, expected.len());
    assert_eq!(trace.raw_candidates, expected.len());
    // Debug CI runners have measured just under 6 ms for this query. Keep a
    // coarse ceiling that still fails the multi-second widening storm.
    assert!(
        elapsed < Duration::from_millis(50),
        "selective filtered ANN took {elapsed:?}"
    );
}

#[test]
fn ann_filtered_subset_enforces_rls_tombstones_and_ttl() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(16, AnnQuantization::Dense, false),
        1,
    )
    .unwrap();
    seed(&mut table, 400, 16);
    let deleted = table
        .query(&mongreldb_core::query::Query::pk(
            Value::Int64(1).encode_key(),
        ))
        .unwrap()[0]
        .row_id;
    table.delete(deleted).unwrap();
    table.commit().unwrap();

    let snap = table.snapshot();
    table
        .put(vec![
            (1, Value::Int64(401)),
            (2, Value::Embedding(embedding(401, 16))),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let historical = table
        .search_at_with_candidate_authorization_and_context(
            &filtered_request(50, 50, 16),
            snap,
            None,
            None,
        )
        .unwrap();
    assert!(historical.iter().all(|hit| hit.row_id != deleted));
    assert!(hit_ids(&historical).iter().all(|id| *id <= 400 && *id != 1));

    let security = SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "even_ids".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqValue {
                column: 1,
                value: Value::Int64(168),
            }),
            with_check: None,
        }],
        masks: Vec::new(),
    };
    let principal = Principal {
        user_id: 0,
        created_epoch: 0,
        username: "tenant".into(),
        is_admin: false,
        roles: Vec::new(),
        permissions: Vec::new(),
    };
    let authorization = CandidateAuthorization {
        table: "docs",
        security: &security,
        principal: &principal,
    };
    let (hits, trace) = mongreldb_core::trace::QueryTrace::capture(|| {
        table.search_at_with_candidate_authorization_and_context(
            &filtered_request(50, 50, 16),
            table.snapshot(),
            Some(&authorization),
            None,
        )
    });
    let hits = hits.unwrap();
    assert_eq!(hit_ids(&hits), vec![168]);
    assert!(trace.authorization_rejected > 0);

    table.set_ttl("created_at", 1).unwrap();
    let expired = table.search(&filtered_request(50, 50, 16)).unwrap();
    assert!(expired.is_empty(), "TTL of 1ns must hide the seeded rows");
}

#[test]
fn ann_filtered_subset_respects_ai_execution_context_budget() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(16, AnnQuantization::Dense, false),
        1,
    )
    .unwrap();
    seed(&mut table, 400, 16);
    let allowed: HashSet<_> = table
        .query(
            &mongreldb_core::query::Query::new().and(Condition::BitmapEq {
                column_id: 3,
                value: Value::Int64(1).encode_key(),
            }),
        )
        .unwrap()
        .into_iter()
        .map(|row| row.row_id)
        .collect();
    assert!(allowed.len() >= 3);
    // Materialization and eligibility each charge one unit per candidate.
    // Leave enough budget for those passes, then require subset scoring to
    // fail closed instead of exhausting the budget during eligibility.
    let eligibility_work = allowed.len().saturating_mul(2);
    let budget = eligibility_work + 1;
    let context = AiExecutionContext::with_limits(Duration::from_secs(30), budget, 1_000);
    let err = table
        .retrieve_at_with_allowed_and_context(
            &Retriever::Ann {
                column_id: 2,
                query: embedding(1, 16),
                k: 50,
            },
            table.snapshot(),
            Some(&allowed),
            Some(&context),
        )
        .unwrap_err();
    assert!(matches!(err, MongrelError::WorkBudgetExceeded));
    assert!(
        context.consumed_work() > eligibility_work,
        "subset scoring must charge work after eligibility, consumed={}",
        context.consumed_work()
    );
}

#[test]
fn search_hard_filter_range_charges_ai_work_before_empty_intersection() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(16, AnnQuantization::Dense, false),
        1,
    )
    .unwrap();
    seed(&mut table, 400, 16);
    table.force_flush().unwrap();
    let mut request = filtered_request(10, 10, 16);
    request.must = vec![
        Condition::Range {
            column_id: 3,
            lo: i64::MIN,
            hi: i64::MAX,
        },
        Condition::BitmapEq {
            column_id: 3,
            value: Value::Int64(999).encode_key(),
        },
    ];
    let context = AiExecutionContext::with_limits(Duration::from_secs(30), 8, 1_000);
    let err = table
        .search_at_with_allowed_and_context(&request, table.snapshot(), None, Some(&context))
        .unwrap_err();
    assert!(matches!(err, MongrelError::WorkBudgetExceeded));
}

#[test]
fn clustered_historical_bitmap_filter_uses_snapshot_membership() {
    let dir = tempdir().unwrap();
    let mut table =
        Table::create(dir.path(), schema_with(16, AnnQuantization::Dense, true), 1).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(embedding(1, 16))),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let snap = table.snapshot();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(embedding(2, 16))),
            (3, Value::Int64(2)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();

    let historical_a = table
        .search_at_with_candidate_authorization_and_context(
            &filtered_request(5, 5, 16),
            snap,
            None,
            None,
        )
        .unwrap();
    assert_eq!(hit_ids(&historical_a), vec![1]);

    let mut bucket_b = filtered_request(5, 5, 16);
    bucket_b.must = vec![Condition::BitmapEq {
        column_id: 3,
        value: Value::Int64(2).encode_key(),
    }];
    let historical_b = table
        .search_at_with_candidate_authorization_and_context(&bucket_b, snap, None, None)
        .unwrap();
    assert!(historical_b.is_empty());
    let current_b = table.search(&bucket_b).unwrap();
    assert_eq!(hit_ids(&current_b), vec![1]);
}

#[test]
fn historical_bitmap_filter_keeps_row_after_same_key_update() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(16, AnnQuantization::Dense, false),
        1,
    )
    .unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(embedding(1, 16))),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let snap = table.snapshot();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(embedding(9, 16))),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let historical = table
        .search_at_with_candidate_authorization_and_context(
            &filtered_request(5, 5, 16),
            snap,
            None,
            None,
        )
        .unwrap();
    assert_eq!(hit_ids(&historical), vec![1]);
}

#[test]
fn ann_filtered_subset_respects_candidate_cap() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(16, AnnQuantization::Dense, false),
        1,
    )
    .unwrap();
    seed(&mut table, 400, 16);
    let allowed: HashSet<_> = table
        .query(
            &mongreldb_core::query::Query::new().and(Condition::BitmapEq {
                column_id: 3,
                value: Value::Int64(1).encode_key(),
            }),
        )
        .unwrap()
        .into_iter()
        .map(|row| row.row_id)
        .collect();
    assert!(allowed.len() >= 3);
    let context = AiExecutionContext::with_limits(Duration::from_secs(30), usize::MAX, 1);
    let (hits, trace) = mongreldb_core::trace::QueryTrace::capture(|| {
        table.retrieve_at_with_allowed_and_context(
            &Retriever::Ann {
                column_id: 2,
                query: embedding(1, 16),
                k: 3,
            },
            table.snapshot(),
            Some(&allowed),
            Some(&context),
        )
    });
    let hits = hits.unwrap();
    assert_eq!(hits.len(), 1);
    assert!(trace.candidate_cap_hit);
}

#[test]
fn ann_filtered_subset_base_plus_delta_updates() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(16, AnnQuantization::Dense, false),
        1,
    )
    .unwrap();
    seed(&mut table, 400, 16);
    table.flush().unwrap();
    let query = vec![0.25; 16];
    let mut request = filtered_request(50, 50, 16);
    request.retrievers[0].retriever = Retriever::Ann {
        column_id: 2,
        query: query.clone(),
        k: 50,
    };
    let before = table.search(&request).unwrap();
    let last_id = match before.last().unwrap().cells.iter().find(|(id, _)| *id == 1) {
        Some((_, Value::Int64(id))) => *id,
        other => panic!("missing id: {other:?}"),
    };
    table
        .put(vec![
            (1, Value::Int64(last_id)),
            (2, Value::Embedding(query.clone())),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let after = table.search(&request).unwrap();
    let first_id = match after[0].cells.iter().find(|(id, _)| *id == 1) {
        Some((_, Value::Int64(id))) => *id,
        other => panic!("missing id: {other:?}"),
    };
    assert_eq!(first_id, last_id);
    assert_eq!(
        after
            .iter()
            .filter(|hit| hit.row_id == after[0].row_id)
            .count(),
        1
    );
}

#[test]
fn ann_filtered_subset_clustered_delta_keeps_same_row_id() {
    let dir = tempdir().unwrap();
    let mut table =
        Table::create(dir.path(), schema_with(16, AnnQuantization::Dense, true), 1).unwrap();
    for id in 1..=400 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(embedding(id, 16))),
                (3, Value::Int64(id % FILTER_MOD)),
                (4, Value::Int64(1_700_000_000_000_000_000)),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    table.flush().unwrap();
    let query = embedding(1, 16);
    let mut request = filtered_request(50, 50, 16);
    request.retrievers[0].retriever = Retriever::Ann {
        column_id: 2,
        query: query.clone(),
        k: 50,
    };
    let before = table.search(&request).unwrap();
    let target = before.last().unwrap().row_id;
    let target_id = match before.last().unwrap().cells.iter().find(|(id, _)| *id == 1) {
        Some((_, Value::Int64(id))) => *id,
        other => panic!("missing id: {other:?}"),
    };
    table
        .put(vec![
            (1, Value::Int64(target_id)),
            (2, Value::Embedding(vec![0.01; 16])),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let after = table.search(&request).unwrap();
    let updated = after.iter().find(|hit| hit.row_id == target);
    assert!(
        updated.is_some(),
        "clustered replacement must keep the same RowId"
    );
    assert_eq!(
        after.iter().filter(|hit| hit.row_id == target).count(),
        1,
        "stale and fresh vectors must not both appear"
    );
}

#[test]
fn ann_filtered_subset_historical_snapshot_keeps_visible_vectors() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(16, AnnQuantization::Dense, false),
        1,
    )
    .unwrap();
    seed(&mut table, 400, 16);
    table.flush().unwrap();
    let request = filtered_request(50, 50, 16);
    let before = hit_ids(&table.search(&request).unwrap());
    let snap = table.snapshot();
    table
        .put(vec![
            (1, Value::Int64(401)),
            (2, Value::Embedding(embedding(401, 16))),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let historical = table
        .search_at_with_candidate_authorization_and_context(&request, snap, None, None)
        .unwrap();
    assert_eq!(hit_ids(&historical), before);
    assert!(!hit_ids(&historical).contains(&401));
}

#[test]
fn ann_filtered_subset_clustered_historical_scores_visible_embedding() {
    let dir = tempdir().unwrap();
    let mut table =
        Table::create(dir.path(), schema_with(16, AnnQuantization::Dense, true), 1).unwrap();
    for id in 1..=400 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(embedding(id, 16))),
                (3, Value::Int64(id % FILTER_MOD)),
                (4, Value::Int64(1_700_000_000_000_000_000)),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    table.flush().unwrap();
    let request = filtered_request(50, 50, 16);
    let before = hit_ids(&table.search(&request).unwrap());
    let snap = table.snapshot();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(vec![9.0; 16])),
            (3, Value::Int64(1)),
            (4, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let historical = table
        .search_at_with_candidate_authorization_and_context(&request, snap, None, None)
        .unwrap();
    assert_eq!(hit_ids(&historical), before);
}

#[test]
fn ann_filtered_subset_product_quantization_scores_exact_subset() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(
        dir.path(),
        schema_with(
            16,
            AnnQuantization::Product {
                num_subvectors: 4,
                bits: 8,
            },
            false,
        ),
        1,
    )
    .unwrap();
    seed(&mut table, 400, 16);
    table.flush().unwrap();
    let hits = table.search(&filtered_request(50, 50, 16)).unwrap();
    let expected = oracle(400, &embedding(1, 16), 16);
    assert_eq!(
        hit_ids(&hits),
        expected.iter().map(|(id, _)| *id).collect::<Vec<_>>()
    );
}
