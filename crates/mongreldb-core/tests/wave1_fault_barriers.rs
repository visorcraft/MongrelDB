//! Wave 1 deterministic barrier & fault-injection regression gates:
//! - P2-02: In-flight `security_version` revocation, RLS tightening, and retry
//!   exhaustion (`Conflict`) during scored retrieval.
//! - P2-04: Interrupted 8-base persisted FM checkpoint collapse + WAL replay +
//!   `Database::check()` parity.
//! - P2-06: Genuine 24-thread simultaneous cold miss on the exact same `.sr`
//!   page via `sorted_run.page_miss` barrier.
//! - P2-08: Cancellation & deadline expiration *inside* streaming exact
//!   fallback and *inside* batched RLS, concurrent `add_column` / `drop_table`
//!   during scored generation acquisition, and P0.7 vanishing hydration row
//!   progress on both hybrid and single-retriever trimmed windows.
//!
//! `mongreldb_fault` is process-global, so every test serializes on
//! `TEST_LOCK` and disarms via `ScopedGuard`.

use mongreldb_core::database::StagedTxnWrite;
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
use mongreldb_core::trace::QueryTrace;
use mongreldb_core::{
    Database, Epoch, ExecutionControl, MongrelError, Permission, Principal, Table, Value,
};
use mongreldb_fault::{Action, ScopedGuard};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;
use tempfile::tempdir;

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn pk_flags() -> ColumnFlags {
    ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
}

fn encode_sparse_pairs(pairs: &[(u32, f32)]) -> Value {
    Value::Bytes(bincode::serialize(&pairs.to_vec()).unwrap())
}

fn hybrid_schema(dim: u32) -> Schema {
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
                name: "vec".into(),
                ty: TypeId::Embedding { dim },
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "sparse".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "body".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 6,
                name: "owner".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "bm_tag".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "ann_vec".into(),
                column_id: 3,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        m: 16,
                        ef_construction: 64,
                        ef_search: 64,
                        quantization: AnnQuantization::Dense,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
            IndexDef {
                name: "sp_vec".into(),
                column_id: 4,
                kind: IndexKind::Sparse,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "fm_body".into(),
                column_id: 5,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    }
}

/// P2-02: Barrier-synchronized in-flight `security_version` revocation,
/// RLS tightening, and retry exhaustion during scored retrieval.
#[test]
fn in_flight_security_version_revocation_and_rls_tightening_fail_closed() {
    let _permit = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempdir().unwrap();
    let db = Arc::new(
        Database::create_with_credentials(dir.path(), "admin", "StrongAdmin!123").unwrap(),
    );
    db.create_table("docs", hybrid_schema(2)).unwrap();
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
    db.transaction(|tx| {
        tx.put(
            "docs",
            vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Embedding(vec![1.0, 0.0])),
                (4, encode_sparse_pairs(&[(1, 1.0)])),
                (5, Value::Bytes(b"bob_secret".to_vec())),
                (6, Value::Bytes(b"bob".to_vec())),
            ],
        )
    })
    .unwrap();

    let allow_bob_rls = SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "owner_match".into(),
            table: "docs".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 6 }),
            with_check: None,
        }],
        masks: Vec::new(),
    };
    db.set_security_catalog(allow_bob_rls.clone()).unwrap();
    let bob = db.authenticate_principal("bob", "StrongBob!123").unwrap();
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 3,
                query: vec![1.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 3,
            query: vec![1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1, 6]),
        limit: 5,
    };

    // Case A: In-flight SELECT revocation right before result publication.
    // Attempt 0 completes retrieval as bob, parks at `before_security_recheck`,
    // admin revokes SELECT from `reader`, reader resumes -> detects
    // `security_version` change -> retries -> fails with `PermissionDenied`
    // and NEVER releases the already-retrieved row!
    {
        let entered = Arc::new(Barrier::new(2));
        let proceed = Arc::new(Barrier::new(2));
        let hits = Arc::new(AtomicUsize::new(0));
        let entered_cb = Arc::clone(&entered);
        let proceed_cb = Arc::clone(&proceed);
        let hits_cb = Arc::clone(&hits);
        let _guard = ScopedGuard::new(
            "scored_read.before_security_recheck",
            Action::Callback(Arc::new(move |_| {
                if hits_cb.fetch_add(1, Ordering::SeqCst) == 0 {
                    entered_cb.wait();
                    proceed_cb.wait();
                }
            })),
        );
        let db_r = Arc::clone(&db);
        let req_r = req.clone();
        let bob_r = bob.clone();
        let reader = std::thread::spawn(move || {
            db_r.search_for_principal_with_context("docs", &req_r, bob_r.as_ref(), None)
        });
        entered.wait();
        db.revoke_permission(
            "reader",
            Permission::Select {
                table: "docs".into(),
            },
        )
        .unwrap();
        proceed.wait();
        let err = reader.join().unwrap().unwrap_err();
        assert!(
            matches!(err, MongrelError::PermissionDenied { .. }),
            "in-flight SELECT revocation must block release with PermissionDenied, got {err:?}"
        );
    }

    // Re-grant SELECT for Case B (in-flight RLS tightening).
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    let bob = db.authenticate_principal("bob", "StrongBob!123").unwrap();
    {
        let entered = Arc::new(Barrier::new(2));
        let proceed = Arc::new(Barrier::new(2));
        let hits = Arc::new(AtomicUsize::new(0));
        let entered_cb = Arc::clone(&entered);
        let proceed_cb = Arc::clone(&proceed);
        let hits_cb = Arc::clone(&hits);
        let _guard = ScopedGuard::new(
            "scored_read.before_security_recheck",
            Action::Callback(Arc::new(move |_| {
                if hits_cb.fetch_add(1, Ordering::SeqCst) == 0 {
                    entered_cb.wait();
                    proceed_cb.wait();
                }
            })),
        );
        let db_r = Arc::clone(&db);
        let req_r = req.clone();
        let bob_r = bob.clone();
        let reader = std::thread::spawn(move || {
            QueryTrace::capture(|| {
                db_r.search_for_principal_with_context("docs", &req_r, bob_r.as_ref(), None)
                    .unwrap()
            })
        });
        entered.wait();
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
        proceed.wait();
        let (rows, trace) = reader.join().unwrap();
        assert!(
            rows.is_empty(),
            "in-flight RLS tightening must prevent releasing pre-change rows"
        );
        assert_eq!(
            trace.authorization_retries, 1,
            "must observe exactly 1 security_version retry"
        );
    }

    // Case C: Security policy mutating on every attempt exhausts RETRIES and
    // fails closed with `MongrelError::Conflict`.
    db.set_security_catalog(allow_bob_rls.clone()).unwrap();
    {
        let db_cb = Arc::clone(&db);
        let cat_cb = allow_bob_rls.clone();
        let _guard = ScopedGuard::new(
            "scored_read.before_security_recheck",
            Action::Callback(Arc::new(move |_| {
                db_cb.set_security_catalog(cat_cb.clone()).unwrap();
            })),
        );
        let err = db
            .search_for_principal_with_context("docs", &req, bob.as_ref(), None)
            .unwrap_err();
        assert!(
            matches!(err, MongrelError::Conflict(_)),
            "continuous security_version churn must fail closed with Conflict, got {err:?}"
        );
    }
}

/// P2-04: Fault-injected interruption during an 8-persisted-base FM checkpoint
/// collapse, followed by WAL mutations, reopen, `Database::check()`, and full
/// query parity!
#[test]
fn interrupted_eight_base_fm_checkpoint_collapse_recovers_with_wal_parity() {
    let _permit = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempdir().unwrap();

    // Seed 8 genuine persisted FM base segments via 8 consecutive
    // write -> checkpoint -> reopen cycles (each checkpoint appends 1 new
    // delta segment on top of the existing persisted segments until all 8
    // `MAX_READ_GENERATION_LAYERS` persisted slots are occupied!).
    for seg in 1..=8i64 {
        let db = if seg == 1 {
            let db = Database::create(dir.path()).unwrap();
            db.create_table("docs", hybrid_schema(2)).unwrap();
            db
        } else {
            Database::open(dir.path()).unwrap()
        };
        db.transaction(|tx| {
            tx.put(
                "docs",
                vec![
                    (1, Value::Int64(seg)),
                    (2, Value::Int64(1)),
                    (3, Value::Embedding(vec![1.0, (seg as f32) * 0.05])),
                    (4, encode_sparse_pairs(&[(1, seg as f32)])),
                    (
                        5,
                        Value::Bytes(format!("base_seg_{seg}_collapse_tok").into_bytes()),
                    ),
                    (6, Value::Bytes(b"u".to_vec())),
                ],
            )
        })
        .unwrap();
        db.checkpoint().unwrap();
    }

    // Reopen lazily (8 persisted FM segments) and append 12 delta rows across
    // read-generation seals so the next checkpoint MUST execute the 8-base FM
    // collapse branch.
    let db = Database::open(dir.path()).unwrap();
    assert_eq!(
        db.table("docs").unwrap().lock().fm_persisted_layer_count(5),
        8,
        "reopened table must hold 8 lazy persisted FM segments before collapse"
    );
    for i in 1..=12i64 {
        db.transaction(|tx| {
            tx.put(
                "docs",
                vec![
                    (1, Value::Int64(100 + i)),
                    (2, Value::Int64(1)),
                    (3, Value::Embedding(vec![0.0, 1.0])),
                    (4, encode_sparse_pairs(&[(2, i as f32)])),
                    (
                        5,
                        Value::Bytes(format!("delta_{i:02}_collapse_tok").into_bytes()),
                    ),
                    (6, Value::Bytes(b"u".to_vec())),
                ],
            )
        })
        .unwrap();
        let _ = db
            .table("docs")
            .unwrap()
            .lock()
            .publish_read_generation()
            .unwrap();
    }

    // P2-04: Interrupt AFTER all 8 persisted FM bases actually enter the
    // collapse branch, decode, build the collapsed segment, and serialize into
    // the temporary v8 checkpoint file (BEFORE atomic rename!).
    {
        let collapse_entered = Arc::new(AtomicUsize::new(0));
        let ce = Arc::clone(&collapse_entered);
        let _collapse_guard = ScopedGuard::new(
            "fm.checkpoint_collapse.after_decode",
            Action::Callback(Arc::new(move |_| {
                ce.fetch_add(1, Ordering::SeqCst);
            })),
        );
        let _write_fail_guard = ScopedGuard::new("global_idx.v8.after_fm_segments", Action::Fail);
        db.checkpoint().unwrap();
        assert_eq!(
            collapse_entered.load(Ordering::SeqCst),
            1,
            "8-base FM collapse branch must actually execute during checkpoint"
        );
        assert_eq!(mongreldb_fault::hits("global_idx.v8.after_fm_segments"), 1);
    }

    // Append 5 more committed WAL mutations AFTER the interrupted checkpoint
    // and close without checkpointing -> exercises reopen + rebuild/WAL replay.
    for i in 1..=5i64 {
        db.transaction(|tx| {
            tx.put(
                "docs",
                vec![
                    (1, Value::Int64(200 + i)),
                    (2, Value::Int64(1)),
                    (3, Value::Embedding(vec![1.0, 1.0])),
                    (4, encode_sparse_pairs(&[(3, i as f32)])),
                    (
                        5,
                        Value::Bytes(format!("post_fault_wal_{i}_collapse_tok").into_bytes()),
                    ),
                    (6, Value::Bytes(b"u".to_vec())),
                ],
            )
        })
        .unwrap();
    }
    drop(db);

    // Reopen cleanly, run full `Database::check()`, and verify zero errors
    // (only the expected stale-checkpoint warning because
    // `global_idx.v8.after_fm_segments` aborted checkpoint finalization mid-
    // serialization while the run persisted) and 100% FM parity across all
    // 8 + 12 + 5 = 25 rows.
    let reopened = Database::open(dir.path()).unwrap();
    let issues = reopened.check();
    assert!(
        issues.iter().all(|i| i.severity != "error"),
        "check() after interrupted 8-base FM checkpoint must report zero errors: {issues:?}"
    );
    let fm_rows = reopened
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 5,
                pattern: b"_collapse_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    let expected_ids: Vec<i64> = (1..=8).chain(101..=112).chain(201..=205).collect();
    let mut recovered_ids: Vec<i64> = fm_rows
        .iter()
        .map(|row| match row.columns.get(&1) {
            Some(Value::Int64(id)) => *id,
            other => panic!("expected Int64 id, got {other:?}"),
        })
        .collect();
    recovered_ids.sort_unstable();
    assert_eq!(recovered_ids, expected_ids);

    // Now run a clean un-faulted checkpoint, reopen, and re-verify exact set.
    reopened.checkpoint().unwrap();
    drop(reopened);
    let reopened2 = Database::open(dir.path()).unwrap();
    assert!(reopened2.check().is_empty());
    let fm_rows2 = reopened2
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 5,
                pattern: b"_collapse_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    let mut recovered_ids2: Vec<i64> = fm_rows2
        .iter()
        .map(|row| match row.columns.get(&1) {
            Some(Value::Int64(id)) => *id,
            other => panic!("expected Int64 id, got {other:?}"),
        })
        .collect();
    recovered_ids2.sort_unstable();
    assert_eq!(recovered_ids2, expected_ids);
}

/// P2-06: Genuine 24-thread simultaneous cold miss on the exact same `.sr`
/// page via `sorted_run.page_miss` barrier.
#[test]
fn twenty_four_threads_simultaneous_same_page_miss_barrier() {
    let _permit = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", hybrid_schema(16)).unwrap();
    let rows: Vec<Vec<(u16, Value)>> = (1..=32i64)
        .map(|i| {
            let mut v = vec![0.0f32; 16];
            v[(i as usize) % 16] = 1.0;
            vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Embedding(v)),
                (4, encode_sparse_pairs(&[(1, i as f32)])),
                (
                    5,
                    Value::Bytes(format!("page_miss_row_{i:02}").into_bytes()),
                ),
                (6, Value::Bytes(b"u".to_vec())),
            ]
        })
        .collect();
    db.transaction(|tx| {
        for row in rows {
            tx.put("docs", row)?;
        }
        Ok(())
    })
    .unwrap();
    db.checkpoint().unwrap();
    drop(db);

    let db = Arc::new(Database::open(dir.path()).unwrap());
    assert_eq!(
        db.table("docs").unwrap().lock().page_cache_len(),
        0,
        "reopen from valid v8 checkpoint must leave page_cache genuinely cold"
    );
    // Sync all 24 threads right inside `sorted_run.page_miss` on their very
    // first cold page miss (the exact same single page of the 32-row run!).
    let miss_barrier = Arc::new(Barrier::new(24));
    let miss_count = Arc::new(AtomicUsize::new(0));
    let mb = Arc::clone(&miss_barrier);
    let mc = Arc::clone(&miss_count);
    let _guard = ScopedGuard::new(
        "sorted_run.page_miss",
        Action::Callback(Arc::new(move |_| {
            let prev = mc.fetch_add(1, Ordering::SeqCst);
            if prev < 24 {
                mb.wait();
            }
        })),
    );

    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 4,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1, 3, 5]),
        limit: 5,
    };
    let mut handles = Vec::with_capacity(24);
    for _ in 0..24 {
        let db_r = Arc::clone(&db);
        let req_r = req.clone();
        handles.push(std::thread::spawn(move || {
            let (hits, trace) =
                QueryTrace::capture(|| db_r.search_for_current_principal("docs", &req_r).unwrap());
            assert_eq!(hits.len(), 5);
            let rows = hits
                .into_iter()
                .map(|h| (h.cells[0].1.clone(), h.cells[2].1.clone()))
                .collect::<Vec<_>>();
            (rows, trace.first_page_miss)
        }));
    }
    let (first_rows, first_miss) = handles.remove(0).join().unwrap();
    let expected_miss = first_miss.expect("each cold thread must observe a sorted-run page miss");
    assert_eq!(
        expected_miss.2, 0,
        "cold 32-row run miss must hit page_seq 0"
    );
    for handle in handles {
        let (rows, miss) = handle.join().unwrap();
        assert_eq!(rows, first_rows);
        assert_eq!(
            miss,
            Some(expected_miss),
            "all 24 threads must collide on the exact same (run_id, column_id, page_seq)"
        );
    }
    assert!(
        miss_count.load(Ordering::SeqCst) >= 24,
        "all 24 threads must have entered the cold same-page miss barrier simultaneously"
    );
}

/// P2-08: Deterministic cancellation & deadline expiration *inside* streaming
/// exact fallback and *inside* batched RLS, concurrent `add_column` /
/// `drop_table` during generation acquisition, AND P0.7 vanishing hydration
/// row progress!
#[test]
fn cancellation_inside_streaming_fallback_rls_ddl_and_vanishing_hydration() {
    let _permit = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Build a 33+33 absorbing component table to deterministically enter
    // `streaming_exact_ann_fallback`.
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), hybrid_schema(2), 1).unwrap();
    for i in 1..=33i64 {
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Embedding(vec![1.0, 0.0])),
                (4, encode_sparse_pairs(&[(1, i as f32)])),
                (5, Value::Bytes(format!("a_{i}").into_bytes())),
                (6, Value::Bytes(b"bob".to_vec())),
            ])
            .unwrap();
    }
    for i in 34..=66i64 {
        table
            .put(vec![
                (1, Value::Int64(i)),
                (2, Value::Int64(1)),
                (3, Value::Embedding(vec![0.0, 1.0])),
                (4, encode_sparse_pairs(&[(1, i as f32)])),
                (5, Value::Bytes(format!("b_{i}").into_bytes())),
                (6, Value::Bytes(b"alice".to_vec())),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    // Install a legacy pre-P2.1 trapped 33+33 checkpoint so ordinary HNSW
    // widening deterministically hits the 33-node plateau and enters
    // `streaming_exact_ann_fallback` (since Wave 3 P2.1 eliminates absorbing
    // sinks on freshly built graphs).
    {
        let schema = table.schema().clone();
        table.force_flush().unwrap();
        drop(table);
        let mut loaded = mongreldb_core::global_idx::read(dir.path(), 1, &schema, None)
            .unwrap()
            .expect("checkpoint after force_flush");
        let mut vectors = Vec::with_capacity(66);
        let mut row_ids = Vec::with_capacity(66);
        let mut graph: Vec<Vec<Vec<usize>>> = Vec::with_capacity(66);
        for i in 0..33usize {
            vectors.push(vec![1.0f32, 0.0]);
            row_ids.push((i + 1) as u64);
            let l0: Vec<usize> = (0..33).filter(|&j| j != i).collect();
            if i == 0 {
                graph.push(vec![l0, vec![33]]);
            } else {
                graph.push(vec![l0]);
            }
        }
        for i in 33..66usize {
            vectors.push(vec![0.0f32, 1.0]);
            row_ids.push((i + 1) as u64);
            let l0: Vec<usize> = (33..66).filter(|&j| j != i).collect();
            if i == 33 {
                graph.push(vec![l0, vec![]]);
            } else {
                graph.push(vec![l0]);
            }
        }
        let trapped: mongreldb_core::index::hnsw::DenseHnsw =
            serde_json::from_value(serde_json::json!({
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
            .unwrap();
        loaded.ann.insert(
            3,
            mongreldb_core::index::AnnIndex::from_dense_graph(trapped, 64),
        );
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
            dir.path(),
            1,
            schema.schema_id,
            loaded.epoch_built,
            snap,
            None,
        )
        .unwrap();
        table = Table::open(dir.path()).unwrap();
    }
    let snap = table.snapshot();

    let fallback_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 3,
                query: vec![0.0, 1.0],
                k: 50,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 50,
    };

    // 1. Cancel *inside* `streaming_exact_ann_fallback` (after ordinary widening
    //    has detected the 33-node plateau and entered the streaming loop!).
    {
        let control = ExecutionControl::new(None);
        let ctx = AiExecutionContext::with_control(control.clone(), usize::MAX, 1000);
        let ctx_cancel = ctx.clone();
        let _guard = ScopedGuard::new(
            "ann.streaming_fallback.pass",
            Action::Callback(Arc::new(move |_| {
                ctx_cancel.cancel();
            })),
        );
        let (res, trace) = QueryTrace::capture(|| {
            table.search_at_with_candidate_authorization_and_context(
                &fallback_req,
                snap,
                None,
                Some(&ctx),
            )
        });
        assert!(
            matches!(res, Err(MongrelError::Cancelled)),
            "cancellation inside streaming fallback must return Cancelled, got {res:?}"
        );
        assert_eq!(mongreldb_fault::hits("ann.streaming_fallback.pass"), 1);
        assert_eq!(trace.ann_exact_fallback_invocations, 0);
    }

    // 2. Deadline expiration *inside* `streaming_exact_ann_fallback` without a
    //    short-timeout race: give 250ms to reach the hook deterministically,
    //    then wait inside the callback until `control.checkpoint()` observes
    //    the deadline has elapsed.
    {
        let control = ExecutionControl::with_timeout(Duration::from_millis(250));
        let control_cb = control.clone();
        let entered = Arc::new(AtomicBool::new(false));
        let entered_cb = Arc::clone(&entered);
        let ctx = AiExecutionContext::with_control(control, usize::MAX, 1000);
        let _guard = ScopedGuard::new(
            "ann.streaming_fallback.pass",
            Action::Callback(Arc::new(move |_| {
                entered_cb.store(true, Ordering::SeqCst);
                while control_cb.checkpoint().is_ok() {
                    std::thread::sleep(Duration::from_millis(5));
                }
            })),
        );
        let res = table.search_at_with_candidate_authorization_and_context(
            &fallback_req,
            snap,
            None,
            Some(&ctx),
        );
        assert!(
            entered.load(Ordering::SeqCst),
            "worker must enter streaming fallback before deadline expires"
        );
        assert!(
            matches!(res, Err(MongrelError::DeadlineExceeded)),
            "deadline inside streaming fallback must return DeadlineExceeded, got {res:?}"
        );
        assert_eq!(mongreldb_fault::hits("ann.streaming_fallback.pass"), 1);
    }

    // 3. Cancellation *inside* batched RLS evaluation.
    {
        let security = SecurityCatalog {
            rls_tables: vec!["docs".into()],
            policies: vec![RowPolicy {
                name: "alice_only".into(),
                table: "docs".into(),
                command: PolicyCommand::Select,
                subjects: vec!["public".into()],
                permissive: true,
                using: Some(SecurityExpr::ColumnEqCurrentUser { column: 6 }),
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
        let control = ExecutionControl::new(None);
        let ctx = AiExecutionContext::with_control(control, usize::MAX, 1000);
        let ctx_cancel = ctx.clone();
        let _guard = ScopedGuard::new(
            "ann.validate_batch.before_rls",
            Action::Callback(Arc::new(move |_| {
                ctx_cancel.cancel();
            })),
        );
        let res = table.search_at_with_candidate_authorization_and_context(
            &fallback_req,
            snap,
            Some(&auth),
            Some(&ctx),
        );
        assert!(
            matches!(res, Err(MongrelError::Cancelled)),
            "cancellation inside batched RLS must return Cancelled, got {res:?}"
        );
        assert!(mongreldb_fault::hits("ann.validate_batch.before_rls") >= 1);
    }

    // 4. P0.7 vanishing hydration row loop progress for BOTH hybrid AND
    //    single-retriever trimmed windows (`window_size = needed`).
    {
        let hybrid_req = SearchRequest {
            must: Vec::new(),
            retrievers: vec![
                NamedRetriever {
                    name: "ann".into(),
                    weight: 1.0,
                    retriever: Retriever::Ann {
                        column_id: 3,
                        query: vec![0.0, 1.0],
                        k: 20,
                    },
                },
                NamedRetriever {
                    name: "sparse".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 4,
                        query: vec![(1, 1.0)],
                        k: 20,
                    },
                },
            ],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: Some(Rerank::ExactVector {
                embedding_column: 3,
                query: vec![0.0, 1.0],
                metric: VectorMetric::Cosine,
                candidate_limit: 20,
                weight: 1.0,
            }),
            projection: Some(vec![1]),
            limit: 5,
        };
        let _guard = ScopedGuard::limited("hydrate.drop_first_row", Action::Fail, 1);
        let (hits, trace) = QueryTrace::capture(|| table.search(&hybrid_req).unwrap());
        assert_eq!(
            hits.len(),
            5,
            "hybrid trimmed hydration must fetch replacement row when slot 0 vanishes"
        );
        assert_eq!(
            trace.projection_rows, 6,
            "expected 5 rows in window 1 (1 vanished) + 1 replacement row in window 2"
        );
        for pair in hits.windows(2) {
            assert!(pair[0].final_score >= pair[1].final_score);
        }
    }
    {
        let single_req = SearchRequest {
            must: Vec::new(),
            retrievers: vec![NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 3,
                    query: vec![0.0, 1.0],
                    k: 20,
                },
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            projection: Some(vec![1]),
            limit: 5,
        };
        let _guard = ScopedGuard::limited("hydrate.drop_first_row", Action::Fail, 1);
        let (hits, trace) = QueryTrace::capture(|| table.search(&single_req).unwrap());
        assert_eq!(
            hits.len(),
            5,
            "single-retriever trimmed hydration must fetch replacement row when slot 0 vanishes"
        );
        assert_eq!(trace.projection_rows, 6);
        for pair in hits.windows(2) {
            assert!(pair[0].final_score >= pair[1].final_score);
        }
    }

    // 5. Concurrent `add_column` and `drop_table` barrier during scored
    //    generation acquisition (P2-08).
    let ddl_dir = tempdir().unwrap();
    let ddl_db = Arc::new(Database::create(ddl_dir.path()).unwrap());
    ddl_db.create_table("docs", hybrid_schema(2)).unwrap();
    ddl_db
        .transaction(|tx| {
            tx.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Int64(1)),
                    (3, Value::Embedding(vec![1.0, 0.0])),
                    (4, encode_sparse_pairs(&[(1, 1.0)])),
                    (5, Value::Bytes(b"pinned_doc".to_vec())),
                    (6, Value::Bytes(b"u".to_vec())),
                ],
            )
        })
        .unwrap();
    let ddl_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 3,
                query: vec![1.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1, 5]),
        limit: 5,
    };
    // 5a. Park reader right AFTER acquiring its pinned generation, run
    //     `add_column` concurrently on the main thread, then release reader.
    {
        let entered = Arc::new(Barrier::new(2));
        let proceed = Arc::new(Barrier::new(2));
        let entered_cb = Arc::clone(&entered);
        let proceed_cb = Arc::clone(&proceed);
        let _guard = ScopedGuard::new(
            "scored_read.after_generation",
            Action::Callback(Arc::new(move |_| {
                entered_cb.wait();
                proceed_cb.wait();
            })),
        );
        let db_r = Arc::clone(&ddl_db);
        let req_r = ddl_req.clone();
        let reader =
            std::thread::spawn(move || db_r.search_for_current_principal("docs", &req_r).unwrap());
        entered.wait();
        ddl_db
            .add_column(
                "docs",
                "extra_col",
                TypeId::Int64,
                ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                None,
            )
            .unwrap();
        proceed.wait();
        let hits = reader.join().unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].cells[0].1, Value::Int64(1));
        assert_eq!(hits[0].cells[1].1, Value::Bytes(b"pinned_doc".to_vec()));
    }
    // 5b. Park reader right AFTER acquiring its pinned generation, run
    //     `drop_table` concurrently on the main thread -> `drop_table` bumps
    //     `security_version`, so the reader retries and fails closed with
    //     `NotFound` without panicking or releasing dropped-table rows!
    {
        let entered = Arc::new(Barrier::new(2));
        let proceed = Arc::new(Barrier::new(2));
        let entered_cb = Arc::clone(&entered);
        let proceed_cb = Arc::clone(&proceed);
        let _guard = ScopedGuard::new(
            "scored_read.after_generation",
            Action::Callback(Arc::new(move |_| {
                entered_cb.wait();
                proceed_cb.wait();
            })),
        );
        let db_r = Arc::clone(&ddl_db);
        let req_r = ddl_req.clone();
        let reader = std::thread::spawn(move || db_r.search_for_current_principal("docs", &req_r));
        entered.wait();
        ddl_db.drop_table("docs").unwrap();
        proceed.wait();
        let res = reader.join().unwrap();
        assert!(
            matches!(res, Err(MongrelError::NotFound(_))),
            "concurrent drop_table during scored read must fail closed cleanly, got {res:?}"
        );
    }
    // Verify subsequent search after drop fails cleanly.
    assert!(
        ddl_db
            .search_for_current_principal("docs", &ddl_req)
            .is_err(),
        "search after drop_table must fail closed"
    );
}

/// P1-01 / P2-05 regression: if a reuse-triggered `rebuild_indexes_from_runs()`
/// fails midway inside `checkpoint_indexes()` AFTER reading flushed `.sr` runs
/// and building local replacement maps, ALL 7 live index families (HOT, Bitmap,
/// ANN, FM, Sparse, MinHash, BM25) MUST remain completely intact instead of
/// being wiped empty while `indexes_complete` stays `true`.
#[test]
fn failed_checkpoint_rebuild_preserves_live_indexes() {
    let _permit = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut full_schema = hybrid_schema(2);
    full_schema.columns.push(ColumnDef {
        id: 7,
        name: "tags".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    full_schema.columns.push(ColumnDef {
        id: 8,
        name: "bm25_text".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    full_schema.indexes.push(IndexDef {
        name: "mh_tags".into(),
        column_id: 7,
        kind: IndexKind::MinHash,
        predicate: None,
        options: IndexOptions::default(),
    });
    full_schema.indexes.push(IndexDef {
        name: "bm25_col".into(),
        column_id: 8,
        kind: IndexKind::Bm25,
        predicate: None,
        options: IndexOptions::default(),
    });
    let make_row = |rid: u64,
                    id: i64,
                    cat: i64,
                    vec2: Vec<f32>,
                    tok: u32,
                    body: &[u8],
                    tags: &[&str],
                    bm25: &[u8]| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(1),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Int64(cat)),
            (3, Value::Embedding(vec2)),
            (4, encode_sparse_pairs(&[(tok, 2.0)])),
            (5, Value::Bytes(body.to_vec())),
            (6, Value::Bytes(b"u".to_vec())),
            (7, Value::Bytes(serde_json::to_vec(tags).unwrap())),
            (8, Value::Bytes(bm25.to_vec())),
        ]),
        deleted: false,
        commit_ts: None,
    };
    for compact_first in [false, true] {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", full_schema.clone()).unwrap();
        let table_id = db.table("docs").unwrap().lock().table_id();

        let p1 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![
                make_row(
                    1,
                    1,
                    10,
                    vec![1.0, 0.0],
                    1,
                    b"alpha_v1_tok",
                    &["tag_old", "shared"],
                    b"old alpha document",
                ),
                make_row(
                    2,
                    2,
                    20,
                    vec![0.0, 1.0],
                    2,
                    b"beta_live_tok",
                    &["tag_beta", "shared"],
                    b"quantum telemetry beta",
                ),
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
        if compact_first {
            // Flush run 1 so the second checkpoint triggers multi-run compaction rebuild.
            db.checkpoint().unwrap();
        }

        // Overwrite RowId(1) in place so `reused_nonclustered_row_ids == true`.
        let p2 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![make_row(
                1,
                1,
                30,
                vec![0.8, 0.6],
                3,
                b"alpha_v2_live_tok",
                &["tag_v2", "shared"],
                b"hyperion alpha updated",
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

        // Inject failure mid-rebuild AFTER runs are read and local `next_*` maps
        // are populated (right before BM25 build & atomic publication).
        {
            let _guard = ScopedGuard::new("index.rebuild.read", Action::Fail);
            let cp_res = db.checkpoint();
            if compact_first {
                assert!(
                    matches!(cp_res, Err(MongrelError::DurableCommit { .. })),
                    "expected DurableCommit when compaction rebuild hits injected fault, got {cp_res:?}"
                );
            } else {
                cp_res.unwrap();
            }
            assert_eq!(
                mongreldb_fault::hits("index.rebuild.read"),
                1,
                "compact_first={compact_first}: rebuild_indexes_from_runs must fire index.rebuild.read once"
            );
        }

        // Immediately verify ALL 7 live index families (PK/HOT, Bitmap, FM, ANN,
        // Sparse, MinHash, BM25) survived the mid-rebuild failure completely intact!
        let pk_rows = db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::Pk(Value::Int64(2).encode_key())),
                None,
            )
            .unwrap();
        assert_eq!(pk_rows.len(), 1);
        assert_eq!(pk_rows[0].columns[&1], Value::Int64(2));

        let bm_rows = db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::BitmapEq {
                    column_id: 2,
                    value: Value::Int64(30).encode_key(),
                }),
                None,
            )
            .unwrap();
        assert_eq!(bm_rows.len(), 1);
        assert_eq!(bm_rows[0].columns[&1], Value::Int64(1));

        let fm_rows = db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 5,
                    pattern: b"beta_live_tok".to_vec(),
                }),
                None,
            )
            .unwrap();
        assert_eq!(fm_rows.len(), 1);
        assert_eq!(fm_rows[0].columns[&1], Value::Int64(2));

        let ann_hits = db
            .search_for_current_principal(
                "docs",
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "ann".into(),
                        weight: 1.0,
                        retriever: Retriever::Ann {
                            column_id: 3,
                            query: vec![0.0, 1.0],
                            k: 2,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 2,
                },
            )
            .unwrap();
        assert_eq!(ann_hits.len(), 2);
        assert_eq!(ann_hits[0].cells[0].1, Value::Int64(2));

        let sparse_hits = db
            .search_for_current_principal(
                "docs",
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "sparse".into(),
                        weight: 1.0,
                        retriever: Retriever::Sparse {
                            column_id: 4,
                            query: vec![(3, 1.0)],
                            k: 2,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 2,
                },
            )
            .unwrap();
        assert_eq!(sparse_hits.len(), 1);
        assert_eq!(sparse_hits[0].cells[0].1, Value::Int64(1));

        let minhash_hits = db
            .search_for_current_principal(
                "docs",
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "minhash".into(),
                        weight: 1.0,
                        retriever: Retriever::MinHash {
                            column_id: 7,
                            members: vec![
                                SetMember::String("tag_beta".into()),
                                SetMember::String("shared".into()),
                            ],
                            k: 2,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 2,
                },
            )
            .unwrap();
        assert!(
            !minhash_hits.is_empty(),
            "MinHash index for RowId(2) must survive failed rebuild"
        );
        assert_eq!(minhash_hits[0].cells[0].1, Value::Int64(2));
        let minhash_hits_r1 = db
            .search_for_current_principal(
                "docs",
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "minhash".into(),
                        weight: 1.0,
                        retriever: Retriever::MinHash {
                            column_id: 7,
                            members: vec![
                                SetMember::String("tag_v2".into()),
                                SetMember::String("shared".into()),
                            ],
                            k: 2,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 2,
                },
            )
            .unwrap();
        assert!(
            !minhash_hits_r1.is_empty(),
            "MinHash index for RowId(1) must survive failed rebuild"
        );
        assert_eq!(minhash_hits_r1[0].cells[0].1, Value::Int64(1));

        let bm25_hits = db
            .search_for_current_principal(
                "docs",
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "bm25".into(),
                        weight: 1.0,
                        retriever: Retriever::Bm25 {
                            column_id: 8,
                            query: "quantum telemetry".into(),
                            k: 2,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 2,
                },
            )
            .unwrap();
        assert_eq!(bm25_hits.len(), 1);
        assert_eq!(bm25_hits[0].cells[0].1, Value::Int64(2));
    }
}

/// P0-01 Site A regression: if a run read fails during `row_id_exists_in_runs_skipping`
/// on a non-clustered RowId write inside an existing run's RowId range, reuse
/// detection MUST fail closed (`reused_nonclustered_row_ids = true`) rather
/// than swallowing the error and letting stale postings be certified clean.
/// Tested on BOTH the standalone `Table::open` private-WAL path (infallible
/// fail-closed `row_id_exists_in_runs_skipping`) AND shared-WAL `apply_staged_txn_writes`
/// (propagated `Err` fail-closed `row_id_exists_in_runs_result`).
#[test]
fn run_probe_error_during_nonclustered_reuse_fails_closed() {
    let _permit = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let make_row = |rid: u64, epoch: u64, id: i64, emb: Value, body: &[u8]| Row {
        row_id: RowId(rid),
        committed_epoch: Epoch(epoch),
        columns: HashMap::from([
            (1, Value::Int64(id)),
            (2, Value::Int64(1)),
            (3, emb),
            (4, encode_sparse_pairs(&[(1, 1.0)])),
            (5, Value::Bytes(body.to_vec())),
            (6, Value::Bytes(b"u".to_vec())),
        ]),
        deleted: false,
        commit_ts: None,
    };

    // Part 1: standalone `Table::open` private-WAL replay (`row_id_exists_in_runs_skipping`).
    // Seed a flushed run with RowId(1) and RowId(100) — RowId(50) is ABSENT
    // from the run (inside [1..=100]). Without a fault, writing RowId(50) keeps
    // `reused_nonclustered_row_ids == false` (DenseHnsw reuse > 0). With a run
    // probe fault at `reuse.run_probe`, `row_id_exists_in_runs_skipping` MUST
    // fail closed (`true`), disabling DenseHnsw reuse!
    let rerank_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 4,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 3,
            query: vec![1.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };

    for inject_fault in [false, true] {
        let tdir = tempdir().unwrap();
        let table = Table::create(tdir.path(), hybrid_schema(2), 1).unwrap();
        let base_epoch = Epoch(table.current_epoch().0 + 1);
        drop(table);

        // Seed RowId(1) and RowId(100) via private WAL, reopen + force_flush
        // so run 1 covers range [1..=100] with NO RowId(50).
        let wal1_path = tdir.path().join("_wal").join("seg-000010.wal");
        let mut wal1 = mongreldb_core::wal::Wal::create(&wal1_path, base_epoch).unwrap();
        wal1.append_txn(
            10,
            mongreldb_core::wal::Op::Put {
                table_id: 1,
                rows: bincode::serialize(&vec![
                    make_row(
                        1,
                        base_epoch.0,
                        1,
                        Value::Embedding(vec![1.0, 0.0]),
                        b"r1_tok",
                    ),
                    make_row(
                        100,
                        base_epoch.0,
                        100,
                        Value::Embedding(vec![0.0, 1.0]),
                        b"r100_tok",
                    ),
                ])
                .unwrap(),
            },
        )
        .unwrap();
        wal1.append_txn(
            10,
            mongreldb_core::wal::Op::TxnCommit {
                epoch: base_epoch.0,
                added_runs: Vec::new(),
            },
        )
        .unwrap();
        wal1.sync().unwrap();
        drop(wal1);

        let mut seeded = Table::open(tdir.path()).unwrap();
        seeded.force_flush().unwrap();
        let next_epoch = Epoch(seeded.current_epoch().0 + 1);
        drop(seeded);

        // Append private-WAL Put for RowId(50) (inside [1..=100], absent from
        // run 1, fresh PK=500, NULL embedding).
        let wal2_path = tdir.path().join("_wal").join("seg-000099.wal");
        let mut wal2 = mongreldb_core::wal::Wal::create(&wal2_path, next_epoch).unwrap();
        wal2.append_txn(
            99,
            mongreldb_core::wal::Op::Put {
                table_id: 1,
                rows: bincode::serialize(&vec![make_row(
                    50,
                    next_epoch.0,
                    500,
                    Value::Null,
                    b"new_r500_tok",
                )])
                .unwrap(),
            },
        )
        .unwrap();
        wal2.append_txn(
            99,
            mongreldb_core::wal::Op::TxnCommit {
                epoch: next_epoch.0,
                added_runs: Vec::new(),
            },
        )
        .unwrap();
        wal2.sync().unwrap();
        drop(wal2);

        let mut reopened = if inject_fault {
            let _guard = ScopedGuard::new("reuse.run_probe", Action::Fail);
            let tbl = Table::open(tdir.path()).unwrap();
            assert!(
                mongreldb_fault::hits("reuse.run_probe") >= 1,
                "private-WAL replay inside run RowId range must invoke reuse.run_probe"
            );
            tbl
        } else {
            Table::open(tdir.path()).unwrap()
        };
        let snap = reopened.snapshot();
        let (_hits, trace) =
            QueryTrace::capture(|| reopened.search_at(&rerank_req, snap, None).unwrap());
        if inject_fault {
            assert_eq!(
                trace.exact_vector_ann_reused, 0,
                "fail-closed run probe error must disable DenseHnsw reuse"
            );
        } else {
            assert!(
                trace.exact_vector_ann_reused >= 2,
                "control reopen without fault must prove RowId(50) is fresh and allow DenseHnsw reuse"
            );
        }
    }

    // Part 2: shared-WAL `apply_staged_txn_writes` (`row_id_exists_in_runs_result`)
    // MUST propagate the run probe error instead of silently applying with
    // `reused_nonclustered_row_ids == false`!
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", hybrid_schema(2)).unwrap();
    let table_id = db.table("docs").unwrap().lock().table_id();
    let p1 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![
            make_row(1, 1, 1, Value::Embedding(vec![1.0, 0.0]), b"r1_tok"),
            make_row(100, 1, 100, Value::Embedding(vec![0.0, 1.0]), b"r100_tok"),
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

    let p2 = StagedTxnWrite::Put {
        table_id,
        rows: bincode::serialize(&vec![make_row(50, 2, 500, Value::Null, b"new_r500_tok")])
            .unwrap(),
    }
    .encode()
    .unwrap();
    {
        let _guard = ScopedGuard::new("reuse.run_probe", Action::Fail);
        let err = db.apply_staged_txn_writes(
            2,
            &[p2],
            mongreldb_types::hlc::HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        );
        assert!(
            err.is_err(),
            "shared-WAL recovery/apply run probe failure must fail closed with Err, got {err:?}"
        );
        assert!(mongreldb_fault::hits("reuse.run_probe") >= 1);
    }
}
