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

use mongreldb_core::query::{
    AiExecutionContext, Condition, Fusion, NamedRetriever, Query, Rerank, Retriever, SearchRequest,
    VectorMetric,
};
use mongreldb_core::schema::{
    AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema,
    TypeId,
};
use mongreldb_core::security::{
    CandidateAuthorization, PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr,
};
use mongreldb_core::trace::QueryTrace;
use mongreldb_core::{
    Database, ExecutionControl, MongrelError, Permission, Principal, Table, Value,
};
use mongreldb_fault::{Action, ScopedGuard};
use std::sync::atomic::{AtomicUsize, Ordering};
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
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", hybrid_schema(2)).unwrap();

    // Seed 8 sealed/active FM segments directly via 7 seals + 1 active row,
    // then flush + checkpoint so `_idx/global.idx` persists 8 FM base segments.
    for seg in 1..=8i64 {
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
        if seg < 8 {
            // Force FM seal via read generation so each row becomes a separate
            // FM segment (7 frozen + 1 active = 8 segments at checkpoint!).
            let _ = db
                .table("docs")
                .unwrap()
                .lock()
                .publish_read_generation()
                .unwrap();
        }
    }
    db.checkpoint().unwrap();
    drop(db);

    // Reopen lazily (8 persisted FM segments) and append 12 delta rows across
    // read-generation seals so the next checkpoint MUST execute the 8-base FM
    // collapse branch.
    let db = Database::open(dir.path()).unwrap();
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

    // Interrupt checkpoint publication at `index.publish.before` (simulating a
    // crash during 8-base FM collapse checkpointing).
    {
        let _guard = ScopedGuard::new("index.publish.before", Action::Fail);
        db.checkpoint().unwrap();
        assert!(mongreldb_fault::hits("index.publish.before") >= 1);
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
    // (only the expected stale-checkpoint warning because `index.publish.before`
    // aborted checkpointing while the run persisted) and 100% FM parity across
    // all 8 + 12 + 5 = 25 rows.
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
    assert_eq!(fm_rows.len(), 25);

    // Now run a clean un-faulted checkpoint, reopen, and re-verify.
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
    assert_eq!(fm_rows2.len(), 25);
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
            let hits = db_r.search_for_current_principal("docs", &req_r).unwrap();
            assert_eq!(hits.len(), 5);
            hits.into_iter()
                .map(|h| (h.cells[0].1.clone(), h.cells[2].1.clone()))
                .collect::<Vec<_>>()
        }));
    }
    let first = handles.remove(0).join().unwrap();
    for handle in handles {
        assert_eq!(handle.join().unwrap(), first);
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

    // 2. Deadline expiration *inside* `streaming_exact_ann_fallback`.
    {
        let control = ExecutionControl::with_timeout(Duration::from_millis(30));
        let ctx = AiExecutionContext::with_control(control, usize::MAX, 1000);
        let _guard = ScopedGuard::new(
            "ann.streaming_fallback.pass",
            Action::Callback(Arc::new(move |_| {
                std::thread::sleep(Duration::from_millis(50));
            })),
        );
        let res = table.search_at_with_candidate_authorization_and_context(
            &fallback_req,
            snap,
            None,
            Some(&ctx),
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
