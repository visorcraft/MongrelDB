//! Wave 2 regression & correctness gates for `mongreldb-core` 32M `.sr` /
//! `global.idx` optimizations:
//! - P1.1: metadata-only overlay visibility resolution (zero full `Row` clones
//!   during visibility/tombstone/TTL resolution)
//! - P1.2: shared-lock cached immutable scored `TableReadGeneration` reuse with
//!   coordinated run/retention pins and full invalidation coverage
//! - P1.4: panic-safe single-flight cold page decode + protected `SYS_*`
//!   decoded-cache metadata partition (plaintext & encrypted DBs)
//! - P1.6: single-pass linear inverse-LF FM recovery on v8 persisted segments

use mongreldb_core::database::TableGuard;
use mongreldb_core::query::{
    AiExecutionContext, Condition, Fusion, NamedRetriever, Query, Rerank, Retriever, SearchRequest,
    VectorMetric,
};
use mongreldb_core::schema::{
    AlterColumn, AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind,
    IndexOptions, Schema, TypeId,
};
use mongreldb_core::security::{PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr};
use mongreldb_core::trace::QueryTrace;
use mongreldb_core::{
    CheckpointOptions, Database, ExecutionControl, MongrelError, OpenOptions, Permission,
    RunCompression, Value,
};
use mongreldb_fault::{Action, ScopedGuard};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Condvar, Mutex};
use tempfile::tempdir;

static FAULT_TEST_LOCK: Mutex<()> = Mutex::new(());

fn pk_flags() -> ColumnFlags {
    ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
}

fn encode_sparse_pairs(pairs: &[(u32, f32)]) -> Value {
    Value::Bytes(bincode::serialize(&pairs.to_vec()).unwrap())
}

fn wave2_hybrid_schema(dim: u32) -> Schema {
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
                name: "expires_at".into(),
                ty: TypeId::TimestampNanos,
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
            ColumnDef {
                id: 8,
                name: "fm_text".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "idx_tag".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                options: IndexOptions::default(),
                predicate: None,
            },
            IndexDef {
                name: "idx_ann".into(),
                column_id: 4,
                kind: IndexKind::Ann,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        quantization: AnnQuantization::Dense,
                        m: 8,
                        ef_construction: 32,
                        ef_search: 32,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
                predicate: None,
            },
            IndexDef {
                name: "idx_sparse".into(),
                column_id: 5,
                kind: IndexKind::Sparse,
                options: IndexOptions::default(),
                predicate: None,
            },
            IndexDef {
                name: "idx_bm25".into(),
                column_id: 6,
                kind: IndexKind::Bm25,
                options: IndexOptions::default(),
                predicate: None,
            },
            IndexDef {
                name: "idx_fm".into(),
                column_id: 8,
                kind: IndexKind::FmIndex,
                options: IndexOptions::default(),
                predicate: None,
            },
        ],
        ..Schema::default()
    }
}

fn make_row(
    id: i64,
    tag: i64,
    expires_at: Option<i64>,
    vec: Vec<f32>,
    sparse: &[(u32, f32)],
    body: Vec<u8>,
    owner: &[u8],
) -> Vec<(u16, Value)> {
    let fm_text = body[..body.len().min(64)].to_vec();
    vec![
        (1, Value::Int64(id)),
        (2, Value::Int64(tag)),
        (3, expires_at.map_or(Value::Null, Value::Int64)),
        (4, Value::Embedding(vec)),
        (5, encode_sparse_pairs(sparse)),
        (6, Value::Bytes(body)),
        (7, Value::Bytes(owner.to_vec())),
        (8, Value::Bytes(fm_text)),
    ]
}

fn unit_vec(dim: usize, hot: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    v[hot % dim] = 1.0;
    v
}

#[test]
fn p1_1_overlay_visibility_parity_with_wide_payloads_ttl_rls_and_tombstones() {
    let _fault_permit = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", wave2_hybrid_schema(8)).unwrap();

    // Base flushed .sr run with wide 16 KiB body payloads.
    let wide_prefix = |label: &str| {
        let mut b = format!("needle {label} ").into_bytes();
        b.resize(16 * 1024, b'x');
        b
    };
    let far_future_ns = i64::MAX / 2;
    let base_rows = vec![
        make_row(
            1,
            10,
            Some(far_future_ns),
            unit_vec(8, 0),
            &[(1, 1.0)],
            wide_prefix("r1_base"),
            b"alice",
        ),
        make_row(
            2,
            10,
            Some(far_future_ns),
            unit_vec(8, 0),
            &[(1, 1.0)],
            wide_prefix("r2_base"),
            b"alice",
        ),
        make_row(
            3,
            10,
            Some(far_future_ns),
            unit_vec(8, 0),
            &[(1, 1.0)],
            wide_prefix("r3_base"),
            b"alice",
        ),
        make_row(
            4,
            10,
            Some(1),
            unit_vec(8, 0),
            &[(1, 1.0)],
            wide_prefix("r4_expired"),
            b"alice",
        ),
        make_row(
            5,
            10,
            Some(far_future_ns),
            unit_vec(8, 0),
            &[(1, 1.0)],
            wide_prefix("r5_bob"),
            b"bob",
        ),
    ];
    db.bulk_load("docs", base_rows).unwrap();
    db.checkpoint_with_options(CheckpointOptions::default())
        .unwrap();

    // Enable TTL on `expires_at` (row 4 expires immediately).
    {
        let handle = db.table("docs").unwrap();
        let mut guard = handle.lock();
        guard.set_ttl("expires_at", 1).unwrap();
        // Overlay in memtable: update row 1 with new body, delete row 2 (tombstone),
        // insert brand-new row 6.
        guard
            .put(make_row(
                1,
                10,
                Some(far_future_ns),
                unit_vec(8, 0),
                &[(1, 1.0)],
                wide_prefix("r1_updated"),
                b"alice",
            ))
            .unwrap();
        // Look up the internal RowId of PK id=2 before deleting it (bulk_load
        // assigns 0-based RowIds: id=1 -> RowId(0), id=2 -> RowId(1), ...).
        let rid_of_2 = guard
            .lookup_pk(&Value::Int64(2).encode_key())
            .expect("pk id=2 present");
        guard.delete(rid_of_2).unwrap();
        guard
            .put(make_row(
                6,
                10,
                Some(far_future_ns),
                unit_vec(8, 0),
                &[(1, 1.0)],
                wide_prefix("r6_mem"),
                b"alice",
            ))
            .unwrap();
        guard.commit().unwrap();
    }

    // Point-lookup query path exercises the borrowed overlay path BEFORE
    // enabling auth (must exclude tombstoned row 2 and TTL-expired row 4).
    let point_rows = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::BitmapEq {
                column_id: 2,
                value: Value::Int64(10).encode_key(),
            }),
            None,
        )
        .unwrap();
    let mut point_ids: Vec<i64> = point_rows
        .iter()
        .map(|r| match r.columns.get(&1) {
            Some(Value::Int64(id)) => *id,
            _ => panic!("expected id"),
        })
        .collect();
    point_ids.sort_unstable();
    assert_eq!(point_ids, vec![1, 3, 5, 6]);

    // Configure RLS so `alice` sees only `owner == "alice"`.
    db.create_user("alice", "StrongPass!123").unwrap();
    db.create_role("reader").unwrap();
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    db.grant_role("alice", "reader").unwrap();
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
    let alice = db
        .authenticate_principal("alice", "StrongPass!123")
        .unwrap();

    // Hybrid scored search across ANN + Sparse + BM25 must honor overlay update
    // (row 1), tombstone (row 2), TTL expiry (row 4), RLS denial (row 5), and
    // memtable insert (row 6).
    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Int64(10).encode_key(),
        }],
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: unit_vec(8, 0),
                    k: 10,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 10,
                },
            },
            NamedRetriever {
                name: "bm25".into(),
                weight: 1.0,
                retriever: Retriever::Bm25 {
                    column_id: 6,
                    query: "needle".into(),
                    k: 10,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: unit_vec(8, 0),
            metric: VectorMetric::Cosine,
            candidate_limit: 10,
            weight: 1.0,
        }),
        projection: Some(vec![1, 6]),
        limit: 10,
    };
    let hits = db
        .search_for_principal_with_context("docs", &req, alice.as_ref(), None)
        .unwrap();
    let mut ids: Vec<i64> = hits
        .iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(id) => id,
            _ => panic!("expected id"),
        })
        .collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        vec![1, 3, 6],
        "tombstoned, expired, and RLS-denied rows excluded"
    );

    let row1_body = hits
        .iter()
        .find(|h| h.cells[0].1 == Value::Int64(1))
        .map(|h| match &h.cells[1].1 {
            Value::Bytes(b) => b.as_slice(),
            _ => panic!("expected bytes"),
        })
        .unwrap();
    assert!(
        row1_body.starts_with(b"needle r1_updated "),
        "overlay update superseded flushed .sr row"
    );
}

#[test]
fn p1_2_shared_read_generation_cache_concurrency_invalidation_and_gc_pins() {
    let _fault_permit = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    db.create_table("docs", wave2_hybrid_schema(8)).unwrap();

    let rows: Vec<_> = (1..=64i64)
        .map(|id| {
            make_row(
                id,
                if id <= 32 { 1 } else { 2 },
                Some(i64::MAX / 2),
                unit_vec(8, id as usize),
                &[(1, 1.0)],
                format!("doc_{id} shared generation body").into_bytes(),
                if id % 2 == 0 { b"alice" } else { b"bob" },
            )
        })
        .collect();
    db.bulk_load("docs", rows).unwrap();
    db.checkpoint_with_options(CheckpointOptions::default())
        .unwrap();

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
                    query: unit_vec(8, 2),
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
            query: unit_vec(8, 2),
            metric: VectorMetric::Cosine,
            candidate_limit: 16,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 8,
    };

    // 1. Prime + run 16 concurrent readers behind a barrier: must hit the
    //    cached read generation under a shared read lock with zero COW clones
    //    and drop active_read_generations back to 0 when done.
    let (prime_hits, prime_trace) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert_eq!(prime_hits.len(), 8);
    assert!(
        !prime_trace.scored_generation_cache_hit,
        "first query primes cache"
    );

    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::with_capacity(16);
    for _ in 0..16 {
        let db_ref = Arc::clone(&db);
        let b = Arc::clone(&barrier);
        let req_c = req.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            let (hits, trace) = QueryTrace::capture(|| {
                db_ref.search_for_current_principal("docs", &req_c).unwrap()
            });
            assert_eq!(hits.len(), 8);
            trace.scored_generation_cache_hit
        }));
    }
    let cache_hits = handles
        .into_iter()
        .map(|h| h.join().unwrap())
        .filter(|&hit| hit)
        .count();
    assert_eq!(
        cache_hits, 16,
        "all 16 clean concurrent readers must hit cached generation"
    );

    let handle = db.table("docs").unwrap();
    let (hits_stat, misses_stat) = handle.cached_read_generation_stats();
    assert_eq!(misses_stat, 1);
    assert_eq!(hits_stat, 16);
    let gen_stats = handle.generation_stats();
    assert_eq!(
        gen_stats.active_read_generations, 0,
        "no leaked active read generations"
    );
    assert_eq!(
        gen_stats.cow_clone_count, 0,
        "cached generation must not force COW clones"
    );

    // 2. Idle cached generation MUST NOT hold any phantom GC pin!
    {
        let table = handle.read();
        assert!(
            table.pin_registry().oldest_pinned().is_none(),
            "idle cached read generation must never pin version GC"
        );
    }

    // 3. Data write invalidates cache immediately; next query misses and sees
    //    the newly committed row, and compaction + GC reclaim retired runs cleanly.
    {
        let mut guard = handle.lock();
        guard
            .put(make_row(
                999,
                1,
                Some(i64::MAX / 2),
                unit_vec(8, 2),
                &[(1, 10.0)],
                b"brand new row 999".to_vec(),
                b"alice",
            ))
            .unwrap();
        guard.commit().unwrap();
    }
    let (after_write_hits, after_write_trace) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert!(
        !after_write_trace.scored_generation_cache_hit,
        "write must invalidate cached generation"
    );
    assert!(
        after_write_hits
            .iter()
            .any(|h| h.cells[0].1 == Value::Int64(999)),
        "new row visible immediately after write invalidation"
    );
    // Subsequent clean read hits the refreshed cached generation again.
    let (_, rehit_trace) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert!(rehit_trace.scored_generation_cache_hit);

    // 4. Compaction + GC succeed cleanly (zero phantom pins blocking GC) and
    //    invalidate the cached generation.
    db.checkpoint_with_options(CheckpointOptions::default())
        .unwrap();
    let _ = db.compact_table("docs").unwrap();
    let _ = db.gc().unwrap();
    let (_, post_compact_trace) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert!(
        !post_compact_trace.scored_generation_cache_hit,
        "compaction must invalidate cached generation"
    );

    // 5. TTL change invalidates cache.
    {
        let mut guard = handle.lock();
        guard.set_ttl("expires_at", 1).unwrap();
    }
    let (_, post_ttl_trace) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert!(
        !post_ttl_trace.scored_generation_cache_hit,
        "set_ttl must invalidate cached generation"
    );

    // 6. DDL (`drop_index` and `add_column`) invalidates cache.
    let (_, warm_before_ddl) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert!(warm_before_ddl.scored_generation_cache_hit);
    db.drop_index("docs", "idx_fm").unwrap();
    let (_, post_drop_idx) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert!(
        !post_drop_idx.scored_generation_cache_hit,
        "drop_index must invalidate cached generation"
    );
    db.add_column(
        "docs",
        "extra",
        TypeId::Int64,
        ColumnFlags::empty().with(ColumnFlags::NULLABLE),
        None,
    )
    .unwrap();
    let (_, post_add_col) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert!(
        !post_add_col.scored_generation_cache_hit,
        "add_column must invalidate cached generation"
    );

    // 7. Security / RLS policy change is enforced live EVEN WHEN hitting a
    //    cached read generation!
    db.create_user("alice", "StrongPass!123").unwrap();
    db.create_role("reader").unwrap();
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    db.grant_role("alice", "reader").unwrap();
    let alice = db
        .authenticate_principal("alice", "StrongPass!123")
        .unwrap();

    // Prime cache while RLS is off -> alice sees odd & even ids.
    let (pre_rls_hits, _) = QueryTrace::capture(|| {
        db.search_for_principal_with_context("docs", &req, alice.as_ref(), None)
            .unwrap()
    });
    assert!(pre_rls_hits
        .iter()
        .any(|h| matches!(h.cells[0].1, Value::Int64(id) if id % 2 != 0)));

    // Enable RLS without touching the table itself: cached generation hits AND
    // immediately filters out bob's odd rows!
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
    let (post_rls_hits, post_rls_trace) = QueryTrace::capture(|| {
        db.search_for_principal_with_context("docs", &req, alice.as_ref(), None)
            .unwrap()
    });
    assert!(
        post_rls_trace.scored_generation_cache_hit,
        "policy change did not mutate table data; cached generation still reusable"
    );
    assert!(
        !post_rls_hits.is_empty()
            && post_rls_hits
                .iter()
                .all(|h| matches!(h.cells[0].1, Value::Int64(id) if id % 2 == 0 || id == 999)),
        "live RLS policy MUST be enforced on cached generation"
    );

    // 8. Wave 2 P1-01: destructuring `TableGuard::CopyOnWrite` WITHOUT invoking
    //    `DerefMut` MUST STILL invalidate `scored_gen_cache` on `handle.lock()`.
    {
        let (_, warm) = QueryTrace::capture(|| {
            db.search_for_principal_with_context("docs", &req, alice.as_ref(), None)
                .unwrap()
        });
        assert!(warm.scored_generation_cache_hit);
        let guard = handle.lock();
        if let TableGuard::CopyOnWrite { table, .. } = guard {
            let _ = table.table_id();
        }
        let (_, after_raw_lock) = QueryTrace::capture(|| {
            db.search_for_principal_with_context("docs", &req, alice.as_ref(), None)
                .unwrap()
        });
        assert!(
            !after_raw_lock.scored_generation_cache_hit,
            "acquiring TableHandle::lock() must eagerly invalidate scored_gen_cache even without DerefMut"
        );
    }

    // 9. Truncate (staged + committed) invalidates cache and yields 0 hits.
    {
        let mut guard = handle.lock();
        guard.truncate().unwrap();
        guard.commit().unwrap();
    }
    let (post_trunc_hits, post_trunc_trace) = QueryTrace::capture(|| {
        db.search_for_principal_with_context("docs", &req, alice.as_ref(), None)
            .unwrap()
    });
    assert!(!post_trunc_trace.scored_generation_cache_hit);
    assert!(post_trunc_hits.is_empty());

    // 10. Wave 2 P1-02: direct `TableHandle::read_generation_with_context` on
    //     a database-mounted handle MUST pin both the database snapshot and
    //     active runs against `drop_table` + `gc` until the generation drops.
    let drop_dir = tempdir().unwrap();
    let drop_db = Database::create(drop_dir.path()).unwrap();
    drop_db
        .create_table("ephemeral", wave2_hybrid_schema(4))
        .unwrap();
    drop_db
        .bulk_load(
            "ephemeral",
            vec![
                make_row(
                    1,
                    1,
                    None,
                    unit_vec(4, 0),
                    &[(1, 1.0)],
                    b"keep_a".to_vec(),
                    b"u",
                ),
                make_row(
                    2,
                    1,
                    None,
                    unit_vec(4, 1),
                    &[(1, 1.0)],
                    b"keep_b".to_vec(),
                    b"u",
                ),
            ],
        )
        .unwrap();
    drop_db
        .checkpoint_with_options(CheckpointOptions::default())
        .unwrap();
    let eph_handle = drop_db.table("ephemeral").unwrap();
    let eph_tid = eph_handle.read().table_id();
    let eph_dir = drop_dir.path().join("tables").join(eph_tid.to_string());
    assert!(eph_dir.exists());

    // Prime cache AND test a direct cached checkout surviving `drop_table` + `gc`.
    let (prime_gen, _prime_snap) = eph_handle.read_generation_with_context(None).unwrap();
    drop(prime_gen);
    let (live_gen, live_snap) = eph_handle.read_generation_with_context(None).unwrap();
    drop_db.drop_table("ephemeral").unwrap();
    // Wave 2 v3 P1-02: retained handles MUST fail closed with `NotFound` after
    // `drop_table`, so a retained clone can never check out a post-drop
    // generation with `snapshot.epoch >= drop_epoch` racing `gc()`.
    let post_drop_checkout = eph_handle.read_generation_with_context(None);
    assert!(
        matches!(post_drop_checkout, Err(MongrelError::NotFound(_))),
        "retained TableHandle checkout after drop_table must fail closed with NotFound, got {:?}",
        post_drop_checkout.as_ref().err()
    );
    let _ = drop_db.gc().unwrap();
    assert!(
        eph_dir.exists(),
        "dropped table dir must NOT be deleted while direct TableHandle::read_generation_with_context is alive"
    );
    let survived = live_gen.visible_rows(live_snap).unwrap();
    assert_eq!(survived.len(), 2);
    drop(live_gen);
    // Run GC now that the generation dropped: dropped table dir MUST be reclaimed!
    let _ = drop_db.gc().unwrap();
    assert!(
        !eph_dir.exists(),
        "dropped table dir must be reclaimed once TableReadGeneration drops"
    );
    let post_gc_checkout = eph_handle.read_generation_with_context(None);
    assert!(
        matches!(post_gc_checkout, Err(MongrelError::NotFound(_))),
        "retained TableHandle checkout after gc must remain NotFound"
    );

    // 11. Wave 2 v5 P0-02 / P0-03 / P2-02: deterministic contention between
    //     mounted `handle.lock().put()/commit()/flush()`, `has_ttl_tables()`,
    //     `rename_table()`, and `drop_table()` MUST complete with ZERO AB-BA
    //     deadlock, AND detached handles MUST fail closed with `NotFound` on
    //     both `put()` and `commit()` (including already-staged mutations!).
    let race_dir = tempdir().unwrap();
    let race_db = Arc::new(Database::create(race_dir.path()).unwrap());
    race_db
        .create_table("racer", wave2_hybrid_schema(4))
        .unwrap();
    let racer_handle = race_db.table("racer").unwrap();
    let staged_handle = race_db.table("racer").unwrap();
    let rename_barrier = Arc::new(Barrier::new(3));
    let commits_ok = Arc::new(AtomicUsize::new(0));
    let (w1_tx, w1_rx) = std::sync::mpsc::channel();
    let t_writer = {
        let h = racer_handle.clone();
        let b = Arc::clone(&rename_barrier);
        let ok = Arc::clone(&commits_ok);
        std::thread::spawn(move || {
            b.wait();
            for i in 1..=24i64 {
                let mut g = h.lock();
                g.put(make_row(
                    i,
                    1,
                    None,
                    unit_vec(4, i as usize),
                    &[(1, 1.0)],
                    b"race".to_vec(),
                    b"u",
                ))
                .unwrap();
                g.commit().unwrap();
                ok.fetch_add(1, Ordering::Relaxed);
                if i % 8 == 0 {
                    g.flush().unwrap();
                }
            }
            let _ = w1_tx.send(());
        })
    };
    let (ttl_tx, ttl_rx) = std::sync::mpsc::channel();
    let t_ttl = {
        let db_ref = Arc::clone(&race_db);
        let b = Arc::clone(&rename_barrier);
        std::thread::spawn(move || {
            b.wait();
            for _ in 0..32 {
                let _ = db_ref.has_ttl_tables();
            }
            let _ = ttl_tx.send(());
        })
    };
    let (ren_tx, ren_rx) = std::sync::mpsc::channel();
    let t_rename = {
        let db_ref = Arc::clone(&race_db);
        let b = Arc::clone(&rename_barrier);
        std::thread::spawn(move || {
            b.wait();
            db_ref.rename_table("racer", "racer_v2").unwrap();
            db_ref.rename_table("racer_v2", "racer").unwrap();
            let _ = ren_tx.send(());
        })
    };
    w1_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("mounted commit/flush deadlocked against concurrent rename_table/has_ttl_tables");
    ttl_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("has_ttl_tables deadlocked against mounted commit/rename");
    ren_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("rename_table deadlocked against mounted commit/has_ttl_tables");
    t_writer.join().unwrap();
    t_ttl.join().unwrap();
    t_rename.join().unwrap();
    assert_eq!(commits_ok.load(Ordering::Relaxed), 24);

    // Wave 2 v6 P2-A: lower spill threshold so `flush()` actually spills runs
    // + appends `Op::Flush` + persists manifest while racing `drop_table`, and
    // seed committed rows in memtable before staging a pre-drop uncommitted op.
    {
        let mut g = staged_handle.lock();
        g.set_mutable_run_spill_bytes(1);
        for i in 100..=104i64 {
            g.put(make_row(
                i,
                1,
                None,
                unit_vec(4, i as usize),
                &[(1, 1.0)],
                b"committed_in_mem".to_vec(),
                b"u",
            ))
            .unwrap();
        }
        g.commit().unwrap();
        g.put(make_row(
            105,
            1,
            None,
            unit_vec(4, 0),
            &[(1, 1.0)],
            b"staged_pre_drop".to_vec(),
            b"u",
        ))
        .unwrap();
    }
    let drop_barrier = Arc::new(Barrier::new(2));
    let (w2_tx, w2_rx) = std::sync::mpsc::channel();
    let t_drop_writer = {
        let h = racer_handle.clone();
        let b = Arc::clone(&drop_barrier);
        std::thread::spawn(move || {
            b.wait();
            for i in 200..=264i64 {
                let mut g = h.lock();
                match g.put(make_row(
                    i,
                    1,
                    None,
                    unit_vec(4, i as usize),
                    &[(1, 1.0)],
                    b"race_drop".to_vec(),
                    b"u",
                )) {
                    Err(MongrelError::NotFound(_)) => break,
                    Err(other) => panic!("unexpected put error during drop race: {other:?}"),
                    Ok(_) => {}
                }
                match g.commit() {
                    Err(MongrelError::NotFound(_)) => break,
                    Err(other) => panic!("unexpected commit error during drop race: {other:?}"),
                    Ok(_) => {}
                }
                // Exercise mid-flush spill/mark_flushed/persist_manifest racing drop_table!
                match g.flush() {
                    Err(MongrelError::NotFound(_)) => break,
                    Err(MongrelError::DurableCommit { .. }) => break,
                    Err(other) => panic!("unexpected flush error during drop race: {other:?}"),
                    Ok(_) => {}
                }
            }
            let _ = w2_tx.send(());
        })
    };
    let (dropper_tx, dropper_rx) = std::sync::mpsc::channel();
    let dropper_thread = {
        let db_ref = Arc::clone(&race_db);
        let b = Arc::clone(&drop_barrier);
        std::thread::spawn(move || {
            b.wait();
            let res = db_ref.drop_table("racer");
            let _ = dropper_tx.send(res);
        })
    };
    dropper_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("drop_table deadlocked against concurrent mounted commit/flush")
        .unwrap();
    w2_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("mounted commit/flush deadlocked against concurrent drop_table");
    t_drop_writer.join().unwrap();
    dropper_thread.join().unwrap();
    // Database itself must remain completely healthy (not poisoned by detached flush!).
    race_db
        .create_table("after_race_healthy", wave2_hybrid_schema(4))
        .unwrap();
    race_db
        .transaction(|txn| {
            txn.put(
                "after_race_healthy",
                make_row(
                    1,
                    1,
                    None,
                    unit_vec(4, 0),
                    &[(1, 1.0)],
                    b"ok".to_vec(),
                    b"u",
                ),
            )?;
            Ok(())
        })
        .unwrap();
    assert!(matches!(
        racer_handle.read_generation_with_context(None),
        Err(MongrelError::NotFound(_))
    ));
    {
        let mut g = staged_handle.lock();
        assert!(
            matches!(g.commit(), Err(MongrelError::NotFound(_))),
            "already-staged mutations on detached handle must fail closed with NotFound on commit"
        );
        assert!(
            matches!(g.flush(), Err(MongrelError::NotFound(_))),
            "detached handle must fail closed with NotFound on flush"
        );
        assert!(
            matches!(g.rebuild_indexes(), Err(MongrelError::NotFound(_))),
            "detached handle must fail closed with NotFound on rebuild_indexes"
        );
        assert!(
            matches!(g.compact(), Err(MongrelError::NotFound(_))),
            "detached handle must fail closed with NotFound on compact"
        );
        assert!(
            matches!(
                g.put(make_row(
                    999,
                    1,
                    None,
                    unit_vec(4, 0),
                    &[(1, 1.0)],
                    b"post_drop".to_vec(),
                    b"u",
                )),
                Err(MongrelError::NotFound(_))
            ),
            "detached handle must fail closed with NotFound on put"
        );
        // Wave 2 v7 P0-02: retained-handle schema & TTL mutators must also fail
        // closed with NotFound after drop without poisoning the database.
        assert!(
            matches!(g.set_ttl("id", 1_000), Err(MongrelError::NotFound(_))),
            "detached handle must fail closed with NotFound on set_ttl"
        );
        assert!(
            matches!(g.clear_ttl(), Err(MongrelError::NotFound(_))),
            "detached handle must fail closed with NotFound on clear_ttl"
        );
        assert!(
            matches!(
                g.add_column("extra_col", TypeId::Int64, ColumnFlags::empty(), None),
                Err(MongrelError::NotFound(_))
            ),
            "detached handle must fail closed with NotFound on add_column"
        );
        assert!(
            matches!(
                g.alter_column("tag", AlterColumn::set_flags(ColumnFlags::empty())),
                Err(MongrelError::NotFound(_))
            ),
            "detached handle must fail closed with NotFound on alter_column"
        );
        assert!(
            matches!(
                g.add_learned_range_index("tag"),
                Err(MongrelError::NotFound(_))
            ),
            "detached handle must fail closed with NotFound on add_learned_range_index"
        );
    }
    // Wave 2 v8 P2-02: prove none of the 5 retained-handle post-drop schema/TTL
    // calls poisoned `race_db`.
    race_db
        .create_table("after_post_drop_mutators_ok", wave2_hybrid_schema(4))
        .unwrap();
    race_db
        .transaction(|txn| {
            txn.put(
                "after_post_drop_mutators_ok",
                make_row(
                    2,
                    1,
                    None,
                    unit_vec(4, 1),
                    &[(1, 1.0)],
                    b"still_healthy".to_vec(),
                    b"u",
                ),
            )?;
            Ok(())
        })
        .unwrap();

    // 11b. Wave 2 v7 P2-01: deterministic mid-publish compaction detachment.
    //      Drop the table AND run `db.gc()` inside `compact_controlled`'s
    //      `before_publish` callback: `TableDirPin` must keep `tables/<id>/`
    //      alive until `compact_controlled` returns `Err(NotFound)`, the
    //      database must stay unpoisoned, and `db.gc()` must reclaim the
    //      directory immediately afterward.
    {
        let mid_dir = tempdir().unwrap();
        let mid_db = Database::create(mid_dir.path()).unwrap();
        mid_db
            .create_table("mid_compact", wave2_hybrid_schema(4))
            .unwrap();
        mid_db
            .bulk_load(
                "mid_compact",
                vec![make_row(
                    1,
                    1,
                    None,
                    unit_vec(4, 0),
                    &[(1, 1.0)],
                    b"run1".to_vec(),
                    b"u",
                )],
            )
            .unwrap();
        let mid_handle = mid_db.table("mid_compact").unwrap();
        mid_handle.lock().force_flush().unwrap();
        mid_db
            .bulk_load(
                "mid_compact",
                vec![make_row(
                    2,
                    2,
                    None,
                    unit_vec(4, 1),
                    &[(1, 1.0)],
                    b"run2".to_vec(),
                    b"u",
                )],
            )
            .unwrap();
        mid_handle.lock().force_flush().unwrap();
        let mid_tid = mid_handle.read().table_id();
        let mid_tdir = mid_dir.path().join("tables").join(mid_tid.to_string());
        assert!(mid_tdir.exists());
        let mid_sr_count = std::fs::read_dir(mid_tdir.join("_runs"))
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("sr"))
            .count();
        assert!(
            mid_sr_count >= 2,
            "mid-publish compaction test requires >= 2 runs, found {mid_sr_count}"
        );
        {
            let mut g = mid_handle.lock();
            let res = g.compact_controlled(&ExecutionControl::new(None), || {
                mid_db.drop_table("mid_compact").unwrap();
                let _ = mid_db.gc().unwrap();
                assert!(
                    mid_tdir.exists(),
                    "TableDirPin must keep table directory alive while compact_controlled is in flight"
                );
                true
            });
            assert!(
                matches!(res, Err(MongrelError::NotFound(_))),
                "mid-publish detached compact_controlled must return NotFound, got {res:?}"
            );
        }
        let _ = mid_db.gc().unwrap();
        assert!(
            !mid_tdir.exists(),
            "dropped table dir must be reclaimed by gc() once compact_controlled drops its TableDirPin"
        );
        // Database must NOT be poisoned.
        mid_db
            .create_table("after_mid_compact_ok", wave2_hybrid_schema(4))
            .unwrap();
        mid_db
            .transaction(|txn| {
                txn.put(
                    "after_mid_compact_ok",
                    make_row(
                        10,
                        1,
                        None,
                        unit_vec(4, 0),
                        &[(1, 1.0)],
                        b"healthy".to_vec(),
                        b"u",
                    ),
                )?;
                Ok(())
            })
            .unwrap();
    }

    // 11c. Wave 2 v7/v8 P0-01 + P2-01: 3-thread deterministic watchdog test
    //      racing `apply_replicated_catalog_command(DropTable)` against mounted
    //      `handle.lock().commit()` AND `Database::transaction` filling an
    //      `AUTO_INCREMENT` column on the SAME table (directly exercising the
    //      v6 `W -> D -> T -> W` lock-order cycle).
    {
        let cycle_dir = tempdir().unwrap();
        let cycle_db = Arc::new(Database::create(cycle_dir.path()).unwrap());
        let auto_inc_schema = Schema {
            schema_id: 1,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "id".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty()
                        .with(ColumnFlags::PRIMARY_KEY)
                        .with(ColumnFlags::AUTO_INCREMENT),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "val".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![],
            clustered: false,
            colocation: vec![],
            constraints: Default::default(),
        };
        cycle_db
            .create_table("auto_victim", auto_inc_schema)
            .unwrap();
        let victim_handle = cycle_db.table("auto_victim").unwrap();
        let start_barrier = Arc::new(Barrier::new(3));
        let (done_tx, done_rx) = std::sync::mpsc::channel();

        let t_mounted = {
            let h = victim_handle.clone();
            let b = Arc::clone(&start_barrier);
            let tx = done_tx.clone();
            std::thread::spawn(move || {
                b.wait();
                for i in 1..=64i64 {
                    let mut g = h.lock();
                    match g.put(vec![(2, Value::Int64(i))]) {
                        Err(MongrelError::NotFound(_)) => break,
                        Err(other) => panic!("unexpected mounted put error: {other:?}"),
                        Ok(_) => {}
                    }
                    match g.commit() {
                        Err(MongrelError::NotFound(_)) => break,
                        Err(other) => panic!("unexpected mounted commit error: {other:?}"),
                        Ok(_) => {}
                    }
                }
                let _ = tx.send("mounted");
            })
        };
        let t_auto_inc = {
            let db_ref = Arc::clone(&cycle_db);
            let b = Arc::clone(&start_barrier);
            let tx = done_tx.clone();
            std::thread::spawn(move || {
                b.wait();
                for i in 1..=64i64 {
                    match db_ref.transaction(|txn| {
                        txn.put("auto_victim", vec![(2, Value::Int64(1000 + i))])?;
                        Ok(())
                    }) {
                        Ok(_) | Err(MongrelError::Conflict(_)) => {}
                        Err(MongrelError::NotFound(_)) => break,
                        Err(other) => panic!("unexpected auto_inc txn error: {other:?}"),
                    }
                }
                let _ = tx.send("auto_inc");
            })
        };
        let t_rep_drop = {
            let db_ref = Arc::clone(&cycle_db);
            let b = Arc::clone(&start_barrier);
            let tx = done_tx;
            std::thread::spawn(move || {
                b.wait();
                let cat_snap = db_ref.catalog_snapshot();
                let drop_rec = mongreldb_core::catalog_cmds::CatalogCommandRecord::next(
                    &cat_snap,
                    mongreldb_core::catalog_cmds::CatalogCommand::DropTable {
                        name: "auto_victim".into(),
                        at_epoch: db_ref.visible_epoch().0.saturating_add(1),
                    },
                );
                db_ref.apply_replicated_catalog_command(&drop_rec).unwrap();
                let _ = tx.send("rep_drop");
            })
        };

        for _ in 0..3 {
            done_rx
                .recv_timeout(std::time::Duration::from_secs(10))
                .expect("3-thread replicated-drop / mounted-commit / auto_inc txn deadlocked");
        }
        t_mounted.join().unwrap();
        t_auto_inc.join().unwrap();
        t_rep_drop.join().unwrap();

        assert!(matches!(
            victim_handle.read_generation_with_context(None),
            Err(MongrelError::NotFound(_))
        ));
        cycle_db
            .create_table("after_cycle_ok", wave2_hybrid_schema(4))
            .unwrap();
        cycle_db
            .transaction(|txn| {
                txn.put(
                    "after_cycle_ok",
                    make_row(
                        1,
                        1,
                        None,
                        unit_vec(4, 0),
                        &[(1, 1.0)],
                        b"healthy".to_vec(),
                        b"u",
                    ),
                )?;
                Ok(())
            })
            .unwrap();
    }

    // 12. Wave 2 v5 P1-01 / P2-03: replicated `DropTable` carrying
    //     `at_epoch < gen_snap.epoch` MUST NOT let `gc()` OR `checkpoint()`
    //     delete the table directory while a live `TableReadGeneration` is
    //     held (verifying `active_table_gens` independently of `at_epoch < min_pin`),
    //     and MUST detach retained handles!
    let rep_dir = tempdir().unwrap();
    let rep_db = Database::create(rep_dir.path()).unwrap();
    rep_db
        .create_table("rep_drop", wave2_hybrid_schema(4))
        .unwrap();
    rep_db
        .create_table("bump_tbl", wave2_hybrid_schema(4))
        .unwrap();
    rep_db
        .bulk_load(
            "rep_drop",
            vec![make_row(
                1,
                1,
                None,
                unit_vec(4, 0),
                &[(1, 1.0)],
                b"rep_live".to_vec(),
                b"u",
            )],
        )
        .unwrap();
    rep_db
        .checkpoint_with_options(CheckpointOptions::default())
        .unwrap();
    let older_drop_epoch = rep_db.visible_epoch().0;
    rep_db
        .transaction(|txn| {
            txn.put(
                "bump_tbl",
                make_row(
                    1,
                    1,
                    None,
                    unit_vec(4, 0),
                    &[(1, 1.0)],
                    b"bump".to_vec(),
                    b"u",
                ),
            )?;
            Ok(())
        })
        .unwrap();
    let rep_handle = rep_db.table("rep_drop").unwrap();
    let rep_tid = rep_handle.read().table_id();
    let rep_tdir = rep_dir.path().join("tables").join(rep_tid.to_string());
    assert!(rep_tdir.exists());
    let (rep_gen, rep_snap) = rep_handle.read_generation_with_context(None).unwrap();
    assert!(
        rep_snap.epoch.0 > older_drop_epoch,
        "test requires at_epoch < gen_snap.epoch to exercise active_table_gens independently"
    );
    let cat_snap = rep_db.catalog_snapshot();
    let drop_rec = mongreldb_core::catalog_cmds::CatalogCommandRecord::next(
        &cat_snap,
        mongreldb_core::catalog_cmds::CatalogCommand::DropTable {
            name: "rep_drop".into(),
            at_epoch: older_drop_epoch,
        },
    );
    rep_db.apply_replicated_catalog_command(&drop_rec).unwrap();
    assert!(matches!(
        rep_handle.read_generation_with_context(None),
        Err(MongrelError::NotFound(_))
    ));
    let _ = rep_db.gc().unwrap();
    assert!(
        rep_tdir.exists(),
        "gc() must not reclaim dir under live TableReadGeneration even when at_epoch < gen_snap.epoch"
    );
    rep_db
        .checkpoint_with_options(CheckpointOptions::default())
        .unwrap();
    assert!(
        rep_tdir.exists(),
        "checkpoint() must not reclaim dir under live TableReadGeneration even when at_epoch < gen_snap.epoch"
    );
    assert_eq!(rep_gen.visible_rows(rep_snap).unwrap().len(), 1);
    drop(rep_gen);
    let _ = rep_db.gc().unwrap();
    assert!(
        !rep_tdir.exists(),
        "replicated dropped table dir must be reclaimed once live generation drops"
    );

    // 13. Wave 2 v5 P1-01 / P1-02: DOCTOR quarantine MUST detach retained
    //     handles AND defer directory rename while a pre-DOCTOR
    //     `TableReadGeneration` is live (leaving cleanup to `gc()` after drop).
    let doc_dir = tempdir().unwrap();
    let doc_db = Database::create(doc_dir.path()).unwrap();
    doc_db
        .create_table("corrupt_me", wave2_hybrid_schema(4))
        .unwrap();
    doc_db
        .bulk_load(
            "corrupt_me",
            vec![make_row(
                1,
                1,
                None,
                unit_vec(4, 0),
                &[(1, 1.0)],
                b"corrupt_payload".to_vec(),
                b"u",
            )],
        )
        .unwrap();
    doc_db
        .checkpoint_with_options(CheckpointOptions::default())
        .unwrap();
    let doc_handle = doc_db.table("corrupt_me").unwrap();
    let doc_tid = doc_handle.read().table_id();
    let (live_doc_gen, _) = doc_handle.read_generation_with_context(None).unwrap();
    let doc_tdir = doc_dir.path().join("tables").join(doc_tid.to_string());
    let mut sr_paths = Vec::new();
    fn collect_sr(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_sr(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("sr") {
                out.push(p);
            }
        }
    }
    collect_sr(&doc_tdir, &mut sr_paths);
    assert!(
        !sr_paths.is_empty(),
        "must find and corrupt at least one .sr run under {doc_tdir:?}"
    );
    for p in &sr_paths {
        let mut bytes = std::fs::read(p).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(p, bytes).unwrap();
    }
    let quarantined = doc_db.doctor().unwrap();
    assert!(
        quarantined.contains(&doc_tid),
        "doctor must quarantine corrupted table {doc_tid}, got {quarantined:?}"
    );
    assert!(
        doc_tdir.exists(),
        "doctor must defer directory rename while pre-DOCTOR TableReadGeneration is live"
    );
    assert!(
        matches!(
            doc_handle.read_generation_with_context(None),
            Err(MongrelError::NotFound(_))
        ),
        "retained TableHandle after DOCTOR quarantine must fail closed with NotFound"
    );
    drop(live_doc_gen);
    let _ = doc_db.gc().unwrap();
    assert!(
        !doc_tdir.exists(),
        "deferred quarantined table dir must be reclaimed by gc() once generation drops"
    );
}

#[test]
fn p1_4_concurrent_cold_sr_page_single_flight_and_encrypted_tamper_fail_closed() {
    let _fault_permit = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for encrypted in [false, true] {
        let dir = tempdir().unwrap();
        let passphrase = "wave2-single-flight-strong-passphrase";
        {
            let db = if encrypted {
                Database::create_encrypted(dir.path(), passphrase).unwrap()
            } else {
                Database::create(dir.path()).unwrap()
            };
            db.create_table("docs", wave2_hybrid_schema(64)).unwrap();

            // Insert 256 rows with compressible 4 KiB bodies + 64-d embeddings so
            // both `body` (DecodedPageCache) and `vec` (embedding_pages) are
            // compressed Zstd pages on disk.
            let rows: Vec<_> = (1..=256i64)
                .map(|id| {
                    let mut body = format!("cold_sf_row_{id:04} ").into_bytes();
                    body.resize(4096, b'A' + (id % 26) as u8);
                    let mut v = vec![0.01f32; 64];
                    v[(id as usize) % 64] = 1.0;
                    make_row(id, 7, None, v, &[(1, 1.0)], body, b"u")
                })
                .collect();
            db.bulk_load("docs", rows).unwrap();
            db.checkpoint_with_options(CheckpointOptions {
                compression: RunCompression::Zstd(3),
            })
            .unwrap();
        }

        // Reopen completely cold (empty decoded_cache & embedding_pages).
        // Use a deterministic fault-hook gate on `page.singleflight.leader_entered`
        // (Wave 2 P2-02: zero sleeps!) to hold the first cold page leader while
        // a timed-out waiter proves deadline cancellation (Wave 2 P1-04) and 15
        // concurrent healthy readers coalesce deterministically.
        let db = Arc::new(if encrypted {
            Database::open_encrypted_with_options(dir.path(), passphrase, OpenOptions::default())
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
                    k: 16,
                },
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            projection: Some(vec![1, 4, 6]),
            limit: 8,
        };

        struct SignalOnDrop(Arc<(Mutex<bool>, Condvar)>);
        impl SignalOnDrop {
            fn new(flag: Arc<(Mutex<bool>, Condvar)>) -> Self {
                Self(flag)
            }
        }
        impl Drop for SignalOnDrop {
            fn drop(&mut self) {
                let (l, cv) = &*self.0;
                *l.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }

        let leader_entered = Arc::new((Mutex::new(false), Condvar::new()));
        let leader_release = Arc::new((Mutex::new(false), Condvar::new()));
        let leader_release_guard = SignalOnDrop::new(Arc::clone(&leader_release));
        let leader_hits = Arc::new(AtomicUsize::new(0));
        let entered_cb = Arc::clone(&leader_entered);
        let release_cb = Arc::clone(&leader_release);
        let hits_cb = Arc::clone(&leader_hits);
        let _sf_guard = ScopedGuard::new(
            "page.singleflight.leader_entered",
            Action::Callback(Arc::new(move |_| {
                if hits_cb.fetch_add(1, Ordering::SeqCst) == 0 {
                    {
                        let (l, cv) = &*entered_cb;
                        *l.lock().unwrap_or_else(|e| e.into_inner()) = true;
                        cv.notify_all();
                    }
                    let (l, cv) = &*release_cb;
                    let guard = l.lock().unwrap_or_else(|e| e.into_inner());
                    let (guard, timeout) = cv
                        .wait_timeout_while(guard, std::time::Duration::from_secs(10), |go| !*go)
                        .unwrap_or_else(|e| e.into_inner());
                    assert!(
                        *guard && !timeout.timed_out(),
                        "leader callback timed out waiting for release"
                    );
                }
            })),
        );

        // Launch leader thread first so it parks deterministically on the first
        // cold page decode. Signal `leader_entered` on drop too so an early
        // error/panic never hangs the main thread (Wave 2 v3 P0-03).
        let leader_handle = {
            let db_ref = Arc::clone(&db);
            let req_c = req.clone();
            let entered_exit = Arc::clone(&leader_entered);
            std::thread::spawn(move || {
                let _exit_signal = SignalOnDrop::new(entered_exit);
                let (hits, trace) = QueryTrace::capture(|| {
                    db_ref.search_for_current_principal("docs", &req_c).unwrap()
                });
                (hits, trace.singleflight_coalesced_decodes)
            })
        };
        {
            let (l, cv) = &*leader_entered;
            let guard = l.lock().unwrap_or_else(|e| e.into_inner());
            let (guard, timeout) = cv
                .wait_timeout_while(guard, std::time::Duration::from_secs(10), |s| !*s)
                .unwrap_or_else(|e| e.into_inner());
            assert!(
                *guard && !timeout.timed_out(),
                "encrypted={encrypted}: timed out waiting for cold single-flight leader"
            );
            assert!(
                leader_hits.load(Ordering::SeqCst) > 0,
                "encrypted={encrypted}: leader finished without hitting page.singleflight.leader_entered"
            );
        }

        // Wave 2 v4 P2-01: launch the 15 healthy waiters FIRST and wait until
        // ALL 15 are confirmed registered in `SingleFlight` before spawning
        // the 2 deadline waiters so deadline-waiter joins can never count
        // toward the 15 healthy-waiter gate!
        let waiters_before = db.decoded_inflight_waiters_joined();
        let healthy_barrier = Arc::new(Barrier::new(15));
        let mut waiter_handles = Vec::with_capacity(15);
        for _ in 0..15 {
            let db_ref = Arc::clone(&db);
            let b = Arc::clone(&healthy_barrier);
            let req_c = req.clone();
            waiter_handles.push(std::thread::spawn(move || {
                b.wait();
                let (hits, trace) = QueryTrace::capture(|| {
                    db_ref.search_for_current_principal("docs", &req_c).unwrap()
                });
                (hits, trace.singleflight_coalesced_decodes)
            }));
        }
        let join_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while db.decoded_inflight_waiters_joined() < waiters_before + 15 {
            assert!(
                std::time::Instant::now() < join_deadline,
                "encrypted={encrypted}: timed out waiting for all 15 healthy waiters to join single-flight (got {})",
                db.decoded_inflight_waiters_joined() - waiters_before
            );
            std::thread::yield_now();
        }

        // Now launch 1 search deadline waiter + 1 direct
        // `retrieve_for_principal_with_context` deadline waiter (P1-03) while
        // the leader is still parked and all 15 healthy waiters are coalescing.
        let dl_barrier = Arc::new(Barrier::new(2));
        let (dl_search_tx, dl_search_rx) = std::sync::mpsc::channel();
        let deadline_search_waiter = {
            let db_ref = Arc::clone(&db);
            let b = Arc::clone(&dl_barrier);
            let req_c = req.clone();
            std::thread::spawn(move || {
                b.wait();
                let short_ctx =
                    AiExecutionContext::with_timeout(std::time::Duration::from_millis(25), 100_000);
                let res = db_ref.search_for_principal_with_context(
                    "docs",
                    &req_c,
                    None,
                    Some(&short_ctx),
                );
                let _ = dl_search_tx.send(res);
            })
        };
        let (dl_retrieve_tx, dl_retrieve_rx) = std::sync::mpsc::channel();
        let deadline_retrieve_waiter = {
            let db_ref = Arc::clone(&db);
            let b = Arc::clone(&dl_barrier);
            let retriever = Retriever::Sparse {
                column_id: 5,
                query: vec![(1, 1.0)],
                k: 16,
            };
            std::thread::spawn(move || {
                b.wait();
                let short_ctx =
                    AiExecutionContext::with_timeout(std::time::Duration::from_millis(25), 100_000);
                let res = db_ref.retrieve_for_principal_with_context(
                    "docs",
                    &retriever,
                    None,
                    Some(&short_ctx),
                );
                let _ = dl_retrieve_tx.send(res);
            })
        };

        // Wait bounded (5s) for BOTH deadline-limited waiters to abort with
        // `DeadlineExceeded` BEFORE releasing the leader (P0-03, P1-03).
        let dl_search_res = dl_search_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("search deadline waiter timed out while leader held single-flight");
        let dl_retrieve_res = dl_retrieve_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("retrieve_for_principal_with_context deadline waiter timed out while leader held single-flight");

        // Release the leader BEFORE joining threads so no thread can ever hang.
        drop(leader_release_guard);
        deadline_search_waiter.join().unwrap();
        deadline_retrieve_waiter.join().unwrap();
        assert!(
            matches!(dl_search_res, Err(MongrelError::DeadlineExceeded)),
            "encrypted={encrypted}: search deadline waiter must exit with DeadlineExceeded while leader holds, got {dl_search_res:?}"
        );
        assert!(
            matches!(dl_retrieve_res, Err(MongrelError::DeadlineExceeded)),
            "encrypted={encrypted}: retrieve_for_principal_with_context deadline waiter must exit with DeadlineExceeded while leader holds, got {dl_retrieve_res:?}"
        );
        let extract_sig = |hits: Vec<mongreldb_core::query::SearchHit>| {
            assert_eq!(hits.len(), 8);
            hits.into_iter()
                .map(|h| {
                    let Value::Int64(id) = h.cells[0].1 else {
                        panic!("expected id");
                    };
                    let Value::Embedding(vec) = &h.cells[1].1 else {
                        panic!("expected embedding");
                    };
                    let Value::Bytes(body) = &h.cells[2].1 else {
                        panic!("expected body");
                    };
                    assert_eq!(vec.len(), 64);
                    assert!(body.starts_with(format!("cold_sf_row_{id:04} ").as_bytes()));
                    (id, body[..24].to_vec(), vec.len())
                })
                .collect::<Vec<_>>()
        };
        let (leader_hits_vec, leader_coalesced) = leader_handle.join().unwrap();
        let first_sig = extract_sig(leader_hits_vec);
        let mut total_coalesced = leader_coalesced;
        for h in waiter_handles {
            let (hits, coalesced) = h.join().unwrap();
            assert_eq!(
                extract_sig(hits),
                first_sig,
                "all concurrent readers must see identical results"
            );
            total_coalesced += coalesced;
        }
        assert!(
            total_coalesced >= 15,
            "encrypted={encrypted}: expected deterministic single-flight coalescing across held waiters, got {total_coalesced}"
        );
        drop(_sf_guard);
        drop(db);

        // Tamper test on encrypted DB: corrupt a byte in the `.sr` page payload
        // on disk and verify concurrent cold readers ALL fail closed with zero
        // deadlock or leaked plaintext.
        if encrypted {
            let mut sr_files = Vec::new();
            fn find_sr(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
                for entry in std::fs::read_dir(dir).unwrap().flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        find_sr(&path, out);
                    } else if path.extension().and_then(|e| e.to_str()) == Some("sr") {
                        out.push(path);
                    }
                }
            }
            find_sr(dir.path(), &mut sr_files);
            assert!(!sr_files.is_empty());
            for sr_path in &sr_files {
                let mut bytes = std::fs::read(sr_path).unwrap();
                let mid = bytes.len() / 2;
                bytes[mid] ^= 0xFF;
                std::fs::write(sr_path, bytes).unwrap();
            }
            let open_res = Database::open_encrypted_with_options(
                dir.path(),
                passphrase,
                OpenOptions::default(),
            );
            match open_res {
                Err(_) => {
                    // Fail-closed at open (run checksum verification rejected tamper).
                }
                Ok(db) => {
                    let db = Arc::new(db);
                    let b = Arc::new(Barrier::new(8));
                    let handles: Vec<_> = (0..8)
                        .map(|_| {
                            let db_ref = Arc::clone(&db);
                            let b_ref = Arc::clone(&b);
                            let req_c = req.clone();
                            std::thread::spawn(move || {
                                b_ref.wait();
                                db_ref.search_for_current_principal("docs", &req_c)
                            })
                        })
                        .collect();
                    for h in handles {
                        assert!(
                            h.join().unwrap().is_err(),
                            "corrupted encrypted .sr page must fail closed for every waiter"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn p1_6_persisted_fm_single_pass_recovery_and_checkpoint_collapse_parity() {
    let _fault_permit = FAULT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempdir().unwrap();

    // Wave 2 P2-03: seed 8 genuine persisted FM base segments via 8
    // write -> checkpoint -> reopen cycles so the subsequent checkpoint MUST
    // enter the 8-base FM collapse branch (matching `wave1_fault_barriers`).
    for seg in 1..=8i64 {
        let db = if seg == 1 {
            let db = Database::create(dir.path()).unwrap();
            db.create_table("docs", wave2_hybrid_schema(4)).unwrap();
            db
        } else {
            Database::open(dir.path()).unwrap()
        };
        let handle = db.table("docs").unwrap();
        let mut guard = handle.lock();
        guard
            .put(make_row(
                seg,
                1,
                None,
                unit_vec(4, seg as usize),
                &[(1, 1.0)],
                format!("fm_base_seg_{seg:02}_alpha").into_bytes(),
                b"u",
            ))
            .unwrap();
        guard.commit().unwrap();
        drop(guard);
        db.checkpoint_with_options(CheckpointOptions::default())
            .unwrap();
    }

    // Reopen cold with 8 lazy persisted FM segments, verify `loaded` is cold
    // (0), append 12 delta rows across read-generation seals, checkpoint
    // through the 8-base collapse branch (asserting `fm.checkpoint_collapse.after_decode`
    // fires AND `loaded` stays 0!), then reopen and verify exact base + delta hits.
    {
        let db = Database::open(dir.path()).unwrap();
        {
            let handle = db.table("docs").unwrap();
            let guard = handle.read();
            assert_eq!(
                guard.fm_persisted_layer_count(8),
                8,
                "reopened table must hold 8 lazy persisted FM segments before collapse"
            );
            assert_eq!(
                guard.fm_persisted_loaded_count(8),
                0,
                "persisted FM segments must start lazily unloaded"
            );
        }
        let handle = db.table("docs").unwrap();
        for extra in 101..=112i64 {
            let mut guard = handle.lock();
            guard
                .put(make_row(
                    extra,
                    1,
                    None,
                    unit_vec(4, extra as usize),
                    &[(1, 1.0)],
                    format!("fm_delta_token_{extra:03}_beta").into_bytes(),
                    b"u",
                ))
                .unwrap();
            guard.commit().unwrap();
            let _ = guard.publish_read_generation().unwrap();
        }
        let collapse_entered = Arc::new(AtomicUsize::new(0));
        let ce = Arc::clone(&collapse_entered);
        let _collapse_guard = ScopedGuard::new(
            "fm.checkpoint_collapse.after_decode",
            Action::Callback(Arc::new(move |_| {
                ce.fetch_add(1, Ordering::SeqCst);
            })),
        );
        // Capture a read generation pinned BEFORE checkpoint so we can also
        // confirm the pre-checkpoint persisted FM segments' `loaded` stays 0!
        let (pinned_gen, _) = handle.read_generation_with_context(None).unwrap();
        db.checkpoint_with_options(CheckpointOptions::default())
            .unwrap();
        assert_eq!(
            collapse_entered.load(Ordering::SeqCst),
            1,
            "checkpoint MUST enter the 8-base FM collapse branch"
        );
        assert_eq!(
            pinned_gen.fm_persisted_loaded_count(8),
            0,
            "single-pass persisted FM recovery during collapse must NEVER warm `loaded`"
        );
        drop(pinned_gen);
    }

    let db = Database::open(dir.path()).unwrap();
    for seg in 1..=8i64 {
        let q_base = Query::new().and(Condition::FmContains {
            column_id: 8,
            pattern: format!("fm_base_seg_{seg:02}_alpha").into_bytes(),
        });
        let r_base = db
            .query_for_current_principal("docs", &q_base, None)
            .unwrap();
        assert_eq!(r_base.len(), 1);
        assert_eq!(r_base[0].columns.get(&1), Some(&Value::Int64(seg)));
    }
    for extra in [101i64, 107, 112] {
        let q_delta = Query::new().and(Condition::FmContains {
            column_id: 8,
            pattern: format!("fm_delta_token_{extra:03}_beta").into_bytes(),
        });
        let r_delta = db
            .query_for_current_principal("docs", &q_delta, None)
            .unwrap();
        assert_eq!(r_delta.len(), 1);
        assert_eq!(r_delta[0].columns.get(&1), Some(&Value::Int64(extra)));
    }
}
