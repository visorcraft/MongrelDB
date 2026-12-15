//! Tests for `Database::checkpoint()` — deterministic-stable byte image.
//!
//! After checkpoint:
//!   - All data is durable in sorted runs (no memtable data)
//!   - Ordinary tables compact to one run. Wide append-only payload tables may retain several.
//!   - At most one WAL segment exists (the fresh active segment)
//!   - The active WAL segment has 0 records (just the header)
//!   - Reopening yields the same data

use mongreldb_core::{schema::*, Database, Value};
use std::sync::{mpsc, Arc};
use tempfile::tempdir;

fn make_schema() -> Schema {
    Schema {
        schema_id: 0,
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
                name: "name".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

#[test]
fn checkpoint_produces_stable_directory() {
    let dir = tempdir().unwrap();

    // Create + populate
    let db = Database::create(dir.path()).unwrap();
    db.create_table("items", make_schema()).unwrap();

    let handle = db.table("items").unwrap();
    {
        let mut t = handle.lock();
        t.put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"alice".to_vec())),
        ])
        .unwrap();
        t.put(vec![
            (1, Value::Int64(2)),
            (2, Value::Bytes(b"bob".to_vec())),
        ])
        .unwrap();
        t.put(vec![
            (1, Value::Int64(3)),
            (2, Value::Bytes(b"carol".to_vec())),
        ])
        .unwrap();
        t.commit().unwrap();
    }

    // Verify data is visible
    assert_eq!(handle.lock().count(), 3);

    // Snapshot
    db.checkpoint().unwrap();

    // Verify: no more than one WAL segment, and it should be header-only
    let wal_dir = dir.path().join("_wal");
    let segments: Vec<_> = std::fs::read_dir(&wal_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "wal"))
        .collect();
    assert!(
        segments.len() <= 1,
        "expected at most 1 WAL segment after checkpoint, found {}",
        segments.len()
    );
    if let Some(seg) = segments.first() {
        let size = seg.metadata().unwrap().len();
        assert!(
            size < 1024,
            "WAL segment should be header-only after checkpoint, got {} bytes",
            size
        );
    }

    // Verify: each table has exactly one sorted run
    let tables_dir = dir.path().join("tables");
    for entry in std::fs::read_dir(&tables_dir).unwrap() {
        let entry = entry.unwrap();
        let runs_dir = entry.path().join("_runs");
        if runs_dir.exists() {
            let runs: Vec<_> = std::fs::read_dir(&runs_dir)
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|ext| ext == "sr"))
                .collect();
            assert_eq!(
                runs.len(),
                1,
                "expected exactly 1 sorted run per table after checkpoint"
            );
        }
    }
}

#[test]
fn not_null_bytes_pk_tombstone_reopens_after_checkpoint() {
    let dir = tempdir().unwrap();
    let schema = Schema {
        schema_id: 1,
        columns: vec![ColumnDef {
            id: 1,
            name: "sequence_name".into(),
            ty: TypeId::Bytes,
            flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
            default_value: None,
            embedding_source: None,
        }],
        indexes: vec![],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    };
    {
        let db = Database::create_encrypted(dir.path(), "tombstone-pass").unwrap();
        db.create_table("sequences", schema).unwrap();
        let (_, rids) = db
            .transaction_with_row_ids(|txn| {
                txn.put("sequences", vec![(1, Value::Bytes(b"accounts".to_vec()))])?;
                Ok(())
            })
            .unwrap();
        db.transaction(|txn| {
            txn.delete("sequences", rids[0])?;
            Ok(())
        })
        .unwrap();
        db.checkpoint().unwrap();
    }
    let db = Database::open_encrypted(dir.path(), "tombstone-pass").unwrap();
    let rows = db.rows_for("sequences", None).unwrap();
    assert!(
        rows.is_empty(),
        "the deleted sequence must stay deleted after reopen, got {} rows",
        rows.len()
    );
}

#[test]
fn checkpoint_preserves_data_after_reopen() {
    let dir = tempdir().unwrap();

    // Create + populate
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("data", make_schema()).unwrap();
        let handle = db.table("data").unwrap();
        {
            let mut t = handle.lock();
            t.put(vec![
                (1, Value::Int64(42)),
                (2, Value::Bytes(b"answer".to_vec())),
            ])
            .unwrap();
            t.commit().unwrap();
        }
        db.checkpoint().unwrap();
    }
    // Database handle dropped (lock released)

    // Reopen and verify data
    let db = Database::open(dir.path()).unwrap();
    let handle = db.table("data").unwrap();
    let mut g = handle.lock();

    assert_eq!(g.count(), 1, "count should include all rows");

    // Query PK = 42
    use mongreldb_core::query::{Condition, Query};
    let key = Value::Int64(42).encode_key();
    let mut q = Query::new();
    q = q.and(Condition::Pk(key));
    let rows = g.query(&q).unwrap();
    assert_eq!(rows.len(), 1, "PK query should find the row");
}

#[test]
fn commit_after_checkpoint_uses_the_new_durable_wal() {
    let dir = tempdir().unwrap();
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("data", make_schema()).unwrap();
        db.transaction(|transaction| {
            transaction.put(
                "data",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"before".to_vec()))],
            )
        })
        .unwrap();
        db.checkpoint().unwrap();
        db.transaction(|transaction| {
            transaction.put(
                "data",
                vec![(1, Value::Int64(2)), (2, Value::Bytes(b"after".to_vec()))],
            )
        })
        .unwrap();
    }

    let db = Database::open(dir.path()).unwrap();
    assert_eq!(db.table("data").unwrap().lock().count(), 2);
}

#[test]
fn checkpoint_blocks_commit_until_wal_reset_finishes() {
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    db.create_table("data", make_schema()).unwrap();
    db.transaction(|transaction| {
        transaction.put(
            "data",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"before".to_vec()))],
        )
    })
    .unwrap();

    let (at_reset_tx, at_reset_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let checkpoint_db = Arc::clone(&db);
    let checkpoint = std::thread::spawn(move || {
        checkpoint_db.checkpoint_controlled(|| {
            at_reset_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            Ok(())
        })
    });
    at_reset_rx.recv().unwrap();

    let (commit_started_tx, commit_started_rx) = mpsc::channel();
    let (commit_done_tx, commit_done_rx) = mpsc::channel();
    let commit_db = Arc::clone(&db);
    let commit = std::thread::spawn(move || {
        commit_started_tx.send(()).unwrap();
        let result = commit_db.transaction(|transaction| {
            transaction.put(
                "data",
                vec![(1, Value::Int64(2)), (2, Value::Bytes(b"after".to_vec()))],
            )
        });
        commit_done_tx.send(result).unwrap();
    });
    commit_started_rx.recv().unwrap();
    assert!(commit_done_rx
        .recv_timeout(std::time::Duration::from_millis(50))
        .is_err());

    release_tx.send(()).unwrap();
    checkpoint.join().unwrap().unwrap();
    commit_done_rx.recv().unwrap().unwrap();
    commit.join().unwrap();
    drop(db);

    let reopened = Database::open(dir.path()).unwrap();
    assert_eq!(reopened.table("data").unwrap().lock().count(), 2);
}

#[test]
fn failed_strict_flush_keeps_old_wal_for_recovery() {
    let dir = tempdir().unwrap();
    let table_id;
    {
        let db = Database::create(dir.path()).unwrap();
        table_id = db.create_table("data", make_schema()).unwrap();
        db.transaction(|transaction| {
            transaction.put(
                "data",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"value".to_vec()))],
            )
        })
        .unwrap();
        let manifest = dir
            .path()
            .join("tables")
            .join(table_id.to_string())
            .join("_mf");
        let saved_manifest = manifest.with_extension("saved");
        std::fs::rename(&manifest, &saved_manifest).unwrap();
        std::fs::create_dir(&manifest).unwrap();
        assert!(db.checkpoint().is_err());
        let wal_files = std::fs::read_dir(dir.path().join("_wal"))
            .unwrap()
            .filter_map(|entry| entry.ok())
            .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "wal"))
            .count();
        assert!(wal_files >= 1);
        std::fs::remove_dir(&manifest).unwrap();
        std::fs::rename(&saved_manifest, &manifest).unwrap();
    }

    let reopened = Database::open(dir.path()).unwrap();
    assert_eq!(reopened.table("data").unwrap().lock().count(), 1);
}

#[test]
fn snapshot_is_idempotent() {
    let dir = tempdir().unwrap();

    let db = Database::create(dir.path()).unwrap();
    db.create_table("t", make_schema()).unwrap();
    let handle = db.table("t").unwrap();
    {
        let mut t = handle.lock();
        t.put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"x".to_vec()))])
            .unwrap();
        t.commit().unwrap();
    }

    // First checkpoint
    db.checkpoint().unwrap();

    // Snapshot the directory listing
    let listing1: Vec<String> = list_all_files(dir.path());

    // Second checkpoint (should be a no-op or produce the same files)
    db.checkpoint().unwrap();

    let listing2: Vec<String> = list_all_files(dir.path());

    // The set of files should be the same (segment numbers may differ
    // if rotation happened, but count should match).
    assert_eq!(
        listing1.len(),
        listing2.len(),
        "directory file count should be stable after repeated checkpoints"
    );
}

#[test]
fn checkpoint_persists_db_epoch_for_history_retention_and_future_writes() {
    let dir = tempdir().unwrap();
    let pre_checkpoint_epoch;
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("items", make_schema()).unwrap();
        db.transaction(|tx| {
            tx.put(
                "items",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"one".to_vec()))],
            )
        })
        .unwrap();
        db.set_history_retention_epochs(0).unwrap();
        pre_checkpoint_epoch = db.snapshot().0.epoch;
        db.checkpoint().unwrap();
    }

    let reopened = Database::open(dir.path()).unwrap();
    assert!(
        reopened.snapshot().0.epoch >= pre_checkpoint_epoch,
        "reopened epoch {:?} must not regress below {:?}",
        reopened.snapshot().0.epoch,
        pre_checkpoint_epoch
    );
    reopened
        .transaction(|tx| {
            tx.put(
                "items",
                vec![(1, Value::Int64(2)), (2, Value::Bytes(b"two".to_vec()))],
            )
        })
        .unwrap();
    assert!(reopened.snapshot().0.epoch > pre_checkpoint_epoch);
    assert_eq!(reopened.table("items").unwrap().lock().count(), 2);
}

#[test]
fn bulk_load_hybrid_table_survives_reopen_without_checkpoint() {
    use mongreldb_core::index::encode_sparse_text_v1;
    use mongreldb_core::query::{Condition, Query};

    let dir = tempdir().unwrap();
    let schema = Schema {
        schema_id: 0,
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
                name: "body".into(),
                ty: TypeId::Bytes,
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
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 4 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "idx_fm".into(),
                column_id: 2,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_sparse".into(),
                column_id: 3,
                kind: IndexKind::Sparse,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_ann".into(),
                column_id: 4,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        m: 8,
                        ef_construction: 32,
                        ef_search: 32,
                        quantization: AnnQuantization::Dense,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    };

    let bulk_epoch;
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("chunks", schema).unwrap();
        let rows = vec![
            vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"alpha_chunk beta_token".to_vec())),
                (
                    3,
                    Value::Bytes(encode_sparse_text_v1(b"alpha_chunk beta_token", 4096)),
                ),
                (4, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
            ],
            vec![
                (1, Value::Int64(2)),
                (2, Value::Bytes(b"gamma_chunk delta_token".to_vec())),
                (
                    3,
                    Value::Bytes(encode_sparse_text_v1(b"gamma_chunk delta_token", 4096)),
                ),
                (4, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
            ],
        ];
        bulk_epoch = db.bulk_load("chunks", rows).unwrap();
    }

    let reopened = Database::open(dir.path()).unwrap();
    assert!(reopened.snapshot().0.epoch >= bulk_epoch);
    let handle = reopened.table("chunks").unwrap();
    let mut table = handle.lock();
    assert_eq!(table.count(), 2);

    let fm_rows = table
        .query(&Query::new().and(Condition::FmContains {
            column_id: 2,
            pattern: b"beta_token".to_vec(),
        }))
        .unwrap();
    assert_eq!(fm_rows.len(), 1);
    assert_eq!(fm_rows[0].columns.get(&1), Some(&Value::Int64(1)));

    let ann_rows = table
        .query(&Query::new().and(Condition::Ann {
            column_id: 4,
            query: vec![0.0, 1.0, 0.0, 0.0],
            k: 1,
        }))
        .unwrap();
    assert_eq!(ann_rows.len(), 1);
    assert_eq!(ann_rows[0].columns.get(&1), Some(&Value::Int64(2)));
}

#[test]
fn database_bulk_load_preserves_replication_cdc_and_pitr_with_zero_retention() {
    use mongreldb_core::pitr::{restore_pitr, PitrCredentials, PitrTarget};

    let source = tempdir().unwrap();
    let archive_parent = tempdir().unwrap();
    let restore_parent = tempdir().unwrap();
    let archive = archive_parent.path().join("archive");

    let db = Database::create(source.path()).unwrap();
    db.create_table("items", make_schema()).unwrap();
    let base = db.create_pitr_archive(&archive).unwrap();

    // Default replication WAL retention is 0; bulk_load must still log rows to
    // the shared WAL for PITR, incremental replication, and CDC.
    let bulk_epoch = db
        .bulk_load(
            "items",
            vec![
                vec![(1, Value::Int64(10)), (2, Value::Bytes(b"ten".to_vec()))],
                vec![(1, Value::Int64(20)), (2, Value::Bytes(b"twenty".to_vec()))],
            ],
        )
        .unwrap();

    // Incremental replication observes the bulk-loaded commit without needing a snapshot.
    let repl = db.replication_batch_since(base.through_epoch).unwrap();
    assert!(!repl.requires_snapshot);
    assert!(
        repl.records
            .iter()
            .any(|r| matches!(r.op, mongreldb_core::wal::Op::Put { .. })),
        "replication batch must contain Put records from Database::bulk_load"
    );

    // CDC observes the bulk-loaded rows.
    let cdc = db.change_events_since(None).unwrap();
    assert!(!cdc.gap);
    let put_rows: usize = cdc
        .events
        .iter()
        .filter(|e| e.op == "put" && e.table == "items")
        .map(|e| {
            e.data
                .as_ref()
                .and_then(|d| d.as_array())
                .map_or(0, Vec::len)
        })
        .sum();
    assert_eq!(put_rows, 2);

    // PITR archive + restore reproduces every bulk-loaded row.
    let archived = db.archive_pitr(&archive).unwrap();
    assert_eq!(archived.through_epoch, bulk_epoch.0);
    let dest = restore_parent.path().join("restored");
    restore_pitr(
        &archive,
        &dest,
        PitrTarget::Epoch(bulk_epoch.0),
        PitrCredentials::None,
    )
    .unwrap();
    let restored = Database::open(&dest).unwrap();
    assert_eq!(restored.table("items").unwrap().lock().count(), 2);
}

#[test]
fn database_bulk_load_enforces_check_constraints_and_without_rowid() {
    use mongreldb_core::constraint::{CheckConstraint, CheckExpr, TableConstraints};

    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();

    // Table with CHECK (id > 0).
    let mut checked_schema = make_schema();
    checked_schema.constraints = TableConstraints {
        checks: vec![CheckConstraint {
            id: 1,
            name: "id_positive".into(),
            expr: CheckExpr::Gt(
                Box::new(CheckExpr::Col(1)),
                Box::new(CheckExpr::Lit(Value::Int64(0))),
            ),
        }],
        ..TableConstraints::default()
    };
    db.create_table("checked", checked_schema).unwrap();
    assert!(db
        .bulk_load(
            "checked",
            vec![
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"ok".to_vec()))],
                vec![(1, Value::Int64(-5)), (2, Value::Bytes(b"bad".to_vec()))],
            ],
        )
        .is_err());
    assert_eq!(db.table("checked").unwrap().lock().count(), 0);
    db.bulk_load(
        "checked",
        vec![vec![
            (1, Value::Int64(7)),
            (2, Value::Bytes(b"good".to_vec())),
        ]],
    )
    .unwrap();
    assert_eq!(db.table("checked").unwrap().lock().count(), 1);

    // WITHOUT ROWID (`clustered = true`) table derives clustered RowIds via
    // coordinated transactions (both non-spilled and spilled paths) and
    // preserves exact physical RowIds across flush/checkpoint/reopen.
    let mut clustered_schema = make_schema();
    clustered_schema.clustered = true;
    db.create_table("clustered_mem", clustered_schema.clone())
        .unwrap();
    db.bulk_load(
        "clustered_mem",
        vec![
            vec![
                (1, Value::Int64(42)),
                (2, Value::Bytes(b"forty-two-v1".to_vec())),
            ],
            vec![(1, Value::Int64(9)), (2, Value::Bytes(b"nine".to_vec()))],
            vec![
                (1, Value::Int64(42)),
                (2, Value::Bytes(b"forty-two-v2".to_vec())),
            ],
        ],
    )
    .unwrap();

    // Force spilling into a uniform-epoch `.sr` run on a second clustered table.
    db.create_table("clustered_spilled", clustered_schema)
        .unwrap();
    db.set_spill_threshold(1);
    db.bulk_load(
        "clustered_spilled",
        vec![
            vec![(1, Value::Int64(100)), (2, Value::Bytes(b"v1".to_vec()))],
            vec![(1, Value::Int64(7)), (2, Value::Bytes(b"seven".to_vec()))],
            vec![(1, Value::Int64(100)), (2, Value::Bytes(b"v2".to_vec()))],
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"one".to_vec()))],
        ],
    )
    .unwrap();

    let assert_clustered_physical_ids =
        |database: &Database, table_name: &str, expected: &[(i64, &[u8])]| {
            let handle = database.table(table_name).unwrap();
            let mut t = handle.lock();
            assert_eq!(t.count(), expected.len() as u64, "table {table_name} count");
            let snap = t.snapshot();
            for &(pk, val) in expected {
                let expected_rid = mongreldb_core::engine::clustered_row_id(&Value::Int64(pk));
                let direct = t.get(expected_rid, snap).unwrap_or_else(|| {
                    panic!(
                        "{table_name}: missing row at clustered RowId {expected_rid} for pk {pk}"
                    )
                });
                assert_eq!(direct.row_id, expected_rid);
                assert_eq!(direct.columns.get(&1), Some(&Value::Int64(pk)));
                assert_eq!(direct.columns.get(&2), Some(&Value::Bytes(val.to_vec())));
                let q = mongreldb_core::query::Query::new().and(
                    mongreldb_core::query::Condition::Pk(Value::Int64(pk).encode_key()),
                );
                let rows = t.query(&q).unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(rows[0].row_id, expected_rid);
                assert_eq!(rows[0].columns.get(&2), Some(&Value::Bytes(val.to_vec())));
            }
        };

    let mem_expected: &[(i64, &[u8])] = &[(42, b"forty-two-v2"), (9, b"nine")];
    let spill_expected: &[(i64, &[u8])] = &[(100, b"v2"), (7, b"seven"), (1, b"one")];
    assert_clustered_physical_ids(&db, "clustered_mem", mem_expected);
    assert_clustered_physical_ids(&db, "clustered_spilled", spill_expected);

    db.checkpoint().unwrap();
    drop(db);

    let reopened = Database::open(dir.path()).unwrap();
    assert_clustered_physical_ids(&reopened, "clustered_mem", mem_expected);
    assert_clustered_physical_ids(&reopened, "clustered_spilled", spill_expected);
}

#[test]
fn mounted_table_rejects_direct_bulk_load_variants_including_unprivileged_principal() {
    use mongreldb_core::auth::Permission;
    use mongreldb_core::columnar::NativeColumn;
    use mongreldb_core::MongrelError;

    let dir = tempdir().unwrap();
    {
        let admin = Database::create_with_credentials(dir.path(), "admin", "admin-pw").unwrap();
        admin.create_table("items", make_schema()).unwrap();
        admin.create_user("reader", "reader-pw").unwrap();
        admin.create_role("ro").unwrap();
        admin
            .grant_permission(
                "ro",
                Permission::Select {
                    table: "items".into(),
                },
            )
            .unwrap();
        admin.grant_role("reader", "ro").unwrap();

        let handle = admin.table("items").unwrap();
        let mut t = handle.lock();
        assert!(matches!(
            t.bulk_load(vec![vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"a".to_vec()))
            ]]),
            Err(MongrelError::InvalidArgument(_))
        ));
        let cols = vec![
            (
                1,
                NativeColumn::Int64 {
                    data: vec![1],
                    validity: vec![1],
                },
            ),
            (
                2,
                NativeColumn::Bytes {
                    values: b"a".to_vec(),
                    offsets: vec![0, 1],
                    validity: vec![1],
                },
            ),
        ];
        assert!(matches!(
            t.bulk_load_columns(cols.clone()),
            Err(MongrelError::InvalidArgument(_))
        ));
        assert!(matches!(
            t.bulk_load_fast(cols),
            Err(MongrelError::InvalidArgument(_))
        ));
        assert_eq!(t.count(), 0);
    }

    // A principal without INSERT permission cannot bypass authorization via direct
    // bulk_load* on a mounted table handle OR via Database::bulk_load.
    let reader = Database::open_with_credentials(dir.path(), "reader", "reader-pw").unwrap();
    assert!(matches!(
        reader.bulk_load(
            "items",
            vec![vec![(1, Value::Int64(2)), (2, Value::Bytes(b"b".to_vec()))]]
        ),
        Err(MongrelError::PermissionDenied { .. })
    ));
    let handle = reader.table("items").unwrap();
    let mut t = handle.lock();
    assert!(matches!(
        t.bulk_load(vec![vec![
            (1, Value::Int64(2)),
            (2, Value::Bytes(b"b".to_vec()))
        ]]),
        Err(MongrelError::InvalidArgument(_))
    ));
    let cols = vec![
        (
            1,
            NativeColumn::Int64 {
                data: vec![2],
                validity: vec![1],
            },
        ),
        (
            2,
            NativeColumn::Bytes {
                values: b"b".to_vec(),
                offsets: vec![0, 1],
                validity: vec![1],
            },
        ),
    ];
    assert!(matches!(
        t.bulk_load_columns(cols.clone()),
        Err(MongrelError::InvalidArgument(_))
    ));
    assert!(matches!(
        t.bulk_load_fast(cols),
        Err(MongrelError::InvalidArgument(_))
    ));
    assert!(matches!(
        t.put_batch_returning(vec![vec![
            (1, Value::Int64(2)),
            (2, Value::Bytes(b"b".to_vec())),
        ]]),
        Err(MongrelError::PermissionDenied { .. })
    ));
    assert_eq!(t.count(), 0);
}

#[test]
fn direct_table_bulk_load_preserves_committed_memtable_rows_on_reopen_and_rejects_clustered() {
    use mongreldb_core::Table;

    // 1. Native schema: committed memtable rows must survive direct Table::bulk_load + reopen.
    let dir = tempdir().unwrap();
    {
        let mut t = Table::create(dir.path(), make_schema(), 1).unwrap();
        t.put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"in_memtable".to_vec())),
        ])
        .unwrap();
        t.commit().unwrap();
        // Now bulk_load while row 1 sits committed in memtable (unflushed).
        t.bulk_load(vec![vec![
            (1, Value::Int64(2)),
            (2, Value::Bytes(b"bulk".to_vec())),
        ]])
        .unwrap();
        // Drop without calling flush()/close() — simulates abrupt crash after bulk_load.
    }
    let reopened = Table::open(dir.path()).unwrap();
    assert_eq!(
        reopened.count(),
        2,
        "committed memtable row must survive bulk_load reopen"
    );

    // 1b. Uncommitted pending writes must be rejected by Table::bulk_load.
    let pending_dir = tempdir().unwrap();
    let mut pending_t = Table::create(pending_dir.path(), make_schema(), 1).unwrap();
    pending_t
        .put(vec![
            (1, Value::Int64(999)),
            (2, Value::Bytes(b"pending".to_vec())),
        ])
        .unwrap();
    assert!(matches!(
        pending_t.bulk_load(vec![vec![
            (1, Value::Int64(2)),
            (2, Value::Bytes(b"bulk".to_vec())),
        ]]),
        Err(mongreldb_core::MongrelError::Conflict(_))
    ));

    // 2. Non-native Embedding schema: committed memtable rows must also survive bulk_load_rows.
    let emb_dir = tempdir().unwrap();
    let emb_schema = Schema {
        schema_id: 0,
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
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    };
    {
        let mut t = Table::create(emb_dir.path(), emb_schema, 1).unwrap();
        t.put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(vec![1.0, 0.0])),
        ])
        .unwrap();
        t.commit().unwrap();
        t.bulk_load(vec![vec![
            (1, Value::Int64(2)),
            (2, Value::Embedding(vec![0.0, 1.0])),
        ]])
        .unwrap();
    }
    assert_eq!(Table::open(emb_dir.path()).unwrap().count(), 2);

    // 3. Direct Table::bulk_load rejects WITHOUT ROWID (`clustered = true`).
    let cl_dir = tempdir().unwrap();
    let mut cl_schema = make_schema();
    cl_schema.clustered = true;
    let mut cl_table = Table::create(cl_dir.path(), cl_schema, 1).unwrap();
    assert!(matches!(
        cl_table.bulk_load(vec![vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"x".to_vec())),
        ]]),
        Err(mongreldb_core::MongrelError::InvalidArgument(_))
    ));
}

#[test]
fn history_retention_and_flush_table_enforce_ddl_authorization() {
    use mongreldb_core::auth::Permission;

    let dir = tempdir().unwrap();
    {
        let admin = Database::create_with_credentials(dir.path(), "admin", "admin-pw").unwrap();
        admin.create_table("items", make_schema()).unwrap();
        admin.create_user("worker", "worker-pw").unwrap();
        admin.create_role("writer").unwrap();
        admin
            .grant_permission(
                "writer",
                Permission::Insert {
                    table: "items".into(),
                },
            )
            .unwrap();
        admin
            .grant_permission(
                "writer",
                Permission::Select {
                    table: "items".into(),
                },
            )
            .unwrap();
        admin.grant_role("worker", "writer").unwrap();
    }

    let worker = Database::open_with_credentials(dir.path(), "worker", "worker-pw").unwrap();
    assert!(matches!(
        worker.set_history_retention_epochs(0),
        Err(mongreldb_core::MongrelError::PermissionDenied { .. })
    ));
    assert!(matches!(
        worker.flush_table("items"),
        Err(mongreldb_core::MongrelError::PermissionDenied { .. })
    ));
    // Non-DDL writer CAN still use authorized Database::bulk_load on granted table.
    worker
        .bulk_load(
            "items",
            vec![vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"ok".to_vec())),
            ]],
        )
        .unwrap();
    assert_eq!(worker.table("items").unwrap().lock().count(), 1);
}

#[test]
fn offline_validation_and_standalone_handles_cannot_call_replica_retention_hook() {
    use mongreldb_core::database::OpenOptions;
    use mongreldb_core::storage_mode::StorageMode;
    use mongreldb_core::MongrelError;
    use mongreldb_types::ids::{ClusterId, DatabaseId, NodeId};

    // 1. Standalone database + offline_validation handle.
    let standalone_dir = tempdir().unwrap();
    {
        let db = Database::create(standalone_dir.path()).unwrap();
        assert!(matches!(
            db.set_history_retention_epochs_for_replica(10),
            Err(MongrelError::InvalidArgument(_))
        ));
        assert_eq!(db.history_retention_epochs(), 0);
    }
    let meta_file = standalone_dir
        .path()
        .join("_meta")
        .join("history_retention");
    assert!(!meta_file.exists());
    {
        let ro = Database::open_with_options(
            standalone_dir.path(),
            OpenOptions::default().with_offline_validation(true),
        )
        .unwrap();
        assert!(ro.is_read_only_replica());
        assert!(matches!(
            ro.set_history_retention_epochs(10),
            Err(MongrelError::ReadOnlyReplica)
        ));
        assert!(matches!(
            ro.set_history_retention_epochs_for_replica(10),
            Err(MongrelError::ReadOnlyReplica)
        ));
        assert_eq!(ro.history_retention_epochs(), 0);
        assert!(
            !meta_file.exists(),
            "offline validation handle must never write _meta/history_retention"
        );
    }

    // 2. Cluster-replica directory opened via offline_validation vs open_cluster_replica.
    let cluster_dir = tempdir().unwrap();
    let cluster_id = ClusterId::from_bytes([1u8; 16]);
    let node_id = NodeId::from_bytes([3u8; 16]);
    let database_id = DatabaseId::from_bytes([2u8; 16]);
    let expected = StorageMode::ClusterReplica {
        cluster_id,
        node_id,
        database_id,
    };
    {
        let replica =
            Database::create_cluster_replica(cluster_dir.path(), cluster_id, node_id, database_id)
                .unwrap();
        // Public API rejects cluster replica; runtime hook succeeds.
        assert!(matches!(
            replica.set_history_retention_epochs(5),
            Err(MongrelError::ReadOnlyReplica)
        ));
        replica.set_history_retention_epochs_for_replica(5).unwrap();
        assert_eq!(replica.history_retention_epochs(), 5);
    }
    let cluster_meta = cluster_dir.path().join("_meta").join("history_retention");
    let before_bytes = std::fs::read(&cluster_meta).unwrap();
    {
        let offline = Database::open_with_options(
            cluster_dir.path(),
            OpenOptions::default().with_offline_validation(true),
        )
        .unwrap();
        assert!(matches!(
            offline.set_history_retention_epochs_for_replica(999),
            Err(MongrelError::ReadOnlyReplica)
        ));
        assert_eq!(offline.history_retention_epochs(), 5);
        assert_eq!(
            std::fs::read(&cluster_meta).unwrap(),
            before_bytes,
            "offline validation handle on cluster replica must not modify _meta/history_retention"
        );
    }
    {
        let runtime_replica =
            Database::open_cluster_replica(cluster_dir.path(), &expected).unwrap();
        runtime_replica
            .set_history_retention_epochs_for_replica(12)
            .unwrap();
        assert_eq!(runtime_replica.history_retention_epochs(), 12);
    }
}

#[test]
fn fm_index_descending_256_byte_doc_roundtrips_through_checkpoint_and_reopen() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind, IndexOptions};

    let dir = tempdir().unwrap();
    let desc_256: Vec<u8> = (0u8..=255u8).rev().collect();
    let mut schema = make_schema();
    schema.indexes.push(IndexDef {
        name: "fm_val".into(),
        column_id: 2,
        kind: IndexKind::FmIndex,
        predicate: None,
        options: IndexOptions::default(),
    });
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("bin", schema).unwrap();
        db.bulk_load(
            "bin",
            vec![vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(desc_256.clone())),
            ]],
        )
        .unwrap();
        db.checkpoint().unwrap();
    }
    let reopened = Database::open(dir.path()).unwrap();
    let handle = reopened.table("bin").unwrap();
    let mut t = handle.lock();
    let hits = t
        .query(&Query::new().and(Condition::FmContains {
            column_id: 2,
            pattern: vec![0xff, 0xfe, 0xfd],
        }))
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].columns.get(&2), Some(&Value::Bytes(desc_256)));
    let zero_hits = t
        .query(&Query::new().and(Condition::FmContains {
            column_id: 2,
            pattern: vec![0x01, 0x00],
        }))
        .unwrap();
    assert_eq!(zero_hits.len(), 1);
    let miss = t
        .query(&Query::new().and(Condition::FmContains {
            column_id: 2,
            pattern: vec![0x00, 0x01],
        }))
        .unwrap();
    assert!(miss.is_empty());
}

#[test]
fn mounted_clustered_delete_then_put_and_put_then_delete_match_wal_recovery() {
    let dir = tempdir().unwrap();
    let rid_42 = mongreldb_core::engine::clustered_row_id(&Value::Int64(42));
    let rid_99 = mongreldb_core::engine::clustered_row_id(&Value::Int64(99));

    {
        let db = Database::create(dir.path()).unwrap();
        let mut clustered_schema = make_schema();
        clustered_schema.clustered = true;
        db.create_table("cl", clustered_schema).unwrap();

        let handle = db.table("cl").unwrap();
        {
            let mut t = handle.lock();
            // Seed row 42 in epoch 1.
            t.put(vec![
                (1, Value::Int64(42)),
                (2, Value::Bytes(b"initial-42".to_vec())),
            ])
            .unwrap();
            t.commit().unwrap();

            // Sequence A: delete(rid_42) THEN put(pk=42) in the SAME mounted commit.
            // Both live mounted commit and WAL-only reopen must retain the replacement row.
            t.delete(rid_42).unwrap();
            t.put(vec![
                (1, Value::Int64(42)),
                (2, Value::Bytes(b"replaced-42".to_vec())),
            ])
            .unwrap();
            t.commit().unwrap();

            // Sequence B: put(pk=99) THEN delete(rid_99) in the SAME mounted commit.
            // Both live mounted commit and WAL-only reopen must leave row 99 deleted.
            t.put(vec![
                (1, Value::Int64(99)),
                (2, Value::Bytes(b"ephemeral-99".to_vec())),
            ])
            .unwrap();
            t.delete(rid_99).unwrap();
            t.commit().unwrap();

            // Verify live mounted state BEFORE reopening.
            let snap = t.snapshot();
            let got_42 = t
                .get(rid_42, snap)
                .expect("pk 42 must be live after delete-then-put");
            assert_eq!(
                got_42.columns.get(&2),
                Some(&Value::Bytes(b"replaced-42".to_vec()))
            );
            assert!(
                t.get(rid_99, snap).is_none(),
                "pk 99 must be deleted after put-then-delete"
            );
            assert_eq!(t.count(), 1);
        }
        // Drop WITHOUT calling checkpoint() or flush() so reopen performs WAL-only recovery.
    }

    let reopened = Database::open(dir.path()).unwrap();
    let handle = reopened.table("cl").unwrap();
    let t = handle.lock();
    let snap = t.snapshot();
    let got_42 = t
        .get(rid_42, snap)
        .expect("pk 42 must still be live after WAL-only recovery");
    assert_eq!(
        got_42.columns.get(&2),
        Some(&Value::Bytes(b"replaced-42".to_vec()))
    );
    assert!(
        t.get(rid_99, snap).is_none(),
        "pk 99 must remain deleted after WAL-only recovery"
    );
    assert_eq!(t.count(), 1);
}

#[test]
fn duplicate_column_ids_rejected_across_table_and_database_writes() {
    use mongreldb_core::{MongrelError, Table};

    let dup_pk = vec![
        (1, Value::Int64(42)),
        (1, Value::Int64(99)),
        (2, Value::Bytes(b"x".to_vec())),
    ];
    let dup_val = vec![
        (1, Value::Int64(42)),
        (2, Value::Bytes(b"a".to_vec())),
        (2, Value::Bytes(b"b".to_vec())),
    ];

    // Standalone Table::put / put_batch_returning.
    let sdir = tempdir().unwrap();
    let mut cl_schema = make_schema();
    cl_schema.clustered = true;
    let mut table = Table::create(sdir.path(), cl_schema.clone(), 1).unwrap();
    assert!(matches!(
        table.put(dup_pk.clone()),
        Err(MongrelError::InvalidArgument(_))
    ));
    assert!(matches!(
        table.put(dup_val.clone()),
        Err(MongrelError::InvalidArgument(_))
    ));
    assert!(matches!(
        table.put_batch_returning(vec![dup_pk.clone()]),
        Err(MongrelError::InvalidArgument(_))
    ));
    assert!(matches!(
        table.put_batch_returning(vec![dup_val.clone()]),
        Err(MongrelError::InvalidArgument(_))
    ));
    assert_eq!(table.count(), 0);

    // Database::bulk_load and Transaction::put / put_batch (non-spilled and spilled).
    let ddir = tempdir().unwrap();
    let db = Database::create(ddir.path()).unwrap();
    db.create_table("cl", cl_schema).unwrap();
    for threshold in [64 * 1024 * 1024, 1] {
        db.set_spill_threshold(threshold);
        assert!(matches!(
            db.bulk_load("cl", vec![dup_pk.clone()]),
            Err(MongrelError::InvalidArgument(_))
        ));
        assert!(matches!(
            db.bulk_load("cl", vec![dup_val.clone()]),
            Err(MongrelError::InvalidArgument(_))
        ));
        let mut tx = db.begin();
        assert!(matches!(
            tx.put("cl", dup_pk.clone()),
            Err(MongrelError::InvalidArgument(_))
        ));
        assert!(matches!(
            tx.put_batch("cl", vec![dup_val.clone()]),
            Err(MongrelError::InvalidArgument(_))
        ));
    }
    assert_eq!(db.table("cl").unwrap().lock().count(), 0);
}

#[test]
fn bound_batch_rejects_concurrent_in_place_add_column_before_commit() {
    use mongreldb_core::schema::{ColumnFlags, TypeId};
    use mongreldb_core::MongrelError;

    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("items", make_schema()).unwrap();
    let (tid, sid) = db.table_identity("items").unwrap();

    // Stage a bound batch while table is at (tid, sid).
    let mut tx = db.begin();
    tx.put_batch_bound(
        "items",
        tid,
        sid,
        vec![vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"before-alter".to_vec())),
        ]],
    )
    .unwrap();

    // Perform an in-place ADD COLUMN: table_id and mounted handle stay the same,
    // while schema_id advances from sid to sid + 1.
    db.add_column(
        "items",
        "extra",
        TypeId::Int64,
        ColumnFlags::empty().with(ColumnFlags::NULLABLE),
        None,
    )
    .unwrap();
    let (tid_after, sid_after) = db.table_identity("items").unwrap();
    assert_eq!(tid_after, tid);
    assert_ne!(sid_after, sid);

    // Committing the transaction bound to the old schema_id MUST fail with Conflict.
    assert!(matches!(tx.commit(), Err(MongrelError::Conflict(_))));
    assert_eq!(db.table("items").unwrap().lock().count(), 0);
}

#[test]
fn checkpoint_and_compaction_propagate_compression_policies_and_preserve_encryption() {
    use mongreldb_core::sorted_run::RunReader;
    use mongreldb_core::{CheckpointOptions, RunCompression};

    fn inspect_table_run_prefixes(
        db_dir: &std::path::Path,
        table_id: u64,
        schema: &Schema,
        passphrase: Option<&str>,
    ) -> Vec<u8> {
        let runs_dir = db_dir
            .join("tables")
            .join(table_id.to_string())
            .join("_runs");
        let kek = passphrase.map(|pw| {
            let salt_path = db_dir.join("_meta").join("keys");
            let salt_bytes = std::fs::read(salt_path).unwrap();
            let salt: [u8; 16] = salt_bytes.try_into().unwrap();
            std::sync::Arc::new(mongreldb_core::encryption::Kek::derive(pw, &salt).unwrap())
        });
        let mut prefixes = Vec::new();
        for entry in std::fs::read_dir(&runs_dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("sr") {
                let mut reader = RunReader::open(&p, schema.clone(), kek.clone()).unwrap();
                for (_, _, prefix) in reader.page_algo_prefixes().unwrap() {
                    prefixes.push(prefix);
                }
            }
        }
        assert!(
            !prefixes.is_empty(),
            "expected at least one sorted run page"
        );
        prefixes
    }

    // 1. Plaintext database: mix LZ4 flush + Plain flush, then compact to Zstd(1), then reopen.
    let dir = tempdir().unwrap();
    let schema = make_schema();
    let table_id;
    {
        let db = Database::create(dir.path()).unwrap();
        table_id = db.create_table("items", schema.clone()).unwrap();
        // Reject invalid Zstd levels cleanly.
        assert!(db
            .checkpoint_with_options(CheckpointOptions {
                compression: RunCompression::Zstd(0),
            })
            .is_err());
        assert!(db
            .flush_table_with_options(
                "items",
                CheckpointOptions {
                    compression: RunCompression::Zstd(23),
                },
            )
            .is_err());

        // Batch 1 -> flush with LZ4.
        db.bulk_load(
            "items",
            (0..20i64)
                .map(|i| {
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Bytes(format!("row_{i}").into_bytes())),
                    ]
                })
                .collect(),
        )
        .unwrap();
        db.flush_table_with_options(
            "items",
            CheckpointOptions {
                compression: RunCompression::Lz4,
            },
        )
        .unwrap();
        let lz4_prefixes = inspect_table_run_prefixes(dir.path(), table_id, &schema, None);
        assert!(
            lz4_prefixes.iter().all(|&b| matches!(b, 4..=6)),
            "expected LZ4 prefixes (4/5/6), got {lz4_prefixes:?}"
        );

        // Batch 2 -> flush with Plain (now mixed LZ4 + Plain runs coexist).
        db.bulk_load(
            "items",
            (20..40i64)
                .map(|i| {
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Bytes(format!("row_{i}").into_bytes())),
                    ]
                })
                .collect(),
        )
        .unwrap();
        db.flush_table_with_options(
            "items",
            CheckpointOptions {
                compression: RunCompression::Plain,
            },
        )
        .unwrap();
        let mixed_prefixes = inspect_table_run_prefixes(dir.path(), table_id, &schema, None);
        assert!(mixed_prefixes.contains(&0), "expected Plain prefix 0");
        assert!(
            mixed_prefixes.iter().any(|&b| matches!(b, 4..=6)),
            "expected LZ4 prefix alongside Plain"
        );

        // Checkpoint with Zstd(1) -> compacts the 2 runs into 1 Zstd(1) run + reaps old runs.
        db.set_history_retention_epochs(0).unwrap();
        db.checkpoint_with_options(CheckpointOptions {
            compression: RunCompression::Zstd(1),
        })
        .unwrap();
        let zstd_prefixes = inspect_table_run_prefixes(dir.path(), table_id, &schema, None);
        assert!(
            zstd_prefixes.iter().all(|&b| matches!(b, 1..=3)),
            "expected Zstd prefixes (1/2/3) after compaction checkpoint, got {zstd_prefixes:?}"
        );
    }
    let reopened = Database::open(dir.path()).unwrap();
    assert_eq!(reopened.table("items").unwrap().lock().count(), 40);

    // 2. Encrypted database with Plain compression: pages are uncompressed (prefix 0)
    //    inside AES-GCM, NEVER plaintext on disk.
    let enc_dir = tempdir().unwrap();
    {
        let db = Database::create_encrypted(enc_dir.path(), "secret-passphrase").unwrap();
        let tid = db.create_table("vault", schema.clone()).unwrap();
        db.bulk_load(
            "vault",
            vec![vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"top_secret_plain_payload_marker".to_vec())),
            ]],
        )
        .unwrap();
        db.checkpoint_with_options(CheckpointOptions {
            compression: RunCompression::Plain,
        })
        .unwrap();
        // Verify prefix 0 after decryption AND zero plaintext leakage on disk.
        let runs_dir = enc_dir
            .path()
            .join("tables")
            .join(tid.to_string())
            .join("_runs");
        for entry in std::fs::read_dir(&runs_dir).unwrap().flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("sr") {
                let raw = std::fs::read(&p).unwrap();
                assert!(
                    !raw.windows(b"top_secret_plain_payload_marker".len())
                        .any(|w| w == b"top_secret_plain_payload_marker"),
                    "encrypted Plain checkpoint leaked plaintext on disk"
                );
            }
        }
        let prefixes =
            inspect_table_run_prefixes(enc_dir.path(), tid, &schema, Some("secret-passphrase"));
        assert!(
            prefixes.iter().all(|&b| b == 0),
            "expected Plain prefix 0 inside encrypted run, got {prefixes:?}"
        );
    }
    let enc_reopened = Database::open_encrypted(enc_dir.path(), "secret-passphrase").unwrap();
    assert_eq!(enc_reopened.table("vault").unwrap().lock().count(), 1);
}

#[test]
fn large_bytes_boundary_plaintext_and_encrypted_flush_compact_checkpoint_reopen() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::{CheckpointOptions, RunCompression};

    let schema = Schema {
        schema_id: 0,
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
                name: "blob".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: Vec::new(),
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    };

    // 1,100 rows x 64 KiB = ~70 MiB of incompressible pseudo-random bytes (>64 MiB
    // MAX_RUN_PAGE_BYTES if placed in a single page!). Shared byte-aware page
    // splitting must produce multiple readable pages across flush, compaction,
    // checkpoint, and reopen for Plain, LZ4, and Zstd(1), both plaintext and encrypted.
    let make_blob = |i: i64| -> Vec<u8> {
        let mut out = vec![0u8; 64 * 1024];
        let mut state = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_F0F0_0F0F;
        for chunk in out.as_chunks_mut::<8>().0 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            chunk.copy_from_slice(&state.to_le_bytes());
        }
        out
    };

    for encrypted in [false, true] {
        for (mode_idx, compression) in [
            RunCompression::Plain,
            RunCompression::Lz4,
            RunCompression::Zstd(1),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = tempdir().unwrap();
            let opts = CheckpointOptions { compression };
            {
                let db = if encrypted {
                    Database::create_encrypted(dir.path(), "boundary-pass").unwrap()
                } else {
                    Database::create(dir.path()).unwrap()
                };
                db.create_table("blobs", schema.clone()).unwrap();

                // Batch 1 (1,080 rows = ~69 MiB) -> exceeds 64 MiB directly in NativeRunWriter
                let batch1: Vec<Vec<(u16, Value)>> = (0..1080i64)
                    .map(|i| vec![(1, Value::Int64(i)), (2, Value::Bytes(make_blob(i)))])
                    .collect();
                db.bulk_load("blobs", batch1).unwrap();

                // Batch 2 (40 rows = ~2.5 MiB) via normal transaction -> force flush with options
                for i in 1080..1120i64 {
                    db.transaction(|txn| {
                        txn.put(
                            "blobs",
                            vec![(1, Value::Int64(i)), (2, Value::Bytes(make_blob(i)))],
                        )?;
                        Ok(())
                    })
                    .unwrap();
                }
                db.flush_table_with_options("blobs", opts).unwrap();

                // Compact + checkpoint (merges all 1,120 rows = ~72 MiB through RunWriter)
                db.checkpoint_with_options(opts).unwrap();
                assert!(
                    db.check().is_empty(),
                    "check failed before reopen (enc={encrypted}, mode={mode_idx})"
                );
            }

            let reopened = if encrypted {
                Database::open_encrypted(dir.path(), "boundary-pass").unwrap()
            } else {
                Database::open(dir.path()).unwrap()
            };
            assert!(
                reopened.check().is_empty(),
                "check failed after reopen (enc={encrypted}, mode={mode_idx})"
            );
            let tbl = reopened.table("blobs").unwrap();
            let mut tbl = tbl.lock();
            assert_eq!(tbl.count(), 1120);
            // Spot-check first, middle, and last row byte-exact after reopen.
            for probe in [0i64, 549, 1079, 1080, 1119] {
                let rows = tbl
                    .query(&Query::new().and(Condition::Range {
                        column_id: 1,
                        lo: probe,
                        hi: probe,
                    }))
                    .unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(
                    rows[0].columns.get(&2),
                    Some(&Value::Bytes(make_blob(probe)))
                );
            }
        }
    }
}

#[test]
fn failed_spill_preserves_committed_rows_across_checkpoint_retry() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::{CheckpointOptions, RunCompression};
    use mongreldb_fault::{Action, ScopedGuard};
    use std::sync::Mutex;

    static FAULT_LOCK: Mutex<()> = Mutex::new(());
    let _permit = FAULT_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let schema = Schema {
        schema_id: 0,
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
                name: "val".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: Vec::new(),
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    };

    for hook in [
        "spill.create.before",
        "run.encode.before",
        "run.write.before",
        "run.sync.before",
    ] {
        for encrypted in [false, true] {
            let dir = tempdir().unwrap();
            {
                let db = if encrypted {
                    Database::create_encrypted(dir.path(), "spill-retry-pass").unwrap()
                } else {
                    Database::create(dir.path()).unwrap()
                };
                db.create_table("items", schema.clone()).unwrap();

                // Commit 25 rows into the memtable via normal transactions.
                for i in 1..=25i64 {
                    db.transaction(|txn| {
                        txn.put(
                            "items",
                            vec![
                                (1, Value::Int64(i)),
                                (2, Value::Bytes(format!("committed_{i}").into_bytes())),
                            ],
                        )?;
                        Ok(())
                    })
                    .unwrap();
                }

                // Inject deterministic failure at the target spill stage.
                {
                    let _guard = ScopedGuard::new(hook, Action::Fail);
                    let err = db
                        .checkpoint_with_options(CheckpointOptions {
                            compression: RunCompression::Lz4,
                        })
                        .expect_err("checkpoint must fail when spill hook is armed");
                    assert!(
                        err.to_string().contains(hook) || err.to_string().contains("fault"),
                        "expected injected fault for {hook}, got {err}"
                    );
                }

                // Rows must still be visible immediately in the live handle AND
                // retrying checkpoint WITHOUT reopening must persist every row
                // before resetting the shared WAL!
                assert_eq!(
                    db.table("items").unwrap().lock().count(),
                    25,
                    "committed rows lost after failed {hook} (enc={encrypted})"
                );
                db.checkpoint_with_options(CheckpointOptions {
                    compression: RunCompression::Lz4,
                })
                .expect("retry checkpoint without reopening must succeed");
                assert_eq!(db.table("items").unwrap().lock().count(), 25);
                assert!(db.check().is_empty());
            }

            // Reopen after WAL reset: all 25 rows must be intact in durable runs!
            let reopened = if encrypted {
                Database::open_encrypted(dir.path(), "spill-retry-pass").unwrap()
            } else {
                Database::open(dir.path()).unwrap()
            };
            let tbl = reopened.table("items").unwrap();
            let mut tbl = tbl.lock();
            assert_eq!(
                tbl.count(),
                25,
                "committed rows lost across reopen after {hook} retry (enc={encrypted})"
            );
            for i in 1..=25i64 {
                let rows = tbl
                    .query(&Query::new().and(Condition::Range {
                        column_id: 1,
                        lo: i,
                        hi: i,
                    }))
                    .unwrap();
                assert_eq!(rows.len(), 1);
                assert_eq!(
                    rows[0].columns.get(&2),
                    Some(&Value::Bytes(format!("committed_{i}").into_bytes()))
                );
            }
            assert!(reopened.check().is_empty());
        }
    }
}

fn list_all_files(root: &std::path::Path) -> Vec<String> {
    let mut files = Vec::new();
    if root.is_dir() {
        for entry in std::fs::read_dir(root).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if path.is_dir() {
                files.extend(list_all_files(&path));
            } else {
                files.push(
                    path.strip_prefix(root)
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                );
            }
        }
    }
    files.sort();
    files
}
