//! Phase 9.1 — `_idx/global.idx`: the persisted index checkpoint lets
//! [`Table::open`] load HOT/bitmap/FM/ANN/sparse/learned-range indexes directly
//! instead of scanning every sorted run. These tests exercise the fast path
//! (checkpoint loaded), the WAL-replay-on-top path, the fallback when no
//! checkpoint exists, and the compaction refresh.

use mongreldb_core::columnar::NativeColumn;
use mongreldb_core::query::{Condition, Query};
use mongreldb_core::schema::{ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId};
use mongreldb_core::trace::QueryTrace;
use mongreldb_core::{Table, Value};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use tempfile::tempdir;

fn schema() -> Schema {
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
                name: "color".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "text".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "score".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "color_bm".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "text_fm".into(),
                column_id: 3,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "score_lr".into(),
                column_id: 4,
                kind: IndexKind::LearnedRange,
                predicate: None,
                options: Default::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn enc_i64(v: i64) -> Vec<u8> {
    Value::Int64(v).encode_key()
}

#[test]
fn checkpoint_loaded_on_reopen_all_indexes() {
    let dir = tempdir().unwrap();
    {
        let mut db = Table::create(dir.path(), schema(), 1).unwrap();
        db.set_mutable_run_spill_bytes(1); // spill so a checkpoint is written
        db.put(vec![
            (1, Value::Int64(10)),
            (2, Value::Bytes(b"red".to_vec())),
            (3, Value::Bytes(b"the quick brown fox".to_vec())),
            (4, Value::Int64(42)),
        ])
        .unwrap();
        db.put(vec![
            (1, Value::Int64(20)),
            (2, Value::Bytes(b"blue".to_vec())),
            (3, Value::Bytes(b"fox in socks".to_vec())),
            (4, Value::Int64(7)),
        ])
        .unwrap();
        db.flush().unwrap();
        assert!(
            dir.path().join("_idx/global.idx").exists(),
            "global.idx checkpoint should exist after flush"
        );
    }
    let mut db = Table::open(dir.path()).unwrap();

    let q = Query::pk(enc_i64(20));
    assert_eq!(db.query(&q).unwrap().len(), 1, "PK (HOT) lookup");

    let q = Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: b"red".to_vec(),
    });
    let red = db.query(&q).unwrap();
    assert_eq!(red.len(), 1);
    assert_eq!(
        red[0].columns.get(&1).and_then(|v| match v {
            Value::Int64(i) => Some(*i),
            _ => None,
        }),
        Some(10)
    );

    let q = Query::new().and(Condition::FmContains {
        column_id: 3,
        pattern: b"fox".to_vec(),
    });
    assert_eq!(db.query(&q).unwrap().len(), 2, "FM substring");

    let q = Query::new().and(Condition::Range {
        column_id: 4,
        lo: 40,
        hi: 50,
    });
    assert_eq!(db.query(&q).unwrap().len(), 1, "learned-range PGM");
}

#[test]
fn wal_replay_indexes_on_top_of_checkpoint() {
    let dir = tempdir().unwrap();
    {
        let mut db = Table::create(dir.path(), schema(), 1).unwrap();
        db.put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"red".to_vec())),
            (4, Value::Int64(100)),
        ])
        .unwrap();
        db.flush().unwrap();
        db.put(vec![
            (1, Value::Int64(2)),
            (2, Value::Bytes(b"blue".to_vec())),
            (4, Value::Int64(200)),
        ])
        .unwrap();
        db.commit().unwrap();
    }
    let mut db = Table::open(dir.path()).unwrap();
    let q = Query::pk(enc_i64(2));
    assert_eq!(
        db.query(&q).unwrap().len(),
        1,
        "WAL-replayed PK must be indexed"
    );
    let all = Query::new();
    assert_eq!(
        db.query(&all).unwrap().len(),
        2,
        "both flushed + replayed rows visible"
    );
    let q = Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: b"blue".to_vec(),
    });
    assert_eq!(
        db.query(&q).unwrap().len(),
        1,
        "replayed bitmap entry present"
    );
}

#[test]
fn fallback_rebuilds_when_checkpoint_absent() {
    let dir = tempdir().unwrap();
    {
        let mut db = Table::create(dir.path(), schema(), 1).unwrap();
        db.set_mutable_run_spill_bytes(1); // spill so a checkpoint is written
        db.put(vec![
            (1, Value::Int64(5)),
            (2, Value::Bytes(b"green".to_vec())),
            (4, Value::Int64(9)),
        ])
        .unwrap();
        db.flush().unwrap();
        std::fs::remove_file(dir.path().join("_idx/global.idx")).unwrap();
    }
    let mut db = Table::open(dir.path()).unwrap();
    let q = Query::pk(enc_i64(5));
    assert_eq!(
        db.query(&q).unwrap().len(),
        1,
        "rebuild-from-runs still indexes the PK"
    );
    let q = Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: b"green".to_vec(),
    });
    assert_eq!(db.query(&q).unwrap().len(), 1);
}

fn payload_schema(payload_columns: u16) -> Schema {
    let mut schema = schema();
    schema.indexes.truncate(1); // Only the bitmap on color.
    schema.columns.truncate(2);
    schema
        .columns
        .extend((3..3 + payload_columns).map(|id| ColumnDef {
            id,
            name: format!("payload_{id}"),
            ty: TypeId::Bytes,
            flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
            default_value: None,
            embedding_source: None,
        }));
    schema
}

#[test]
fn checkpoint_appends_wide_payload_without_rescanning_runs() {
    use mongreldb_core::{Database, OpenProfile};

    let dir = tempdir().unwrap();
    let red = Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: b"red".to_vec(),
    });
    let reopen = || {
        let (db, profile) = OpenProfile::capture(|| {
            Database::open_encrypted(dir.path(), "checkpoint-test").unwrap()
        });
        assert_eq!(profile.checkpoint_rejection_reason, None);
        assert_eq!(profile.index_rebuild_from_runs_ns, 0);
        db
    };
    // Eight rows of 32 base64-sized cells model a 128 KiB raw append.
    let append = |db: &Database, batch: i64| {
        db.transaction(|tx| {
            for key in batch * 8..batch * 8 + 8 {
                let mut row = vec![(1, Value::Int64(key)), (2, Value::Bytes(b"red".to_vec()))];
                row.extend((3..35).map(|id| (id, Value::Bytes(vec![key as u8; 684]))));
                tx.put("chunks", row)?;
            }
            Ok(())
        })
        .unwrap();
        let (_, trace) = QueryTrace::capture(|| db.checkpoint().unwrap());
        assert_eq!(trace.index_rebuild_from_runs, 0);
        trace
    };

    {
        let db = Database::create_encrypted(dir.path(), "checkpoint-test").unwrap();
        db.create_table("chunks", payload_schema(32)).unwrap();
        let handle = db.table("chunks").unwrap();
        append(&db, 0);
        let first = handle.lock().run_ids()[0];
        let second = append(&db, 1);
        assert!(
            !second.row_materialized,
            "second checkpoint scanned payloads"
        );
        assert_eq!(handle.lock().run_ids()[0], first);
        assert_eq!(handle.lock().run_count(), 2);
    }
    {
        let db = reopen();
        let handle = db.table("chunks").unwrap();
        let (snap, _pin) = db.snapshot();
        // Later appends must not rewrite the first run, regardless of how
        // many equal batches have accumulated.
        let base = handle.lock().run_ids()[0];
        for batch in 2..6 {
            let trace = append(&db, batch);
            assert!(
                !trace.row_materialized,
                "checkpoint {batch} scanned payloads"
            );
        }
        let mut table = handle.lock();
        assert_eq!(table.run_count(), 6);
        assert_eq!(table.run_ids()[0], base);
        assert_eq!(
            table.query_at_with_allowed(&red, snap, None).unwrap().len(),
            16
        );
    }

    let db = reopen();
    let handle = db.table("chunks").unwrap();
    let mut table = handle.lock();
    assert_eq!(table.count(), 48);
    assert_eq!(table.query(&red).unwrap().len(), 48);
    for key in [0, 47] {
        let rows = table.query(&Query::pk(enc_i64(key))).unwrap();
        assert_eq!(rows[0].columns[&34], Value::Bytes(vec![key as u8; 684]));
    }

    // A tombstone can shadow a row in an older tier. Merge all runs and
    // restore the pinned reader's historical bitmap membership.
    let (snap, _pin) = db.snapshot();
    let rid = table.lookup_pk(&enc_i64(0)).unwrap();
    drop(table);
    db.transaction(|tx| tx.delete("chunks", rid)).unwrap();
    db.checkpoint().unwrap();
    let mut table = handle.lock();
    assert_eq!(table.run_count(), 1);
    assert_eq!(
        table.query_at_with_allowed(&red, snap, None).unwrap().len(),
        48
    );
    assert_eq!(table.query(&red).unwrap().len(), 47);
}

fn run_file_len(root: &std::path::Path, table_id: u64, run_id: u128) -> u64 {
    let path = root
        .join("tables")
        .join(table_id.to_string())
        .join("_runs")
        .join(format!("r-{}.sr", run_id as u64));
    std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0)
}

/// Non-bitmap indexes used to force a full run rewrite on every checkpoint:
/// `compact_for_checkpoint` only size-tiered tables whose secondaries were all
/// bitmaps (and only when `indexes_complete` was set). An FM or learned-range
/// index made every later checkpoint rescan and rewrite every stored payload.
#[test]
fn checkpoint_does_not_rewrite_payloads_with_non_bitmap_indexes() {
    use mongreldb_core::{Database, OpenProfile};

    let dir = tempdir().unwrap();
    let chunks = Schema {
        schema_id: 7,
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
                name: "label".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "score".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "color".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "payload".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "label_fm".into(),
                column_id: 2,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "score_lr".into(),
                column_id: 3,
                kind: IndexKind::LearnedRange,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "color_bm".into(),
                column_id: 4,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: Default::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    };

    let payload = vec![0xA5u8; 64 * 1024];
    let db = Database::create_encrypted(dir.path(), "checkpoint-test").unwrap();
    db.create_table("facts", schema()).unwrap();
    db.create_table("chunks", chunks).unwrap();
    db.transaction(|tx| {
        for key in 0..32 {
            tx.put(
                "facts",
                vec![
                    (1, Value::Int64(key)),
                    (2, Value::Bytes(format!("fact-{key}").into_bytes())),
                    (3, Value::Bytes(b"red".to_vec())),
                    (4, Value::Int64(key)),
                ],
            )?;
        }
        Ok(())
    })
    .unwrap();
    db.checkpoint().unwrap();
    let facts_id = db.table_id("facts").unwrap();
    let chunks_id = db.table_id("chunks").unwrap();
    let facts_run = db.table("facts").unwrap().lock().run_ids();
    let facts_len = run_file_len(dir.path(), facts_id, facts_run[0]);
    assert!(facts_len > 0);

    let mut first_run = None;
    let mut first_len = 0u64;
    for batch in 0..4 {
        db.transaction(|tx| {
            for key in batch * 2..batch * 2 + 2 {
                tx.put(
                    "chunks",
                    vec![
                        (1, Value::Int64(key)),
                        (2, Value::Bytes(format!("label-{key}").into_bytes())),
                        (3, Value::Int64(key)),
                        (4, Value::Bytes(b"red".to_vec())),
                        (5, Value::Bytes(payload.clone())),
                    ],
                )?;
            }
            Ok(())
        })
        .unwrap();
        let (_, trace) = QueryTrace::capture(|| db.checkpoint().unwrap());
        assert_eq!(
            trace.index_rebuild_from_runs, 0,
            "checkpoint {batch} rebuilt indexes from stored payloads"
        );
        assert!(
            !trace.row_materialized,
            "checkpoint {batch} materialized stored payloads"
        );
        let ids = db.table("chunks").unwrap().lock().run_ids();
        assert_eq!(ids.len(), batch as usize + 1);
        let oldest = ids[0];
        let oldest_len = run_file_len(dir.path(), chunks_id, oldest);
        if batch == 0 {
            first_run = Some(oldest);
            first_len = oldest_len;
            assert!(first_len > 0, "first payload run was not written");
        } else {
            assert_eq!(oldest, first_run.unwrap());
            assert_eq!(
                oldest_len, first_len,
                "checkpoint {batch} rewrote the first payload run ({oldest_len} bytes, was {first_len})"
            );
        }
        assert_eq!(db.table("facts").unwrap().lock().run_ids(), facts_run);
        assert_eq!(run_file_len(dir.path(), facts_id, facts_run[0]), facts_len);
    }
    drop(db);

    let (db, profile) =
        OpenProfile::capture(|| Database::open_encrypted(dir.path(), "checkpoint-test").unwrap());
    assert_eq!(profile.checkpoint_rejection_reason, None);
    assert_eq!(profile.index_rebuild_from_runs_ns, 0);
    let chunks_handle = db.table("chunks").unwrap();
    let mut chunks = chunks_handle.lock();
    assert_eq!(chunks.count(), 8);
    assert_eq!(chunks.run_ids()[0], first_run.unwrap());
    let fm = Query::new().and(Condition::FmContains {
        column_id: 2,
        pattern: b"label-3".to_vec(),
    });
    assert_eq!(chunks.query(&fm).unwrap().len(), 1);
    let range = Query::new().and(Condition::Range {
        column_id: 3,
        lo: 6,
        hi: 7,
    });
    assert_eq!(chunks.query(&range).unwrap().len(), 2);
    let color = Query::new().and(Condition::BitmapEq {
        column_id: 4,
        value: b"red".to_vec(),
    });
    assert_eq!(chunks.query(&color).unwrap().len(), 8);
    let row = chunks.query(&Query::pk(enc_i64(7))).unwrap();
    assert_eq!(row[0].columns.get(&5), Some(&Value::Bytes(payload)));
    drop(chunks);
    assert_eq!(
        db.table("facts")
            .unwrap()
            .lock()
            .query(&Query::pk(enc_i64(31)))
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn compaction_reuses_complete_indexes() {
    let schema = payload_schema(1);
    let dir = tempdir().unwrap();
    {
        let mut db = Table::create(dir.path(), schema, 1).unwrap();
        db.set_mutable_run_spill_bytes(1);
        db.put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"red".to_vec())),
            (3, Value::Bytes(vec![b'x'; 64 * 1024])),
        ])
        .unwrap();
        db.flush().unwrap();
        let payload_row = db
            .put(vec![
                (1, Value::Int64(2)),
                (2, Value::Bytes(b"red".to_vec())),
                (3, Value::Bytes(vec![b'y'; 64 * 1024])),
            ])
            .unwrap();
        db.flush().unwrap();
        assert!(db.indexes_complete());
        let (_, trace) = QueryTrace::capture(|| db.compact().unwrap());
        assert_eq!(
            trace.index_rebuild_from_runs, 0,
            "checkpoint compaction must not rescan rows to rebuild complete indexes"
        );
        let row = db.get(payload_row, db.snapshot()).unwrap();
        assert_eq!(
            row.columns.get(&3),
            Some(&Value::Bytes(vec![b'y'; 64 * 1024]))
        );
    }
    let mut db = Table::open(dir.path()).unwrap();
    let q = Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: b"red".to_vec(),
    });
    assert_eq!(db.query(&q).unwrap().len(), 2);
    let q = Query::pk(enc_i64(2));
    assert_eq!(db.query(&q).unwrap().len(), 1);
}

#[test]
fn compaction_still_rebuilds_incomplete_indexes() {
    let dir = tempdir().unwrap();
    let mut db = Table::create(dir.path(), schema(), 1).unwrap();
    db.set_mutable_run_spill_bytes(1);
    db.put(vec![
        (1, Value::Int64(1)),
        (2, Value::Bytes(b"red".to_vec())),
        (4, Value::Int64(1)),
    ])
    .unwrap();
    db.flush().unwrap();
    db.put(vec![
        (1, Value::Int64(2)),
        (2, Value::Bytes(b"blue".to_vec())),
        (4, Value::Int64(2)),
    ])
    .unwrap();
    db.flush().unwrap();
    db.set_indexes_incomplete_for_test();
    let (_, trace) = QueryTrace::capture(|| db.compact().unwrap());
    assert_eq!(trace.index_rebuild_from_runs, 1);
    let q = Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: b"blue".to_vec(),
    });
    assert_eq!(db.query(&q).unwrap().len(), 1);
}

#[test]
fn compaction_refreshes_checkpoint() {
    let dir = tempdir().unwrap();
    {
        let mut db = Table::create(dir.path(), schema(), 1).unwrap();
        db.set_mutable_run_spill_bytes(1); // spill per flush so compaction + checkpoint fire
        db.put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"red".to_vec())),
            (4, Value::Int64(1)),
        ])
        .unwrap();
        db.flush().unwrap();
        db.put(vec![
            (1, Value::Int64(2)),
            (2, Value::Bytes(b"red".to_vec())),
            (4, Value::Int64(2)),
        ])
        .unwrap();
        db.flush().unwrap();
        db.compact().unwrap();
        assert!(
            dir.path().join("_idx/global.idx").exists(),
            "checkpoint refreshed after compaction"
        );
    }
    let mut db = Table::open(dir.path()).unwrap();
    let q = Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: b"red".to_vec(),
    });
    assert_eq!(
        db.query(&q).unwrap().len(),
        2,
        "post-compaction checkpoint serves both rows"
    );
    let q = Query::pk(enc_i64(1));
    assert_eq!(db.query(&q).unwrap().len(), 1);
}

#[test]
fn ann_and_sparse_roundtrip_through_checkpoint() {
    fn tokenize(text: &str) -> Vec<(u32, f32)> {
        let mut terms: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
        for word in text.split(|c: char| !c.is_alphanumeric()) {
            if word.is_empty() {
                continue;
            }
            let mut h = DefaultHasher::new();
            word.to_lowercase().hash(&mut h);
            let token = (h.finish() & 0xFFFF_FFFF) as u32;
            *terms.entry(token).or_insert(0.0) += 1.0;
        }
        terms.into_iter().collect()
    }
    fn sparse_value(text: &str) -> Value {
        Value::Bytes(bincode::serialize(&tokenize(text)).unwrap())
    }

    let s = Schema {
        schema_id: 2,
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
                ty: TypeId::Embedding { dim: 8 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "doc".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "emb_ann".into(),
                column_id: 2,
                kind: IndexKind::Ann,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "doc_sparse".into(),
                column_id: 3,
                kind: IndexKind::Sparse,
                predicate: None,
                options: Default::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    };
    let dir = tempdir().unwrap();
    {
        let mut db = Table::create(dir.path(), s, 2).unwrap();
        db.put(vec![
            (1, Value::Int64(0)),
            (
                2,
                Value::Embedding(vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]),
            ),
            (3, sparse_value("the quick brown fox")),
        ])
        .unwrap();
        db.put(vec![
            (1, Value::Int64(1)),
            (
                2,
                Value::Embedding(vec![-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]),
            ),
            (3, sparse_value("lazy dog")),
        ])
        .unwrap();
        db.flush().unwrap();
    }
    let mut db = Table::open(dir.path()).unwrap();

    let q = Query::new().and(Condition::Ann {
        column_id: 2,
        query: vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        k: 1,
    });
    assert_eq!(db.query(&q).unwrap().len(), 1, "ANN from graph checkpoint");

    let q = Query::new().and(Condition::SparseMatch {
        column_id: 3,
        query: tokenize("fox"),
        k: 2,
    });
    assert_eq!(
        db.query(&q).unwrap().len(),
        1,
        "sparse index served from checkpoint"
    );
}

#[test]
fn bulk_load_columns_builds_indexes_and_checkpoints() {
    // Phase 14.2: bulk_load_columns bulk-builds the live indexes straight from
    // the typed columns (no per-row index_into, no Row/Value), writes the
    // checkpoint, and PK lookups work in the live session — no reopen-rebuild
    // needed.
    let s = Schema {
        schema_id: 3,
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
                name: "score".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![IndexDef {
            name: "score_lr".into(),
            column_id: 2,
            kind: IndexKind::LearnedRange,
            predicate: None,
            options: Default::default(),
        }],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    };
    let dir = tempdir().unwrap();
    {
        let mut db = Table::create(dir.path(), s, 3).unwrap();
        let ids = NativeColumn::int64_sequence(1, 3);
        let scores = NativeColumn::Int64 {
            data: vec![10, 20, 30],
            validity: vec![0xFF; 3_usize.div_ceil(8)],
        };
        db.bulk_load_columns(vec![(1, ids), (2, scores)]).unwrap();
        assert_eq!(db.count(), 3);
        // The HOT is built from the typed PK column → lookup works immediately.
        let q = Query::pk(enc_i64(2));
        assert_eq!(
            db.query(&q).unwrap().len(),
            1,
            "bulk_load_columns must build the PK index from typed columns"
        );
        // Indexes are complete → checkpoint is written (instant reopen).
        assert!(
            dir.path().join("_idx/global.idx").exists(),
            "bulk_load_columns must checkpoint its bulk-built indexes"
        );
    }
    let mut db = Table::open(dir.path()).unwrap();
    assert_eq!(db.count(), 3, "rows survive reopen");
    let q = Query::pk(enc_i64(2));
    assert_eq!(db.query(&q).unwrap().len(), 1);
}

fn v8_test_schema() -> Schema {
    Schema {
        schema_id: 7,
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
                name: "tag".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "text".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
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
                name: "tag_bm".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "text_fm".into(),
                column_id: 3,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "sparse_idx".into(),
                column_id: 4,
                kind: IndexKind::Sparse,
                predicate: None,
                options: Default::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn encode_sparse_pairs(pairs: &[(u32, f32)]) -> Value {
    Value::Bytes(bincode::serialize(pairs).unwrap())
}

#[test]
fn v8_open_is_lazy_zero_sparse_blocks_zero_fm_validation_and_docs_only_fm() {
    use mongreldb_core::global_idx::{self, IDX_MAGIC_V8};
    use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
    use mongreldb_core::{Database, OpenProfile, QueryTrace};

    let dir = tempdir().unwrap();
    let table_id = {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", v8_test_schema()).unwrap();
        let rows: Vec<Vec<(u16, Value)>> = (0..300i64)
            .map(|i| {
                // Row 0 uses all 256 byte values to exercise DocsOnly binary FM segment.
                let text = if i == 0 {
                    let mut all_bytes: Vec<u8> = (0u8..=255).rev().collect();
                    all_bytes.extend_from_slice(b"binary_sentinel_needle");
                    all_bytes
                } else {
                    format!("document {i} alpha_token_{} omega_payload", i % 17).into_bytes()
                };
                let pairs = vec![
                    ((i % 23) as u32 + 1, 1.5),
                    (1000 + (i % 7) as u32, 2.0),
                    (9999, if i == 42 { 10.0 } else { 0.1 }),
                ];
                vec![
                    (1, Value::Int64(i)),
                    (2, Value::Bytes(format!("tag_{}", i % 5).into_bytes())),
                    (3, Value::Bytes(text)),
                    (4, encode_sparse_pairs(&pairs)),
                ]
            })
            .collect();
        db.bulk_load("docs", rows).unwrap();
        db.checkpoint().unwrap();
        db.table("docs").unwrap().lock().table_id()
    };

    let idx_path = dir
        .path()
        .join("tables")
        .join(table_id.to_string())
        .join("_idx")
        .join("global.idx");
    let raw = std::fs::read(&idx_path).unwrap();
    assert_eq!(
        &raw[..8],
        &IDX_MAGIC_V8,
        "fresh checkpoint must be written in v8 format"
    );

    // Cold open must read ZERO sparse posting blocks and perform ZERO FM
    // inverse-LF validation or SA-IS rebuilds.
    let (db_res, open_profile) = OpenProfile::capture(|| Database::open(dir.path()));
    let db = db_res.unwrap();
    assert_eq!(open_profile.sparse_posting_blocks_read, 0);
    assert_eq!(open_profile.fm_inverse_lf_validation_ns, 0);
    assert_eq!(open_profile.fm_build_inner_calls, 0);
    assert_eq!(open_profile.index_rebuild_from_runs_ns, 0);
    assert_eq!(open_profile.checkpoint_rejection_reason, None);

    // First sparse query reads posting blocks lazily; second hits the block cache.
    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 4,
                query: vec![(9999, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let (first_res, first_trace) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert_eq!(first_res.len(), 5);
    assert_eq!(first_res[0].cells[0], (1, Value::Int64(42)));
    assert!(
        first_trace.sparse_posting_blocks_read > 0,
        "first sparse search should lazily read posting blocks"
    );
    assert!(first_trace.single_retriever_fast_path);

    let (second_res, second_trace) =
        QueryTrace::capture(|| db.search_for_current_principal("docs", &req).unwrap());
    assert_eq!(second_res[0].cells, first_res[0].cells);
    assert_eq!(
        second_trace.sparse_posting_blocks_read, 0,
        "repeated sparse search should serve posting blocks from cache"
    );

    // FM substring queries work lazily on both text docs and DocsOnly 256-byte doc.
    let fm_q = Query::new().and(Condition::FmContains {
        column_id: 3,
        pattern: b"binary_sentinel_needle".to_vec(),
    });
    let fm_rows = db.query_for_current_principal("docs", &fm_q, None).unwrap();
    assert_eq!(fm_rows.len(), 1);
    assert_eq!(fm_rows[0].columns.get(&1), Some(&Value::Int64(0)));

    let fm_q2 = Query::new().and(Condition::FmContains {
        column_id: 3,
        pattern: b"alpha_token_5".to_vec(),
    });
    let fm_rows2 = db
        .query_for_current_principal("docs", &fm_q2, None)
        .unwrap();
    assert!(!fm_rows2.is_empty());

    // Offline integrity check passes cleanly.
    assert!(
        db.check().is_empty(),
        "check() on valid v8 checkpoint must pass"
    );
    let _ = global_idx::IDX_VERSION;
}

#[test]
fn v7_checkpoint_opens_without_rewrite_and_upgrades_to_v8_on_checkpoint() {
    use mongreldb_core::encryption::Kek;
    use mongreldb_core::global_idx::{self, IndexSnapshot, IDX_MAGIC, IDX_MAGIC_V8};
    use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
    use mongreldb_core::{Database, OpenProfile};

    for encrypted in [false, true] {
        let dir = tempdir().unwrap();
        let passphrase = "v7-upgrade-test-passphrase";
        let (table_id, table_schema, table_dir, idx_dek) = {
            let db = if encrypted {
                Database::create_encrypted(dir.path(), passphrase).unwrap()
            } else {
                Database::create(dir.path()).unwrap()
            };
            db.create_table("docs", v8_test_schema()).unwrap();
            let rows: Vec<Vec<(u16, Value)>> = (0..64i64)
                .map(|i| {
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Bytes(format!("tag_{}", i % 4).into_bytes())),
                        (
                            3,
                            Value::Bytes(format!("legacy v7 doc {i} needle_{i}").into_bytes()),
                        ),
                        (4, encode_sparse_pairs(&[(77, (i + 1) as f32)])),
                    ]
                })
                .collect();
            db.bulk_load("docs", rows).unwrap();
            db.checkpoint().unwrap();
            let (tid, tschema) = {
                let h = db.table("docs").unwrap();
                let g = h.lock();
                (g.table_id(), g.schema().clone())
            };
            let tdir = dir.path().join("tables").join(tid.to_string());
            let idx_dek = if encrypted {
                let salt_bytes = std::fs::read(dir.path().join("_meta").join("keys")).unwrap();
                let salt: [u8; 16] = salt_bytes.try_into().unwrap();
                let kek = Kek::derive(passphrase, &salt).unwrap();
                Some(*kek.derive_idx_key())
            } else {
                None
            };
            (tid, tschema, tdir, idx_dek)
        };

        // Load the v8 checkpoint and rewrite it on disk as an authentic legacy v7
        // checkpoint at the EXACT same `epoch_built` (so flushed_epoch == global_idx_epoch).
        let loaded = global_idx::read(&table_dir, table_id, &table_schema, idx_dek.as_ref())
            .unwrap()
            .expect("valid v8 checkpoint");
        global_idx::write_atomic_v7_for_test(
            &table_dir,
            table_id,
            loaded.epoch_built,
            IndexSnapshot {
                hot: &loaded.hot,
                bitmap: &loaded.bitmap,
                ann: &loaded.ann,
                fm: &loaded.fm,
                sparse: &loaded.sparse,
                minhash: &loaded.minhash,
                learned_range: &loaded.learned_range,
            },
            idx_dek.as_ref(),
        )
        .unwrap();

        let idx_path = global_idx::path(&table_dir);
        let v7_bytes = std::fs::read(&idx_path).unwrap();
        if encrypted {
            assert_ne!(&v7_bytes[..8], &IDX_MAGIC_V8);
        } else {
            assert_eq!(&v7_bytes[..8], &IDX_MAGIC);
        }

        // Open v7 database: must load cleanly WITHOUT rewriting `_idx/global.idx`.
        let (db_res, prof_v7) = OpenProfile::capture(|| {
            if encrypted {
                Database::open_encrypted(dir.path(), passphrase)
            } else {
                Database::open(dir.path())
            }
        });
        let db = db_res.unwrap();
        assert_eq!(prof_v7.index_rebuild_from_runs_ns, 0);
        assert_eq!(
            std::fs::read(&idx_path).unwrap(),
            v7_bytes,
            "ordinary open must NOT rewrite legacy v7 checkpoint"
        );

        let req = SearchRequest {
            must: Vec::new(),
            retrievers: vec![NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 4,
                    query: vec![(77, 1.0)],
                    k: 3,
                },
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            projection: Some(vec![1]),
            limit: 3,
        };
        let res = db.search_for_current_principal("docs", &req).unwrap();
        assert_eq!(res[0].cells[0], (1, Value::Int64(63)));
        let fm_hits = db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 3,
                    pattern: b"needle_19".to_vec(),
                }),
                None,
            )
            .unwrap();
        assert_eq!(fm_hits.len(), 1);
        assert!(db.check().is_empty());

        // Authorized checkpoint with ZERO new writes must still upgrade v7 -> v8
        // via `checkpoint_format_needs_upgrade`.
        db.checkpoint().unwrap();
        drop(db);

        let v8_bytes = std::fs::read(&idx_path).unwrap();
        assert_eq!(
            &v8_bytes[..8],
            &IDX_MAGIC_V8,
            "checkpoint must upgrade legacy v7 (encrypted={encrypted}) to v8"
        );

        // Reopen upgraded v8 checkpoint lazily and verify exact results.
        let (db2_res, prof_v8) = OpenProfile::capture(|| {
            if encrypted {
                Database::open_encrypted(dir.path(), passphrase)
            } else {
                Database::open(dir.path())
            }
        });
        let db2 = db2_res.unwrap();
        assert_eq!(prof_v8.sparse_posting_blocks_read, 0);
        assert_eq!(prof_v8.fm_inverse_lf_validation_ns, 0);
        assert_eq!(prof_v8.index_rebuild_from_runs_ns, 0);
        let res2 = db2.search_for_current_principal("docs", &req).unwrap();
        assert_eq!(res2[0].cells[0], (1, Value::Int64(63)));
        assert!(db2.check().is_empty());
    }
}

#[test]
fn late_corruption_in_lazy_sections_fails_queries_and_database_check() {
    use mongreldb_core::encryption::Kek;
    use mongreldb_core::global_idx;
    use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
    use mongreldb_core::Database;

    for encrypted in [false, true] {
        let dir = tempdir().unwrap();
        let passphrase = "late-corruption-passphrase";
        let (table_dir, idx_dek) = {
            let db = if encrypted {
                Database::create_encrypted(dir.path(), passphrase).unwrap()
            } else {
                Database::create(dir.path()).unwrap()
            };
            db.create_table("docs", v8_test_schema()).unwrap();
            let rows: Vec<Vec<(u16, Value)>> = (0..120i64)
                .map(|i| {
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Bytes(b"tag".to_vec())),
                        (3, Value::Bytes(format!("lazy_fm_row_{i}").into_bytes())),
                        (4, encode_sparse_pairs(&[(55, 1.0), (88, 2.0)])),
                    ]
                })
                .collect();
            db.bulk_load("docs", rows).unwrap();
            db.checkpoint().unwrap();
            let tid = db.table("docs").unwrap().lock().table_id();
            let tdir = dir.path().join("tables").join(tid.to_string());
            let idx_dek = if encrypted {
                let salt_bytes = std::fs::read(dir.path().join("_meta").join("keys")).unwrap();
                let salt: [u8; 16] = salt_bytes.try_into().unwrap();
                let kek = Kek::derive(passphrase, &salt).unwrap();
                Some(*kek.derive_idx_key())
            } else {
                None
            };
            (tdir, idx_dek)
        };

        // Flip a byte inside BOTH lazy Sparse postings (kind=9, role=2) and
        // lazy FM segment data (kind=4, role=4) while keeping header & directory intact.
        let offsets = global_idx::inspect_v8_section_offsets(&table_dir, idx_dek.as_ref()).unwrap();
        let lazy_offsets: Vec<usize> = offsets
            .into_iter()
            .filter_map(|(kind, role, off)| {
                ((kind == 9 && role == 2) || (kind == 4 && role == 4)).then_some(off as usize)
            })
            .collect();
        assert!(lazy_offsets.len() >= 2);
        let idx_path = global_idx::path(&table_dir);
        let mut bytes = std::fs::read(&idx_path).unwrap();
        for off in lazy_offsets {
            bytes[off] ^= 0xFF;
        }
        std::fs::write(&idx_path, &bytes).unwrap();

        // Lazy open succeeds (directory & header untouched), but BOTH sparse
        // search AND FM query MUST return Err (never silent empty results),
        // AND `Database::check()` MUST flag an error!
        let db = if encrypted {
            Database::open_encrypted(dir.path(), passphrase).unwrap()
        } else {
            Database::open(dir.path()).unwrap()
        };
        let req = SearchRequest {
            must: Vec::new(),
            retrievers: vec![NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 4,
                    query: vec![(55, 1.0)],
                    k: 5,
                },
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            projection: Some(vec![1]),
            limit: 5,
        };
        assert!(
            db.search_for_current_principal("docs", &req).is_err(),
            "corrupt lazy sparse block (encrypted={encrypted}) must propagate Err"
        );
        let fm_q = Query::new().and(Condition::FmContains {
            column_id: 3,
            pattern: b"lazy_fm_row_10".to_vec(),
        });
        assert!(
            db.query_for_current_principal("docs", &fm_q, None).is_err(),
            "corrupt lazy FM segment (encrypted={encrypted}) must propagate Err"
        );
        let issues = db.check();
        assert!(
            issues
                .iter()
                .any(|i| i.severity == "error" && i.description.contains("global index checkpoint")),
            "Database::check() (encrypted={encrypted}) must detect corrupt lazy sections, got: {issues:?}"
        );
    }
}

#[test]
fn concurrent_checkpoint_replacement_keeps_lazy_reads_intact() {
    use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
    use mongreldb_core::{Database, OpenProfile};
    use std::sync::{Arc, Barrier};

    let dir = tempdir().unwrap();
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", v8_test_schema()).unwrap();
        // 1,200 rows x 7 distinct tokens = 8,400 postings (> 3x the 2,730-posting
        // default sparse block size), placing token 10 strictly in block 0 while
        // token 70 starts at posting 7,200 (strictly in blocks 2..3 — completely
        // disjoint from block 0).
        let rows: Vec<Vec<(u16, Value)>> = (0..1200i64)
            .map(|i| {
                let w = (i + 1) as f32;
                vec![
                    (1, Value::Int64(i)),
                    (2, Value::Bytes(b"gen1".to_vec())),
                    (
                        3,
                        Value::Bytes(format!("gen1_doc_{i:04}_alpha").into_bytes()),
                    ),
                    (
                        4,
                        encode_sparse_pairs(&[
                            (10, w),
                            (20, 1.0),
                            (30, 1.0),
                            (40, 1.0),
                            (50, 1.0),
                            (60, 1.0),
                            (70, w),
                        ]),
                    ),
                ]
            })
            .collect();
        db.bulk_load("docs", rows).unwrap();
        db.checkpoint().unwrap();
    }

    // Reopen lazily (v8 PersistedSparse + PersistedFmSegment completely unloaded).
    let (db_raw, open_profile) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(
        open_profile.sparse_posting_blocks_read, 0,
        "lazy v8 reopen must read 0 sparse posting blocks"
    );
    assert_eq!(
        open_profile.fm_build_inner_calls, 0,
        "lazy v8 reopen must perform 0 eager FM builds"
    );
    assert_eq!(
        open_profile.fm_inverse_lf_validation_ns, 0,
        "lazy v8 reopen must perform 0 eager FM inverse-LF validations"
    );
    let db = Arc::new(db_raw);
    let handle = db.table("docs").unwrap();
    // Pin an actual old immutable read generation holding the unloaded persisted
    // SparseIndex + FmIndex backed by the old `_idx/global.idx` inode.
    let (old_gen, old_snap) = handle.read_generation_with_context(None).unwrap();

    // Coordinate concurrent lazy reads on the old generation WITH a concurrent
    // bulk_load + checkpoint replacing `_idx/global.idx` atomically on disk!
    let start_barrier = Arc::new(Barrier::new(3));

    // Thread 1: concurrent lazy sparse read of token 10 ONLY (strictly block 0)
    // on old_gen while replacement happens. Blocks 2..3 (token 70) remain untouched.
    let old_gen_sparse = old_gen.clone();
    let b_start_1 = start_barrier.clone();
    let t_sparse = std::thread::spawn(move || {
        b_start_1.wait();
        let req = SearchRequest {
            must: Vec::new(),
            retrievers: vec![NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 4,
                    query: vec![(10, 1.0)],
                    k: 10,
                },
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            projection: Some(vec![1]),
            limit: 10,
        };
        let (hits, pre_profile) = OpenProfile::capture(|| {
            old_gen_sparse
                .search_at_with_candidate_authorization_on_generation(&req, old_snap, None, None)
                .expect("old generation lazy sparse read must survive replacement")
        });
        assert_eq!(
            pre_profile.sparse_posting_blocks_read, 1,
            "token 10 must load only block 0 (leaving higher blocks untouched)"
        );
        assert_eq!(hits.len(), 10);
        assert_eq!(hits[0].cells[0], (1, Value::Int64(1199)));
    });

    // Thread 2: writer adds gen2 rows and checkpoints (replaces `_idx/global.idx`).
    let db_writer = db.clone();
    let b_start_2 = start_barrier.clone();
    let t_writer = std::thread::spawn(move || {
        b_start_2.wait();
        let rows2: Vec<Vec<(u16, Value)>> = (1200..1500i64)
            .map(|i| {
                vec![
                    (1, Value::Int64(i)),
                    (2, Value::Bytes(b"gen2".to_vec())),
                    (
                        3,
                        Value::Bytes(format!("gen2_doc_{i:04}_beta").into_bytes()),
                    ),
                    (4, encode_sparse_pairs(&[(10, 1.0), (500, (i + 1) as f32)])),
                ]
            })
            .collect();
        db_writer.bulk_load("docs", rows2).unwrap();
        db_writer.checkpoint().unwrap();
    });

    // Main thread joins start + waits for both worker threads (propagating any panic
    // cleanly without deadlock), then forces previously UNTOUCHED sparse blocks
    // (token 70, blocks 2..3) and an UNTOUCHED FM segment to load through the pinned
    // old generation (unlinked inode!) AND verifies the new generation independently.
    start_barrier.wait();
    t_sparse.join().unwrap();
    t_writer.join().unwrap();

    // Token 70 lives in blocks 2..3, completely unread before replacement!
    let (old_untouched_sparse, old_post_profile) = OpenProfile::capture(|| {
        old_gen
            .search_at_with_candidate_authorization_on_generation(
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "sparse".into(),
                        weight: 1.0,
                        retriever: Retriever::Sparse {
                            column_id: 4,
                            query: vec![(70, 1.0)],
                            k: 10,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 10,
                },
                old_snap,
                None,
                None,
            )
            .expect("untouched sparse blocks must load cleanly from old pinned generation")
    });
    assert!(
        old_post_profile.sparse_posting_blocks_read >= 1,
        "post-replacement query on token 70 must load fresh unread sparse block(s) from the old replaced file, got {}",
        old_post_profile.sparse_posting_blocks_read
    );
    assert_eq!(old_untouched_sparse.len(), 10);
    assert_eq!(old_untouched_sparse[0].cells[0], (1, Value::Int64(1199)));
    assert!(old_untouched_sparse.iter().all(|h| match h.cells[0].1 {
        Value::Int64(v) => v < 1200,
        _ => false,
    }));

    // Untouched FM segment on the OLD pinned generation must validate & serve
    // directly from the old replaced inode (never seeing gen2 rows).
    let mut old_fm_reader = (**old_gen).clone();
    let (old_untouched_fm, old_fm_profile) = OpenProfile::capture(|| {
        old_fm_reader
            .query_at_with_allowed(
                &Query::new().and(Condition::FmContains {
                    column_id: 3,
                    pattern: b"gen1_doc_0042_alpha".to_vec(),
                }),
                old_snap,
                None,
            )
            .expect("untouched FM segment must load cleanly from old pinned generation")
    });
    assert!(
        old_fm_profile.global_idx_read_ns > 0
            && (old_fm_profile.fm_inverse_lf_validation_ns > 0
                || old_fm_profile.fm_build_inner_calls > 0),
        "post-replacement FM query on old generation must lazily read and validate/build the untouched persisted FM segment, got {old_fm_profile}"
    );
    assert_eq!(old_untouched_fm.len(), 1);
    assert_eq!(old_untouched_fm[0].columns.get(&1), Some(&Value::Int64(42)));
    let old_sees_gen2 = old_fm_reader
        .query_at_with_allowed(
            &Query::new().and(Condition::FmContains {
                column_id: 3,
                pattern: b"gen2_doc_".to_vec(),
            }),
            old_snap,
            None,
        )
        .unwrap();
    assert!(old_sees_gen2.is_empty());
    drop(old_fm_reader);
    drop(old_gen);

    // New generation sees BOTH gen1 and gen2 accurately.
    let new_sparse = db
        .search_for_current_principal(
            "docs",
            &SearchRequest {
                must: Vec::new(),
                retrievers: vec![NamedRetriever {
                    name: "sparse".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 4,
                        query: vec![(70, 1.0), (500, 1.0)],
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
    assert_eq!(new_sparse.len(), 5);
    assert_eq!(new_sparse[0].cells[0], (1, Value::Int64(1499)));

    let fm_new = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 3,
                pattern: b"gen2_doc_1342_beta".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(fm_new.len(), 1);
    let issues = db.check();
    assert!(issues.is_empty(), "db.check() issues: {issues:?}");

    // Reopening from the newly published v8 checkpoint lazily loads fresh
    // unread blocks from the replacement file as well.
    drop(db);
    let (reopened, reopen_prof) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(reopen_prof.sparse_posting_blocks_read, 0);
    let (reopen_hits, reopen_query_prof) = OpenProfile::capture(|| {
        reopened
            .search_for_current_principal(
                "docs",
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "sparse".into(),
                        weight: 1.0,
                        retriever: Retriever::Sparse {
                            column_id: 4,
                            query: vec![(70, 1.0), (500, 1.0)],
                            k: 5,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 5,
                },
            )
            .unwrap()
    });
    assert!(reopen_query_prof.sparse_posting_blocks_read >= 1);
    assert_eq!(reopen_hits[0].cells[0], (1, Value::Int64(1499)));
    assert!(reopened.check().is_empty());
}

#[test]
fn open_profile_records_v8_decompression_time() {
    use mongreldb_core::{Database, OpenProfile};

    let dir = tempdir().unwrap();
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", v8_test_schema()).unwrap();
        // Enough rows that eager sections (HOT + Bitmap) exceed the Zstd
        // compression threshold and are stored with CODEC_ZSTD in v8.
        let rows: Vec<Vec<(u16, Value)>> = (0..500i64)
            .map(|i| {
                vec![
                    (1, Value::Int64(i)),
                    (2, Value::Bytes(format!("cat_{}", i % 10).into_bytes())),
                    (3, Value::Bytes(format!("body_doc_{i:04}").into_bytes())),
                    (4, encode_sparse_pairs(&[(10, 1.0)])),
                ]
            })
            .collect();
        db.bulk_load("docs", rows).unwrap();
        db.checkpoint().unwrap();
    }

    let (reopened, profile) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert!(
        profile.global_idx_decompress_ns > 0,
        "v8 open with Zstd-compressed eager sections must record global_idx_decompress_ns > 0, got {profile}"
    );
    assert_eq!(reopened.table("docs").unwrap().lock().count(), 500);
}

#[test]
fn check_reports_missing_mismatched_and_stale_endorsed_checkpoints_distinctly() {
    use mongreldb_core::Database;

    let make_db = |dir: &std::path::Path| -> u64 {
        let db = Database::create(dir).unwrap();
        let tid = db.create_table("docs", v8_test_schema()).unwrap();
        db.bulk_load(
            "docs",
            vec![vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"cat".to_vec())),
                (3, Value::Bytes(b"hello world".to_vec())),
                (4, encode_sparse_pairs(&[(10, 1.0)])),
            ]],
        )
        .unwrap();
        db.checkpoint().unwrap();
        tid
    };

    // 1. Missing endorsed checkpoint file -> warning (reopenable via rebuild).
    {
        let dir = tempdir().unwrap();
        let tid = make_db(dir.path());
        let idx_path = dir
            .path()
            .join("tables")
            .join(tid.to_string())
            .join("_idx")
            .join("global.idx");
        std::fs::remove_file(&idx_path).unwrap();

        let db = Database::open(dir.path()).unwrap();
        let issues = db.check();
        assert!(
            issues
                .iter()
                .any(|i| i.severity == "warning" && i.description.contains("missing")),
            "expected warning for missing endorsed checkpoint, got {issues:?}"
        );
    }

    // 2. Epoch mismatch between manifest endorsement and on-disk checkpoint -> warning.
    {
        let dir = tempdir().unwrap();
        let tid = make_db(dir.path());
        let table_dir = dir.path().join("tables").join(tid.to_string());
        let idx_path = table_dir.join("_idx").join("global.idx");
        // Snapshot epoch 1 checkpoint bytes, advance table to a newer checkpoint,
        // then swap the older valid checkpoint file back onto disk.
        let older_idx_bytes = std::fs::read(&idx_path).unwrap();
        {
            let db = Database::open(dir.path()).unwrap();
            db.bulk_load(
                "docs",
                vec![vec![
                    (1, Value::Int64(2)),
                    (2, Value::Bytes(b"cat2".to_vec())),
                    (3, Value::Bytes(b"second doc".to_vec())),
                    (4, encode_sparse_pairs(&[(20, 1.0)])),
                ]],
            )
            .unwrap();
            db.checkpoint().unwrap();
        }
        std::fs::write(&idx_path, older_idx_bytes).unwrap();

        let db = Database::open(dir.path()).unwrap();
        let issues = db.check();
        assert!(
            issues
                .iter()
                .any(|i| i.severity == "warning" && i.description.contains("epoch")),
            "expected warning for epoch mismatch between manifest and checkpoint, got {issues:?}"
        );
    }

    // 3. Corrupt on-disk checkpoint -> error.
    {
        let dir = tempdir().unwrap();
        let tid = make_db(dir.path());
        let idx_path = dir
            .path()
            .join("tables")
            .join(tid.to_string())
            .join("_idx")
            .join("global.idx");
        let mut bytes = std::fs::read(&idx_path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&idx_path, bytes).unwrap();

        let db = Database::open(dir.path()).unwrap();
        let issues = db.check();
        assert!(
            issues.iter().any(|i| i.severity == "error"
                && i.description.contains("global index checkpoint")),
            "expected error for corrupted on-disk checkpoint, got {issues:?}"
        );
    }

    // 4. Endorsed checkpoint stale relative to a newer published run -> warning.
    //    Simulate a crash between persisting a newly flushed run at epoch E2 in
    //    MANIFEST and refreshing `_idx/global.idx` (still endorsed at epoch E1).
    {
        let dir = tempdir().unwrap();
        let tid = make_db(dir.path());
        let table_dir = dir.path().join("tables").join(tid.to_string());
        let idx_path = table_dir.join("_idx").join("global.idx");
        let older_manifest = mongreldb_core::manifest::read(&table_dir, None).unwrap();
        let older_idx_bytes = std::fs::read(&idx_path).unwrap();
        {
            let db = Database::open(dir.path()).unwrap();
            db.bulk_load(
                "docs",
                vec![vec![
                    (1, Value::Int64(99)),
                    (2, Value::Bytes(b"cat_stale".to_vec())),
                    (3, Value::Bytes(b"newer run doc".to_vec())),
                    (4, encode_sparse_pairs(&[(30, 1.0)])),
                ]],
            )
            .unwrap();
            db.flush_table("docs").unwrap();
        }
        // Roll back `global_idx_epoch` + `_idx/global.idx` to the prior endorsed
        // epoch while keeping the newer epoch-2 run published in MANIFEST.
        let mut m = mongreldb_core::manifest::read(&table_dir, None).unwrap();
        assert!(
            m.runs.iter().map(|r| r.epoch_created).max().unwrap_or(0)
                > older_manifest.global_idx_epoch
        );
        m.global_idx_epoch = older_manifest.global_idx_epoch;
        mongreldb_core::manifest::write_atomic(&table_dir, &mut m, None).unwrap();
        std::fs::write(&idx_path, older_idx_bytes).unwrap();

        let db = Database::open(dir.path()).unwrap();
        let issues = db.check();
        assert!(
            issues
                .iter()
                .any(|i| i.severity == "warning" && i.description.contains("stale")),
            "expected warning for stale endorsed checkpoint vs runs, got {issues:?}"
        );
    }
}

#[test]
fn clean_v8_checkpoint_skips_bitmap_repair_and_legacy_v8_upgrades_once() {
    use mongreldb_core::global_idx;
    use mongreldb_core::{Database, OpenProfile, RowId};

    let dir = tempdir().unwrap();
    let table_schema = {
        let mut s = schema();
        s.clustered = true;
        s
    };
    let (table_id, table_schema) = {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", table_schema).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Bytes(b"current".to_vec())),
                    (3, Value::Bytes(b"hello world".to_vec())),
                    (4, Value::Int64(10)),
                ],
            )?;
            Ok(())
        })
        .unwrap();
        db.checkpoint().unwrap();
        let handle = db.table("docs").unwrap();
        let table = handle.lock();
        (table.table_id(), table.schema().clone())
    };

    // Clean v0.70.4+ reopen must NOT scan runs to repair bitmaps.
    let (db_clean, prof_clean) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(prof_clean.checkpoint_rejection_reason, None);
    assert_eq!(prof_clean.index_rebuild_from_runs_ns, 0);
    assert_eq!(prof_clean.bitmap_repair_runs_scanned, 0);
    drop(db_clean);

    // Rewrite `_idx/global.idx` as a legacy v8 checkpoint (without
    // V8_FLAG_BITMAP_CURRENT_ONLY) containing a poisoned stale bitmap key.
    let table_dir = dir.path().join("tables").join(table_id.to_string());
    let mut loaded = global_idx::read(&table_dir, table_id, &table_schema, None)
        .unwrap()
        .expect("checkpoint present");
    let rid = {
        let db = Database::open(dir.path()).unwrap();
        db.table("docs")
            .unwrap()
            .lock()
            .lookup_pk(&Value::Int64(1).encode_key())
            .unwrap()
    };
    loaded
        .bitmap
        .get_mut(&2)
        .unwrap()
        .insert(b"stale_legacy".to_vec(), RowId(rid.0));
    global_idx::write_atomic_v8_legacy_for_test(
        &table_dir,
        table_id,
        table_schema.schema_id,
        loaded.epoch_built,
        global_idx::IndexSnapshot {
            hot: &loaded.hot,
            bitmap: &loaded.bitmap,
            ann: &loaded.ann,
            fm: &loaded.fm,
            sparse: &loaded.sparse,
            minhash: &loaded.minhash,
            learned_range: &loaded.learned_range,
        },
        None,
    )
    .unwrap();

    // First open repairs the legacy checkpoint once without triggering a full rebuild.
    let (db_legacy, prof_legacy) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(prof_legacy.checkpoint_rejection_reason, None);
    assert_eq!(prof_legacy.index_rebuild_from_runs_ns, 0);
    assert_eq!(prof_legacy.bitmap_repair_runs_scanned, 1);
    assert!(db_legacy
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::BitmapEq {
                column_id: 2,
                value: b"stale_legacy".to_vec(),
            }),
            None,
        )
        .unwrap()
        .is_empty());
    assert_eq!(
        db_legacy
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::BitmapEq {
                    column_id: 2,
                    value: b"current".to_vec(),
                }),
                None,
            )
            .unwrap()
            .len(),
        1
    );

    // Zero-write checkpoint upgrades the flag; subsequent open skips repair.
    db_legacy.checkpoint().unwrap();
    drop(db_legacy);

    let (db_upgraded, prof_upgraded) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(prof_upgraded.checkpoint_rejection_reason, None);
    assert_eq!(prof_upgraded.index_rebuild_from_runs_ns, 0);
    assert_eq!(prof_upgraded.bitmap_repair_runs_scanned, 0);
    assert_eq!(
        db_upgraded
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::BitmapEq {
                    column_id: 2,
                    value: b"current".to_vec(),
                }),
                None,
            )
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn shared_wal_recovery_reconciles_bitmap_replacements_without_full_repair() {
    use mongreldb_core::{Database, OpenProfile};

    let dir = tempdir().unwrap();
    let mut table_schema = schema();
    table_schema.clustered = true;
    table_schema.columns[2].flags = ColumnFlags::empty().with(ColumnFlags::NULLABLE);
    table_schema.indexes[0].predicate = Some("text IS NOT NULL".into());
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", table_schema).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Bytes(b"a".to_vec())),
                    (3, Value::Bytes(b"live".to_vec())),
                    (4, Value::Int64(1)),
                ],
            )?;
            Ok(())
        })
        .unwrap();
        db.checkpoint().unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Bytes(b"b".to_vec())),
                    (3, Value::Bytes(b"mid".to_vec())),
                    (4, Value::Int64(2)),
                ],
            )?;
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Bytes(b"c".to_vec())),
                    (3, Value::Null),
                    (4, Value::Int64(3)),
                ],
            )?;
            Ok(())
        })
        .unwrap();
    }

    let (db, profile) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(profile.bitmap_repair_runs_scanned, 0);
    assert_eq!(profile.index_rebuild_from_runs_ns, 0);
    for stale in [b"a".as_slice(), b"b".as_slice(), b"c".as_slice()] {
        assert!(db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::BitmapEq {
                    column_id: 2,
                    value: stale.to_vec(),
                }),
                None,
            )
            .unwrap()
            .is_empty());
    }
}

#[test]
fn bm25_v8_checkpoint_persists_skips_rebuild_and_preserves_scores_and_history() {
    use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
    use mongreldb_core::{Database, OpenProfile};

    let dir = tempdir().unwrap();
    let mut table_schema = schema();
    table_schema.indexes.retain(|i| i.column_id != 3);
    table_schema.indexes.push(IndexDef {
        name: "text_bm25".into(),
        column_id: 3,
        kind: IndexKind::Bm25,
        predicate: None,
        options: Default::default(),
    });

    let (before_current, before_hist, snap_v1);
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", table_schema.clone()).unwrap();
        db.set_history_retention_epochs(100).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Bytes(b"red".to_vec())),
                    (
                        3,
                        Value::Bytes(b"kestrel archive control plane checksum".to_vec()),
                    ),
                    (4, Value::Int64(10)),
                ],
            )?;
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(2)),
                    (2, Value::Bytes(b"blue".to_vec())),
                    (
                        3,
                        Value::Bytes(b"database transaction rollback retry".to_vec()),
                    ),
                    (4, Value::Int64(20)),
                ],
            )?;
            Ok(())
        })
        .unwrap();
        let (s1, _guard) = db.snapshot();
        snap_v1 = s1;
        // Update row 1 in a second commit so BM25 history has multiple revisions.
        let r1 = db
            .rows_for("docs", None)
            .unwrap()
            .into_iter()
            .find(|r| r.columns.get(&1) == Some(&Value::Int64(1)))
            .unwrap()
            .row_id;
        db.transaction(|txn| {
            txn.update_many(
                "docs",
                vec![(
                    r1,
                    vec![(
                        3,
                        Value::Bytes(b"kestrel replication port updated".to_vec()),
                    )],
                )],
            )?;
            Ok(())
        })
        .unwrap();
        let req = SearchRequest {
            must: Vec::new(),
            retrievers: vec![NamedRetriever {
                name: "bm25".into(),
                retriever: Retriever::Bm25 {
                    column_id: 3,
                    query: "kestrel checksum".into(),
                    k: 5,
                },
                weight: 1.0,
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            limit: 5,
            projection: Some(vec![1]),
        };
        before_current = db.search_for_current_principal("docs", &req).unwrap();
        before_hist = db
            .search_for_current_principal_at_snapshot("docs", &req, snap_v1)
            .unwrap();
        drop(_guard);
        db.checkpoint().unwrap();
    }

    let (reopened, profile) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(profile.checkpoint_rejection_reason, None);
    assert_eq!(profile.index_rebuild_from_runs_ns, 0);
    assert_eq!(
        profile.bm25_rebuild_ns, 0,
        "clean v8 checkpoint with V8_FLAG_HAS_BM25 must skip rebuild_bm25 on reopen"
    );
    assert!(
        profile.bm25_decode_ns > 0,
        "clean v8 checkpoint must decode K_BM25 section"
    );

    let req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "bm25".into(),
            retriever: Retriever::Bm25 {
                column_id: 3,
                query: "kestrel checksum".into(),
                k: 5,
            },
            weight: 1.0,
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 5,
        projection: Some(vec![1]),
    };
    let after_current = reopened.search_for_current_principal("docs", &req).unwrap();
    let after_hist = reopened
        .search_for_current_principal_at_snapshot("docs", &req, snap_v1)
        .unwrap();
    assert_eq!(after_current.len(), before_current.len());
    for (a, b) in after_current.iter().zip(before_current.iter()) {
        assert_eq!(a.row_id, b.row_id);
        assert!((a.final_score - b.final_score).abs() < 1e-12);
    }
    assert_eq!(after_hist.len(), before_hist.len());
    for (a, b) in after_hist.iter().zip(before_hist.iter()) {
        assert_eq!(a.row_id, b.row_id);
        assert!((a.final_score - b.final_score).abs() < 1e-12);
    }
}

#[test]
fn candidate_restricted_range_and_zero_clone_overlay_match_exhaustive_across_layouts() {
    use mongreldb_core::Database;

    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut s = schema();
    s.columns.push(ColumnDef {
        id: 5,
        name: "valid_from".into(),
        ty: TypeId::TimestampNanos,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    s.columns.push(ColumnDef {
        id: 6,
        name: "valid_to".into(),
        ty: TypeId::TimestampNanos,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    db.create_table("items", s).unwrap();

    // Populate WAL-only overlay first, then flush + add second overlay + checkpoint.
    db.transaction(|txn| {
        for i in 1..=200i64 {
            let bucket = if i % 20 == 0 {
                b"hot".as_slice()
            } else {
                b"cold".as_slice()
            };
            let text_val = if i % 3 == 0 {
                Value::Null
            } else {
                Value::Bytes(format!("doc_{i}").into_bytes())
            };
            txn.put(
                "items",
                vec![
                    (1, Value::Int64(i)),
                    (2, Value::Bytes(bucket.to_vec())),
                    (3, text_val),
                    (4, Value::Int64(i * 10)),
                    (5, Value::Int64(i * 100)),
                    (6, Value::Int64(if i % 40 == 0 { 500 } else { i64::MAX })),
                ],
            )?;
        }
        Ok(())
    })
    .unwrap();

    let check_all = |db: &Database| {
        let q = Query::new()
            .and(Condition::BitmapEq {
                column_id: 2,
                value: b"hot".to_vec(),
            })
            .and(Condition::Range {
                column_id: 5,
                lo: i64::MIN,
                hi: 10_000,
            })
            .and(Condition::Range {
                column_id: 6,
                lo: 10_000,
                hi: i64::MAX,
            })
            .and(Condition::IsNotNull { column_id: 3 });
        let rows = db
            .query_for_current_principal("items", &q, Some(&[1, 5, 6]))
            .unwrap();
        let mut got: Vec<i64> = rows
            .iter()
            .map(|r| match r.columns.get(&1) {
                Some(Value::Int64(v)) => *v,
                other => panic!("unexpected id: {other:?}"),
            })
            .collect();
        got.sort_unstable();
        // i in 1..=200 where i%20==0, i*100<=10_000 (i<=100), i%40!=0 (not expired), i%3!=0 (not null)
        // i%20==0 && i<=100 => {20, 40, 60, 80, 100}; i%40!=0 => {20, 60, 100}; i%3!=0 => {20, 100}
        assert_eq!(got, vec![20, 100]);
    };

    // Layout 1: WAL-only (zero runs)
    check_all(&db);
    // Layout 2: single flushed run
    db.flush_table("items").unwrap();
    check_all(&db);
    // Layout 3: checkpointed + reopen
    db.checkpoint().unwrap();
    drop(db);
    let reopened = Database::open(dir.path()).unwrap();
    check_all(&reopened);
}
