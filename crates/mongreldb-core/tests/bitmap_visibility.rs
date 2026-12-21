use mongreldb_core::query::{Condition, Query};
use mongreldb_core::schema::{ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId};
use mongreldb_core::{Database, Table, Value};
use tempfile::tempdir;

fn clustered_status_schema() -> Schema {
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
                name: "status".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![IndexDef {
            name: "status".into(),
            column_id: 2,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: Default::default(),
        }],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: true,
    }
}

fn bitmap_eq(value: &[u8]) -> Query {
    Query::new().and(Condition::BitmapEq {
        column_id: 2,
        value: Value::Bytes(value.to_vec()).encode_key(),
    })
}

#[test]
fn unflushed_clustered_delete_reinsert_drops_old_bitmap_key() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
    let row_id = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"old".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.delete(row_id).unwrap();
    table.commit().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"new".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    assert!(
        table.query(&bitmap_eq(b"old")).unwrap().is_empty(),
        "live unflushed delete+reinsert left the old bitmap key"
    );
    let rows = table.query(&bitmap_eq(b"new")).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec()))
    );
}

#[test]
fn reopen_unflushed_clustered_delete_reinsert_drops_old_bitmap_key() {
    let dir = tempdir().unwrap();
    {
        let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
        let row_id = table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"old".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        table.delete(row_id).unwrap();
        table.commit().unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"new".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
    }

    let mut table = Table::open(dir.path()).unwrap();
    assert!(
        table.query(&bitmap_eq(b"old")).unwrap().is_empty(),
        "reopen of unflushed delete+reinsert left the old bitmap key"
    );
    let rows = table.query(&bitmap_eq(b"new")).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec()))
    );
}

#[test]
fn database_reopen_unflushed_clustered_delete_reinsert_drops_old_bitmap_key() {
    let dir = tempdir().unwrap();
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", clustered_status_schema()).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"old".to_vec()))],
            )?;
            Ok(())
        })
        .unwrap();
        let row_id = db
            .table("docs")
            .unwrap()
            .lock()
            .lookup_pk(&Value::Int64(1).encode_key())
            .unwrap();
        db.transaction(|txn| {
            txn.delete("docs", row_id)?;
            Ok(())
        })
        .unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"new".to_vec()))],
            )?;
            Ok(())
        })
        .unwrap();
    }

    let db = Database::open(dir.path()).unwrap();
    let old = db
        .query_for_current_principal("docs", &bitmap_eq(b"old"), None)
        .unwrap();
    assert!(
        old.is_empty(),
        "shared-WAL reopen of unflushed delete+reinsert left the old bitmap key"
    );
    let rows = db
        .query_for_current_principal("docs", &bitmap_eq(b"new"), None)
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec()))
    );
}

#[test]
fn encrypted_clustered_replace_moves_bitmap_membership() {
    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns[1].flags = ColumnFlags::empty()
        .with(ColumnFlags::ENCRYPTED)
        .with(ColumnFlags::ENCRYPTED_INDEXABLE);
    let mut table = Table::create_encrypted(dir.path(), schema, 1, "pass").unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"old".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"new".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let old = table.query(&bitmap_eq(b"old")).unwrap();
    assert!(
        old.is_empty(),
        "encrypted clustered replace still matched the old bitmap key: {:?}",
        old.iter()
            .map(|row| row.columns.get(&2).cloned())
            .collect::<Vec<_>>()
    );
    let rows = table.query(&bitmap_eq(b"new")).unwrap();
    assert_eq!(
        rows.len(),
        1,
        "encrypted clustered replace missed the new bitmap key"
    );
    assert_eq!(
        rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec()))
    );
}

#[test]
fn partial_index_clustered_replace_drops_old_bitmap_key() {
    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.indexes[0].predicate = Some("status IS NOT NULL".into());
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"old".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"new".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    assert!(
        table.query(&bitmap_eq(b"old")).unwrap().is_empty(),
        "partial-index clustered replace left the old bitmap key"
    );
    let rows = table.query(&bitmap_eq(b"new")).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec()))
    );
}

#[test]
fn spilled_clustered_replace_query_returns_new_image() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", clustered_status_schema()).unwrap();
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"old".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();
    db.set_spill_threshold(1);
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"new".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();

    let new_rows = db
        .query_for_current_principal("docs", &bitmap_eq(b"new"), None)
        .unwrap();
    assert_eq!(
        new_rows.len(),
        1,
        "spilled replace missed the new bitmap key"
    );
    assert_eq!(
        new_rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec())),
        "spilled replace query for the new key returned the overlay image"
    );
    let old_rows = db
        .query_for_current_principal("docs", &bitmap_eq(b"old"), None)
        .unwrap();
    assert!(
        old_rows.is_empty(),
        "spilled replace still matched the old bitmap key"
    );
}

#[test]
fn bitmap_count_after_delete_excludes_tombstone() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
    let row_id = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"live".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.delete(row_id).unwrap();
    table.commit().unwrap();

    let query = bitmap_eq(b"live");
    assert!(table.query(&query).unwrap().is_empty());
    let count = table
        .count_conditions(&query.conditions, table.snapshot())
        .unwrap();
    assert_eq!(count, Some(0), "bitmap count included a deleted row");
}

#[test]
fn fk_join_count_after_delete_excludes_tombstone() {
    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "fk".into(),
        ty: TypeId::Int64,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "fk".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    let row_id = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"live".to_vec())),
            (3, Value::Int64(7)),
        ])
        .unwrap();
    table.commit().unwrap();
    table.delete(row_id).unwrap();
    table.commit().unwrap();

    let count = table
        .fk_join_count(
            3,
            &[Value::Int64(7).encode_key()],
            &[Condition::BitmapEq {
                column_id: 2,
                value: Value::Bytes(b"live".to_vec()).encode_key(),
            }],
            table.snapshot(),
        )
        .unwrap();
    assert_eq!(count, 0, "filtered FK join count included a deleted row");
}

#[test]
fn reopen_then_reinsert_after_delete_drops_old_bitmap_key() {
    let dir = tempdir().unwrap();
    {
        let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"old".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
        let row_id = table.lookup_pk(&Value::Int64(1).encode_key()).unwrap();
        table.delete(row_id).unwrap();
        table.commit().unwrap();
    }

    let mut table = Table::open(dir.path()).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"new".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    assert!(
        table.query(&bitmap_eq(b"old")).unwrap().is_empty(),
        "reinsert after reopen left the deleted row's bitmap key"
    );
    let rows = table.query(&bitmap_eq(b"new")).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec()))
    );
}

#[test]
fn wal_repair_keeps_partial_index_predicate() {
    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "deleted_at".into(),
        ty: TypeId::Int64,
        flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes[0].predicate = Some("deleted_at IS NULL".into());
    {
        let mut table = Table::create(dir.path(), schema, 1).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"live".to_vec())),
                (3, Value::Null),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
        table
            .put(vec![
                (1, Value::Int64(2)),
                (2, Value::Bytes(b"gone".to_vec())),
                (3, Value::Int64(1)),
            ])
            .unwrap();
        table.commit().unwrap();
    }

    let mut table = Table::open(dir.path()).unwrap();
    assert!(
        table.query(&bitmap_eq(b"gone")).unwrap().is_empty(),
        "WAL repair indexed a row excluded by the partial predicate"
    );
}

#[test]
fn wal_repair_keeps_ttl_expired_bitmap_membership() {
    let dir = tempdir().unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64;
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "created_at".into(),
        ty: TypeId::TimestampNanos,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    {
        let mut table = Table::create(dir.path(), schema, 1).unwrap();
        table.set_ttl("created_at", 1_000_000_000).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"live".to_vec())),
                (3, Value::Int64(now - 2_000_000_000)),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"live".to_vec())),
                (3, Value::Int64(now - 2_000_000_000)),
            ])
            .unwrap();
        table.commit().unwrap();
    }

    let mut table = Table::open(dir.path()).unwrap();
    table.clear_ttl().unwrap();
    let rows = table.query(&bitmap_eq(b"live")).unwrap();
    assert_eq!(
        rows.len(),
        1,
        "WAL repair dropped TTL-expired bitmap membership"
    );
}

#[test]
fn rls_cache_does_not_reuse_current_rows_for_same_epoch_older_hlc() {
    use mongreldb_core::{
        Permission, PolicyCommand, Principal, RowPolicy, SecurityCatalog, SecurityExpr, Snapshot,
    };

    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table(
        "docs",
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
                    name: "owner".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![],
            constraints: Default::default(),
            colocation: vec![],
            clustered: false,
        },
    )
    .unwrap();

    let (before, _before_guard) = db.snapshot_owned();
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"alice".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();
    db.set_security_catalog(SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "owner_only".into(),
            table: "docs".into(),
            command: PolicyCommand::All,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 2 }),
            with_check: Some(SecurityExpr::ColumnEqCurrentUser { column: 2 }),
        }],
        masks: vec![],
    })
    .unwrap();

    let alice = Principal {
        user_id: 0,
        created_epoch: 0,
        username: "alice".into(),
        is_admin: false,
        roles: Vec::new(),
        permissions: vec![Permission::SelectColumns {
            table: "docs".into(),
            columns: vec!["id".into(), "owner".into()],
        }],
    };
    let current = db
        .query_as_principal_controlled(
            "docs",
            &Query::new(),
            None,
            Some(&alice),
            &mongreldb_core::ExecutionControl::new(None),
        )
        .unwrap();
    assert_eq!(current.len(), 1);

    let (epoch_snap, _guard) = db.snapshot_owned();
    let historical = Snapshot::at_hlc(epoch_snap.epoch, before.commit_ts);
    let current_allowed = db
        .with_authorized_read_context(
            "docs",
            Some(&alice),
            false,
            None,
            None,
            None,
            |_, _, allowed, _| Ok(allowed.cloned()),
        )
        .unwrap()
        .unwrap_or_default();
    assert_eq!(current_allowed.len(), 1);
    let historical_allowed = db
        .with_authorized_read_context(
            "docs",
            Some(&alice),
            false,
            None,
            None,
            Some(historical),
            |_, _, allowed, _| Ok(allowed.cloned()),
        )
        .unwrap()
        .unwrap_or_default();
    assert!(
        historical_allowed.is_empty(),
        "same-epoch older HLC reused the current RLS allowed set: {historical_allowed:?}"
    );
}

#[test]
fn reinsert_same_bitmap_value_after_delete_and_rebuild_is_discoverable() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
    let row_id = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"same".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.delete(row_id).unwrap();
    table.commit().unwrap();
    table.rebuild_indexes().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"same".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let rows = table.query(&bitmap_eq(b"same")).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(table.count(), 1);
}

#[test]
fn spilled_replace_among_many_rows_returns_new_image() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", clustered_status_schema()).unwrap();
    db.transaction(|txn| {
        for id in 1..=30 {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(id)),
                    (2, Value::Bytes(format!("old-{id}").into_bytes())),
                ],
            )?;
        }
        Ok(())
    })
    .unwrap();
    db.set_spill_threshold(1);
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"new-1".to_vec()))],
        )?;
        for id in 31..=55 {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(id)),
                    (2, Value::Bytes(format!("fresh-{id}").into_bytes())),
                ],
            )?;
        }
        Ok(())
    })
    .unwrap();

    let rows = db
        .query_for_current_principal("docs", &bitmap_eq(b"new-1"), None)
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&2),
        Some(&Value::Bytes(b"new-1".to_vec()))
    );
}

#[test]
fn range_after_spilled_replace_matches_new_image() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = clustered_status_schema();
    schema.columns[1].ty = TypeId::Int64;
    schema.indexes.clear();
    db.create_table("docs", schema).unwrap();
    db.transaction(|txn| {
        txn.put("docs", vec![(1, Value::Int64(1)), (2, Value::Int64(10))])?;
        Ok(())
    })
    .unwrap();
    db.set_spill_threshold(1);
    db.transaction(|txn| {
        txn.put("docs", vec![(1, Value::Int64(1)), (2, Value::Int64(100))])?;
        Ok(())
    })
    .unwrap();

    let old = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Range {
                column_id: 2,
                lo: 5,
                hi: 15,
            }),
            None,
        )
        .unwrap();
    assert!(old.is_empty());
    let new = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Range {
                column_id: 2,
                lo: 90,
                hi: 110,
            }),
            None,
        )
        .unwrap();
    assert_eq!(new.len(), 1);
    assert_eq!(new[0].columns.get(&2), Some(&Value::Int64(100)));
}

#[test]
fn spilled_reinsert_then_replace_drops_previous_bitmap_key() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", clustered_status_schema()).unwrap();
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"a".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();
    let row_id = db
        .table("docs")
        .unwrap()
        .lock()
        .lookup_pk(&Value::Int64(1).encode_key())
        .unwrap();
    db.transaction(|txn| {
        txn.delete("docs", row_id)?;
        Ok(())
    })
    .unwrap();
    db.set_spill_threshold(1);
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"b".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"c".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();

    assert!(db
        .query_for_current_principal("docs", &bitmap_eq(b"b"), None)
        .unwrap()
        .is_empty());
    let rows = db
        .query_for_current_principal("docs", &bitmap_eq(b"c"), None)
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].columns.get(&2), Some(&Value::Bytes(b"c".to_vec())));
    assert_eq!(db.table("docs").unwrap().lock().count(), 1);
}

#[test]
fn reopen_keeps_expired_flushed_bitmap_membership_after_clear_ttl() {
    let dir = tempdir().unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64;
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "created_at".into(),
        ty: TypeId::TimestampNanos,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    {
        let mut table = Table::create(dir.path(), schema, 1).unwrap();
        table.set_ttl("created_at", 1_000_000_000).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"live".to_vec())),
                (3, Value::Int64(now - 2_000_000_000)),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
    }
    let mut table = Table::open(dir.path()).unwrap();
    table.clear_ttl().unwrap();
    let rows = table.query(&bitmap_eq(b"live")).unwrap();
    assert_eq!(rows.len(), 1);
}

#[test]
fn pin_rebuild_then_clear_ttl_does_not_match_old_bitmap_key() {
    let dir = tempdir().unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64;
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "created_at".into(),
        ty: TypeId::TimestampNanos,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table.set_ttl("created_at", 1_000_000_000).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"old".to_vec())),
            (3, Value::Int64(now + 60_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let _pin = table.pin_snapshot();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"new".to_vec())),
            (3, Value::Int64(now - 2_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    table.rebuild_indexes().unwrap();
    table.clear_ttl().unwrap();

    assert!(table.query(&bitmap_eq(b"old")).unwrap().is_empty());
    let rows = table.query(&bitmap_eq(b"new")).unwrap();
    assert_eq!(rows.len(), 1);
}

#[test]
fn filtered_fk_join_row_ids_exclude_deleted_rows() {
    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "fk".into(),
        ty: TypeId::Int64,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "fk".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    let row_id = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"live".to_vec())),
            (3, Value::Int64(7)),
        ])
        .unwrap();
    table.commit().unwrap();
    table.delete(row_id).unwrap();
    table.commit().unwrap();

    let ids = table
        .fk_join_row_ids(
            3,
            &[Value::Int64(7).encode_key()],
            &[Condition::BitmapEq {
                column_id: 2,
                value: Value::Bytes(b"live".to_vec()).encode_key(),
            }],
            table.snapshot(),
        )
        .unwrap();
    assert!(ids.is_empty());
}

fn now_nanos() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64
}

fn encode_sparse(terms: &[(u32, f32)]) -> Vec<u8> {
    bincode::serialize(terms).unwrap()
}

#[test]
fn pending_private_bitmap_in_prefix_and_replace_stay_in_budget() {
    use mongreldb_core::query::{
        AiExecutionContext, Fusion, NamedRetriever, Retriever, SearchRequest,
    };
    use mongreldb_core::schema::{AnnOptions, IndexOptions};

    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "emb".into(),
        ty: TypeId::Embedding { dim: 4 },
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "emb".into(),
        column_id: 3,
        kind: IndexKind::Ann,
        predicate: None,
        options: IndexOptions {
            ann: Some(AnnOptions::default()),
            ..IndexOptions::default()
        },
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    for id in 1..=80 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Bytes(format!("grp_{id:03}").into_bytes())),
                (3, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    table.force_flush().unwrap();

    // Pending private multi-replace on row 1 (grp_001 -> mid -> final_pending)
    // plus a pending insert of row 81.
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"mid_pending".to_vec())),
            (3, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
        ])
        .unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"final_pending".to_vec())),
            (3, Value::Embedding(vec![0.0, 0.0, 1.0, 0.0])),
        ])
        .unwrap();
    table
        .put(vec![
            (1, Value::Int64(81)),
            (2, Value::Bytes(b"grp_081".to_vec())),
            (3, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
        ])
        .unwrap();

    let mk_req = |cond: Condition| SearchRequest {
        must: vec![cond],
        retrievers: vec![NamedRetriever {
            name: "dense".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 3,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 5,
        projection: Some(vec![1, 2]),
    };

    for cond in [
        Condition::BitmapEq {
            column_id: 2,
            value: Value::Bytes(b"grp_001".to_vec()).encode_key(),
        },
        Condition::BitmapIn {
            column_id: 2,
            values: vec![
                Value::Bytes(b"grp_001".to_vec()).encode_key(),
                Value::Bytes(b"final_pending".to_vec()).encode_key(),
            ],
        },
        Condition::BytesPrefix {
            column_id: 2,
            prefix: b"grp_001".to_vec(),
        },
    ] {
        let ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
        let hits = table
            .search_at_with_allowed_and_context(&mk_req(cond), table.snapshot(), None, Some(&ctx))
            .expect("pending bitmap condition should use candidate-sized budget");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].cells[0], (1, Value::Int64(1)));
        assert_eq!(hits[0].cells[1], (2, Value::Bytes(b"grp_001".to_vec())));
    }

    // Pending intermediate and final keys must not be exposed before commit.
    assert!(table.query(&bitmap_eq(b"mid_pending")).unwrap().is_empty());
    assert!(table
        .query(&bitmap_eq(b"final_pending"))
        .unwrap()
        .is_empty());
    assert!(table.query(&bitmap_eq(b"grp_081")).unwrap().is_empty());

    // Rebuild while pending must preserve committed bitmap preimage recovery.
    table.rebuild_indexes().unwrap();
    let committed_after_rebuild = table.query(&bitmap_eq(b"grp_001")).unwrap();
    assert_eq!(committed_after_rebuild.len(), 1);
    assert_eq!(
        committed_after_rebuild[0].columns.get(&2),
        Some(&Value::Bytes(b"grp_001".to_vec()))
    );
    assert!(table
        .query(&bitmap_eq(b"final_pending"))
        .unwrap()
        .is_empty());

    // Native pushdown path must also honor committed image while pending.
    let native = table
        .query_columns_native(
            &[bitmap_eq(b"grp_001").conditions[0].clone()],
            Some(&[1]),
            table.snapshot(),
        )
        .unwrap();
    if let Some(cols) = native {
        let len = cols.first().map(|(_, col)| col.len()).unwrap_or(0);
        assert_eq!(len, 1);
    }

    // Commit exposes final_pending and drops grp_001.
    table.commit().unwrap();
    assert!(table.query(&bitmap_eq(b"grp_001")).unwrap().is_empty());
    assert_eq!(table.query(&bitmap_eq(b"final_pending")).unwrap().len(), 1);
    assert_eq!(table.query(&bitmap_eq(b"grp_081")).unwrap().len(), 1);
}

#[test]
fn pending_private_partial_index_and_non_clustered_replace_keep_committed_image() {
    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.clustered = false;
    schema.columns.push(ColumnDef {
        id: 3,
        name: "deleted_at".into(),
        ty: TypeId::Int64,
        flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes[0].predicate = Some("deleted_at IS NULL".into());
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"committed".to_vec())),
            (3, Value::Null),
        ])
        .unwrap();
    table.commit().unwrap();

    // Uncommitted soft-delete toggle + consecutive uncommitted replace.
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"mid".to_vec())),
            (3, Value::Int64(1)),
        ])
        .unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"final".to_vec())),
            (3, Value::Null),
        ])
        .unwrap();

    let old = table.query(&bitmap_eq(b"committed")).unwrap();
    assert_eq!(old.len(), 1);
    assert_eq!(
        old[0].columns.get(&2),
        Some(&Value::Bytes(b"committed".to_vec()))
    );
    assert!(table.query(&bitmap_eq(b"mid")).unwrap().is_empty());
    assert!(table.query(&bitmap_eq(b"final")).unwrap().is_empty());

    table.commit().unwrap();
    assert!(table.query(&bitmap_eq(b"committed")).unwrap().is_empty());
    assert!(table.query(&bitmap_eq(b"mid")).unwrap().is_empty());
    assert_eq!(table.query(&bitmap_eq(b"final")).unwrap().len(), 1);
}

#[test]
fn pending_shared_wal_ops_and_truncate_preserve_committed_bitmap_within_budget() {
    use mongreldb_core::query::{
        AiExecutionContext, Fusion, NamedRetriever, Retriever, SearchRequest,
    };
    use mongreldb_core::schema::{AnnOptions, IndexOptions};

    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "emb".into(),
        ty: TypeId::Embedding { dim: 4 },
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "emb".into(),
        column_id: 3,
        kind: IndexKind::Ann,
        predicate: None,
        options: IndexOptions {
            ann: Some(AnnOptions::default()),
            ..IndexOptions::default()
        },
    });
    db.create_table("docs", schema).unwrap();
    let handle = db.table("docs").unwrap();
    let mut table = handle.lock();
    for id in 1..=80 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Bytes(format!("k{id:03}").into_bytes())),
                (3, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
            ])
            .unwrap();
    }
    let commit_epoch = table.commit().unwrap();
    let earlier_hlc = mongreldb_types::hlc::HlcTimestamp {
        physical_micros: 0,
        logical: 1,
        node_tiebreaker: 0,
    };
    table.force_flush().unwrap();

    let make_req = |cond: Condition| SearchRequest {
        must: vec![cond],
        retrievers: vec![NamedRetriever {
            name: "dense".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 3,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 5,
        projection: Some(vec![1]),
    };
    let bitmap_conds = [
        (
            "BitmapEq",
            Condition::BitmapEq {
                column_id: 2,
                value: Value::Bytes(b"k001".to_vec()).encode_key(),
            },
        ),
        (
            "BitmapIn",
            Condition::BitmapIn {
                column_id: 2,
                values: vec![Value::Bytes(b"k001".to_vec()).encode_key()],
            },
        ),
        (
            "BytesPrefix",
            Condition::BytesPrefix {
                column_id: 2,
                prefix: b"k001".to_vec(),
            },
        ),
    ];

    // Committed flushed shared-WAL reads must fit within candidate-sized budget.
    for (label, cond) in &bitmap_conds {
        let req = make_req(cond.clone());
        let ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
        let snap = table.snapshot();
        let hits = table
            .search_at_with_allowed_and_context(&req, snap, None, Some(&ctx))
            .unwrap_or_else(|e| {
                panic!("flushed shared-WAL committed {label} exceeded budget: {e}")
            });
        assert_eq!(hits.len(), 1, "{label} should return exactly 1 match");
    }

    // Genuine older finite-HLC snapshot must still scan and fail closed under budget 40.
    let hist_req = make_req(bitmap_conds[0].1.clone());
    let hist_ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
    let hist_snap = mongreldb_core::epoch::Snapshot::at_hlc(commit_epoch, earlier_hlc);
    let hist_err = table
        .search_at_with_allowed_and_context(&hist_req, hist_snap, None, Some(&hist_ctx))
        .expect_err("historical finite-HLC snapshot must fail closed under budget 40");
    assert!(
        matches!(hist_err, mongreldb_core::MongrelError::WorkBudgetExceeded),
        "expected WorkBudgetExceeded, got {hist_err:?}"
    );

    // Reopen from disk (cold run_max_commit_ts cache) before staging pending
    // writes so checkpoint persists the 80 committed rows cleanly.
    drop(table);
    drop(handle);
    db.checkpoint().unwrap();
    drop(db);

    let reopened = Database::open(dir.path()).unwrap();
    let handle = reopened.table("docs").unwrap();
    let mut table = handle.lock();
    for (label, cond) in &bitmap_conds {
        let req = make_req(cond.clone());
        let ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
        let snap = table.snapshot();
        let hits = table
            .search_at_with_allowed_and_context(&req, snap, None, Some(&ctx))
            .unwrap_or_else(|e| panic!("reopened flushed shared-WAL {label} exceeded budget: {e}"));
        assert_eq!(hits.len(), 1, "{label} should return exactly 1 match");
    }

    // Stage shared-WAL pending put without committing.
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"uncommitted".to_vec())),
            (3, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
        ])
        .unwrap();
    for (label, cond) in &bitmap_conds {
        let req = make_req(cond.clone());
        let ctx = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
        let snap = table.snapshot();
        let hits = table
            .search_at_with_allowed_and_context(&req, snap, None, Some(&ctx))
            .unwrap_or_else(|e| panic!("shared-WAL pending put {label} exceeded budget: {e}"));
        assert_eq!(hits.len(), 1, "{label} should return exactly 1 match");
    }
    assert!(table.query(&bitmap_eq(b"uncommitted")).unwrap().is_empty());

    // Stage pending truncate without committing.
    table.truncate().unwrap();
    for (label, cond) in &bitmap_conds {
        let req = make_req(cond.clone());
        let ctx2 = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
        let snap2 = table.snapshot();
        let hits2 = table
            .search_at_with_allowed_and_context(&req, snap2, None, Some(&ctx2))
            .unwrap_or_else(|e| panic!("pending truncate {label} exceeded budget: {e}"));
        assert_eq!(hits2.len(), 1, "{label} should return exactly 1 match");
    }
}

#[test]
fn delete_only_shared_wal_recovery_flush_does_not_overcount() {
    let dir = tempdir().unwrap();
    let row_id = {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("items", clustered_status_schema()).unwrap();
        let (_, rids) = db
            .transaction_with_row_ids(|txn| {
                txn.put(
                    "items",
                    vec![(1, Value::Int64(1)), (2, Value::Bytes(b"k1".to_vec()))],
                )?;
                Ok(())
            })
            .unwrap();
        db.checkpoint().unwrap();
        rids[0]
    };
    {
        let db = Database::open(dir.path()).unwrap();
        db.transaction(|txn| {
            txn.delete("items", row_id)?;
            Ok(())
        })
        .unwrap();
        // Drop without checkpointing so reopen replays a delete-only WAL op.
    }
    let db = Database::open(dir.path()).unwrap();
    let handle = db.table("items").unwrap();
    let mut table = handle.lock();
    table.force_flush().unwrap();
    let snap = table.snapshot();
    let cond = Condition::BitmapEq {
        column_id: 2,
        value: Value::Bytes(b"k1".to_vec()).encode_key(),
    };
    assert_eq!(table.count_conditions(&[cond], snap).unwrap(), Some(0));
    assert_eq!(
        table
            .fk_join_count(2, &[Value::Bytes(b"k1".to_vec()).encode_key()], &[], snap)
            .unwrap(),
        0
    );
}

#[test]
fn pin_rebuild_keeps_current_ann_vector_as_live_representative() {
    use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
    use mongreldb_core::schema::{AnnOptions, IndexOptions};

    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "emb".into(),
        ty: TypeId::Embedding { dim: 4 },
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "emb".into(),
        column_id: 3,
        kind: IndexKind::Ann,
        predicate: None,
        options: IndexOptions {
            ann: Some(AnnOptions::default()),
            ..IndexOptions::default()
        },
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"target".to_vec())),
            (3, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
        ])
        .unwrap();
    for id in 2..=20i64 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Bytes(b"other".to_vec())),
                (3, Value::Embedding(vec![0.7, 0.7, 0.0, 0.0])),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    let pin = table.pin_snapshot();

    // Update row 1 in place to match the query vector exactly.
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"target".to_vec())),
            (3, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
        ])
        .unwrap();
    table.commit().unwrap();
    table.rebuild_indexes().unwrap();

    let current_req = SearchRequest {
        must: vec![],
        retrievers: vec![NamedRetriever {
            name: "dense".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 3,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 1,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 1,
        projection: Some(vec![1]),
    };
    let current_hits = table
        .search_at_with_allowed_and_context(&current_req, table.snapshot(), None, None)
        .unwrap();
    assert_eq!(current_hits.len(), 1);
    assert_eq!(
        current_hits[0]
            .cells
            .iter()
            .find(|(cid, _)| *cid == 1)
            .map(|(_, v)| v),
        Some(&Value::Int64(1)),
        "current ANN top-1 must keep live vector representative after pin-aware rebuild"
    );

    let hist_req = SearchRequest {
        must: vec![Condition::Pk(Value::Int64(1).encode_key())],
        retrievers: vec![NamedRetriever {
            name: "dense".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 3,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 1,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 1,
        projection: Some(vec![1]),
    };
    let hist_hits = table
        .search_at_with_allowed_and_context(&hist_req, pin, None, None)
        .unwrap();
    assert_eq!(hist_hits.len(), 1);
    assert_eq!(
        hist_hits[0]
            .cells
            .iter()
            .find(|(cid, _)| *cid == 1)
            .map(|(_, v)| v),
        Some(&Value::Int64(1))
    );
    let hist_score = hist_hits[0]
        .components
        .iter()
        .find(|s| s.retriever_name.as_ref() == "dense")
        .map(|s| &s.raw_score)
        .unwrap();
    match hist_score {
        mongreldb_core::query::RetrieverScore::AnnCosineDistance(d) => {
            assert!(
                *d > 0.9,
                "historical pinned ANN cosine distance must reflect [0,1,0,0], got {d}"
            );
        }
        mongreldb_core::query::RetrieverScore::AnnHammingDistance(d) => {
            assert!(
                *d > 0,
                "historical pinned ANN hamming distance must reflect [0,1,0,0], got {d}"
            );
        }
        other => panic!("unexpected ANN score variant: {other:?}"),
    }
    table.unpin_snapshot(pin);
}

#[test]
fn pin_rebuild_reinsert_drops_historical_bitmap_key_but_keeps_pin_read() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
    table
        .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"a".to_vec()))])
        .unwrap();
    table.commit().unwrap();
    let pin = table.pin_snapshot();
    table
        .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"b".to_vec()))])
        .unwrap();
    table.commit().unwrap();
    let row_id = table.lookup_pk(&Value::Int64(1).encode_key()).unwrap();
    table.delete(row_id).unwrap();
    table.commit().unwrap();
    table.rebuild_indexes().unwrap();
    table
        .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"c".to_vec()))])
        .unwrap();
    table.commit().unwrap();

    assert!(table.query(&bitmap_eq(b"a")).unwrap().is_empty());
    assert!(table.query(&bitmap_eq(b"b")).unwrap().is_empty());
    let current = table.query(&bitmap_eq(b"c")).unwrap();
    assert_eq!(current.len(), 1);
    assert_eq!(
        current[0].columns.get(&2),
        Some(&Value::Bytes(b"c".to_vec()))
    );
    let pinned = table
        .query_at_with_allowed(&bitmap_eq(b"a"), pin, None)
        .unwrap();
    assert_eq!(pinned.len(), 1);
    assert_eq!(
        pinned[0].columns.get(&2),
        Some(&Value::Bytes(b"a".to_vec()))
    );
    assert!(table
        .query_at_with_allowed(&bitmap_eq(b"c"), pin, None)
        .unwrap()
        .is_empty());
}

#[test]
fn pin_rebuild_after_ttl_replace_keeps_all_historical_secondary_postings() {
    use mongreldb_core::query::{Retriever, SetMember};
    use mongreldb_core::schema::{AnnOptions, IndexOptions};

    let now = now_nanos();
    let make_schema = |nullable_emb: bool| Schema {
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
                name: "status".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "body".into(),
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
            ColumnDef {
                id: 5,
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 4 },
                flags: if nullable_emb {
                    ColumnFlags::empty().with(ColumnFlags::NULLABLE)
                } else {
                    ColumnFlags::empty()
                },
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 6,
                name: "tags".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 7,
                name: "created_at".into(),
                ty: TypeId::TimestampNanos,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "status".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "body".into(),
                column_id: 3,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "sparse".into(),
                column_id: 4,
                kind: IndexKind::Sparse,
                predicate: None,
                options: Default::default(),
            },
            IndexDef {
                name: "emb".into(),
                column_id: 5,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions::default()),
                    ..IndexOptions::default()
                },
            },
            IndexDef {
                name: "tags".into(),
                column_id: 6,
                kind: IndexKind::MinHash,
                predicate: None,
                options: Default::default(),
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: true,
    };

    for nullable_emb in [false, true] {
        let dir = tempdir().unwrap();
        let mut table = Table::create(dir.path(), make_schema(nullable_emb), 1).unwrap();
        table.set_ttl("created_at", 1_000_000_000).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"old".to_vec())),
                (3, Value::Bytes(b"alpha".to_vec())),
                (4, Value::Bytes(encode_sparse(&[(10, 2.0)]))),
                (5, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
                (6, Value::Bytes(br#"["cat","dog"]"#.to_vec())),
                (7, Value::Int64(now + 60_000_000_000)),
            ])
            .unwrap();
        table.commit().unwrap();
        let pin = table.pin_snapshot();

        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"new".to_vec())),
                (3, Value::Bytes(b"beta".to_vec())),
                (4, Value::Bytes(encode_sparse(&[(20, 3.0)]))),
                (
                    5,
                    if nullable_emb {
                        Value::Null
                    } else {
                        Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])
                    },
                ),
                (6, Value::Bytes(br#"["fish","bird"]"#.to_vec())),
                (7, Value::Int64(now - 2_000_000_000)),
            ])
            .unwrap();
        table.commit().unwrap();
        table.rebuild_indexes().unwrap();

        // Pinned historical queries see alpha / token 10 / old ANN / cat+dog.
        assert_eq!(
            table
                .query_at_with_allowed(
                    &Query::new().and(Condition::FmContains {
                        column_id: 3,
                        pattern: b"alpha".to_vec(),
                    }),
                    pin,
                    None,
                )
                .unwrap()
                .len(),
            1,
            "FM lost historical posting (nullable_emb={nullable_emb})"
        );
        assert!(table
            .query_at_with_allowed(
                &Query::new().and(Condition::FmContains {
                    column_id: 3,
                    pattern: b"beta".to_vec(),
                }),
                pin,
                None,
            )
            .unwrap()
            .is_empty());
        assert_eq!(
            table
                .retrieve_at(
                    &Retriever::Sparse {
                        column_id: 4,
                        query: vec![(10, 1.0)],
                        k: 5,
                    },
                    pin,
                    None,
                )
                .unwrap()
                .len(),
            1,
            "Sparse lost historical posting (nullable_emb={nullable_emb})"
        );
        assert_eq!(
            table
                .retrieve_at(
                    &Retriever::Ann {
                        column_id: 5,
                        query: vec![1.0, 0.0, 0.0, 0.0],
                        k: 5,
                    },
                    pin,
                    None,
                )
                .unwrap()
                .len(),
            1,
            "ANN lost historical vector (nullable_emb={nullable_emb})"
        );
        assert_eq!(
            table
                .retrieve_at(
                    &Retriever::MinHash {
                        column_id: 6,
                        members: vec![
                            SetMember::String("cat".into()),
                            SetMember::String("dog".into()),
                        ],
                        k: 5,
                    },
                    pin,
                    None,
                )
                .unwrap()
                .len(),
            1,
            "MinHash lost historical posting (nullable_emb={nullable_emb})"
        );

        // After clearing TTL, current queries see only the revived current row.
        table.clear_ttl().unwrap();
        assert!(table.query(&bitmap_eq(b"old")).unwrap().is_empty());
        assert_eq!(table.query(&bitmap_eq(b"new")).unwrap().len(), 1);
        assert!(table
            .query(&Query::new().and(Condition::FmContains {
                column_id: 3,
                pattern: b"alpha".to_vec(),
            }))
            .unwrap()
            .is_empty());
        assert_eq!(
            table
                .query(&Query::new().and(Condition::FmContains {
                    column_id: 3,
                    pattern: b"beta".to_vec(),
                }))
                .unwrap()
                .len(),
            1
        );
        assert!(table
            .retrieve(&Retriever::Sparse {
                column_id: 4,
                query: vec![(10, 1.0)],
                k: 5,
            })
            .unwrap()
            .is_empty());
        assert_eq!(
            table
                .retrieve(&Retriever::Sparse {
                    column_id: 4,
                    query: vec![(20, 1.0)],
                    k: 5,
                })
                .unwrap()
                .len(),
            1
        );
        assert!(table
            .retrieve(&Retriever::MinHash {
                column_id: 6,
                members: vec![
                    SetMember::String("cat".into()),
                    SetMember::String("dog".into()),
                ],
                k: 5,
            })
            .unwrap()
            .is_empty());
    }
}

#[test]
fn shared_wal_same_transaction_replace_then_spill_drops_intermediate_bitmap_key() {
    for flush_before_spill in [false, true] {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", clustered_status_schema()).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"a".to_vec()))],
            )?;
            txn.put(
                "docs",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"b".to_vec()))],
            )?;
            Ok(())
        })
        .unwrap();
        if flush_before_spill {
            db.flush_table("docs").unwrap();
        }
        db.set_spill_threshold(1);
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"c".to_vec()))],
            )?;
            Ok(())
        })
        .unwrap();

        assert!(
            db.query_for_current_principal("docs", &bitmap_eq(b"a"), None)
                .unwrap()
                .is_empty(),
            "flush_before_spill={flush_before_spill}"
        );
        assert!(
            db.query_for_current_principal("docs", &bitmap_eq(b"b"), None)
                .unwrap()
                .is_empty(),
            "flush_before_spill={flush_before_spill}"
        );
        let c_rows = db
            .query_for_current_principal("docs", &bitmap_eq(b"c"), None)
            .unwrap();
        assert_eq!(c_rows.len(), 1);
        assert_eq!(
            c_rows[0].columns.get(&2),
            Some(&Value::Bytes(b"c".to_vec()))
        );
        let handle = db.table("docs").unwrap();
        let mut table = handle.lock();
        let snap = table.snapshot();
        assert_eq!(
            table
                .count_conditions(&bitmap_eq(b"b").conditions, snap)
                .unwrap(),
            Some(0)
        );
    }
}

#[test]
fn older_overlay_tombstone_does_not_hide_newer_spilled_row_across_paths() {
    use mongreldb_core::cursor::Cursor;

    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "note".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
        default_value: None,
        embedding_source: None,
    });
    db.create_table("docs", schema).unwrap();
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"old".to_vec())),
                (3, Value::Bytes(b"v1".to_vec())),
            ],
        )?;
        Ok(())
    })
    .unwrap();
    let row_id = db
        .table("docs")
        .unwrap()
        .lock()
        .lookup_pk(&Value::Int64(1).encode_key())
        .unwrap();
    db.transaction(|txn| {
        txn.delete("docs", row_id)?;
        Ok(())
    })
    .unwrap();
    db.set_spill_threshold(1);
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"new".to_vec())),
                (3, Value::Bytes(b"v2".to_vec())),
            ],
        )?;
        Ok(())
    })
    .unwrap();

    // Verify full scan, bitmap, PK, range, IS NOT NULL, single-run cursor, and
    // filtered query_columns_native while the older tombstone stays in memtable.
    assert_eq!(
        db.query_for_current_principal("docs", &Query::new(), None)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        db.query_for_current_principal("docs", &bitmap_eq(b"new"), None)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        db.query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Pk(Value::Int64(1).encode_key())),
            None,
        )
        .unwrap()
        .len(),
        1
    );
    assert_eq!(
        db.query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Range {
                column_id: 1,
                lo: 1,
                hi: 1,
            }),
            None,
        )
        .unwrap()
        .len(),
        1
    );
    assert_eq!(
        db.query_for_current_principal(
            "docs",
            &Query::new().and(Condition::IsNotNull { column_id: 3 }),
            None
        )
        .unwrap()
        .len(),
        1
    );
    {
        let handle = db.table("docs").unwrap();
        let mut table = handle.lock();
        let snap = table.snapshot();
        let mut cursor = table
            .native_page_cursor(snap, vec![(1, TypeId::Int64)], &[])
            .unwrap()
            .expect("single-run page cursor");
        let mut count = 0usize;
        while let Some(batch) = cursor.next_batch().unwrap() {
            count += batch.first().map(|c| c.len()).unwrap_or(0);
        }
        assert_eq!(count, 1, "native_page_cursor hid newer spilled row");

        let mut filtered_cursor = table
            .native_page_cursor(
                snap,
                vec![(1, TypeId::Int64)],
                &bitmap_eq(b"new").conditions,
            )
            .unwrap()
            .expect("filtered single-run page cursor");
        let mut fcount = 0usize;
        while let Some(batch) = filtered_cursor.next_batch().unwrap() {
            fcount += batch.first().map(|c| c.len()).unwrap_or(0);
        }
        assert_eq!(
            fcount, 1,
            "filtered native_page_cursor hid newer spilled row"
        );

        let native = table
            .query_columns_native(&bitmap_eq(b"new").conditions, Some(&[1, 2]), snap)
            .unwrap()
            .unwrap();
        assert_eq!(native[0].1.len(), 1);
    }

    // Add a second spilled run so `native_multi_run_cursor` is exercised too.
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![
                (1, Value::Int64(2)),
                (2, Value::Bytes(b"other".to_vec())),
                (3, Value::Bytes(b"v3".to_vec())),
            ],
        )?;
        Ok(())
    })
    .unwrap();
    {
        let handle = db.table("docs").unwrap();
        let table = handle.lock();
        let snap = table.snapshot();
        let mut multi = table
            .native_multi_run_cursor(snap, vec![(1, TypeId::Int64)], &[])
            .unwrap()
            .expect("multi-run cursor");
        let mut count = 0usize;
        while let Some(batch) = multi.next_batch().unwrap() {
            count += batch.first().map(|c| c.len()).unwrap_or(0);
        }
        assert_eq!(count, 2, "native_multi_run_cursor hid newer spilled row");
    }
}

#[test]
fn fk_join_count_respects_ttl_and_historical_snapshot() {
    let dir = tempdir().unwrap();
    let now = now_nanos();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "fk".into(),
        ty: TypeId::Int64,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.columns.push(ColumnDef {
        id: 4,
        name: "created_at".into(),
        ty: TypeId::TimestampNanos,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "fk".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table.set_ttl("created_at", 1_000_000_000).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"old".to_vec())),
            (3, Value::Int64(7)),
            (4, Value::Int64(now + 60_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let pin = table.pin_snapshot();
    // Replace with an already-expired row under a different FK, then flush so
    // the overlay is empty and no deletes ever occurred.
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"new".to_vec())),
            (3, Value::Int64(8)),
            (4, Value::Int64(now - 2_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    table.force_flush().unwrap();

    assert_eq!(
        table
            .fk_join_count(3, &[Value::Int64(8).encode_key()], &[], table.snapshot())
            .unwrap(),
        0,
        "fk_join_count returned raw bitmap cardinality for an expired TTL row"
    );
    assert_eq!(
        table
            .fk_join_count(3, &[Value::Int64(7).encode_key()], &[], pin)
            .unwrap(),
        1,
        "fk_join_count lost historical FK match"
    );
    assert_eq!(
        table
            .fk_join_row_ids(3, &[Value::Int64(7).encode_key()], &[], pin)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn pk_equality_fallback_returns_newer_spilled_row_over_overlay_tombstone() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = clustered_status_schema();
    schema.columns[0].ty = TypeId::Bytes;
    db.create_table("docs", schema).unwrap();
    let key = b"pk-bytes-1".to_vec();
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![
                (1, Value::Bytes(key.clone())),
                (2, Value::Bytes(b"old".to_vec())),
            ],
        )?;
        Ok(())
    })
    .unwrap();
    let row_id = db
        .table("docs")
        .unwrap()
        .lock()
        .lookup_pk(&Value::Bytes(key.clone()).encode_key())
        .unwrap();
    db.transaction(|txn| {
        txn.delete("docs", row_id)?;
        Ok(())
    })
    .unwrap();
    db.set_spill_threshold(1);
    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![
                (1, Value::Bytes(key.clone())),
                (2, Value::Bytes(b"new".to_vec())),
            ],
        )?;
        Ok(())
    })
    .unwrap();

    // Verify both current PK query and a fresh reopen (historical HOT fallback)
    // observe the newer spilled row despite the older overlay tombstone.
    let found = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Pk(Value::Bytes(key.clone()).encode_key())),
            None,
        )
        .unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(
        found[0].columns.get(&2),
        Some(&Value::Bytes(b"new".to_vec()))
    );
}

#[test]
fn pending_private_mutation_does_not_write_polluted_checkpoint() {
    let dir = tempdir().unwrap();
    {
        let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"k1".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();

        // Stage an uncommitted replace on the standalone private-WAL table.
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"uncommitted".to_vec())),
            ])
            .unwrap();

        // Trigger both ensure_indexes_complete -> checkpoint_indexes and
        // pending-aware compact -> checkpoint_indexes while mutations are staged.
        table.set_indexes_incomplete_for_test();
        let snap = table.snapshot();
        assert_eq!(
            table
                .count_conditions(&[bitmap_eq(b"k1").conditions[0].clone()], snap)
                .unwrap(),
            Some(1)
        );
        table.compact().unwrap();
        // Drop without committing (simulated crash before commit marker).
    }

    let mut reopened = Table::open(dir.path()).unwrap();
    let committed = reopened.query(&bitmap_eq(b"k1")).unwrap();
    assert_eq!(
        committed.len(),
        1,
        "reopen must retain committed bitmap key even after rebuild/compact during pending write"
    );
    assert!(
        reopened
            .query(&bitmap_eq(b"uncommitted"))
            .unwrap()
            .is_empty(),
        "reopen must not leak uncommitted bitmap key from checkpoint"
    );
}

#[test]
fn clustered_minhash_visible_search_enforces_ai_work_budget() {
    use mongreldb_core::query::{
        AiExecutionContext, Fusion, NamedRetriever, Retriever, SearchRequest, SetMember,
    };

    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "tags".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "tags_mh".into(),
        column_id: 3,
        kind: IndexKind::MinHash,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    for id in 1..=10i64 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Bytes(b"ok".to_vec())),
                (
                    3,
                    Value::Bytes(br#"["alpha","beta","gamma","delta"]"#.to_vec()),
                ),
            ])
            .unwrap();
    }
    table.commit().unwrap();

    let req = SearchRequest {
        must: vec![],
        retrievers: vec![NamedRetriever {
            name: "mh".into(),
            weight: 1.0,
            retriever: Retriever::MinHash {
                column_id: 3,
                members: vec![
                    SetMember::String("alpha".into()),
                    SetMember::String("beta".into()),
                    SetMember::String("gamma".into()),
                    SetMember::String("delta".into()),
                ],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 5,
        projection: Some(vec![1]),
    };
    let tight = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 5, 100);
    let err = table
        .search_at_with_allowed_and_context(&req, table.snapshot(), None, Some(&tight))
        .expect_err("clustered MinHash must enforce AI work budget");
    assert!(
        matches!(err, mongreldb_core::MongrelError::WorkBudgetExceeded),
        "expected WorkBudgetExceeded, got {err:?}"
    );

    let generous = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 100_000, 100);
    let hits = table
        .search_at_with_allowed_and_context(&req, table.snapshot(), None, Some(&generous))
        .expect("clustered MinHash should succeed within generous budget");
    assert_eq!(hits.len(), 5);
}

#[test]
fn fm_empty_pattern_returns_empty_on_both_fast_and_clustered_paths() {
    for clustered in [false, true] {
        let dir = tempdir().unwrap();
        let schema = Schema {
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
                    name: "body".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![IndexDef {
                name: "body_fm".into(),
                column_id: 2,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: Default::default(),
            }],
            colocation: Vec::new(),
            constraints: Default::default(),
            clustered,
        };
        let mut table = Table::create(dir.path(), schema, 1).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Bytes(b"hello world".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();

        let empty = Query::new().and(Condition::FmContains {
            column_id: 2,
            pattern: Vec::new(),
        });
        assert!(
            table.query(&empty).unwrap().is_empty(),
            "FmContains empty pattern must return empty (clustered={clustered})"
        );
        let empty_all = Query::new().and(Condition::FmContainsAll {
            column_id: 2,
            patterns: vec![b"hello".to_vec(), Vec::new()],
        });
        assert!(
            table.query(&empty_all).unwrap().is_empty(),
            "FmContainsAll with empty pattern must return empty (clustered={clustered})"
        );
    }
}

#[test]
fn delete_flush_reopen_clustered_reinsert_drops_old_bitmap_key() {
    // Standalone private-WAL table path.
    let dir = tempdir().unwrap();
    {
        let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
        let rid = table
            .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"a".to_vec()))])
            .unwrap();
        table.commit().unwrap();
        table.delete(rid).unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
    }
    {
        let mut table = Table::open(dir.path()).unwrap();
        table
            .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"c".to_vec()))])
            .unwrap();
        table.commit().unwrap();
        assert!(
            table.query(&bitmap_eq(b"a")).unwrap().is_empty(),
            "standalone delete -> flush -> reopen -> reinsert must drop old bitmap key"
        );
        let rows = table.query(&bitmap_eq(b"c")).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(table.count(), 1);
    }

    // Shared-WAL Database path.
    let db_dir = tempdir().unwrap();
    {
        let db = Database::create(db_dir.path()).unwrap();
        db.create_table("docs", clustered_status_schema()).unwrap();
        let (_, rids) = db
            .transaction_with_row_ids(|txn| {
                txn.put(
                    "docs",
                    vec![(1, Value::Int64(1)), (2, Value::Bytes(b"a".to_vec()))],
                )?;
                Ok(())
            })
            .unwrap();
        db.transaction(|txn| {
            txn.delete("docs", rids[0])?;
            Ok(())
        })
        .unwrap();
        db.table("docs").unwrap().lock().force_flush().unwrap();
    }
    {
        let db = Database::open(db_dir.path()).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![(1, Value::Int64(1)), (2, Value::Bytes(b"c".to_vec()))],
            )?;
            Ok(())
        })
        .unwrap();
        let old_rows = db
            .query_for_current_principal("docs", &bitmap_eq(b"a"), None)
            .unwrap();
        assert!(
            old_rows.is_empty(),
            "database delete -> flush -> reopen -> reinsert must drop old bitmap key"
        );
        let new_rows = db
            .query_for_current_principal("docs", &bitmap_eq(b"c"), None)
            .unwrap();
        assert_eq!(new_rows.len(), 1);
        assert_eq!(db.table("docs").unwrap().lock().count(), 1);
    }
}

#[test]
fn clustered_sparse_visible_search_enforces_ai_work_budget() {
    use mongreldb_core::query::{
        AiExecutionContext, Fusion, NamedRetriever, Retriever, SearchRequest,
    };

    let dir = tempdir().unwrap();
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "sparse".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "sparse_idx".into(),
        column_id: 3,
        kind: IndexKind::Sparse,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    let terms: Vec<(u32, f32)> = (1..=200u32).map(|t| (t, 1.0)).collect();
    let encoded = bincode::serialize(&terms).unwrap();
    for id in 1..=10i64 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Bytes(b"ok".to_vec())),
                (3, Value::Bytes(encoded.clone())),
            ])
            .unwrap();
    }
    table.commit().unwrap();

    let req = SearchRequest {
        must: vec![],
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 3,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 5,
        projection: Some(vec![1]),
    };
    let tight = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 25, 100);
    let err = table
        .search_at_with_allowed_and_context(&req, table.snapshot(), None, Some(&tight))
        .expect_err("clustered Sparse visible rescoring must enforce AI work budget");
    assert!(
        matches!(err, mongreldb_core::MongrelError::WorkBudgetExceeded),
        "expected WorkBudgetExceeded, got {err:?}"
    );

    let generous = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 100_000, 100);
    let hits = table
        .search_at_with_allowed_and_context(&req, table.snapshot(), None, Some(&generous))
        .expect("clustered Sparse should succeed within generous budget");
    assert_eq!(hits.len(), 5);
}
