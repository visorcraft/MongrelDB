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
