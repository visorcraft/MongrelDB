use mongreldb_core::manifest;
use mongreldb_core::{ColumnDef, ColumnFlags, Database, Schema, Table, TypeId, Value};
use std::time::{SystemTime, UNIX_EPOCH};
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
                name: "created_at".into(),
                ty: TypeId::TimestampNanos,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: Vec::new(),
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: false,
    }
}

fn now_nanos() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64
}

#[test]
fn ttl_hides_rows_persists_and_compaction_reclaims() {
    let dir = tempdir().unwrap();
    let now = now_nanos();
    let (expired_id, live_id, null_id) = {
        let mut table = Table::create(dir.path(), schema(), 1).unwrap();
        table.set_mutable_run_spill_bytes(1);
        table.set_ttl("created_at", 1_000_000_000).unwrap();
        let expired = table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(now - 2_000_000_000)),
            ])
            .unwrap();
        let live = table
            .put(vec![
                (1, Value::Int64(2)),
                (2, Value::Int64(now + 60_000_000_000)),
            ])
            .unwrap();
        let null = table
            .put(vec![(1, Value::Int64(3)), (2, Value::Null)])
            .unwrap();
        table.flush().unwrap();
        (expired, live, null)
    };

    let mut table = Table::open(dir.path()).unwrap();
    let policy = table.ttl().unwrap();
    assert_eq!(policy.column_id, 2);
    assert_eq!(policy.duration_nanos, 1_000_000_000);
    assert!(table.get(expired_id, table.snapshot()).is_none());
    assert!(table.get(live_id, table.snapshot()).is_some());
    assert!(table.get(null_id, table.snapshot()).is_some());
    assert_eq!(table.count(), 2);
    assert_eq!(table.visible_rows(table.snapshot()).unwrap().len(), 2);

    assert!(table.should_compact());
    table.compact().unwrap();
    assert_eq!(table.run_count(), 1);
    table.clear_ttl().unwrap();
    assert_eq!(table.count(), 2, "expired row was physically reclaimed");
    assert!(table.get(expired_id, table.snapshot()).is_none());
    assert_eq!(table.lookup_pk(&Value::Int64(1).encode_key()), None);
}

#[test]
fn database_ttl_ddl_recovers_from_wal() {
    let dir = tempdir().unwrap();
    let table_id = {
        let db = Database::create(dir.path()).unwrap();
        let table_id = db.create_table("events", schema()).unwrap();
        let policy = db
            .set_table_ttl("events", "created_at", 86_400_000_000_000)
            .unwrap();
        assert_eq!(policy.column_id, 2);
        table_id
    };

    // Simulate a crash after the DDL commit reached the shared WAL but before
    // its table manifest checkpoint was published.
    let table_dir = dir.path().join("tables").join(table_id.to_string());
    let mut stale = manifest::read(&table_dir, None).unwrap();
    stale.ttl = None;
    stale.current_epoch = 0;
    manifest::write_atomic(&table_dir, &mut stale, None).unwrap();

    let db = Database::open(dir.path()).unwrap();
    let policy = db.table("events").unwrap().lock().ttl().unwrap();
    assert_eq!(policy.column_id, 2);
    assert_eq!(policy.duration_nanos, 86_400_000_000_000);
}

#[test]
fn ttl_rejects_non_timestamp_columns_and_zero_duration() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), schema(), 1).unwrap();
    assert!(table.set_ttl("id", 1).is_err());
    assert!(table.set_ttl("created_at", 0).is_err());
}

#[test]
fn ttl_ddl_replicates_incrementally() {
    let dir = tempdir().unwrap();
    let leader_path = dir.path().join("leader");
    let follower_path = dir.path().join("follower");
    let leader = Database::create(&leader_path).unwrap();
    leader.create_table("events", schema()).unwrap();

    let snapshot = leader.replication_snapshot().unwrap();
    snapshot.install(&follower_path).unwrap();
    leader
        .set_table_ttl("events", "created_at", 3_600_000_000_000)
        .unwrap();
    let batch = leader.replication_batch_since(snapshot.epoch()).unwrap();
    assert!(!batch.requires_snapshot);

    let follower = Database::open(&follower_path).unwrap();
    follower.append_replication_batch(&batch).unwrap();
    drop(follower);
    let follower = Database::open(&follower_path).unwrap();
    let policy = follower.table("events").unwrap().lock().ttl().unwrap();
    assert_eq!(policy.duration_nanos, 3_600_000_000_000);
}

/// Regression: a from-runs index rebuild taken while a TTL policy is active
/// must still index TTL-expired rows (HOT and secondaries). Expiry is a
/// query-time eligibility filter, not an index-content rule: skipping
/// expired rows at rebuild time loses the HOT entry a later same-PK put
/// needs to tombstone the old row, so `clear_ttl` would resurrect it.
#[test]
fn rebuild_under_active_ttl_keeps_expired_rows_replaceable() {
    use mongreldb_core::Query;

    let dir = tempdir().unwrap();
    let now = now_nanos();
    let mut table = Table::create(dir.path(), schema(), 1).unwrap();
    table.set_mutable_run_spill_bytes(1);
    let old_rid = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(now - 7_200_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    table.flush().unwrap();

    // The row is immediately expired under a 1-hour TTL (its timestamp is
    // two hours old). Rebuild the indexes in this state.
    table.set_ttl("created_at", 3_600_000_000_000).unwrap();
    table.rebuild_indexes().unwrap();

    // Replace the PK while the old row is expired: the old row must still
    // be tombstoned through the rebuilt HOT entry.
    let new_rid = table
        .put(vec![(1, Value::Int64(1)), (2, Value::Int64(now))])
        .unwrap();
    assert_ne!(old_rid, new_rid);
    table.commit().unwrap();

    // Clearing TTL must not resurrect the replaced row.
    table.clear_ttl().unwrap();
    let snap = table.snapshot();
    assert!(table.get(old_rid, snap).is_none());
    assert!(table.get(new_rid, snap).is_some());
    let live: Vec<u64> = table
        .query(&Query::new())
        .unwrap()
        .into_iter()
        .map(|row| row.row_id.0)
        .collect();
    assert_eq!(live, vec![new_rid.0]);
}

#[test]
fn bitmap_eq_hides_ttl_expired_rows() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let now = now_nanos();
    let mut schema = schema();
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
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
            (2, Value::Int64(now - 2_000_000_000)),
            (3, Value::Bytes(b"live".to_vec())),
        ])
        .unwrap();
    table
        .put(vec![
            (1, Value::Int64(2)),
            (2, Value::Int64(now + 60_000_000_000)),
            (3, Value::Bytes(b"live".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.flush().unwrap();

    let query = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"live".to_vec()).encode_key(),
    });
    let rows = table.query(&query).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].columns.get(&1), Some(&Value::Int64(2)));
    let count = table
        .count_conditions(&query.conditions, table.snapshot())
        .unwrap();
    assert_eq!(count, Some(1));

    let limited = table.query(&query.clone().with_limit(1)).unwrap();
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].columns.get(&1), Some(&Value::Int64(2)));
    let skipped = table.query(&query.with_offset(1)).unwrap();
    assert!(skipped.is_empty());
}

#[test]
fn bitmap_eq_limit_skips_deleted_row() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let mut schema = schema();
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    let deleted = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(1)),
            (3, Value::Bytes(b"live".to_vec())),
        ])
        .unwrap();
    table
        .put(vec![
            (1, Value::Int64(2)),
            (2, Value::Int64(2)),
            (3, Value::Bytes(b"live".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.delete(deleted).unwrap();
    table.commit().unwrap();
    table.flush().unwrap();

    let query = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"live".to_vec()).encode_key(),
    });
    let limited = table.query(&query.with_limit(1)).unwrap();
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].columns.get(&1), Some(&Value::Int64(2)));
}

#[test]
fn bitmap_eq_keeps_overlay_row_after_earlier_delete() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let mut schema = schema();
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table.set_mutable_run_spill_bytes(1);
    let mut deleted = None;
    for id in 1..=8 {
        let row_id = table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Int64(id)),
                (3, Value::Bytes(b"live".to_vec())),
            ])
            .unwrap();
        if id == 1 {
            deleted = Some(row_id);
        }
    }
    table.commit().unwrap();
    table.delete(deleted.unwrap()).unwrap();
    table.commit().unwrap();
    table.flush().unwrap();
    table
        .put(vec![
            (1, Value::Int64(9)),
            (2, Value::Int64(9)),
            (3, Value::Bytes(b"live".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let query = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"live".to_vec()).encode_key(),
    });
    let rows = table.query(&query).unwrap();
    let ids: Vec<_> = rows
        .iter()
        .filter_map(|row| match row.columns.get(&1) {
            Some(Value::Int64(id)) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(ids, vec![2, 3, 4, 5, 6, 7, 8, 9]);
}

#[test]
fn clustered_ttl_replace_drops_old_bitmap_key() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let now = now_nanos();
    let mut schema = schema();
    schema.clustered = true;
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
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
            (2, Value::Int64(now - 2_000_000_000)),
            (3, Value::Bytes(b"old".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.flush().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(now + 60_000_000_000)),
            (3, Value::Bytes(b"new".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let old = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"old".to_vec()).encode_key(),
    });
    let new = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"new".to_vec()).encode_key(),
    });
    assert!(table.query(&old).unwrap().is_empty());
    let rows = table.query(&new).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&3),
        Some(&Value::Bytes(b"new".to_vec()))
    );

    table.flush().unwrap();
    drop(table);
    let mut table = Table::open(dir.path()).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(now + 120_000_000_000)),
            (3, Value::Bytes(b"newer".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    assert!(table.query(&new).unwrap().is_empty());
    let newer = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"newer".to_vec()).encode_key(),
    });
    let rows = table.query(&newer).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&3),
        Some(&Value::Bytes(b"newer".to_vec()))
    );
}

#[test]
fn clustered_batch_ttl_replace_drops_old_bitmap_key() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let now = now_nanos();
    let mut schema = schema();
    schema.clustered = true;
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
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
            (2, Value::Int64(now - 2_000_000_000)),
            (3, Value::Bytes(b"old".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.flush().unwrap();
    table
        .put_batch(vec![
            vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(now + 60_000_000_000)),
                (3, Value::Bytes(b"new".to_vec())),
            ],
            vec![
                (1, Value::Int64(2)),
                (2, Value::Int64(now + 60_000_000_000)),
                (3, Value::Bytes(b"other".to_vec())),
            ],
        ])
        .unwrap();
    table.commit().unwrap();

    let old = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"old".to_vec()).encode_key(),
    });
    assert!(table.query(&old).unwrap().is_empty());
}

#[test]
fn reopen_indexes_unflushed_bitmap_insert() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let mut schema = schema();
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    {
        let mut table = Table::create(dir.path(), schema, 1).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Bytes(b"first".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
        table
            .put(vec![
                (1, Value::Int64(2)),
                (2, Value::Int64(2)),
                (3, Value::Bytes(b"second".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
    }

    let mut table = Table::open(dir.path()).unwrap();
    let query = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"second".to_vec()).encode_key(),
    });
    let rows = table.query(&query).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].columns.get(&1), Some(&Value::Int64(2)));
}

#[test]
fn clustered_delete_reinsert_drops_old_bitmap_key() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let mut schema = schema();
    schema.clustered = true;
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let row_id = {
        let mut table = Table::create(dir.path(), schema, 1).unwrap();
        let row_id = table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Bytes(b"old".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
        table.delete(row_id).unwrap();
        table.commit().unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(2)),
                (3, Value::Bytes(b"new".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        row_id
    };

    let mut table = Table::open(dir.path()).unwrap();
    let old = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"old".to_vec()).encode_key(),
    });
    let new = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"new".to_vec()).encode_key(),
    });
    assert!(table.query(&old).unwrap().is_empty());
    let rows = table.query(&new).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].row_id, row_id);
}

#[test]
fn reopen_replays_intermediate_clustered_bitmap_keys() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let mut schema = schema();
    schema.clustered = true;
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    {
        let mut table = Table::create(dir.path(), schema, 1).unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(1)),
                (3, Value::Bytes(b"a".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        table.force_flush().unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(2)),
                (3, Value::Bytes(b"b".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
        table
            .put(vec![
                (1, Value::Int64(1)),
                (2, Value::Int64(3)),
                (3, Value::Bytes(b"c".to_vec())),
            ])
            .unwrap();
        table.commit().unwrap();
    }

    let mut table = Table::open(dir.path()).unwrap();
    let b = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"b".to_vec()).encode_key(),
    });
    let c = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"c".to_vec()).encode_key(),
    });
    assert!(table.query(&b).unwrap().is_empty());
    let rows = table.query(&c).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].columns.get(&3), Some(&Value::Bytes(b"c".to_vec())));
}

#[test]
fn delete_expired_clustered_row_then_reinsert_drops_old_bitmap_key() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let now = now_nanos();
    let mut schema = schema();
    schema.clustered = true;
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table.set_ttl("created_at", 1_000_000_000).unwrap();
    let row_id = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(now - 2_000_000_000)),
            (3, Value::Bytes(b"old".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table.delete(row_id).unwrap();
    table.commit().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(now + 60_000_000_000)),
            (3, Value::Bytes(b"new".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let old = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"old".to_vec()).encode_key(),
    });
    assert!(table.query(&old).unwrap().is_empty());
}

#[test]
fn uncommitted_clustered_replace_does_not_match_new_bitmap_key() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind};

    let dir = tempdir().unwrap();
    let mut schema = schema();
    schema.clustered = true;
    schema.columns.push(mongreldb_core::ColumnDef {
        id: 3,
        name: "status".into(),
        ty: TypeId::Bytes,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    schema.indexes.push(IndexDef {
        name: "status".into(),
        column_id: 3,
        kind: IndexKind::Bitmap,
        predicate: None,
        options: Default::default(),
    });
    let mut table = Table::create(dir.path(), schema, 1).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(1)),
            (3, Value::Bytes(b"old".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Int64(2)),
            (3, Value::Bytes(b"new".to_vec())),
        ])
        .unwrap();

    let new = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"new".to_vec()).encode_key(),
    });
    let old = Query::new().and(Condition::BitmapEq {
        column_id: 3,
        value: Value::Bytes(b"old".to_vec()).encode_key(),
    });
    assert!(table.query(&new).unwrap().is_empty());
    let rows = table.query(&old).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].columns.get(&3),
        Some(&Value::Bytes(b"old".to_vec()))
    );
}
