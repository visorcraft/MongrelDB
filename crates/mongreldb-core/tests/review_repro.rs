use mongreldb_core::query::{
    AiExecutionContext, Condition, Fusion, NamedRetriever, Query, Retriever, SearchRequest,
};
use mongreldb_core::schema::{
    AnnOptions, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
};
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

fn fm_schema() -> Schema {
    let mut schema = clustered_status_schema();
    schema.columns.push(ColumnDef {
        id: 3,
        name: "body".into(),
        ty: TypeId::Bytes,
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
        name: "body".into(),
        column_id: 3,
        kind: IndexKind::FmIndex,
        predicate: None,
        options: Default::default(),
    });
    schema
}

fn now_nanos() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64
}

#[test]
fn pending_replace_keeps_committed_bitmap_image() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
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

    let old = table.query(&bitmap_eq(b"old")).unwrap();
    assert_eq!(
        old.len(),
        1,
        "pending replace hid the committed bitmap image"
    );
    assert_eq!(old[0].columns.get(&2), Some(&Value::Bytes(b"old".to_vec())));
    assert!(
        table.query(&bitmap_eq(b"new")).unwrap().is_empty(),
        "pending replace exposed the uncommitted bitmap image"
    );
}

#[test]
fn pending_bitmap_search_does_not_charge_full_table_budget() {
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
                (2, Value::Bytes(format!("k{id}").into_bytes())),
                (3, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    table.force_flush().unwrap();

    let request = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Bytes(b"k1".to_vec()).encode_key(),
        }],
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
    let committed = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
    table
        .search_at_with_allowed_and_context(&request, table.snapshot(), None, Some(&committed))
        .expect("committed bitmap search should fit a candidate-sized budget");

    table
        .put(vec![
            (1, Value::Int64(81)),
            (2, Value::Bytes(b"pending".to_vec())),
            (3, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0])),
        ])
        .unwrap();
    let pending = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 40, 100);
    table
        .search_at_with_allowed_and_context(&request, table.snapshot(), None, Some(&pending))
        .expect("pending bitmap search charged a full-table scan budget");
}

#[test]
fn pin_rebuild_reinsert_does_not_keep_historical_bitmap_key() {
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

    assert!(
        table.query(&bitmap_eq(b"a")).unwrap().is_empty(),
        "current BitmapEq(A) matched the reinserted C row"
    );
    assert!(table.query(&bitmap_eq(b"b")).unwrap().is_empty());
    let rows = table.query(&bitmap_eq(b"c")).unwrap();
    assert_eq!(rows.len(), 1);
    let pinned = table
        .query_at_with_allowed(&bitmap_eq(b"a"), pin, None)
        .unwrap();
    assert_eq!(pinned.len(), 1, "pinned snapshot lost historical A");
}

#[test]
fn same_transaction_replace_then_spill_drops_intermediate_bitmap_key() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), clustered_status_schema(), 1).unwrap();
    table
        .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"a".to_vec()))])
        .unwrap();
    table
        .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"b".to_vec()))])
        .unwrap();
    table.commit().unwrap();
    table.set_mutable_run_spill_bytes(1);
    table
        .put(vec![(1, Value::Int64(1)), (2, Value::Bytes(b"c".to_vec()))])
        .unwrap();
    table.commit().unwrap();

    assert!(
        table.query(&bitmap_eq(b"b")).unwrap().is_empty(),
        "spilled replace left the intermediate same-transaction bitmap key"
    );
    assert!(table.query(&bitmap_eq(b"a")).unwrap().is_empty());
    let rows = table.query(&bitmap_eq(b"c")).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].columns.get(&2), Some(&Value::Bytes(b"c".to_vec())));
}

#[test]
fn pin_rebuild_after_ttl_replace_keeps_historical_fm_posting() {
    let dir = tempdir().unwrap();
    let now = now_nanos();
    let mut table = Table::create(dir.path(), fm_schema(), 1).unwrap();
    table.set_ttl("created_at", 1_000_000_000).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"live".to_vec())),
            (3, Value::Bytes(b"alpha".to_vec())),
            (4, Value::Int64(now + 60_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let pin = table.pin_snapshot();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"live".to_vec())),
            (3, Value::Bytes(b"beta".to_vec())),
            (4, Value::Int64(now - 2_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    table.rebuild_indexes().unwrap();

    let pinned = table
        .query_at_with_allowed(
            &Query::new().and(Condition::FmContains {
                column_id: 3,
                pattern: b"alpha".to_vec(),
            }),
            pin,
            None,
        )
        .unwrap();
    assert_eq!(
        pinned.len(),
        1,
        "pinned FmContains(alpha) lost the historical posting after TTL rebuild"
    );
}

#[test]
fn spilled_reinsert_after_delete_is_visible_to_scan_and_pk() {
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
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"new".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();

    let rows = db
        .query_for_current_principal("docs", &Query::new(), None)
        .unwrap();
    assert_eq!(
        rows.len(),
        1,
        "spilled reinsert disappeared from the full scan"
    );
    let bitmap = db
        .query_for_current_principal("docs", &bitmap_eq(b"new"), None)
        .unwrap();
    assert_eq!(
        bitmap.len(),
        1,
        "spilled reinsert missed the new bitmap key"
    );
    let pk = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Pk(Value::Int64(1).encode_key())),
            None,
        )
        .unwrap();
    assert_eq!(pk.len(), 1, "spilled reinsert missed the primary key");

    let table_handle = db.table("docs").unwrap();
    let mut table = table_handle.lock();
    let snapshot = table.snapshot();
    let native = table
        .query_columns_native(&[], Some(&[1, 2]), snapshot)
        .unwrap();
    if let Some(cols) = native {
        let ids = cols
            .iter()
            .find(|(id, _)| *id == 1)
            .map(|(_, col)| col.len())
            .unwrap_or(0);
        assert_eq!(
            ids, 1,
            "spilled reinsert disappeared from the native cursor"
        );
    }
}

#[test]
fn pinned_fm_contains_does_not_return_replaced_text() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), fm_schema(), 1).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"live".to_vec())),
            (3, Value::Bytes(b"alpha".to_vec())),
            (4, Value::Int64(now_nanos())),
        ])
        .unwrap();
    table.commit().unwrap();
    let pin = table.pin_snapshot();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"live".to_vec())),
            (3, Value::Bytes(b"beta".to_vec())),
            (4, Value::Int64(now_nanos())),
        ])
        .unwrap();
    table.commit().unwrap();

    let pinned_beta = table
        .query_at_with_allowed(
            &Query::new().and(Condition::FmContains {
                column_id: 3,
                pattern: b"beta".to_vec(),
            }),
            pin,
            None,
        )
        .unwrap();
    assert!(
        pinned_beta.is_empty(),
        "pinned FmContains(beta) returned the historical alpha image: {:?}",
        pinned_beta
            .iter()
            .map(|row| row.columns.get(&3).cloned())
            .collect::<Vec<_>>()
    );
    let pinned_alpha = table
        .query_at_with_allowed(
            &Query::new().and(Condition::FmContains {
                column_id: 3,
                pattern: b"alpha".to_vec(),
            }),
            pin,
            None,
        )
        .unwrap();
    assert_eq!(pinned_alpha.len(), 1);
}
