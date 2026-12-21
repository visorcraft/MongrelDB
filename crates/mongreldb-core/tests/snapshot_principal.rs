use mongreldb_core::query::{Fusion, NamedRetriever, Query, Retriever, SearchRequest};
use mongreldb_core::schema::{
    AnnOptions, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
};
use mongreldb_core::{
    Database, Permission, PolicyCommand, Principal, RowPolicy, SecurityCatalog, SecurityExpr, Value,
};

#[test]
fn snapshot_pinned_principal_query_and_search_isolate_concurrent_writes() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();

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
                name: "emb".into(),
                ty: TypeId::Embedding { dim: 4 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![IndexDef {
            name: "idx_emb".into(),
            column_id: 2,
            kind: IndexKind::Ann,
            predicate: None,
            options: IndexOptions {
                ann: Some(AnnOptions::default()),
                ..IndexOptions::default()
            },
        }],
        constraints: Default::default(),
        colocation: vec![],
        clustered: false,
    };
    db.create_table("docs", schema).unwrap();

    let mut t1 = db.begin();
    t1.put(
        "docs",
        vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0])),
        ],
    )
    .unwrap();
    t1.commit().unwrap();

    let (snap, _guard) = db.snapshot_owned();

    // Commit a second row after the pinned snapshot.
    let mut t2 = db.begin();
    t2.put(
        "docs",
        vec![
            (1, Value::Int64(2)),
            (2, Value::Embedding(vec![0.99, 0.01, 0.0, 0.0])),
        ],
    )
    .unwrap();
    t2.commit().unwrap();

    let q = Query::new();
    let pinned_rows = db
        .query_for_current_principal_at_snapshot("docs", &q, None, snap)
        .unwrap();
    let latest_rows = db.query_for_current_principal("docs", &q, None).unwrap();
    assert_eq!(pinned_rows.len(), 1);
    assert_eq!(pinned_rows[0].columns.get(&1), Some(&Value::Int64(1)));
    assert_eq!(latest_rows.len(), 2);

    let req = SearchRequest {
        must: vec![],
        retrievers: vec![NamedRetriever {
            name: "dense".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 2,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 10,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 10,
        projection: Some(vec![1]),
    };
    let pinned_hits = db
        .search_for_current_principal_at_snapshot("docs", &req, snap)
        .unwrap();
    let latest_hits = db.search_for_current_principal("docs", &req).unwrap();
    assert_eq!(pinned_hits.len(), 1);
    assert_eq!(latest_hits.len(), 2);

    // Dropping the last live guard makes the unretained epoch fail explicitly.
    drop(_guard);
    assert!(db
        .search_for_current_principal_at_snapshot("docs", &req, snap)
        .is_err());
    assert!(db
        .query_for_current_principal_at_snapshot("docs", &q, None, snap)
        .is_err());
}

#[test]
fn snapshot_pinned_rls_query_does_not_reuse_current_allowed_rows() {
    let dir = tempfile::tempdir().unwrap();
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

    let mut insert = db.begin();
    insert
        .put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"alice".to_vec()))],
        )
        .unwrap();
    insert.commit().unwrap();
    let row_id = db.rows_for("docs", None).unwrap()[0].row_id;
    let (snap, _guard) = db.snapshot_owned();
    let mut delete = db.begin();
    delete.delete("docs", row_id).unwrap();
    delete.commit().unwrap();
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
    let control = mongreldb_core::ExecutionControl::new(None);
    let current = db
        .query_as_principal_controlled("docs", &Query::new(), None, Some(&alice), &control)
        .unwrap();
    assert!(current.is_empty());

    let historical = db
        .with_authorized_read_context(
            "docs",
            Some(&alice),
            false,
            None,
            None,
            Some(snap),
            |table, snapshot, allowed, _| {
                let mut rows = table.visible_rows(snapshot)?;
                if let Some(allowed) = allowed {
                    rows.retain(|row| allowed.contains(&row.row_id));
                }
                Ok(rows)
            },
        )
        .unwrap();
    assert_eq!(historical.len(), 1);
    assert_eq!(historical[0].columns.get(&1), Some(&Value::Int64(1)));
}

#[test]
fn spilled_insert_indexes_bitmap_membership() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.set_spill_threshold(1);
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
            constraints: Default::default(),
            colocation: vec![],
            clustered: false,
        },
    )
    .unwrap();

    db.transaction(|txn| {
        txn.put(
            "docs",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"live".to_vec()))],
        )?;
        Ok(())
    })
    .unwrap();

    let rows = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(mongreldb_core::query::Condition::BitmapEq {
                column_id: 2,
                value: Value::Bytes(b"live".to_vec()).encode_key(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(rows.len(), 1);
}
