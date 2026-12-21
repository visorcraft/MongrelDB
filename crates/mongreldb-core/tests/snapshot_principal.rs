use mongreldb_core::query::{Fusion, NamedRetriever, Query, Retriever, SearchRequest};
use mongreldb_core::schema::{
    AnnOptions, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
};
use mongreldb_core::{Database, Value};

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
