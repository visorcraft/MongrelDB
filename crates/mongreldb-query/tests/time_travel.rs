use arrow::array::Int64Array;
use futures::StreamExt;
use mongreldb_core::{Database, Epoch, Value};
use mongreldb_query::MongrelSession;
use std::sync::Arc;
use tempfile::tempdir;

fn put(db: &Database, value: i64) -> Epoch {
    db.transaction(|transaction| {
        transaction.put(
            "items",
            vec![(1, Value::Int64(1)), (2, Value::Int64(value))],
        )?;
        Ok(())
    })
    .unwrap();
    db.visible_epoch()
}

#[tokio::test]
async fn sql_as_of_epoch_uses_retained_full_scan() {
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    let session = MongrelSession::open(Arc::clone(&db)).unwrap();
    session
        .run("CREATE TABLE items (id BIGINT PRIMARY KEY, value BIGINT)")
        .await
        .unwrap();
    db.set_history_retention_epochs(100).unwrap();
    db.table("items")
        .unwrap()
        .lock()
        .set_mutable_run_spill_bytes(1);

    let first = put(&db, 10);
    db.checkpoint().unwrap();
    put(&db, 20);
    db.checkpoint().unwrap();
    db.compact().unwrap();

    let batches = session
        .run(&format!(
            "SELECT value FROM items AS OF EPOCH {} WHERE value = 10",
            first.0
        ))
        .await
        .unwrap();
    assert_eq!(
        batches.iter().map(|batch| batch.num_rows()).sum::<usize>(),
        1
    );
    let values = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(values.value(0), 10);

    let aliased = session
        .run(&format!(
            "SELECT old.value FROM items AS OF EPOCH {} AS old",
            first.0
        ))
        .await
        .unwrap();
    assert_eq!(aliased[0].num_rows(), 1);
}

#[tokio::test]
async fn streaming_as_of_holds_snapshot_until_stream_drop() {
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    let session = MongrelSession::open(Arc::clone(&db)).unwrap();
    session
        .run("CREATE TABLE items (id BIGINT PRIMARY KEY, value BIGINT)")
        .await
        .unwrap();
    db.set_history_retention_epochs(10).unwrap();
    let first = put(&db, 10);
    put(&db, 20);

    let mut stream = session
        .run_stream(&format!("SELECT value FROM items AS OF EPOCH {}", first.0))
        .await
        .unwrap();
    let batch = stream.next().await.unwrap().unwrap();
    assert_eq!(batch.num_rows(), 1);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn sql_as_of_rejects_epoch_outside_window() {
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    let session = MongrelSession::open(Arc::clone(&db)).unwrap();
    session
        .run("CREATE TABLE items (id BIGINT PRIMARY KEY, value BIGINT)")
        .await
        .unwrap();
    db.set_history_retention_epochs(1).unwrap();
    let old = put(&db, 1);
    put(&db, 2);
    put(&db, 3);

    let error = session
        .run(&format!("SELECT * FROM items AS OF EPOCH {}", old.0))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("no longer retained"));
}

#[tokio::test]
async fn historical_rls_uses_past_owners_and_applies_masks() {
    use arrow::array::StringArray;
    let dir = tempdir().unwrap();
    let db =
        Arc::new(Database::create_with_credentials(dir.path(), "admin", "admin-password").unwrap());
    db.set_history_retention_epochs(100).unwrap();
    let admin = MongrelSession::open(db.clone()).unwrap();
    for sql in [
        "CREATE TABLE docs (id BIGINT PRIMARY KEY, owner TEXT, secret TEXT)",
        "CREATE INDEX owners ON docs USING bitmap (owner)",
        "CREATE INDEX secrets ON docs USING bitmap (secret)",
        "CREATE USER alice WITH PASSWORD 'test-password'",
        "CREATE ROLE tenant",
        "GRANT SELECT ON docs TO tenant",
        "GRANT tenant TO alice",
        "ALTER TABLE docs ENABLE ROW LEVEL SECURITY",
        "CREATE POLICY own ON docs FOR SELECT TO PUBLIC USING (owner = CURRENT_USER)",
        "CREATE MASK hide ON docs(secret) USING REDACT 'masked'",
        "INSERT INTO docs VALUES (1, 'alice', 'first'), (2, 'bob', 'second')",
    ] {
        admin
            .run(sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let epoch = db.visible_epoch().0;
    admin
        .run("UPDATE docs SET owner = 'bob' WHERE id = 1")
        .await
        .unwrap();
    admin
        .run("UPDATE docs SET owner = 'alice' WHERE id = 2")
        .await
        .unwrap();
    let alice =
        MongrelSession::open_as(db.clone(), db.resolve_principal("alice").unwrap()).unwrap();
    for filter in ["", " WHERE owner = 'alice'", " WHERE secret = 'masked'"] {
        let batches = alice
            .run(&format!(
                "SELECT id, secret FROM docs AS OF EPOCH {epoch}{filter}"
            ))
            .await
            .unwrap();
        assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 1);
        assert_eq!(
            batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            1
        );
        assert_eq!(
            batches[0]
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .value(0),
            "masked"
        );
    }
    let count = alice
        .run(&format!(
            "SELECT COUNT(*) FROM docs AS OF EPOCH {epoch} WHERE owner = 'bob'"
        ))
        .await
        .unwrap();
    assert_eq!(
        count[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        0
    );
}

#[tokio::test]
async fn historical_ann_applies_filters_before_top_k_or_refuses_them() {
    use mongreldb_core::{ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId};
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    let column = |id, name: &str, ty| ColumnDef {
        id,
        name: name.into(),
        ty,
        flags: if id == 1 {
            ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
        } else {
            ColumnFlags::empty()
        },
        default_value: None,
        embedding_source: None,
    };
    db.create_table(
        "docs",
        Schema {
            columns: vec![
                column(1, "id", TypeId::Int64),
                column(2, "v", TypeId::Embedding { dim: 8 }),
            ],
            indexes: vec![IndexDef {
                name: "ann".into(),
                column_id: 2,
                kind: IndexKind::Ann,
                predicate: None,
                options: Default::default(),
            }],
            ..Schema::default()
        },
    )
    .unwrap();
    db.set_history_retention_epochs(100).unwrap();
    let row = |id, sign| vec![(1, Value::Int64(id)), (2, Value::Embedding(vec![sign; 8]))];
    let epoch = db
        .bulk_load(
            "docs",
            vec![row(1, 1.0), row(2, 1.0), row(3, -1.0), row(4, -1.0)],
        )
        .unwrap()
        .0;
    db.bulk_load("docs", vec![row(3, 1.0), row(5, 1.0)])
        .unwrap();
    let session = MongrelSession::open(db).unwrap();
    let sql = format!(
        "SELECT id FROM docs AS OF EPOCH {epoch} WHERE ann_search(v, '[1,1,1,1,1,1,1,1]', 2)"
    );
    let batches = session
        .run(&format!("{sql} AND id >= 3 ORDER BY id"))
        .await
        .unwrap();
    let ids: Vec<_> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    assert_eq!(ids, [3, 4]);
    let error = session
        .run(&format!("{sql} AND id % 2 = 0"))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("exact prefilters"), "{error}");
}
