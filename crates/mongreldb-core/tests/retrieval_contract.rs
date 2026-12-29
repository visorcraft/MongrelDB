//! Retrieval-contract tests for incremental ANN maintenance, BM25, model
//! identity, and historical exactness.

use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
use mongreldb_core::schema::{
    AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema,
    TypeId,
};
use mongreldb_core::{
    Database, EmbeddingFailurePolicy, EmbeddingNormalization, EmbeddingSource,
    GeneratedEmbeddingSpec, MongrelError, Snapshot, Table, Value,
};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};
use tempfile::tempdir;

fn pk_flags() -> ColumnFlags {
    ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
}

fn dense_ann_schema() -> Schema {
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
                name: "embedding".into(),
                ty: TypeId::Embedding { dim: 8 },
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
        ],
        indexes: vec![
            IndexDef {
                name: "ann".into(),
                column_id: 2,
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
            IndexDef {
                name: "body_bm25".into(),
                column_id: 3,
                kind: IndexKind::Bm25,
                predicate: None,
                options: Default::default(),
            },
        ],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn generated_schema() -> Schema {
    Schema {
        schema_id: 2,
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
                name: "text".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "embedding".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: Some(EmbeddingSource::GeneratedColumnSpec {
                    spec: GeneratedEmbeddingSpec {
                        provider_id: "docs".into(),
                        model_id: "mini".into(),
                        model_version: "1".into(),
                        source_columns: vec![2],
                        input_template: "{text}".into(),
                        dimension: 2,
                        normalization: EmbeddingNormalization::None,
                        failure_policy: EmbeddingFailurePolicy::AbortWrite,
                    },
                }),
            },
        ],
        indexes: vec![IndexDef {
            name: "ann".into(),
            column_id: 3,
            kind: IndexKind::Ann,
            predicate: None,
            options: IndexOptions {
                ann: Some(AnnOptions {
                    quantization: AnnQuantization::Dense,
                    ..AnnOptions::default()
                }),
                ..IndexOptions::default()
            },
        }],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn vector(seed: u64) -> Vec<f32> {
    (0..8)
        .map(|i| (((seed + i as u64) % 17) as f32) / 17.0)
        .collect()
}

#[test]
fn ann_seal_does_not_rebuild_on_every_generation() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), dense_ann_schema(), 1).unwrap();
    for id in 0..40 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(vector(id as u64))),
                (3, Value::Bytes(format!("doc {id}").into_bytes())),
            ])
            .unwrap();
        table.commit().unwrap();
        let _ = table
            .retrieve(&Retriever::Ann {
                column_id: 2,
                query: vector(id as u64),
                k: 3,
            })
            .unwrap();
    }
    let hits = table
        .retrieve(&Retriever::Ann {
            column_id: 2,
            query: vector(3),
            k: 5,
        })
        .unwrap();
    assert_eq!(hits.len(), 5);
}

#[test]
fn concurrent_readers_do_not_stall_for_seconds_during_writes() {
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    db.create_table("docs", dense_ann_schema()).unwrap();
    {
        let handle = db.table("docs").unwrap();
        let mut table = handle.lock();
        for id in 0..200 {
            table
                .put(vec![
                    (1, Value::Int64(id)),
                    (2, Value::Embedding(vector(id as u64))),
                    (3, Value::Bytes(format!("seed document {id}").into_bytes())),
                ])
                .unwrap();
        }
        table.commit().unwrap();
    }

    let barrier = Arc::new(Barrier::new(5));
    let mut readers = Vec::new();
    for _ in 0..4 {
        let db = Arc::clone(&db);
        let barrier = Arc::clone(&barrier);
        readers.push(thread::spawn(move || {
            barrier.wait();
            {
                let handle = db.table("docs").unwrap();
                let mut table = handle.lock();
                let _ = table
                    .retrieve(&Retriever::Ann {
                        column_id: 2,
                        query: vector(7),
                        k: 5,
                    })
                    .unwrap();
            }
            let mut worst = Duration::ZERO;
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                let started = Instant::now();
                let handle = db.table("docs").unwrap();
                let mut table = handle.lock();
                let _ = table
                    .retrieve(&Retriever::Ann {
                        column_id: 2,
                        query: vector(7),
                        k: 5,
                    })
                    .unwrap();
                worst = worst.max(started.elapsed());
            }
            worst
        }));
    }
    let writer_db = Arc::clone(&db);
    let writer_barrier = Arc::clone(&barrier);
    let writer = thread::spawn(move || {
        writer_barrier.wait();
        let handle = writer_db.table("docs").unwrap();
        for id in 200..260 {
            let mut table = handle.lock();
            table
                .put(vec![
                    (1, Value::Int64(id)),
                    (2, Value::Embedding(vector(id as u64))),
                    (3, Value::Bytes(format!("write {id}").into_bytes())),
                ])
                .unwrap();
            table.commit().unwrap();
        }
    });
    writer.join().unwrap();
    for reader in readers {
        let worst = reader.join().unwrap();
        assert!(
            worst < Duration::from_secs(5),
            "reader stalled for {worst:?}"
        );
    }
}

#[test]
fn bm25_ranks_stemmed_rare_terms_and_hybrid_rrf() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), dense_ann_schema(), 1).unwrap();
    let docs = [
        (1, "portfolio losses after earnings report"),
        (2, "sunny weather and travel plans"),
        (3, "earnings losses hit the portfolio hard"),
        (4, "cooking recipes for dinner"),
    ];
    let mut row_ids = Vec::new();
    for (id, text) in docs {
        let (row_id, _) = table
            .put_returning(vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(vector(id as u64))),
                (3, Value::Bytes(text.as_bytes().to_vec())),
            ])
            .unwrap();
        row_ids.push(row_id.0);
    }
    table.commit().unwrap();
    let hits = table
        .retrieve(&Retriever::Bm25 {
            column_id: 3,
            query: "portfolio loss".into(),
            k: 2,
        })
        .unwrap();
    let ids: Vec<u64> = hits.iter().map(|hit| hit.row_id.0).collect();
    assert!(
        ids.contains(&row_ids[0]) || ids.contains(&row_ids[2]),
        "BM25 hits {ids:?} missed portfolio docs {row_ids:?}"
    );
    assert_ne!(hits[0].row_id.0, row_ids[1]);
    assert_ne!(hits[0].row_id.0, row_ids[3]);

    let hybrid = table
        .search(&SearchRequest {
            must: vec![],
            retrievers: vec![
                NamedRetriever {
                    name: "dense".into(),
                    weight: 1.0,
                    retriever: Retriever::Ann {
                        column_id: 2,
                        query: vector(1),
                        k: 3,
                    },
                },
                NamedRetriever {
                    name: "bm25".into(),
                    weight: 1.0,
                    retriever: Retriever::Bm25 {
                        column_id: 3,
                        query: "portfolio losses".into(),
                        k: 3,
                    },
                },
            ],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            limit: 3,
            projection: None,
        })
        .unwrap();
    assert!(!hybrid.is_empty());
}

#[test]
fn generated_columns_reject_raw_vectors_and_queries() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), generated_schema(), 1).unwrap();
    let err = table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Bytes(b"hello".to_vec())),
            (3, Value::Embedding(vec![0.1, 0.2])),
        ])
        .unwrap_err();
    assert!(
        matches!(err, MongrelError::EmbeddingIdentity(_)),
        "expected typed identity error, got {err}"
    );
    let query_err = table
        .retrieve(&Retriever::Ann {
            column_id: 3,
            query: vec![0.1, 0.2],
            k: 1,
        })
        .unwrap_err();
    assert!(matches!(query_err, MongrelError::EmbeddingIdentity(_)));
}

#[test]
fn unmanaged_vector_columns_still_accept_raw_writes() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), dense_ann_schema(), 1).unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(vector(1))),
            (3, Value::Bytes(b"plain".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();
    let hits = table
        .retrieve(&Retriever::Ann {
            column_id: 2,
            query: vector(1),
            k: 1,
        })
        .unwrap();
    assert_eq!(hits.len(), 1);
}

#[test]
fn historical_ann_and_bm25_are_exact_after_updates() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), dense_ann_schema(), 1).unwrap();
    let (row_id, _) = table
        .put_returning(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
            (3, Value::Bytes(b"alpha unique token".to_vec())),
        ])
        .unwrap();
    let epoch = table.commit().unwrap();
    table
        .put(vec![
            (1, Value::Int64(1)),
            (2, Value::Embedding(vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
            (3, Value::Bytes(b"omega replacement".to_vec())),
        ])
        .unwrap();
    table.commit().unwrap();

    let historical = Snapshot::at(epoch);
    let ann = table
        .retrieve_at(
            &Retriever::Ann {
                column_id: 2,
                query: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                k: 1,
            },
            historical,
            None,
        )
        .unwrap();
    assert_eq!(ann[0].row_id, row_id);

    let bm25 = table
        .retrieve_at(
            &Retriever::Bm25 {
                column_id: 3,
                query: "alpha unique".into(),
                k: 1,
            },
            historical,
            None,
        )
        .unwrap();
    assert_eq!(bm25[0].row_id, row_id);
}
