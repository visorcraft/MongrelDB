//! Retrieval-contract measurements: ANN churn, BM25 nDCG, AS OF latency,
//! and model-identity rejection.

use mongreldb_core::query::{Fusion, NamedRetriever, Retriever, SearchRequest};
use mongreldb_core::schema::{
    AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema,
    TypeId,
};
use mongreldb_core::{
    Database, EmbeddingFailurePolicy, EmbeddingNormalization, EmbeddingSource,
    GeneratedEmbeddingSpec, MongrelError, Snapshot, Table, Value,
};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;
use tempfile::tempdir;

fn pk() -> ColumnFlags {
    ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
}

fn vector(seed: u64, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|i| (((seed.wrapping_mul(1103515245).wrapping_add(i as u64)) % 1000) as f32) / 1000.0)
        .collect()
}

fn percentile(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let idx = ((samples.len() as f64 - 1.0) * p).round() as usize;
    samples[idx]
}

fn ann_schema(dim: u32) -> Schema {
    Schema {
        schema_id: 1,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "embedding".into(),
                ty: TypeId::Embedding { dim },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![IndexDef {
            name: "ann".into(),
            column_id: 2,
            kind: IndexKind::Ann,
            predicate: None,
            options: IndexOptions {
                ann: Some(AnnOptions {
                    m: 16,
                    ef_construction: 100,
                    ef_search: 100,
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

fn text_schema() -> Schema {
    Schema {
        schema_id: 2,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk(),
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
            name: "body_bm25".into(),
            column_id: 2,
            kind: IndexKind::Bm25,
            predicate: None,
            options: Default::default(),
        }],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn generated_schema() -> Schema {
    Schema {
        schema_id: 3,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "id".into(),
                ty: TypeId::Int64,
                flags: pk(),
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
            options: Default::default(),
        }],
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn measure_churn() {
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    db.create_table("docs", ann_schema(32)).unwrap();
    {
        let handle = db.table("docs").unwrap();
        let mut table = handle.lock();
        for id in 0..2000 {
            table
                .put(vec![
                    (1, Value::Int64(id)),
                    (2, Value::Embedding(vector(id as u64, 32))),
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
            let mut samples = Vec::new();
            let start = Instant::now();
            while start.elapsed().as_millis() < 1500 {
                let t0 = Instant::now();
                let handle = db.table("docs").unwrap();
                let mut table = handle.lock();
                let _ = table
                    .retrieve(&Retriever::Ann {
                        column_id: 2,
                        query: vector(9, 32),
                        k: 10,
                    })
                    .unwrap();
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            samples
        }));
    }
    barrier.wait();
    let mut commit_ms = Vec::new();
    let handle = db.table("docs").unwrap();
    for id in 2000..2120 {
        let t0 = Instant::now();
        let mut table = handle.lock();
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(vector(id as u64, 32))),
            ])
            .unwrap();
        table.commit().unwrap();
        commit_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let mut reads = Vec::new();
    for reader in readers {
        reads.extend(reader.join().unwrap());
    }
    let qps = reads.len() as f64 / 1.5;
    println!(
        "churn commit_p50_ms={:.3} commit_p95_ms={:.3} reader_p95_ms={:.3} reader_qps={:.1} samples={}",
        percentile(&mut commit_ms, 0.50),
        percentile(&mut commit_ms, 0.95),
        percentile(&mut reads, 0.95),
        qps,
        reads.len()
    );
}

fn ndcg_at_10(ranked: &[String], rel: &HashMap<String, f64>) -> f64 {
    let mut dcg = 0.0;
    for (i, doc) in ranked.iter().take(10).enumerate() {
        let gain = rel.get(doc).copied().unwrap_or(0.0);
        dcg += (2f64.powf(gain) - 1.0) / ((i as f64 + 2.0).log2());
    }
    let mut ideal: Vec<f64> = rel.values().copied().collect();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let mut idcg = 0.0;
    for (i, gain) in ideal.iter().take(10).enumerate() {
        idcg += (2f64.powf(*gain) - 1.0) / ((i as f64 + 2.0).log2());
    }
    if idcg == 0.0 {
        0.0
    } else {
        dcg / idcg
    }
}

fn measure_scifact(root: &Path) {
    let corpus_path = root.join("corpus.jsonl");
    let queries_path = root.join("queries.jsonl");
    let qrels_path = root.join("qrels/test.tsv");
    if !corpus_path.exists() {
        println!("scifact skipped: {} missing", corpus_path.display());
        return;
    }
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), text_schema(), 1).unwrap();
    let mut id_map = HashMap::new();
    let file = BufReader::new(File::open(&corpus_path).unwrap());
    let mut next_id = 1i64;
    for line in file.lines() {
        let value: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        let doc_id = value["_id"].as_str().unwrap().to_string();
        let title = value["title"].as_str().unwrap_or("");
        let text = value["text"].as_str().unwrap_or("");
        let body = format!("{title} {text}");
        let (row_id, _) = table
            .put_returning(vec![
                (1, Value::Int64(next_id)),
                (2, Value::Bytes(body.into_bytes())),
            ])
            .unwrap();
        id_map.insert(row_id.0, doc_id);
        next_id += 1;
    }
    table.commit().unwrap();

    let mut queries = HashMap::new();
    for line in BufReader::new(File::open(&queries_path).unwrap()).lines() {
        let value: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
        queries.insert(
            value["_id"].as_str().unwrap().to_string(),
            value["text"].as_str().unwrap_or("").to_string(),
        );
    }
    let mut qrels: HashMap<String, HashMap<String, f64>> = HashMap::new();
    for (i, line) in BufReader::new(File::open(&qrels_path).unwrap())
        .lines()
        .enumerate()
    {
        let line = line.unwrap();
        if i == 0 && line.to_ascii_lowercase().contains("query") {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        qrels
            .entry(parts[0].to_string())
            .or_default()
            .insert(parts[1].to_string(), parts[2].parse().unwrap_or(0.0));
    }

    let mut scores = Vec::new();
    for (qid, rel) in &qrels {
        let Some(query) = queries.get(qid) else {
            continue;
        };
        let hits = table
            .retrieve(&Retriever::Bm25 {
                column_id: 2,
                query: query.clone(),
                k: 10,
            })
            .unwrap();
        let ranked: Vec<String> = hits
            .iter()
            .filter_map(|hit| id_map.get(&hit.row_id.0).cloned())
            .collect();
        scores.push(ndcg_at_10(&ranked, rel));
    }
    let mean = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
    println!(
        "scifact bm25 ndcg@10={:.4} queries={}",
        mean,
        scores.len()
    );
}

fn measure_as_of() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), ann_schema(32), 1).unwrap();
    for id in 0..500 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(vector(id as u64, 32))),
            ])
            .unwrap();
    }
    let epoch = table.commit().unwrap();
    for id in 0..50 {
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Embedding(vector(10_000 + id as u64, 32))),
            ])
            .unwrap();
    }
    table.commit().unwrap();
    let mut samples = Vec::new();
    for _ in 0..40 {
        let t0 = Instant::now();
        let hits = table
            .retrieve_at(
                &Retriever::Ann {
                    column_id: 2,
                    query: vector(3, 32),
                    k: 10,
                },
                Snapshot::at(epoch),
                None,
            )
            .unwrap();
        assert_eq!(hits.len(), 10);
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    println!(
        "as_of ann median_ms={:.3} p95_ms={:.3}",
        percentile(&mut samples, 0.50),
        percentile(&mut samples, 0.95)
    );
}

fn measure_identity() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), generated_schema(), 1).unwrap();
    let write = table.put(vec![
        (1, Value::Int64(1)),
        (2, Value::Bytes(b"hello".to_vec())),
        (3, Value::Embedding(vec![0.3, 0.4])),
    ]);
    let query = table.retrieve(&Retriever::Ann {
        column_id: 3,
        query: vec![0.3, 0.4],
        k: 1,
    });
    let write_rejected = matches!(write, Err(MongrelError::EmbeddingIdentity(_)));
    let query_rejected = matches!(query, Err(MongrelError::EmbeddingIdentity(_)));
    println!(
        "identity raw_write_rejected={} raw_query_rejected={}",
        write_rejected, query_rejected
    );
}

fn main() {
    measure_churn();
    let scifact = std::env::var("SCIFACT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/tmp/beir/scifact"));
    measure_scifact(&scifact);
    measure_as_of();
    measure_identity();
    let _ = SearchRequest {
        must: vec![],
        retrievers: vec![NamedRetriever {
            name: "unused".into(),
            weight: 1.0,
            retriever: Retriever::Bm25 {
                column_id: 2,
                query: "x".into(),
                k: 1,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 1,
        projection: None,
    };
}
