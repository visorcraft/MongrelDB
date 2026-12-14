//! Release-mode chunk ingest, checkpoint, reopen, and query benchmark.
//!
//! Simulates 21,845 chunks across three configurations:
//!   1. Sparse (PK + text + Sparse index encoded with `encode_sparse_text_v1`)
//!   2. FM + Sparse (PK + FM-indexed text + Sparse)
//!   3. Hybrid ANN 128-dim (PK + FM text + Sparse + Dense HNSW 128-dim)
//!
//! Run with:
//!   cargo test -p mongreldb-core --release --test chunk_ingest_bench -- --ignored --nocapture

use mongreldb_core::index::{encode_sparse_text_v1, sparse_terms_from_text_v1};
use mongreldb_core::query::{Condition, Fusion, NamedRetriever, Query, Retriever, SearchRequest};
use mongreldb_core::schema::*;
use mongreldb_core::{Database, OpenProfile, Value};
use std::path::Path;
use std::time::Instant;
use tempfile::tempdir;

const NUM_CHUNKS: usize = 21_845;
const VOCAB_MOD: u32 = 1 << 20;
const EMB_DIM: usize = 128;

fn make_chunk_text(i: usize) -> Vec<u8> {
    let modules = [
        "storage_engine",
        "query_planner",
        "hnsw_graph",
        "fm_wavelet",
        "wal_recovery",
        "catalog_meta",
        "sparse_recall",
        "compaction_lsm",
    ];
    let verbs = [
        "validate",
        "serialize",
        "checkpoint",
        "materialize",
        "partition",
        "reconcile",
        "compress",
        "retrieve",
    ];
    let m = modules[i % modules.len()];
    let v = verbs[(i / 7) % verbs.len()];
    format!(
        "fn {v}_{m}_{i}(ctx_v{ver}, batch_id_{b}) -> Result<Row_{r}> {{ // module::{m} topic_{t} chunk_{i:05} }}",
        ver = (i % 19) + 1,
        b = i / 64,
        r = i % 512,
        t = i % 257,
    )
    .into_bytes()
}

fn make_embedding(i: usize) -> Vec<f32> {
    let mut state = (i as u64)
        .wrapping_add(1)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut v = Vec::with_capacity(EMB_DIM);
    let mut norm_sq = 0.0f32;
    for _ in 0..EMB_DIM {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let x =
            ((state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0;
        norm_sq += x * x;
        v.push(x);
    }
    let inv = 1.0 / norm_sq.sqrt().max(1e-12);
    for x in &mut v {
        *x *= inv;
    }
    v
}

#[derive(Default)]
struct DiskBreakdown {
    wal: u64,
    runs: u64,
    idx: u64,
    other: u64,
}

impl DiskBreakdown {
    fn total(&self) -> u64 {
        self.wal + self.runs + self.idx + self.other
    }
}

fn walk_disk(root: &Path, dir: &Path, acc: &mut DiskBreakdown) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk_disk(root, &path, acc);
        } else if let Ok(meta) = entry.metadata() {
            let len = meta.len();
            let rel = path.strip_prefix(root).unwrap_or(&path);
            let s = rel.to_string_lossy();
            if s.contains("_wal") {
                acc.wal += len;
            } else if s.contains("_runs") {
                acc.runs += len;
            } else if s.contains("_idx") {
                acc.idx += len;
            } else {
                acc.other += len;
            }
        }
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn schema_for(with_fm: bool, with_ann: bool) -> Schema {
    let mut columns = vec![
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
        ColumnDef {
            id: 3,
            name: "sparse".into(),
            ty: TypeId::Bytes,
            flags: ColumnFlags::empty(),
            default_value: None,
            embedding_source: None,
        },
    ];
    let mut indexes = vec![IndexDef {
        name: "idx_sparse".into(),
        column_id: 3,
        kind: IndexKind::Sparse,
        predicate: None,
        options: IndexOptions::default(),
    }];
    if with_fm {
        indexes.push(IndexDef {
            name: "idx_body_fm".into(),
            column_id: 2,
            kind: IndexKind::FmIndex,
            predicate: None,
            options: IndexOptions::default(),
        });
    }
    if with_ann {
        columns.push(ColumnDef {
            id: 4,
            name: "emb".into(),
            ty: TypeId::Embedding {
                dim: EMB_DIM as u32,
            },
            flags: ColumnFlags::empty(),
            default_value: None,
            embedding_source: None,
        });
        indexes.push(IndexDef {
            name: "idx_emb_ann".into(),
            column_id: 4,
            kind: IndexKind::Ann,
            predicate: None,
            options: IndexOptions {
                ann: Some(AnnOptions {
                    m: 16,
                    ef_construction: 64,
                    ef_search: 48,
                    quantization: AnnQuantization::Dense,
                    ..AnnOptions::default()
                }),
                ..IndexOptions::default()
            },
        });
    }
    Schema {
        schema_id: 0,
        columns,
        indexes,
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn run_mode(
    label: &str,
    with_fm: bool,
    with_ann: bool,
    compression: mongreldb_core::RunCompression,
    texts: &[Vec<u8>],
    sparses: &[Vec<u8>],
) {
    let dir = tempdir().unwrap();

    let rows: Vec<Vec<(u16, Value)>> = (0..NUM_CHUNKS)
        .map(|i| {
            let mut r = Vec::with_capacity(if with_ann { 4 } else { 3 });
            r.push((1, Value::Int64(i as i64)));
            r.push((2, Value::Bytes(texts[i].clone())));
            r.push((3, Value::Bytes(sparses[i].clone())));
            if with_ann {
                r.push((4, Value::Embedding(make_embedding(i))));
            }
            r
        })
        .collect();

    let t_ingest = Instant::now();
    {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("chunks", schema_for(with_fm, with_ann))
            .unwrap();
        db.bulk_load("chunks", rows).unwrap();
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let t_ckpt = Instant::now();
        db.set_history_retention_epochs(0).unwrap();
        db.checkpoint_with_options(mongreldb_core::CheckpointOptions { compression })
            .unwrap();
        let ckpt_ms = t_ckpt.elapsed().as_secs_f64() * 1000.0;

        println!(
            "\n=== {label} ({NUM_CHUNKS} chunks) ===\n  ingest:       {ingest_ms:.1} ms ({:.0} chunks/s)\n  checkpoint:   {ckpt_ms:.1} ms\n  ingest+ckpt:  {:.1} ms",
            NUM_CHUNKS as f64 / (ingest_ms / 1000.0),
            ingest_ms + ckpt_ms
        );
    }

    let mut disk = DiskBreakdown::default();
    walk_disk(dir.path(), dir.path(), &mut disk);
    println!(
        "  disk total:   {:.2} MiB (_wal: {:.3} MiB [{} B], _runs: {:.2} MiB, _idx: {:.2} MiB, other: {:.3} MiB)",
        mib(disk.total()),
        mib(disk.wal),
        disk.wal,
        mib(disk.runs),
        mib(disk.idx),
        mib(disk.other),
    );

    // Reopen (OS page cache is not evicted by this harness)
    let t_open = Instant::now();
    let (db_res, open_profile) = OpenProfile::capture(|| Database::open(dir.path()));
    let db = db_res.unwrap();
    let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
    println!("  reopen:       {open_ms:.1} ms");
    println!("  open profile: {open_profile}");

    let handle = db.table("chunks").unwrap();
    let mut table = handle.lock();
    assert_eq!(table.count(), NUM_CHUNKS as u64);

    // First & steady-state Sparse queries (varying targets to bypass result cache)
    let q_terms_first = sparse_terms_from_text_v1(&texts[12_345], VOCAB_MOD);
    let q_first = Query::new().and(Condition::SparseMatch {
        column_id: 3,
        query: q_terms_first,
        k: 10,
    });
    let t_q1 = Instant::now();
    let hits = table.query(&q_first).unwrap();
    let sparse_first_ms = t_q1.elapsed().as_secs_f64() * 1000.0;
    assert!(!hits.is_empty());

    const STEADY_ITERS: usize = 50;
    let mut sparse_times = Vec::with_capacity(STEADY_ITERS);
    for k in 0..STEADY_ITERS {
        let target = (k * 401 + 17) % NUM_CHUNKS;
        let q = Query::new().and(Condition::SparseMatch {
            column_id: 3,
            query: sparse_terms_from_text_v1(&texts[target], VOCAB_MOD),
            k: 10,
        });
        let t = Instant::now();
        let res = table.query(&q).unwrap();
        sparse_times.push(t.elapsed().as_secs_f64() * 1000.0);
        assert!(!res.is_empty());
    }
    sparse_times.sort_by(|a, b| a.total_cmp(b));
    let sparse_med = sparse_times[STEADY_ITERS / 2];
    println!("  sparse query: first={sparse_first_ms:.2} ms, steady p50={sparse_med:.2} ms");
    drop(table);

    // Authorized scored single-retriever Sparse search (id-only projection & full projection)
    let make_search = |target: usize, proj: Option<Vec<u16>>| SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 3,
                query: sparse_terms_from_text_v1(&texts[target], VOCAB_MOD),
                k: 10,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        limit: 10,
        projection: proj,
    };
    let t_s1 = Instant::now();
    let s1 = db
        .search_for_current_principal("chunks", &make_search(12_345, Some(vec![1])))
        .unwrap();
    let scored_first_ms = t_s1.elapsed().as_secs_f64() * 1000.0;
    assert!(!s1.is_empty());

    let mut scored_id_times = Vec::with_capacity(STEADY_ITERS);
    let mut scored_full_times = Vec::with_capacity(STEADY_ITERS);
    for k in 0..STEADY_ITERS {
        let target = (k * 401 + 17) % NUM_CHUNKS;
        let req_id = make_search(target, Some(vec![1]));
        let t = Instant::now();
        let res = db.search_for_current_principal("chunks", &req_id).unwrap();
        scored_id_times.push(t.elapsed().as_secs_f64() * 1000.0);
        assert!(!res.is_empty());

        let req_full = make_search(target, None);
        let t = Instant::now();
        let res = db
            .search_for_current_principal("chunks", &req_full)
            .unwrap();
        scored_full_times.push(t.elapsed().as_secs_f64() * 1000.0);
        assert!(!res.is_empty());
    }
    scored_id_times.sort_by(|a, b| a.total_cmp(b));
    scored_full_times.sort_by(|a, b| a.total_cmp(b));
    println!(
        "  scored sparse: first={scored_first_ms:.2} ms, id-proj p50={:.3} ms, full-proj p50={:.3} ms",
        scored_id_times[STEADY_ITERS / 2],
        scored_full_times[STEADY_ITERS / 2],
    );

    let mut table = handle.lock();

    if with_fm {
        let q_fm1 = Query::new().and(Condition::FmContains {
            column_id: 2,
            pattern: b"chunk_12345".to_vec(),
        });
        let t_fm1 = Instant::now();
        let res = table.query(&q_fm1).unwrap();
        let fm_first_ms = t_fm1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].columns.get(&1), Some(&Value::Int64(12_345)));

        let mut fm_times = Vec::with_capacity(STEADY_ITERS);
        for k in 0..STEADY_ITERS {
            let target = (k * 409 + 31) % NUM_CHUNKS;
            let pat = format!("chunk_{target:05}").into_bytes();
            let q = Query::new().and(Condition::FmContains {
                column_id: 2,
                pattern: pat,
            });
            let t = Instant::now();
            let res = table.query(&q).unwrap();
            fm_times.push(t.elapsed().as_secs_f64() * 1000.0);
            assert_eq!(res.len(), 1);
        }
        fm_times.sort_by(|a, b| a.total_cmp(b));
        let fm_med = fm_times[STEADY_ITERS / 2];
        println!("  fm query:     first={fm_first_ms:.2} ms, steady p50={fm_med:.2} ms");
    }

    if with_ann {
        let q_ann1 = Query::new().and(Condition::Ann {
            column_id: 4,
            query: make_embedding(12_345),
            k: 10,
        });
        let t_ann1 = Instant::now();
        let res = table.query(&q_ann1).unwrap();
        let ann_first_ms = t_ann1.elapsed().as_secs_f64() * 1000.0;
        assert!(!res.is_empty());
        assert!(res
            .iter()
            .any(|r| r.columns.get(&1) == Some(&Value::Int64(12_345))));

        let mut ann_times = Vec::with_capacity(STEADY_ITERS);
        let mut self_hits = 0usize;
        for k in 0..STEADY_ITERS {
            let target = (k * 419 + 53) % NUM_CHUNKS;
            let q = Query::new().and(Condition::Ann {
                column_id: 4,
                query: make_embedding(target),
                k: 10,
            });
            let t = Instant::now();
            let res = table.query(&q).unwrap();
            ann_times.push(t.elapsed().as_secs_f64() * 1000.0);
            if res
                .iter()
                .any(|r| r.columns.get(&1) == Some(&Value::Int64(target as i64)))
            {
                self_hits += 1;
            }
        }
        ann_times.sort_by(|a, b| a.total_cmp(b));
        let ann_med = ann_times[STEADY_ITERS / 2];
        println!(
            "  ann query:    first={ann_first_ms:.2} ms, steady p50={ann_med:.2} ms (top-10 self recall {self_hits}/{STEADY_ITERS})"
        );
    }
}

#[test]
#[ignore = "release-mode 21,845-chunk ingest/query benchmark; run with --release -- --ignored --nocapture"]
fn bench_chunk_ingest_21845() {
    let texts: Vec<Vec<u8>> = (0..NUM_CHUNKS).map(make_chunk_text).collect();
    let total_text_bytes: usize = texts.iter().map(Vec::len).sum();
    let t_enc = Instant::now();
    let sparses: Vec<Vec<u8>> = texts
        .iter()
        .map(|t| encode_sparse_text_v1(t, VOCAB_MOD))
        .collect();
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    println!(
        "sparse_encode_text_v1: {NUM_CHUNKS} chunks ({:.2} MiB text) encoded in {enc_ms:.1} ms ({:.2} us/chunk)",
        total_text_bytes as f64 / (1024.0 * 1024.0),
        (enc_ms * 1000.0) / NUM_CHUNKS as f64
    );

    run_mode(
        "1. Sparse [Default/Zstd(3)]",
        false,
        false,
        mongreldb_core::RunCompression::Default,
        &texts,
        &sparses,
    );
    run_mode(
        "2. FM + Sparse [Default/Zstd(3)]",
        true,
        false,
        mongreldb_core::RunCompression::Default,
        &texts,
        &sparses,
    );
    run_mode(
        "3. Hybrid ANN 128-dim [Default/Zstd(3)]",
        true,
        true,
        mongreldb_core::RunCompression::Default,
        &texts,
        &sparses,
    );
}

#[test]
#[ignore = "release-mode compression policy matrix (Plain/LZ4/Zstd1/Zstd3); run with --release -- --ignored --nocapture"]
fn bench_chunk_ingest_compression_modes() {
    use mongreldb_core::RunCompression;
    let texts: Vec<Vec<u8>> = (0..NUM_CHUNKS).map(make_chunk_text).collect();
    let sparses: Vec<Vec<u8>> = texts
        .iter()
        .map(|t| encode_sparse_text_v1(t, VOCAB_MOD))
        .collect();

    for (cname, comp) in [
        ("Plain", RunCompression::Plain),
        ("LZ4", RunCompression::Lz4),
        ("Zstd(1)", RunCompression::Zstd(1)),
        ("Zstd(3)", RunCompression::Zstd(3)),
    ] {
        run_mode(
            &format!("Sparse [{cname}]"),
            false,
            false,
            comp,
            &texts,
            &sparses,
        );
    }
    for (cname, comp) in [
        ("Plain", RunCompression::Plain),
        ("LZ4", RunCompression::Lz4),
        ("Zstd(1)", RunCompression::Zstd(1)),
        ("Zstd(3)", RunCompression::Zstd(3)),
    ] {
        run_mode(
            &format!("FM + Sparse [{cname}]"),
            true,
            false,
            comp,
            &texts,
            &sparses,
        );
    }
    for (cname, comp) in [
        ("Plain", RunCompression::Plain),
        ("LZ4", RunCompression::Lz4),
        ("Zstd(1)", RunCompression::Zstd(1)),
        ("Zstd(3)", RunCompression::Zstd(3)),
    ] {
        run_mode(
            &format!("Hybrid ANN 128-dim [{cname}]"),
            true,
            true,
            comp,
            &texts,
            &sparses,
        );
    }
}
