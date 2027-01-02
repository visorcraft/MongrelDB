//! Wave 3 regression & correctness gates for `mongreldb-core`:
//! - P2.1: Malkov-Yashunin HNSW diversity selection + directed outgoing-edge
//!   repair eliminating `<64`-node absorbing components at construction time.
//! - P2.2: Background lock-free index-generation compaction (merging base +
//!   deltas outside `handle.lock()`, atomic prefix-verified splice, and pin-tied
//!   reclamation of superseded `_idx/gen-*.idx` generation files across both
//!   plaintext and AES-256-GCM encrypted databases).
//! - P2.3: Historical delta-aware retrieval (exact changed-RowId window for
//!   Bitmap, Sparse, ANN, and ExactVector rerank with conservative fallback —
//!   strictly honoring Codex Trap 6.7 across RLS revocation, state/bitmap
//!   mutation, deletes, vector replacement/NULL, partial predicates, inserts,
//!   HLC watermarks, and overflow/truncate/compaction fallbacks).
//! - Transatlantic Finding #2: non-clustered (`clustered: false`)
//!   `ClusterReplica` `SIGKILL` WAL replay permitting duplicate `Op::Put(row_id)`
//!   while preserving fail-closed duplicate rejection on ordinary standalone WALs.
//! - Transatlantic Finding #3: clean `Database::close()` on `ClusterReplica`
//!   flushing committed memtable rows to `.sr` runs without relaxing user-write
//!   `ReadOnlyReplica` guards or writing during `OpenOptions::offline_validation`.

use mongreldb_core::catalog_cmds::{CatalogCommand, CatalogCommandRecord};
use mongreldb_core::database::StagedTxnWrite;
use mongreldb_core::index::hnsw::DenseHnsw;
use mongreldb_core::memtable::Row;
use mongreldb_core::query::{
    Condition, Fusion, NamedRetriever, Query, Rerank, Retriever, SearchRequest, VectorMetric,
};
use mongreldb_core::schema::{
    AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema,
    TypeId,
};
use mongreldb_core::security::{PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr};
use mongreldb_core::storage_mode::StorageMode;
use mongreldb_core::trace::{OpenProfile, QueryTrace};
use mongreldb_core::{
    CheckpointOptions, Database, Epoch, MongrelError, OpenOptions, Permission, RowId, Snapshot,
    Table, Value,
};
use mongreldb_types::hlc::HlcTimestamp;
use mongreldb_types::ids::{ClusterId, DatabaseId, NodeId};
use std::sync::{Arc, Barrier};
use tempfile::tempdir;

fn pk_flags() -> ColumnFlags {
    ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY)
}

fn encode_sparse(pairs: &[(u32, f32)]) -> Value {
    Value::Bytes(bincode::serialize(&pairs.to_vec()).unwrap())
}

fn unit_vec(dim: usize, hot: usize) -> Value {
    let mut v = vec![0.0f32; dim];
    v[hot % dim] = 1.0;
    Value::Embedding(v)
}

fn wave3_hybrid_schema(
    dim: u32,
    partial_ann: Option<&str>,
    partial_sparse: Option<&str>,
) -> Schema {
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
                name: "state".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "tenant".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "vec".into(),
                ty: TypeId::Embedding { dim },
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "sparse".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 6,
                name: "body".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 7,
                name: "active_flag".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "idx_state".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_tenant".into(),
                column_id: 3,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_vec".into(),
                column_id: 4,
                kind: IndexKind::Ann,
                predicate: partial_ann.map(str::to_string),
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        m: 16,
                        ef_construction: 64,
                        ef_search: 64,
                        quantization: AnnQuantization::Dense,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
            IndexDef {
                name: "idx_sparse".into(),
                column_id: 5,
                kind: IndexKind::Sparse,
                predicate: partial_sparse.map(str::to_string),
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "idx_body_fm".into(),
                column_id: 6,
                kind: IndexKind::FmIndex,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        clustered: false,
        colocation: vec![],
        constraints: Default::default(),
    }
}

fn make_row(
    id: i64,
    state: &[u8],
    tenant: &[u8],
    vec_val: Value,
    sparse: &[(u32, f32)],
    body: &[u8],
    active_flag: i64,
) -> Vec<(u16, Value)> {
    vec![
        (1, Value::Int64(id)),
        (2, Value::Bytes(state.to_vec())),
        (3, Value::Bytes(tenant.to_vec())),
        (4, vec_val),
        (5, encode_sparse(sparse)),
        (6, Value::Bytes(body.to_vec())),
        (
            7,
            if active_flag != 0 {
                Value::Int64(active_flag)
            } else {
                Value::Null
            },
        ),
    ]
}

fn cluster_kv_schema(clustered: bool) -> Schema {
    Schema {
        schema_id: 1,
        columns: vec![
            ColumnDef {
                id: 1,
                name: "seq_id".into(),
                ty: TypeId::Int64,
                flags: pk_flags(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 2,
                name: "tag".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "payload".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![IndexDef {
            name: "idx_tag".into(),
            column_id: 2,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        }],
        clustered,
        colocation: vec![],
        constraints: Default::default(),
    }
}

// ---------------------------------------------------------------------------
// P2.1: Malkov-Yashunin HNSW diversity selection + directed outgoing repair
// ---------------------------------------------------------------------------

#[test]
fn p2_1_dense_hnsw_eliminates_absorbing_components_across_duplicate_perturbed_and_multicluster() {
    // 1. Exact 33+33 orthogonal duplicates in 2D AND padded to 768D.
    for dim in [2usize, 768usize] {
        let mut h = DenseHnsw::new(dim, 16, 64);
        let mut va = vec![0.0f32; dim];
        va[0] = 1.0;
        let mut vb = vec![0.0f32; dim];
        vb[1] = 1.0;
        for i in 1..=33u64 {
            h.insert(va.clone(), RowId(i));
        }
        for i in 34..=66u64 {
            h.insert(vb.clone(), RowId(i));
        }
        assert!(
            h.layer0_strongly_connected(),
            "dim={dim}: 33+33 orthogonal graph must be strongly connected at layer 0"
        );
        assert_eq!(
            h.min_reachable_from_upper_layers(),
            66,
            "dim={dim}: every upper-layer descent node must reach all 66 layer-0 nodes"
        );
        assert!(h.max_adjacency_at(0) <= h.degree_limit_for_layer(0));
        let hits = h.search_with_context(&vb, 50, 50, None).unwrap();
        assert_eq!(
            hits.len(),
            50,
            "dim={dim}: direct HNSW search must escape group B and return all 50 hits"
        );
    }

    // 2. Slightly perturbed 40+40 orthogonal clusters (adversarial near-duplicates
    //    where raw distance can occlude an escape bridge without outgoing repair).
    {
        let mut h = DenseHnsw::new(4, 16, 64);
        for i in 1..=40u64 {
            h.insert(vec![1.0, (i as f32) * 1e-4, 0.0, 0.0], RowId(i));
        }
        for i in 41..=80u64 {
            h.insert(vec![((i - 40) as f32) * 1e-4, 1.0, 0.0, 0.0], RowId(i));
        }
        assert!(
            h.layer0_strongly_connected(),
            "perturbed 40+40 graph must be strongly connected at layer 0"
        );
        assert_eq!(h.min_reachable_from_upper_layers(), 80);
        assert!(h.max_adjacency_at(0) <= h.degree_limit_for_layer(0));
        let hits = h
            .search_with_context(&[0.0, 1.0, 0.0, 0.0], 64, 64, None)
            .unwrap();
        assert_eq!(hits.len(), 64);
    }

    // 3. 4 orthogonal clusters x 50 nodes = 200 nodes.
    {
        let mut h = DenseHnsw::new(4, 16, 64);
        for c in 0..4usize {
            for j in 0..50usize {
                let mut v = vec![0.0f32; 4];
                v[c] = 1.0;
                v[(c + 1) % 4] = (j as f32) * 1e-5;
                h.insert(v, RowId((c * 50 + j + 1) as u64));
            }
        }
        assert!(h.layer0_strongly_connected());
        assert_eq!(h.min_reachable_from_upper_layers(), 200);
        assert!(h.max_adjacency_at(0) <= h.degree_limit_for_layer(0));
        for c in 0..4usize {
            let mut q = vec![0.0f32; 4];
            q[c] = 1.0;
            let hits = h.search_with_context(&q, 120, 120, None).unwrap();
            assert_eq!(hits.len(), 120, "cluster {c} must reach >= 120 nodes");
        }
    }

    // 4. 500-node random 32-d corpus: strong connectivity + high recall + serde roundtrip.
    {
        let mut h = DenseHnsw::new(32, 16, 64);
        let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut next_f32 = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((state >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };
        let mut vecs = Vec::with_capacity(500);
        for i in 1..=500u64 {
            let v: Vec<f32> = (0..32).map(|_| next_f32()).collect();
            h.insert(v.clone(), RowId(i));
            vecs.push((RowId(i), v));
        }
        assert!(h.layer0_strongly_connected());
        assert_eq!(h.min_reachable_from_upper_layers(), 500);
        assert!(h.max_adjacency_at(0) <= h.degree_limit_for_layer(0));
        let bytes = bincode::serialize(&h).unwrap();
        let decoded: DenseHnsw = bincode::deserialize(&bytes).unwrap();
        assert!(decoded.layer0_strongly_connected());
        let q = &vecs[0].1;
        let hits = decoded.search(q, 10, 64);
        assert_eq!(hits[0].0, RowId(1));
    }
}

// ---------------------------------------------------------------------------
// P2.2: Background lock-free index-generation compaction + pin-tied file GC
// ---------------------------------------------------------------------------

#[test]
fn p2_2_background_lock_free_index_compaction_concurrent_rw_stale_abort_and_pin_tied_file_reclaim()
{
    for encrypted in [false, true] {
        let dir = tempdir().unwrap();
        let passphrase = "wave3-p22-compaction-strong-passphrase";
        let db = Arc::new(if encrypted {
            Database::create_encrypted(dir.path(), passphrase).unwrap()
        } else {
            Database::create(dir.path()).unwrap()
        });
        db.create_table("docs", wave3_hybrid_schema(8, None, None))
            .unwrap();
        let initial_rows: Vec<_> = (1..=60i64)
            .map(|i| {
                make_row(
                    i,
                    b"active",
                    b"alice",
                    unit_vec(8, i as usize),
                    &[(10 + (i as u32 % 5), 1.0), (100 + i as u32, 2.0)],
                    format!("base_corpus_doc_{i}_needle_common").as_bytes(),
                    1,
                )
            })
            .collect();
        db.bulk_load("docs", initial_rows).unwrap();
        db.checkpoint_with_options(CheckpointOptions::default())
            .unwrap();
        drop(db);

        // Reopen so FM & Sparse bases mount as lazy persisted v8 segments!
        let db = Arc::new(if encrypted {
            Database::open_encrypted(dir.path(), passphrase).unwrap()
        } else {
            Database::open(dir.path()).unwrap()
        });
        let handle = db.table("docs").unwrap();
        let tid = handle.read().table_id();
        let idx_dir = dir.path().join("tables").join(tid.to_string()).join("_idx");

        // Create 4 distinct sealed frozen delta layers on top of persisted base
        // (write -> read_generation seals active -> repeat).
        for step in 1..=4i64 {
            let id = 1000 + step;
            db.transaction(|txn| {
                txn.put(
                    "docs",
                    make_row(
                        id,
                        b"active",
                        b"alice",
                        unit_vec(8, step as usize),
                        &[(10, 1.5), (500 + step as u32, 3.0)],
                        format!("delta_layer_{step}_needle_common").as_bytes(),
                        1,
                    ),
                )?;
                Ok(())
            })
            .unwrap();
            let _ = handle.read_generation_with_context(None).unwrap();
        }
        assert_eq!(
            handle.read().fm_persisted_layer_count(6),
            1,
            "persisted FM base must stay intact across foreground seals"
        );

        // 1. Deterministic `before_swap` barrier proving:
        //    (a) foreground readers AND writers execute UNBLOCKED during Phase B,
        //    (b) concurrent second `compact_index_generations()` returns `already_in_flight`,
        //    (c) a new delta committed & sealed during Phase B is preserved by atomic
        //        prefix splice (NOT lost!),
        //    (d) persisted FM + Sparse stay persisted via `_idx/gen-*.idx` (zero RAM de-persistence!).
        let entered_barrier = Arc::new(Barrier::new(2));
        let proceed_barrier = Arc::new(Barrier::new(2));
        let h_bg = handle.clone();
        let b_ent = Arc::clone(&entered_barrier);
        let b_pro = Arc::clone(&proceed_barrier);
        let bg = std::thread::spawn(move || {
            h_bg.compact_index_generations_controlled(None, || {
                b_ent.wait();
                b_pro.wait();
                Ok(())
            })
        });

        // Wait until background compaction has finished Phase B and is parked
        // OUTSIDE `handle.lock()`.
        entered_barrier.wait();

        // (a) Concurrent second compaction must immediately report `already_in_flight`.
        let dup = handle.compact_index_generations().unwrap();
        assert!(dup.already_in_flight);
        assert!(!dup.compacted);

        // (b) Concurrent reader & concurrent writer MUST succeed with zero deadlock!
        let (rg_during, snap_during) = handle.read_generation_with_context(None).unwrap();
        assert_eq!(rg_during.visible_rows(snap_during).unwrap().len(), 64);
        drop(rg_during);

        db.transaction(|txn| {
            txn.put(
                "docs",
                make_row(
                    2001,
                    b"active",
                    b"alice",
                    unit_vec(8, 7),
                    &[(10, 2.0), (999, 5.0)],
                    b"concurrent_writer_during_phase_b_needle_common",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();
        // Seal that new concurrent delta as a suffix layer AFTER the captured prefix!
        let _ = handle.read_generation_with_context(None).unwrap();

        // Release Phase C!
        proceed_barrier.wait();
        let outcome1 = bg.join().unwrap().unwrap();
        assert!(
            outcome1.compacted,
            "encrypted={encrypted}: first compaction must splice prefix cleanly"
        );
        assert!(outcome1.fm_compacted >= 1);
        assert!(outcome1.sparse_compacted >= 1);
        assert!(outcome1.ann_compacted >= 1);
        let gen_file_1 = outcome1
            .persisted_generation_file
            .clone()
            .expect("persisted FM/Sparse base must compact into a fresh _idx/gen-*.idx file");
        // P2-03: verify gen filename carries a unique 16-hex-char random nonce.
        assert!(
            gen_file_1.starts_with("gen-")
                && gen_file_1.ends_with(".idx")
                && gen_file_1.matches('-').count() == 2,
            "generation filename must include a random restart-safe nonce, got {gen_file_1}"
        );
        let gen_path_1 = idx_dir.join(&gen_file_1);
        assert!(gen_path_1.exists(), "gen-1 file must exist on disk");
        assert_eq!(
            handle.read().fm_persisted_layer_count(6),
            1,
            "compacted FM base must remain lazily persisted (zero RAM de-persistence)"
        );

        // Verify ALL rows (60 base + 4 pre-compaction deltas + 1 concurrent Phase-B delta = 65)
        // are queryable via FM, Sparse, Bitmap, and ANN!
        let fm_hits = handle
            .lock()
            .query(&Query {
                conditions: vec![Condition::FmContains {
                    column_id: 6,
                    pattern: b"needle_common".to_vec(),
                }],
                limit: None,
                offset: 0,
            })
            .unwrap();
        assert_eq!(fm_hits.len(), 65);
        let fm_concurrent = handle
            .lock()
            .query(&Query {
                conditions: vec![Condition::FmContains {
                    column_id: 6,
                    pattern: b"concurrent_writer_during_phase_b".to_vec(),
                }],
                limit: None,
                offset: 0,
            })
            .unwrap();
        assert_eq!(fm_concurrent.len(), 1);

        // 2. Pin-tied reclamation of superseded `_idx/gen-1.idx`:
        //    Pin a `TableReadGeneration` referencing `gen-1.idx`, add another
        //    sealed delta, compact again into `gen-2.idx`, run `db.gc()`:
        //    - While the pre-compaction `TableReadGeneration` is held, `gen-1.idx`
        //      MUST remain on disk and stay readable!
        //    - Once the `TableReadGeneration` drops, `db.gc()` MUST unlink `gen-1.idx`!
        let (pinned_gen1, pinned_snap1) = handle.read_generation_with_context(None).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                make_row(
                    2002,
                    b"active",
                    b"alice",
                    unit_vec(8, 3),
                    &[(10, 2.5), (998, 4.0)],
                    b"post_gen1_delta_needle_common",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();
        let _ = handle.read_generation_with_context(None).unwrap();

        let outcome2 = db.compact_index_generations("docs").unwrap();
        assert!(outcome2.compacted);
        let gen_file_2 = outcome2
            .persisted_generation_file
            .clone()
            .expect("second compaction must publish gen-2.idx");
        assert_ne!(gen_file_1, gen_file_2);
        assert!(idx_dir.join(&gen_file_2).exists());

        // `db.gc()` MUST NOT delete `gen-1.idx` while `pinned_gen1` is held!
        let _ = db.gc().unwrap();
        assert!(
            gen_path_1.exists(),
            "encrypted={encrypted}: gc() must NOT unlink retired {gen_file_1} while pre-compaction TableReadGeneration is live"
        );
        // Pinned reader still reads from `gen-1.idx` cleanly!
        let pinned_hits = pinned_gen1
            .retrieve_at_with_candidate_authorization_on_generation(
                &Retriever::Sparse {
                    column_id: 5,
                    query: vec![(10, 1.0)],
                    k: 10,
                },
                pinned_snap1,
                None,
                None,
            )
            .unwrap();
        assert_eq!(pinned_hits.len(), 10);

        // Drop `pinned_gen1`: `db.gc()` MUST immediately reclaim `gen-1.idx`
        // EVEN WITHOUT any subsequent write (proving `self.published` and
        // `scored_gen_cache` dropped all `Arc<SectionFile>` refs on Phase C!).
        drop(pinned_gen1);
        let reaped = db.gc().unwrap();
        assert!(reaped >= 1);
        assert!(
            !gen_path_1.exists(),
            "encrypted={encrypted}: gc() must reclaim retired {gen_file_1} once TableReadGeneration pin drops"
        );
        assert!(
            idx_dir.join(&gen_file_2).exists(),
            "active {gen_file_2} must stay intact"
        );
        // Advance 1 epoch to verify further writes stay clean after gen-1 reap.
        db.transaction(|txn| {
            txn.put(
                "docs",
                make_row(
                    2003,
                    b"active",
                    b"alice",
                    unit_vec(8, 2),
                    &[(10, 1.0)],
                    b"advance_epoch_for_gc",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();

        // 3. Stale-generation abort: if `rebuild_indexes()` runs during Phase B,
        //    Phase C MUST abort cleanly (`aborted_stale_generation == true`) AND
        //    delete its unused `_idx/gen-*.idx` file!
        let _ = handle.read_generation_with_context(None).unwrap();
        let b1 = Arc::new(Barrier::new(2));
        let b2 = Arc::new(Barrier::new(2));
        let h_stale = handle.clone();
        let b1_c = Arc::clone(&b1);
        let b2_c = Arc::clone(&b2);
        let stale_bg = std::thread::spawn(move || {
            h_stale.compact_index_generations_controlled(None, || {
                b1_c.wait();
                b2_c.wait();
                Ok(())
            })
        });
        b1.wait();
        handle.lock().rebuild_indexes().unwrap();
        b2.wait();
        let stale_outcome = stale_bg.join().unwrap().unwrap();
        assert!(stale_outcome.aborted_stale_generation);
        assert!(!stale_outcome.compacted);
        assert!(stale_outcome.persisted_generation_file.is_none());

        // 4. Crash-recovery sweep: drop BOTH a stray `_idx/gen-999999.idx` AND
        //    an interrupted atomic-write `_idx/.gen-999999.idx.tmp-4242-deadbeef01234567`
        //    file on disk, close & reopen -> reopen sweeps BOTH without
        //    touching `_idx/global.idx` or losing any row!
        let stray = idx_dir.join("gen-999999.idx");
        let stray_tmp = idx_dir.join(".gen-999999.idx.tmp-4242-deadbeef01234567");
        std::fs::write(&stray, b"stray-crash-gen").unwrap();
        std::fs::write(&stray_tmp, b"stray-crash-tmp").unwrap();
        assert!(stray.exists() && stray_tmp.exists());
        drop(handle);
        drop(db);
        let reopened = if encrypted {
            Database::open_encrypted(dir.path(), passphrase).unwrap()
        } else {
            Database::open(dir.path()).unwrap()
        };
        assert!(
            !stray.exists(),
            "writable reopen must sweep stray _idx/gen-*.idx files"
        );
        assert!(
            !stray_tmp.exists(),
            "writable reopen must sweep interrupted _idx/.gen-*.idx.tmp-* files (P2-02)"
        );
        assert_eq!(reopened.table("docs").unwrap().read().count(), 67);
        drop(reopened);

        // 5. Read-only / offline-validation fail-closed guard on P2.2:
        //    `compact_index_generations()` on a read-only open MUST fail closed
        //    with `ReadOnly` / `ReadOnlyReplica` and NEVER write `_idx/gen-*.idx`.
        if !encrypted {
            let ro = Database::open_with_options(
                dir.path(),
                OpenOptions::default().with_offline_validation(true),
            )
            .unwrap();
            let ro_err = ro.compact_index_generations("docs").unwrap_err();
            assert!(
                matches!(ro_err, MongrelError::ReadOnlyReplica),
                "expected ReadOnlyReplica rejection on offline_validation compaction, got {ro_err:?}"
            );
            ro.close().unwrap();
        }
    }
}

// ---------------------------------------------------------------------------
// P2.3: Historical delta-aware retrieval (Codex Trap 6.7 full matrix!)
// ---------------------------------------------------------------------------

#[test]
fn p2_3_historical_delta_aware_retrieval_strict_codex_trap_6_7_parity() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("memories", wave3_hybrid_schema(4, None, None))
        .unwrap();

    // Seed 20 initial rows at snapshot S0:
    // - Row 1: state="active", tenant="alice", vec=[1,0,0,0] (nearest to q=[1,0,0,0]), sparse=[(1,10.0)]
    // - Row 2: state="active", tenant="alice", vec=[0.9,0.435,0,0], sparse=[(1,8.0)]
    // - Row 3: state="active", tenant="alice", vec=[0.8,0.6,0,0], sparse=[(1,6.0)]
    // - Row 4: state="active", tenant="alice", vec=[0.7,0.714,0,0], sparse=[(1,5.0)]
    // - Row 5: state="superseded", tenant="alice", vec=[0.99,0.1,0,0], sparse=[(1,12.0)]
    // - Row 6..=20: state="active", tenant="alice", vec=[0,1,0,0], sparse=[(1,1.0)]
    let mut seed = vec![
        make_row(
            1,
            b"active",
            b"alice",
            Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
            &[(1, 10.0)],
            b"r1",
            1,
        ),
        make_row(
            2,
            b"active",
            b"alice",
            Value::Embedding(vec![0.9, 0.43589, 0.0, 0.0]),
            &[(1, 8.0)],
            b"r2",
            1,
        ),
        make_row(
            3,
            b"active",
            b"alice",
            Value::Embedding(vec![0.8, 0.6, 0.0, 0.0]),
            &[(1, 6.0)],
            b"r3",
            1,
        ),
        make_row(
            4,
            b"active",
            b"alice",
            Value::Embedding(vec![0.7, 0.71414, 0.0, 0.0]),
            &[(1, 5.0)],
            b"r4",
            1,
        ),
        make_row(
            5,
            b"superseded",
            b"alice",
            Value::Embedding(vec![0.99, 0.141, 0.0, 0.0]),
            &[(1, 12.0)],
            b"r5",
            1,
        ),
    ];
    for i in 6..=20i64 {
        seed.push(make_row(
            i,
            b"active",
            b"alice",
            Value::Embedding(vec![0.0, 1.0, 0.0, 0.0]),
            &[(1, 1.0)],
            format!("r{i}").as_bytes(),
            1,
        ));
    }
    db.transaction(|txn| {
        for r in seed {
            txn.put("memories", r)?;
        }
        Ok(())
    })
    .unwrap();

    // Configure RLS policy: principal "alice" can ONLY see rows where tenant (col 3) == current_user.
    let sec = SecurityCatalog {
        rls_tables: vec!["memories".into()],
        policies: vec![RowPolicy {
            name: "tenant_iso".into(),
            table: "memories".into(),
            command: PolicyCommand::Select,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 3 }),
            with_check: None,
        }],
        masks: Vec::new(),
    };
    let alice = mongreldb_core::auth::Principal {
        user_id: 1,
        username: "alice".into(),
        roles: vec![],
        permissions: vec![Permission::Select {
            table: "memories".into(),
        }],
        is_admin: false,
        created_epoch: 0,
    };

    // Pin historical snapshot S0 (BOTH epoch-only AND HLC-authoritative!).
    let handle = db.table("memories").unwrap();
    let snap_s0 = handle.read().snapshot();
    let snap_s0_epoch_only = Snapshot::at(snap_s0.epoch);

    // Reference results AT S0 BEFORE any post-S0 mutations!
    let hybrid_req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Bytes(b"active".to_vec()).encode_key(),
        }],
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.0, 0.0, 0.0],
                    k: 4,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 4,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            weight: 1.0,
            candidate_limit: 8,
        }),
        projection: Some(vec![1]),
        limit: 4,
    };

    let auth_ctx = mongreldb_core::security::CandidateAuthorization {
        security: &sec,
        principal: &alice,
        table: "memories",
    };
    let expected_s0: Vec<i64> = handle
        .lock()
        .search_at_with_candidate_authorization_and_context(
            &hybrid_req,
            snap_s0,
            Some(&auth_ctx),
            None,
        )
        .unwrap()
        .into_iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(v) => v,
            _ => panic!("expected Int64 id"),
        })
        .collect();
    assert_eq!(expected_s0, vec![1, 2, 3, 4]);

    // NOW apply ALL Codex Trap 6.7 mutations AFTER S0:
    // (a) Row 1 (nearest ANN + top Sparse): DELETED after S0!
    // (b) Row 2: RLS tenant changed "alice" -> "bob" (revoked after S0, STILL visible to alice at S0!).
    // (c) Row 3: bitmap state changed "active" -> "superseded" AND vector replaced with orthogonal [0,0,1,0]!
    // (d) Row 4: vector replaced with NULL AND sparse zeroed!
    // (e) Row 5: bitmap state changed "superseded" -> "active" (must NOT appear at S0!).
    // (f) Row 21: brand-new perfect-match row inserted after S0 (must NOT leak at S0!).
    // (g) Row 6: RLS tenant was "bob" at S0? Add row 22 with tenant="bob" mutated to "alice" — test via row 6 -> bob, row 5 -> active!
    let r1_id = handle
        .lock()
        .query(&Query {
            conditions: vec![Condition::Pk(Value::Int64(1).encode_key())],
            limit: Some(1),
            offset: 0,
        })
        .unwrap()[0]
        .row_id;
    db.transaction(|txn| {
        // Delete row 1 (PK=1).
        txn.delete("memories", r1_id)?;
        // Supersede/update rows 2, 3, 4, 5 via PK upsert.
        txn.put(
            "memories",
            make_row(
                2,
                b"active",
                b"bob",
                Value::Embedding(vec![0.9, 0.43589, 0.0, 0.0]),
                &[(1, 8.0)],
                b"r2_revoked",
                1,
            ),
        )?;
        txn.put(
            "memories",
            make_row(
                3,
                b"superseded",
                b"alice",
                Value::Embedding(vec![0.0, 0.0, 1.0, 0.0]),
                &[(1, 0.1)],
                b"r3_replaced",
                0,
            ),
        )?;
        txn.put(
            "memories",
            make_row(
                4,
                b"active",
                b"alice",
                Value::Null,
                &[(99, 1.0)],
                b"r4_null",
                1,
            ),
        )?;
        txn.put(
            "memories",
            make_row(
                5,
                b"active",
                b"alice",
                Value::Embedding(vec![0.99, 0.141, 0.0, 0.0]),
                &[(1, 12.0)],
                b"r5_activated",
                1,
            ),
        )?;
        // Brand-new perfect match after S0.
        txn.put(
            "memories",
            make_row(
                21,
                b"active",
                b"alice",
                Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                &[(1, 100.0)],
                b"r21_future",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();

    // Verify historical search at BOTH HLC `snap_s0` AND epoch-only `snap_s0_epoch_only`:
    // MUST match `expected_s0 == [1, 2, 3, 4]` identically AND use delta-aware paths!
    for snap in [snap_s0, snap_s0_epoch_only] {
        let (hits, trace) = QueryTrace::capture(|| {
            handle
                .lock()
                .search_at_with_candidate_authorization_and_context(
                    &hybrid_req,
                    snap,
                    Some(&auth_ctx),
                    None,
                )
                .unwrap()
        });
        let got: Vec<i64> = hits
            .into_iter()
            .map(|h| match h.cells[0].1 {
                Value::Int64(v) => v,
                _ => panic!("expected Int64 id"),
            })
            .collect();
        assert_eq!(
            got, expected_s0,
            "Codex Trap 6.7 violation at historical snapshot {snap:?}: got {got:?}, expected {expected_s0:?}"
        );
        assert!(trace.ann_historical_fallback_used);
        assert!(trace.sparse_historical_fallback_used);
        assert!(
            trace.historical_delta_bitmap_used,
            "historical bitmap filter must use delta-aware path"
        );
        assert!(
            trace.historical_delta_sparse_used,
            "historical Sparse must use delta-aware path"
        );
        assert!(
            trace.historical_delta_ann_used,
            "historical ANN must use delta-aware path"
        );
        assert!(
            trace.ann_visible_vectors_gathered <= trace.historical_delta_changed_rows,
            "exact-subset historical ANN must gather ONLY changed rows ({}), gathered {}",
            trace.historical_delta_changed_rows,
            trace.ann_visible_vectors_gathered
        );
        assert!(
            trace.exact_vector_ann_reused > 0
                || trace.exact_vector_storage_gathered <= trace.historical_delta_changed_rows,
            "ExactVector rerank must gather only changed rows"
        );
    }

    // Current snapshot MUST see the new world: Row 21 (top), Row 5 (now active),
    // and ZERO rows 1 (deleted), 2 (bob), 3 (superseded)!
    let cur_snap = handle.read().snapshot();
    let cur_ids: Vec<i64> = handle
        .lock()
        .search_at_with_candidate_authorization_and_context(
            &hybrid_req,
            cur_snap,
            Some(&auth_ctx),
            None,
        )
        .unwrap()
        .into_iter()
        .map(|h| match h.cells[0].1 {
            Value::Int64(v) => v,
            _ => panic!("expected Int64 id"),
        })
        .collect();
    assert_eq!(&cur_ids[..2], &[21, 5]);
    assert!(!cur_ids.contains(&1));
    assert!(!cur_ids.contains(&2));
    assert!(!cur_ids.contains(&3));

    // Partial-predicate mutation parity (leaving & entering partial Sparse/ANN):
    {
        let pdir = tempdir().unwrap();
        let pdb = Database::create(pdir.path()).unwrap();
        pdb.create_table(
            "part",
            wave3_hybrid_schema(
                4,
                Some("active_flag IS NOT NULL"),
                Some("active_flag IS NOT NULL"),
            ),
        )
        .unwrap();
        pdb.transaction(|txn| {
            txn.put(
                "part",
                make_row(
                    1,
                    b"ok",
                    b"a",
                    Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                    &[(1, 10.0)],
                    b"p1",
                    1,
                ),
            )?;
            txn.put(
                "part",
                make_row(
                    2,
                    b"ok",
                    b"a",
                    Value::Embedding(vec![0.9, 0.1, 0.0, 0.0]),
                    &[(1, 20.0)],
                    b"p2",
                    0,
                ),
            )?;
            Ok(())
        })
        .unwrap();
        let ph = pdb.table("part").unwrap();
        let p1_rid = ph
            .lock()
            .query(&Query {
                conditions: vec![Condition::Pk(Value::Int64(1).encode_key())],
                limit: Some(1),
                offset: 0,
            })
            .unwrap()[0]
            .row_id;
        let ps0 = ph.read().snapshot();
        // Flip active_flag: row 1 leaves partial index (1 -> 0), row 2 enters (0 -> 1).
        pdb.transaction(|txn| {
            txn.put(
                "part",
                make_row(
                    1,
                    b"ok",
                    b"a",
                    Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                    &[(1, 10.0)],
                    b"p1",
                    0,
                ),
            )?;
            txn.put(
                "part",
                make_row(
                    2,
                    b"ok",
                    b"a",
                    Value::Embedding(vec![0.9, 0.1, 0.0, 0.0]),
                    &[(1, 20.0)],
                    b"p2",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();
        let sp_hits = ph
            .lock()
            .retrieve_at(
                &Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 5,
                },
                ps0,
                None,
            )
            .unwrap();
        assert_eq!(sp_hits.len(), 1);
        assert_eq!(sp_hits[0].row_id, p1_rid);
        let ann_hits = ph
            .lock()
            .retrieve_at(
                &Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.0, 0.0, 0.0],
                    k: 5,
                },
                ps0,
                None,
            )
            .unwrap();
        assert_eq!(ann_hits.len(), 1);
        assert_eq!(ann_hits[0].row_id, p1_rid);
    }
}

#[test]
fn p2_3_broad_table_historical_delta_bounds_gathered_vectors_and_overflow_falls_back_cleanly() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = wave3_hybrid_schema(4, None, None);
    for idx in &mut schema.indexes {
        if idx.kind == IndexKind::Ann {
            idx.options.ann = Some(AnnOptions {
                m: 8,
                ef_construction: 16,
                ef_search: 16,
                quantization: AnnQuantization::Dense,
                ..AnnOptions::default()
            });
        }
    }
    db.create_table("broad", schema).unwrap();

    // 9,000 rows (> ANN_FILTERED_EXACT_WIDE_CANDIDATES = 8,192) to trigger
    // broad historical delta HNSW + exact changed-row merge!
    let mut rows = Vec::with_capacity(9_000);
    rows.push(make_row(
        1,
        b"active",
        b"t",
        Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
        &[(1, 50.0)],
        b"best",
        1,
    ));
    for i in 2..=9_000i64 {
        rows.push(make_row(
            i,
            b"active",
            b"t",
            Value::Embedding(vec![0.0, 1.0, (i as f32) * 1e-5, 0.0]),
            &[(1, 1.0)],
            b"bg",
            1,
        ));
    }
    db.bulk_load("broad", rows).unwrap();
    let handle = db.table("broad").unwrap();
    handle.lock().ensure_indexes_complete().unwrap();
    let snap0 = handle.read().snapshot();

    // Mutate ONLY 1 row (rank-reversing row 1 to orthogonal + inserting row 9001).
    db.transaction(|txn| {
        txn.put(
            "broad",
            make_row(
                1,
                b"active",
                b"t",
                Value::Embedding(vec![0.0, 0.0, 0.0, 1.0]),
                &[(1, 0.01)],
                b"demoted",
                1,
            ),
        )?;
        txn.put(
            "broad",
            make_row(
                9001,
                b"active",
                b"t",
                Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                &[(1, 99.0)],
                b"future_winner",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();

    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Bytes(b"active".to_vec()).encode_key(),
        }],
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.0, 0.0, 0.0],
                    k: 5,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 5,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            weight: 1.0,
            candidate_limit: 10,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };

    let (hits, trace) = QueryTrace::capture(|| {
        handle
            .lock()
            .search_at_with_candidate_authorization_and_context(&req, snap0, None, None)
            .unwrap()
    });
    assert_eq!(hits.len(), 5);
    assert_eq!(
        hits[0].cells[0].1,
        Value::Int64(1),
        "rank-reversed row 1 must STILL win #1 at snap0 via changed-RowId exact preimage"
    );
    assert!(
        hits.iter().all(|h| h.cells[0].1 != Value::Int64(9001)),
        "post-snap0 row 9001 must NEVER leak at snap0"
    );
    assert!(trace.historical_delta_bitmap_used);
    assert!(trace.historical_delta_sparse_used);
    assert!(trace.historical_delta_ann_used);
    assert!(
        trace.ann_visible_vectors_gathered <= 4,
        "broad historical delta ANN must gather ONLY changed rows (<= 4), not 9,000! got {}",
        trace.ann_visible_vectors_gathered
    );
    assert!(
        trace.exact_vector_ann_reused >= 4,
        "ExactVector rerank must reuse DenseHnsw vectors for unchanged candidates"
    );

    // Overflow (> 4,096 changed rows): must conservatively fall back to full
    // historical path (`historical_delta_bitmap_used == false`) with exact parity!
    db.transaction(|txn| {
        for i in 10_000..14_500i64 {
            txn.put(
                "broad",
                make_row(
                    i,
                    b"active",
                    b"t",
                    Value::Embedding(vec![0.0, 0.0, 1.0, 0.0]),
                    &[(1, 0.5)],
                    b"overflow",
                    1,
                ),
            )?;
        }
        Ok(())
    })
    .unwrap();
    let (ov_hits, ov_trace) = QueryTrace::capture(|| {
        handle
            .lock()
            .search_at_with_candidate_authorization_and_context(&req, snap0, None, None)
            .unwrap()
    });
    assert_eq!(ov_hits.len(), 5);
    assert_eq!(ov_hits[0].cells[0].1, Value::Int64(1));
    assert!(
        !ov_trace.historical_delta_bitmap_used && !ov_trace.historical_delta_ann_used,
        "overflowing the 4,096-row delta window must fall back cleanly to conservative scan"
    );
}

// ---------------------------------------------------------------------------
// Transatlantic Finding #2 & #3: Non-clustered ClusterReplica SIGKILL replay
// and clean Database::close() flush
// ---------------------------------------------------------------------------

#[test]
fn transatlantic_finding_2_nonclustered_cluster_replica_sigkill_duplicate_rowid_wal_replay() {
    let dir = tempdir().unwrap();
    let cluster_id = ClusterId::from_bytes([42; 16]);
    let node_id = NodeId::from_bytes([1; 16]);
    let database_id = DatabaseId::from_bytes([7; 16]);
    let mode = StorageMode::ClusterReplica {
        cluster_id,
        node_id,
        database_id,
    };
    let db =
        Database::create_cluster_replica(dir.path(), cluster_id, node_id, database_id).unwrap();
    let schema = cluster_kv_schema(false); // non-clustered (`clustered: false`)!
    let cat = db.catalog_snapshot();
    let create_rec = CatalogCommandRecord::next(
        &cat,
        CatalogCommand::CreateTable {
            name: "soak_kv".into(),
            schema: schema.clone(),
            created_epoch: 1,
        },
    );
    db.apply_replicated_catalog_command(&create_rec).unwrap();
    let tid = db.table("soak_kv").unwrap().read().table_id();

    // Apply Raft entry `seq_id = 1405` with explicit `RowId(1405)`.
    let mut row_v1 = Row::new(RowId(1405), Epoch(0));
    row_v1.columns.insert(1, Value::Int64(1405));
    row_v1.columns.insert(2, Value::Bytes(b"batch_a".to_vec()));
    row_v1
        .columns
        .insert(3, Value::Bytes(b"payload_v1".to_vec()));
    let staged_v1 = vec![StagedTxnWrite::Put {
        table_id: tid,
        rows: bincode::serialize(&vec![row_v1]).unwrap(),
    }
    .encode()
    .unwrap()];
    let ts1 = HlcTimestamp {
        physical_micros: 1_700_000_000_000_000,
        logical: 1,
        node_tiebreaker: 1,
    };
    assert!(db.apply_staged_txn_writes(1405, &staged_v1, ts1).unwrap());

    // Simulate SIGKILL (drop WITHOUT calling `Database::close()`, leaving WAL
    // unflushed and Raft state-machine checkpoint behind entry 1405).
    drop(db);

    // Restart #1: open ClusterReplica, recover RowId(1405) from WAL, THEN
    // replay the SAME RowId(1405) (both idempotent replay AND an upsert v2!)
    // via `apply_staged_txn_writes`, then SIGKILL again (drop without close)!
    {
        let db1 = Database::open_cluster_replica(dir.path(), &mode).unwrap();
        assert_eq!(db1.table("soak_kv").unwrap().read().count(), 1);
        assert!(db1
            .apply_staged_txn_writes(
                1405,
                &staged_v1,
                HlcTimestamp {
                    physical_micros: 1_700_000_000_000_001,
                    logical: 1,
                    node_tiebreaker: 1,
                }
            )
            .unwrap());
        let mut row_v2 = Row::new(RowId(1405), Epoch(0));
        row_v2.columns.insert(1, Value::Int64(1405));
        row_v2.columns.insert(2, Value::Bytes(b"batch_b".to_vec()));
        row_v2
            .columns
            .insert(3, Value::Bytes(b"payload_v2".to_vec()));
        let staged_v2 = vec![StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![row_v2]).unwrap(),
        }
        .encode()
        .unwrap()];
        assert!(db1
            .apply_staged_txn_writes(
                1406,
                &staged_v2,
                HlcTimestamp {
                    physical_micros: 1_700_000_000_000_002,
                    logical: 1,
                    node_tiebreaker: 1,
                }
            )
            .unwrap());
        // Drop without close() so all 3 `Op::Put(RowId(1405))` records remain
        // un-flushed in the shared WAL!
    }

    // Restart #2: previously FAILED with:
    // `CorruptWal("committed WAL repeats recovered row id 1405 for table 0")`.
    // Must now recover cleanly with exact winning row `payload_v2`!
    {
        let db2 = Database::open_cluster_replica(dir.path(), &mode).unwrap();
        let h = db2.table("soak_kv").unwrap();
        assert_eq!(h.read().count(), 1);
        let rows = h.lock().query(&Query::default()).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].row_id, RowId(1405));
        assert_eq!(
            rows[0].columns.get(&2),
            Some(&Value::Bytes(b"batch_b".to_vec()))
        );
        assert_eq!(
            rows[0].columns.get(&3),
            Some(&Value::Bytes(b"payload_v2".to_vec()))
        );
        // Bitmap query must NOT return stale `batch_a`!
        let stale_hits = h
            .lock()
            .query(&Query {
                conditions: vec![Condition::BitmapEq {
                    column_id: 2,
                    value: Value::Bytes(b"batch_a".to_vec()).encode_key(),
                }],
                limit: None,
                offset: 0,
            })
            .unwrap();
        assert!(stale_hits.is_empty());
    }

    // Offline validation opening the same crashed ClusterReplica root must ALSO
    // succeed cleanly (and NOT modify files on close!).
    {
        let opts = OpenOptions::default().with_offline_validation(true);
        let offline = Database::open_with_options(dir.path(), opts).unwrap();
        assert_eq!(offline.table("soak_kv").unwrap().read().count(), 1);
        offline.close().unwrap();
    }
}

#[test]
fn transatlantic_finding_3_cluster_replica_clean_close_flushes_memtable_and_preserves_readonly_guard(
) {
    for clustered in [false, true] {
        let dir = tempdir().unwrap();
        let cluster_id = ClusterId::from_bytes([99; 16]);
        let node_id = NodeId::from_bytes([2; 16]);
        let database_id = DatabaseId::from_bytes([3; 16]);
        let mode = StorageMode::ClusterReplica {
            cluster_id,
            node_id,
            database_id,
        };
        let db =
            Database::create_cluster_replica(dir.path(), cluster_id, node_id, database_id).unwrap();
        let schema = cluster_kv_schema(clustered);
        let cat = db.catalog_snapshot();
        let create_rec = CatalogCommandRecord::next(
            &cat,
            CatalogCommand::CreateTable {
                name: "soak_kv".into(),
                schema,
                created_epoch: 1,
            },
        );
        db.apply_replicated_catalog_command(&create_rec).unwrap();
        let tid = db.table("soak_kv").unwrap().read().table_id();

        for i in 1..=25i64 {
            let mut row = Row::new(RowId(i as u64), Epoch(0));
            row.columns.insert(1, Value::Int64(i));
            row.columns.insert(2, Value::Bytes(b"live".to_vec()));
            row.columns
                .insert(3, Value::Bytes(format!("val_{i}").into_bytes()));
            let staged = vec![StagedTxnWrite::Put {
                table_id: tid,
                rows: bincode::serialize(&vec![row]).unwrap(),
            }
            .encode()
            .unwrap()];
            db.apply_staged_txn_writes(
                i as u64,
                &staged,
                HlcTimestamp {
                    physical_micros: 1_700_000_000_000_000 + i as u64,
                    logical: 0,
                    node_tiebreaker: 2,
                },
            )
            .unwrap();
        }

        let handle = db.table("soak_kv").unwrap();
        assert_eq!(handle.read().memtable_len(), 25);

        // Security invariant: user writes and direct user flushes MUST STILL
        // fail closed with `ReadOnlyReplica` on `ClusterReplica`!
        assert!(matches!(
            db.transaction(|txn| {
                txn.put(
                    "soak_kv",
                    vec![
                        (1, Value::Int64(999)),
                        (2, Value::Bytes(b"bad".to_vec())),
                        (3, Value::Bytes(b"bad".to_vec())),
                    ],
                )?;
                Ok(())
            }),
            Err(MongrelError::ReadOnlyReplica)
        ));
        assert!(matches!(
            handle.lock().force_flush(),
            Err(MongrelError::ReadOnlyReplica)
        ));
        assert!(matches!(
            handle.lock().close(),
            Err(MongrelError::ReadOnlyReplica)
        ));

        // Clean `Database::close()` MUST flush the committed memtable to an
        // immutable `.sr` run, advance `flushed_epoch`, and succeed cleanly!
        drop(handle);
        db.close().unwrap();
        drop(db);

        let runs_dir = dir
            .path()
            .join("tables")
            .join(tid.to_string())
            .join("_runs");
        let sr_count = std::fs::read_dir(&runs_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("sr"))
            .count();
        assert!(
            sr_count >= 1,
            "clustered={clustered}: Database::close() on ClusterReplica must flush memtable to >= 1 .sr run"
        );

        // Reopen: memtable MUST be empty (all 25 rows served directly from `.sr`
        // run with zero WAL replay needed!) and all 25 rows intact.
        let reopened = Database::open_cluster_replica(dir.path(), &mode).unwrap();
        let h2 = reopened.table("soak_kv").unwrap();
        assert_eq!(
            h2.read().memtable_len(),
            0,
            "clustered={clustered}: reopened ClusterReplica after clean close must have 0 memtable rows"
        );
        assert_eq!(h2.read().count(), 25);
        assert_eq!(h2.lock().query(&Query::default()).unwrap().len(), 25);
    }

    // Verify `OpenOptions::offline_validation` close NEVER writes `.sr` files!
    {
        let dir = tempdir().unwrap();
        let cluster_id = ClusterId::from_bytes([77; 16]);
        let node_id = NodeId::from_bytes([3; 16]);
        let database_id = DatabaseId::from_bytes([4; 16]);
        let db =
            Database::create_cluster_replica(dir.path(), cluster_id, node_id, database_id).unwrap();
        let cat = db.catalog_snapshot();
        let create_rec = CatalogCommandRecord::next(
            &cat,
            CatalogCommand::CreateTable {
                name: "ro_check".into(),
                schema: cluster_kv_schema(false),
                created_epoch: 1,
            },
        );
        db.apply_replicated_catalog_command(&create_rec).unwrap();
        let tid = db.table("ro_check").unwrap().read().table_id();
        let mut row = Row::new(RowId(1), Epoch(0));
        row.columns.insert(1, Value::Int64(1));
        row.columns.insert(2, Value::Bytes(b"k".to_vec()));
        row.columns.insert(3, Value::Bytes(b"v".to_vec()));
        let staged = vec![StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&vec![row]).unwrap(),
        }
        .encode()
        .unwrap()];
        db.apply_staged_txn_writes(1, &staged, HlcTimestamp::ZERO)
            .unwrap();
        // Drop without close so memtable stays unflushed.
        drop(db);

        let offline = Database::open_with_options(
            dir.path(),
            OpenOptions::default().with_offline_validation(true),
        )
        .unwrap();
        assert_eq!(offline.table("ro_check").unwrap().read().memtable_len(), 1);
        offline.close().unwrap();
        drop(offline);

        let runs_dir = dir
            .path()
            .join("tables")
            .join(tid.to_string())
            .join("_runs");
        let sr_count = std::fs::read_dir(&runs_dir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("sr"))
                    .count()
            })
            .unwrap_or(0);
        assert_eq!(
            sr_count, 0,
            "offline_validation Database::close() must NEVER write .sr files to disk"
        );
    }
}

#[test]
fn transatlantic_finding_2_standalone_duplicate_rowid_wal_still_fails_closed() {
    use mongreldb_core::wal::{Op, SharedWal};
    // Verify BOTH ordinary standalone txn IDs (bit 31 clear) AND forged/raw
    // bit-31 txn IDs (`0x8000_0001` / `0x8000_0002`, P1-02) fail closed on an
    // ordinary standalone database!
    for (txn1, txn2) in [(101u64, 102u64), (0x8000_0001u64, 0x8000_0002u64)] {
        let dir = tempdir().unwrap();
        let epoch = {
            let db = Database::create(dir.path()).unwrap();
            db.create_table("items", cluster_kv_schema(false)).unwrap();
            db.visible_epoch().0 + 1
        };
        let mut wal = SharedWal::open(dir.path(), Epoch(epoch - 1), None).unwrap();
        let mut row1 = Row::new(RowId(1405), Epoch(epoch));
        row1.columns.insert(1, Value::Int64(1405));
        row1.columns.insert(2, Value::Bytes(b"a".to_vec()));
        row1.columns.insert(3, Value::Bytes(b"v1".to_vec()));
        let mut row2 = Row::new(RowId(1405), Epoch(epoch + 1));
        row2.columns.insert(1, Value::Int64(1405));
        row2.columns.insert(2, Value::Bytes(b"b".to_vec()));
        row2.columns.insert(3, Value::Bytes(b"v2".to_vec()));
        wal.append(
            txn1,
            0,
            Op::Put {
                table_id: 0,
                rows: bincode::serialize(&vec![row1]).unwrap(),
            },
        )
        .unwrap();
        wal.append_commit(txn1, Epoch(epoch), &[]).unwrap();
        wal.append(
            txn2,
            0,
            Op::Put {
                table_id: 0,
                rows: bincode::serialize(&vec![row2]).unwrap(),
            },
        )
        .unwrap();
        wal.append_commit(txn2, Epoch(epoch + 1), &[]).unwrap();
        wal.group_sync().unwrap();
        drop(wal);

        let err = match Database::open(dir.path()) {
            Ok(_) => panic!(
                "standalone non-clustered duplicate WAL RowId must fail closed for txn_ids=({txn1:#x}, {txn2:#x})"
            ),
            Err(err) => err,
        };
        match err {
            MongrelError::CorruptWal { reason, .. } => {
                assert!(
                    reason.contains("repeats recovered row id 1405"),
                    "unexpected CorruptWal reason: {reason}"
                );
            }
            other => panic!("expected CorruptWal, got {other:?}"),
        }
    }
}

#[test]
fn p2_2_cooperative_cancellation_deletes_staged_gen_file_and_releases_in_flight_guard() {
    use mongreldb_core::{CancellationReason, ExecutionControl};
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", wave3_hybrid_schema(8, None, None))
        .unwrap();
    let rows: Vec<_> = (1..=30i64)
        .map(|i| {
            make_row(
                i,
                b"active",
                b"alice",
                unit_vec(8, i as usize),
                &[(10, 1.0)],
                format!("cancel_doc_{i}_needle").as_bytes(),
                1,
            )
        })
        .collect();
    db.bulk_load("docs", rows).unwrap();
    db.checkpoint_with_options(CheckpointOptions::default())
        .unwrap();
    drop(db);

    let db = Database::open(dir.path()).unwrap();
    let handle = db.table("docs").unwrap();
    let tid = handle.read().table_id();
    let idx_dir = dir.path().join("tables").join(tid.to_string()).join("_idx");
    db.transaction(|txn| {
        txn.put(
            "docs",
            make_row(
                100,
                b"active",
                b"alice",
                unit_vec(8, 1),
                &[(10, 2.0)],
                b"cancel_delta_needle",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();
    let _ = handle.read_generation_with_context(None).unwrap();

    let control = ExecutionControl::new(None);
    let err = handle
        .compact_index_generations_controlled(Some(&control), || {
            control.cancel(CancellationReason::ClientRequest);
            Ok(())
        })
        .unwrap_err();
    assert!(
        matches!(err, MongrelError::Cancelled),
        "expected Cancelled error, got {err:?}"
    );
    let stray_gen_files: Vec<_> = std::fs::read_dir(&idx_dir)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("gen-") && n.ends_with(".idx"))
        })
        .collect();
    assert!(
        stray_gen_files.is_empty(),
        "cancelled compaction must unlink its staged gen-*.idx file, found {stray_gen_files:?}"
    );

    // Subsequent compaction MUST succeed cleanly (proving `index_compaction_in_flight` cleared).
    let outcome = handle.compact_index_generations().unwrap();
    assert!(outcome.compacted);
    assert!(!outcome.already_in_flight);
}

#[test]
fn p2_3_hlc_older_watermark_and_post_compact_fall_back_conservatively_with_exact_parity() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("hist", wave3_hybrid_schema(4, None, None))
        .unwrap();
    db.transaction(|txn| {
        txn.put(
            "hist",
            make_row(
                1,
                b"active",
                b"alice",
                Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                &[(1, 10.0)],
                b"a",
                1,
            ),
        )?;
        txn.put(
            "hist",
            make_row(
                2,
                b"active",
                b"alice",
                Value::Embedding(vec![0.0, 1.0, 0.0, 0.0]),
                &[(1, 2.0)],
                b"b",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();
    let handle = db.table("hist").unwrap();
    handle.lock().force_flush().unwrap();
    let (s1, _s1_guard) = db.snapshot();
    db.transaction(|txn| {
        txn.put(
            "hist",
            make_row(
                1,
                b"active",
                b"alice",
                Value::Embedding(vec![0.0, 0.0, 1.0, 0.0]),
                &[(1, 0.1)],
                b"a2",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();
    handle.lock().force_flush().unwrap();
    handle.lock().compact().unwrap();

    // After `compact()`, `coverage_floor_epoch` advances to `s2.epoch > s1.epoch`:
    // querying at `s1` MUST fall back cleanly (`historical_delta_ann_used == false`)
    // and STILL return row 1 as top hit!
    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Bytes(b"active".to_vec()).encode_key(),
        }],
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 2,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 2,
    };
    let (hits, trace) = QueryTrace::capture(|| {
        handle
            .lock()
            .search_at_with_candidate_authorization_and_context(&req, s1, None, None)
            .unwrap()
    });
    assert!(!trace.historical_delta_ann_used);
    assert_eq!(hits[0].cells[0].1, Value::Int64(1));

    // Same-epoch older HLC watermark against flushed floor run MUST fall back
    // conservatively (not falsely trust floor runs with newer HLC!).
    let s2 = handle.read().snapshot();
    let older_same_epoch = Snapshot::at_hlc(
        s2.epoch,
        HlcTimestamp {
            physical_micros: s1.commit_ts.physical_micros.saturating_sub(1).max(1),
            logical: 0,
            node_tiebreaker: 0,
        },
    );
    let (old_hits, old_trace) = QueryTrace::capture(|| {
        handle
            .lock()
            .search_at_with_candidate_authorization_and_context(&req, older_same_epoch, None, None)
            .unwrap()
    });
    assert!(
        !old_trace.historical_delta_ann_used && !old_trace.historical_delta_bitmap_used,
        "older HLC watermark at floor epoch must conservatively fall back"
    );
    assert!(
        old_hits.is_empty(),
        "watermark older than all commits must see 0 rows"
    );
}

#[test]
fn p2_2_ann_compaction_deduplicates_updated_vector_across_frozen_layers() {
    // P0-01 regression: updating an existing row's embedding on a clustered
    // table (same RowId across sealed frozen layers with empty `invalidated`)
    // MUST deduplicate during `compact_index_generations()`, NEVER duplicating
    // graph nodes or resurrecting the stale embedding!
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = wave3_hybrid_schema(4, None, None);
    schema.clustered = true;
    db.create_table("vecs", schema).unwrap();

    // Layer 0: PK=1 has [1,0,0,0], PK=2..=10 have [0,0,1,0].
    db.transaction(|txn| {
        txn.put(
            "vecs",
            make_row(
                1,
                b"active",
                b"alice",
                Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                &[(1, 1.0)],
                b"v1",
                1,
            ),
        )?;
        for i in 2..=10i64 {
            txn.put(
                "vecs",
                make_row(
                    i,
                    b"active",
                    b"alice",
                    Value::Embedding(vec![0.0, 0.0, 1.0, 0.0]),
                    &[(1, 1.0)],
                    b"bg",
                    1,
                ),
            )?;
        }
        Ok(())
    })
    .unwrap();
    let handle = db.table("vecs").unwrap();
    // Seal layer 0.
    let _ = handle.read_generation_with_context(None).unwrap();

    // Layer 1: update PK=1 (SAME clustered RowId!) to orthogonal [0,1,0,0].
    db.transaction(|txn| {
        txn.put(
            "vecs",
            make_row(
                1,
                b"active",
                b"alice",
                Value::Embedding(vec![0.0, 1.0, 0.0, 0.0]),
                &[(1, 1.0)],
                b"v1_updated",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();
    // Seal layer 1 -> now layers[0] has (rid1, [1,0,0,0]) and layers[1] has
    // (rid1, [0,1,0,0]) with `invalidated` empty!
    let _ = handle.read_generation_with_context(None).unwrap();

    let outcome = db.compact_index_generations("vecs").unwrap();
    assert!(outcome.compacted);
    assert_eq!(outcome.ann_compacted, 1);

    // Inspect ANN directly via search & checkpoint:
    // 1. Querying [0,1,0,0] returns PK=1 once with exact distance 0.0 (and total
    //    unique hits == 10, zero duplicate RowIds!).
    let snap = handle.read().snapshot();
    let hits_new = handle
        .lock()
        .retrieve_at(
            &Retriever::Ann {
                column_id: 4,
                query: vec![0.0, 1.0, 0.0, 0.0],
                k: 20,
            },
            snap,
            None,
        )
        .unwrap();
    assert_eq!(
        hits_new.len(),
        10,
        "compacted ANN must contain exactly 10 unique rows, never duplicate RowIds"
    );
    let pk1_rid = handle
        .lock()
        .query(&Query {
            conditions: vec![Condition::Pk(Value::Int64(1).encode_key())],
            limit: Some(1),
            offset: 0,
        })
        .unwrap()[0]
        .row_id;
    assert_eq!(hits_new[0].row_id, pk1_rid);
    assert_eq!(
        hits_new.iter().filter(|h| h.row_id == pk1_rid).count(),
        1,
        "PK=1 must appear strictly once after compaction"
    );

    // 2. Querying the STALE vector [1,0,0,0] must NOT find PK=1 at distance 0.0!
    //    Also verify via raw `AnnIndex` directly by checkpointing + reading global.idx!
    db.checkpoint_with_options(CheckpointOptions::default())
        .unwrap();
    let loaded = mongreldb_core::global_idx::read(
        &dir.path()
            .join("tables")
            .join(handle.read().table_id().to_string()),
        handle.read().table_id(),
        handle.read().schema(),
        None,
    )
    .unwrap()
    .expect("checkpoint must exist");
    let ann = loaded.ann.get(&4).expect("ANN index on col 4");
    assert_eq!(
        ann.len(),
        10,
        "P0-01: persisted compacted ANN must have exact len=10 (no duplicate node for updated RowId)"
    );
    let raw_stale = ann.search(&[1.0, 0.0, 0.0, 0.0], 10).unwrap();
    for (rid, dist) in &raw_stale {
        if *rid == pk1_rid {
            match dist {
                mongreldb_core::index::AnnDistance::Cosine(d) => {
                    assert!(
                        *d > 0.5,
                        "P0-01: stale vector [1,0,0,0] resurrected for PK=1 (cosine dist={d})"
                    );
                }
                other => panic!("expected Cosine distance, got {other:?}"),
            }
        }
    }
}

#[test]
fn p2_3_replicated_spilled_run_recovery_resets_historical_deltas() {
    // P1-01 regression: linking a committed `TxnCommit.added_runs` `.sr` run
    // via `Table::recover_spilled_run` during WAL recovery MUST reset
    // `HistoricalDeltaLog` (advancing `coverage_floor_epoch` past pre-spill
    // epoch `s1_epoch`!) so once indexes rebuild, historical queries at `s1`
    // fall back conservatively instead of trusting the rebuilt current indexes
    // with an empty delta log and leaking post-spill `RowId(99)`!
    use mongreldb_core::sorted_run::RunWriter;
    use mongreldb_core::wal::{AddedRun, SharedWal};

    let dir = tempdir().unwrap();
    let initial_schema = wave3_hybrid_schema(4, None, None);
    let (tid, schema, s1_epoch) = {
        let db = Database::create(dir.path()).unwrap();
        db.create_table("spilled", initial_schema).unwrap();
        db.transaction(|txn| {
            txn.put(
                "spilled",
                make_row(
                    1,
                    b"active",
                    b"alice",
                    Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                    &[(1, 10.0)],
                    b"orig",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();
        db.checkpoint_with_options(CheckpointOptions::default())
            .unwrap();
        let h = db.table("spilled").unwrap();
        let tid = h.read().table_id();
        let schema = h.read().schema().clone();
        let ep = db.visible_epoch();
        (tid, schema, ep)
    };
    let spill_epoch = s1_epoch.0 + 1;

    // Stage a valid `.sr` run directly in `_runs/r-9001.sr` containing a new
    // perfect-match row (PK=99, RowId(99)) at `spill_epoch`, and append the
    // committed `TxnCommit { added_runs }` WAL record (simulating a crash
    // between WAL commit sync and manifest publish!).
    let mut r99 = Row::new(RowId(99), Epoch(0));
    r99.columns.insert(1, Value::Int64(99));
    r99.columns.insert(2, Value::Bytes(b"active".to_vec()));
    r99.columns.insert(3, Value::Bytes(b"alice".to_vec()));
    r99.columns
        .insert(4, Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]));
    r99.columns.insert(5, encode_sparse(&[(1, 999.0)]));
    r99.columns
        .insert(6, Value::Bytes(b"spilled_future".to_vec()));
    r99.columns.insert(7, Value::Int64(1));

    let runs_dir = dir
        .path()
        .join("tables")
        .join(tid.to_string())
        .join("_runs");
    std::fs::create_dir_all(&runs_dir).unwrap();
    let run_path = runs_dir.join("r-9001.sr");
    let header = RunWriter::new(&schema, 9001, Epoch(0), 0)
        .uniform_epoch(true)
        .write(&run_path, &[r99])
        .unwrap();

    let mut wal = SharedWal::open(dir.path(), s1_epoch, None).unwrap();
    wal.append_commit(
        5001,
        Epoch(spill_epoch),
        &[AddedRun {
            table_id: tid,
            run_id: 9001,
            row_count: header.row_count,
            level: 0,
            min_row_id: header.min_row_id,
            max_row_id: header.max_row_id,
            content_hash: header.content_hash,
        }],
    )
    .unwrap();
    wal.group_sync().unwrap();
    drop(wal);

    // Reopen runs `Table::open_in` (setting `coverage_floor_epoch = s1_epoch`)
    // followed by Pass-3 `Table::recover_spilled_run(r-9001.sr)`!
    let db = Database::open(dir.path()).unwrap();
    let handle = db.table("spilled").unwrap();

    // Trigger lazy index rebuild via current query so `indexes_complete` flips
    // back to `true` (now current Bitmap/Sparse/ANN include RowId(99)!).
    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Bytes(b"active".to_vec()).encode_key(),
        }],
        retrievers: vec![
            NamedRetriever {
                name: "ann".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, 0.0, 0.0, 0.0],
                    k: 5,
                },
            },
            NamedRetriever {
                name: "sparse".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 5,
                    query: vec![(1, 1.0)],
                    k: 5,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };
    let cur_snap = handle.read().snapshot();
    let cur_hits = handle
        .lock()
        .search_at_with_candidate_authorization_and_context(&req, cur_snap, None, None)
        .unwrap();
    assert_eq!(
        cur_hits.len(),
        2,
        "current snapshot must see PK=1 and PK=99"
    );

    // Historical query at `s1_epoch` MUST fall back conservatively (NEVER
    // trusting rebuilt current indexes with an empty delta log!) and MUST NOT
    // leak post-spill PK=99!
    let (hist_hits, hist_trace) = QueryTrace::capture(|| {
        handle
            .lock()
            .search_at_with_candidate_authorization_and_context(
                &req,
                Snapshot::at(s1_epoch),
                None,
                None,
            )
            .unwrap()
    });
    assert!(
        !hist_trace.historical_delta_bitmap_used
            && !hist_trace.historical_delta_ann_used
            && !hist_trace.historical_delta_sparse_used,
        "P1-01: recover_spilled_run must reset HistoricalDeltaLog so pre-spill snapshot falls back conservatively"
    );
    assert_eq!(hist_hits.len(), 1);
    assert_eq!(hist_hits[0].cells[0].1, Value::Int64(1));
}

#[test]
fn p2_3_broad_historical_delta_tight_cap_does_not_starve_unchanged_nearest_neighbor() {
    // P1-03 regression: when `changed.len() >= cap` on a >8,192-row table,
    // broad historical delta MUST fall through instead of exhausting `cap` on
    // `changed` rows and dropping 100% of unchanged nearest neighbors!
    use mongreldb_core::query::AiExecutionContext;
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = wave3_hybrid_schema(4, None, None);
    for idx in &mut schema.indexes {
        if idx.kind == IndexKind::Ann {
            idx.options.ann = Some(AnnOptions {
                m: 8,
                ef_construction: 16,
                ef_search: 16,
                quantization: AnnQuantization::Dense,
                ..AnnOptions::default()
            });
        }
    }
    db.create_table("tight_broad", schema).unwrap();

    let mut rows = Vec::with_capacity(9_000);
    // Row 1 (UNCHANGED!): exact match [1, 0, 0, 0]!
    rows.push(make_row(
        1,
        b"active",
        b"t",
        Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
        &[(1, 1.0)],
        b"unchanged_best",
        1,
    ));
    for i in 2..=9_000i64 {
        rows.push(make_row(
            i,
            b"active",
            b"t",
            Value::Embedding(vec![0.0, 1.0, (i as f32) * 1e-5, 0.0]),
            &[(1, 1.0)],
            b"bg",
            1,
        ));
    }
    db.bulk_load("tight_broad", rows).unwrap();
    let handle = db.table("tight_broad").unwrap();
    handle.lock().ensure_indexes_complete().unwrap();
    let snap0 = handle.read().snapshot();

    // Mutate 25 FAR rows (5000..=5024) -> 50 changed RowIds (25 tombstoned + 25 new).
    db.transaction(|txn| {
        for i in 5_000..5_025i64 {
            txn.put(
                "tight_broad",
                make_row(
                    i,
                    b"active",
                    b"t",
                    Value::Embedding(vec![0.0, 0.0, 0.0, 1.0]),
                    &[(1, 0.1)],
                    b"far_mut",
                    1,
                ),
            )?;
        }
        Ok(())
    })
    .unwrap();

    let req = SearchRequest {
        must: vec![Condition::BitmapEq {
            column_id: 2,
            value: Value::Bytes(b"active".to_vec()).encode_key(),
        }],
        retrievers: vec![NamedRetriever {
            name: "ann".into(),
            weight: 1.0,
            retriever: Retriever::Ann {
                column_id: 4,
                query: vec![1.0, 0.0, 0.0, 0.0],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 5,
    };

    // Tight candidate_cap = 15 (< changed.len() = 50): MUST NOT exhaust cap on
    // changed rows 5000..5024 and starve unchanged nearest neighbor PK=1!
    let tight_ctx =
        AiExecutionContext::with_limits(std::time::Duration::from_secs(30), usize::MAX, 15);
    let hits = handle
        .lock()
        .search_at_with_candidate_authorization_and_context(&req, snap0, None, Some(&tight_ctx))
        .unwrap();
    assert_eq!(hits.len(), 5);
    assert_eq!(
        hits[0].cells[0].1,
        Value::Int64(1),
        "P1-03: unchanged nearest neighbor PK=1 must NOT be starved when changed.len() >= candidate_cap"
    );
}

#[test]
fn p2_2_ann_compaction_deduplicates_intra_layer_base_updates_hnsw_and_diskann() {
    // Residual P0-01 regression: insert PK=1 ([1,0,0,0]) and update PK=1
    // ([0,1,0,0]) in separate commits BEFORE the first seal so BOTH nodes live
    // inside `layers[0]` (empty `invalidated`, intra-layer duplicate RowId!),
    // then seal `layers[0]`, insert unrelated PK=11, seal `layers[1]`, and run
    // `compact_index_generations()`. Must deduplicate `layers[0]` for BOTH
    // Dense HNSW AND DiskANN (and also for 1-layer dirty base compaction!).
    use mongreldb_core::schema::{AnnAlgorithm, DiskAnnOptions};

    for algo in [AnnAlgorithm::Hnsw, AnnAlgorithm::DiskAnn] {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        let mut schema = wave3_hybrid_schema(4, None, None);
        schema.clustered = true;
        for idx in &mut schema.indexes {
            if idx.kind == IndexKind::Ann {
                idx.options.ann = Some(AnnOptions {
                    m: 16,
                    ef_construction: 64,
                    ef_search: 64,
                    quantization: AnnQuantization::Dense,
                    algorithm: algo,
                    diskann: (algo == AnnAlgorithm::DiskAnn).then(DiskAnnOptions::default),
                    ..AnnOptions::default()
                });
            }
        }
        db.create_table("intra", schema).unwrap();

        // Commit 1: insert PK=1 ([1,0,0,0]) + PK=2..=10 ([0,0,1,0]).
        db.transaction(|txn| {
            txn.put(
                "intra",
                make_row(
                    1,
                    b"active",
                    b"alice",
                    Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                    &[(1, 1.0)],
                    b"orig",
                    1,
                ),
            )?;
            for i in 2..=10i64 {
                txn.put(
                    "intra",
                    make_row(
                        i,
                        b"active",
                        b"alice",
                        Value::Embedding(vec![0.0, 0.0, 1.0, 0.0]),
                        &[(1, 1.0)],
                        b"bg",
                        1,
                    ),
                )?;
            }
            Ok(())
        })
        .unwrap();

        // Commit 2 (NO seal between commit 1 and commit 2!): update PK=1 to
        // orthogonal [0,1,0,0] inside the SAME `active` backend -> intra-layer
        // duplicate RowId!
        db.transaction(|txn| {
            txn.put(
                "intra",
                make_row(
                    1,
                    b"active",
                    b"alice",
                    Value::Embedding(vec![0.0, 1.0, 0.0, 0.0]),
                    &[(1, 1.0)],
                    b"updated",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();

        let handle = db.table("intra").unwrap();
        // Seal dirty `layers[0]` (11 graph nodes for 10 unique RowIds).
        let _ = handle.read_generation_with_context(None).unwrap();

        // Commit 3: insert unrelated PK=11 ([0,0,0,1]) and seal `layers[1]`.
        // `layers[1]` does NOT overlap `layers[0]` at all — only `layers[0]`
        // holds an internal duplicate!
        db.transaction(|txn| {
            txn.put(
                "intra",
                make_row(
                    11,
                    b"active",
                    b"alice",
                    Value::Embedding(vec![0.0, 0.0, 0.0, 1.0]),
                    &[(1, 1.0)],
                    b"unrel",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();
        let _ = handle.read_generation_with_context(None).unwrap();

        let outcome = db.compact_index_generations("intra").unwrap();
        assert!(outcome.compacted);
        assert_eq!(outcome.ann_compacted, 1);

        let pk1_rid = handle
            .lock()
            .query(&Query {
                conditions: vec![Condition::Pk(Value::Int64(1).encode_key())],
                limit: Some(1),
                offset: 0,
            })
            .unwrap()[0]
            .row_id;

        // Checkpoint & inspect raw persisted ANN graph directly!
        db.checkpoint_with_options(CheckpointOptions::default())
            .unwrap();
        let loaded = mongreldb_core::global_idx::read(
            &dir.path()
                .join("tables")
                .join(handle.read().table_id().to_string()),
            handle.read().table_id(),
            handle.read().schema(),
            None,
        )
        .unwrap()
        .expect("checkpoint must exist");
        let ann = loaded.ann.get(&4).expect("ANN index on col 4");
        assert_eq!(
            ann.len(),
            11,
            "algo={algo:?}: intra-layer base duplicate must be deduplicated (expected len=11, got {})",
            ann.len()
        );
        let raw_stale = ann.search(&[1.0, 0.0, 0.0, 0.0], 20).unwrap();
        assert_eq!(
            raw_stale.iter().filter(|(r, _)| *r == pk1_rid).count(),
            1,
            "algo={algo:?}: PK=1 must appear strictly once in raw ANN search"
        );
        for (rid, dist) in &raw_stale {
            if *rid == pk1_rid {
                match dist {
                    mongreldb_core::index::AnnDistance::Cosine(d) => {
                        assert!(
                            *d > 0.5,
                            "algo={algo:?}: stale intra-layer vector [1,0,0,0] resurrected for PK=1 (dist={d})"
                        );
                    }
                    other => panic!("expected Cosine distance, got {other:?}"),
                }
            }
        }
        let raw_new = ann.search(&[0.0, 1.0, 0.0, 0.0], 5).unwrap();
        assert_eq!(raw_new[0].0, pk1_rid);
        match raw_new[0].1 {
            mongreldb_core::index::AnnDistance::Cosine(d) => assert!(d < 1e-4),
            other => panic!("expected Cosine distance, got {other:?}"),
        }
    }
}

/// Wave 3.5 Fix A: upgrading a pre-Wave-1 `0.71.1` legacy checkpoint (lacking
/// `V8_FLAG_CLEAN_SECONDARY_INDEXES`) while `history_retention_epochs > 0` and
/// an active snapshot pin exist MUST succeed on `db.checkpoint()` when the
/// non-clustered table has zero actual same-`RowId` reuse (even with normal
/// PK updates and deletes creating tombstones), restoring fast `DenseHnsw`
/// exact-vector reuse on reopen while preserving historical snapshot reads.
#[test]
fn wave35_legacy_checkpoint_upgrades_under_history_retention_and_pins_when_no_reuse() {
    let dir = tempdir().unwrap();
    let mut schema = wave3_hybrid_schema(4, None, None);
    for idx in &mut schema.indexes {
        if idx.kind == IndexKind::Ann {
            idx.options.ann = Some(AnnOptions {
                m: 8,
                ef_construction: 16,
                ef_search: 16,
                quantization: AnnQuantization::Dense,
                ..AnnOptions::default()
            });
        }
    }

    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", schema.clone()).unwrap();
    db.set_history_retention_epochs(256).unwrap();

    // Commit 1: insert 3 rows.
    db.transaction(|txn| {
        txn.put(
            "docs",
            make_row(
                1,
                b"active",
                b"alice",
                Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                &[(1, 5.0)],
                b"alpha_original_tok",
                1,
            ),
        )?;
        txn.put(
            "docs",
            make_row(
                2,
                b"active",
                b"alice",
                Value::Embedding(vec![0.0, 1.0, 0.0, 0.0]),
                &[(1, 3.0)],
                b"beta_deleted_tok",
                1,
            ),
        )?;
        txn.put(
            "docs",
            make_row(
                3,
                b"active",
                b"alice",
                Value::Embedding(vec![0.0, 0.0, 1.0, 0.0]),
                &[(1, 2.0)],
                b"gamma_stable_tok",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();
    let (hist_snap, hist_guard) = db.snapshot();
    db.checkpoint().unwrap();

    // Commit 2: normal PK update on id=1 (allocates a fresh RowId and
    // tombstones the old RowId) + delete id=2 (zero same-RowId reuse).
    let rid2 = db
        .query_for_current_principal(
            "docs",
            &Query::new().and(Condition::Pk(Value::Int64(2).encode_key())),
            None,
        )
        .unwrap()[0]
        .row_id;
    db.transaction(|txn| {
        txn.put(
            "docs",
            make_row(
                1,
                b"active",
                b"alice",
                Value::Embedding(vec![0.8, 0.6, 0.0, 0.0]),
                &[(1, 6.0)],
                b"alpha_updated_tok",
                1,
            ),
        )?;
        txn.delete("docs", rid2)?;
        Ok(())
    })
    .unwrap();
    db.checkpoint().unwrap();
    drop(hist_guard);

    let (table_id, table_schema) = {
        let h = db.table("docs").unwrap();
        let g = h.lock();
        (g.table_id(), g.schema().clone())
    };
    let table_dir = dir.path().join("tables").join(table_id.to_string());
    let cur_ckpt = mongreldb_core::global_idx::read(&table_dir, table_id, &table_schema, None)
        .unwrap()
        .expect("checkpoint must exist");
    drop(db);

    // Rewrite `global.idx` without `V8_FLAG_CLEAN_SECONDARY_INDEXES` to
    // simulate a pre-Wave-1 `0.71.1` database with `history_retention = 256`.
    mongreldb_core::global_idx::write_atomic_v8_legacy_for_test(
        &table_dir,
        table_id,
        table_schema.schema_id,
        cur_ckpt.epoch_built,
        mongreldb_core::global_idx::IndexSnapshot {
            hot: &cur_ckpt.hot,
            bitmap: &cur_ckpt.bitmap,
            ann: &cur_ckpt.ann,
            fm: &cur_ckpt.fm,
            sparse: &cur_ckpt.sparse,
            minhash: &cur_ckpt.minhash,
            learned_range: &cur_ckpt.learned_range,
        },
        None,
    )
    .unwrap();

    let rerank_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![0.8, 0.6, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };

    // Reopen legacy checkpoint: must fail closed before checkpoint upgrade.
    let reopened = Database::open(dir.path()).unwrap();
    assert_eq!(reopened.history_retention_epochs(), 256);
    let (_hits_before, trace_before) = QueryTrace::capture(|| {
        reopened
            .search_for_current_principal("docs", &rerank_req)
            .unwrap()
    });
    assert_eq!(
        trace_before.exact_vector_ann_reused, 0,
        "legacy unflagged checkpoint must still fail closed on open before upgrade"
    );

    // Hold an active snapshot pin IN ADDITION to `history_retention = 256` and
    // run `checkpoint()` - must detect zero actual same-RowId reuse, clear
    // `reused_nonclustered_row_ids`, and stamp `V8_FLAG_CLEAN_SECONDARY_INDEXES`.
    let (_pin_snap, pin_guard) = reopened.snapshot();
    reopened.checkpoint().unwrap();
    drop(pin_guard);
    drop(reopened);

    let _upgraded_ckpt =
        mongreldb_core::global_idx::read(&table_dir, table_id, &table_schema, None)
            .unwrap()
            .expect("upgraded checkpoint must exist");

    // Reopen upgraded DB: zero rebuild, fast DenseHnsw exact-vector reuse active
    // (which requires `V8_FLAG_CLEAN_SECONDARY_INDEXES` on disk), and historical
    // snapshot still sees pre-update/pre-delete rows!
    let (upgraded, profile) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert_eq!(profile.checkpoint_rejection_reason, None);
    assert_eq!(profile.index_rebuild_from_runs_ns, 0);
    assert!(upgraded.check().is_empty());

    let (hits_after, trace_after) = QueryTrace::capture(|| {
        upgraded
            .search_for_current_principal("docs", &rerank_req)
            .unwrap()
    });
    assert_eq!(hits_after.len(), 2);
    assert_eq!(hits_after[0].cells[0].1, Value::Int64(1));
    assert!(
        trace_after.exact_vector_ann_reused >= 2,
        "upgraded checkpoint must restore DenseHnsw exact-vector reuse, trace={trace_after}"
    );

    let hist_fm = upgraded
        .query_for_current_principal_at_snapshot(
            "docs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"beta_deleted_tok".to_vec(),
            }),
            None,
            hist_snap,
        )
        .unwrap();
    assert_eq!(
        hist_fm.len(),
        1,
        "historical FM read must still find the row tombstoned after hist_snap"
    );
    assert_eq!(hist_fm[0].columns[&1], Value::Int64(2));
}

/// Wave 3.5 Fix A negative security control: when a non-clustered table has
/// ACTUAL same-`RowId` reuse (both cross-run and intra-run compacted under
/// retention pins, as well as tombstone-then-resurrect at the same `RowId`)
/// while an active pin or `history_retention_epochs > 0` retains the old
/// version, `checkpoint()` MUST keep `reused_nonclustered_row_ids = true`,
/// MUST NOT stamp `V8_FLAG_CLEAN_SECONDARY_INDEXES`, and MUST block stale
/// cross-tenant DenseHnsw/FM/Sparse leakage.
#[test]
fn wave35_actual_nonclustered_reuse_under_active_pin_still_fails_closed() {
    let make_staged_row =
        |rid: u64, id: i64, emb: Value, sparse: &[(u32, f32)], body: &[u8], owner: &[u8]| Row {
            row_id: RowId(rid),
            committed_epoch: Epoch(1),
            columns: std::collections::HashMap::from([
                (1, Value::Int64(id)),
                (2, Value::Bytes(b"active".to_vec())),
                (3, Value::Bytes(owner.to_vec())),
                (4, emb),
                (5, encode_sparse(sparse)),
                (6, Value::Bytes(body.to_vec())),
                (7, Value::Int64(1)),
            ]),
            deleted: false,
            commit_ts: None,
        };

    let rerank_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "sparse".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 5,
                query: vec![(1, 1.0)],
                k: 5,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: Some(Rerank::ExactVector {
            embedding_column: 4,
            query: vec![1.0, 0.0, 0.0, 0.0],
            metric: VectorMetric::Cosine,
            candidate_limit: 5,
            weight: 1.0,
        }),
        projection: Some(vec![1]),
        limit: 5,
    };

    // Part 1: live overwrite (Alice@1 -> Bob@2 at RowId(42)) retained across
    // compaction into a SINGLE multi-version `.sr` run under history_retention + pin.
    {
        let dir = tempdir().unwrap();
        let mut schema = wave3_hybrid_schema(4, None, None);
        for idx in &mut schema.indexes {
            if idx.kind == IndexKind::Ann {
                idx.options.ann = Some(AnnOptions {
                    m: 8,
                    ef_construction: 16,
                    ef_search: 16,
                    quantization: AnnQuantization::Dense,
                    ..AnnOptions::default()
                });
            }
        }
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", schema.clone()).unwrap();
        db.set_history_retention_epochs(256).unwrap();
        let table_id = db.table("docs").unwrap().lock().table_id();

        let p1 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![make_staged_row(
                42,
                100,
                Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                &[(1, 1.0), (77, 9.0)],
                b"secret_alice_retained_needle",
                b"alice",
            )])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        let (alice_snap, alice_guard) = db.snapshot();
        db.checkpoint().unwrap();

        let p2 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![make_staged_row(
                42,
                100,
                Value::Null,
                &[(1, 1.0)],
                b"public_bob_overwrite_text",
                b"bob",
            )])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[p2],
            HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();

        // Checkpoint compacts r-1.sr + r-2.sr while retaining BOTH Alice@1 and
        // Bob@2 inside the single compacted run because `alice_guard` +
        // `history_retention = 256` protect epoch 1!
        db.checkpoint().unwrap();
        // Second checkpoint tests intra-run detection when only 1 run exists.
        db.checkpoint().unwrap();

        let table_dir = dir.path().join("tables").join(table_id.to_string());
        let on_disk =
            mongreldb_core::global_idx::read(&table_dir, table_id, &schema, None).unwrap();
        let cur_epoch = db.visible_epoch().0;
        assert!(
            on_disk.as_ref().is_none_or(|c| c.epoch_built < cur_epoch),
            "checkpoint MUST NOT endorse global.idx at cur_epoch={cur_epoch} while intra-run same-RowId reuse is pinned (built={:?})",
            on_disk.as_ref().map(|c| c.epoch_built)
        );

        let (hits, trace) = QueryTrace::capture(|| {
            db.search_for_current_principal("docs", &rerank_req)
                .unwrap()
        });
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].exact_rerank_score, None);
        assert_eq!(
            trace.exact_vector_ann_reused, 0,
            "actual intra-run same-RowId reuse must keep DenseHnsw reuse disabled"
        );
        let fm_leak = db
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 6,
                    pattern: b"secret_alice_retained_needle".to_vec(),
                }),
                None,
            )
            .unwrap();
        assert!(
            fm_leak.is_empty(),
            "current query must not leak Alice's retained FM text"
        );

        // Historical query at Alice's pinned snapshot must still find Alice!
        let alice_hist = db
            .query_for_current_principal_at_snapshot(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 6,
                    pattern: b"secret_alice_retained_needle".to_vec(),
                }),
                None,
                alice_snap,
            )
            .unwrap();
        assert_eq!(alice_hist.len(), 1);
        drop(alice_guard);
        drop(db);

        // Reopen with retention still active: stale global.idx is rejected and
        // cold rebuild MUST set `reused_nonclustered_row_ids = true` so neither
        // DenseHnsw nor FM/Sparse leak Alice's retained epoch-1 postings!
        let reopened = Database::open(dir.path()).unwrap();
        let (re_hits, re_trace) = QueryTrace::capture(|| {
            reopened
                .search_for_current_principal("docs", &rerank_req)
                .unwrap()
        });
        assert_eq!(re_hits.len(), 1);
        assert_eq!(re_hits[0].exact_rerank_score, None);
        assert_eq!(re_trace.exact_vector_ann_reused, 0);
        let re_fm_leak = reopened
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 6,
                    pattern: b"secret_alice_retained_needle".to_vec(),
                }),
                None,
            )
            .unwrap();
        assert!(
            re_fm_leak.is_empty(),
            "reopened cold rebuild under retention must not leak Alice's retained FM text"
        );
        let re_sp_leak = reopened
            .search_for_current_principal(
                "docs",
                &SearchRequest {
                    must: Vec::new(),
                    retrievers: vec![NamedRetriever {
                        name: "sparse".into(),
                        weight: 1.0,
                        retriever: Retriever::Sparse {
                            column_id: 5,
                            query: vec![(77, 1.0)],
                            k: 5,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    projection: Some(vec![1]),
                    limit: 5,
                },
            )
            .unwrap();
        assert!(
            re_sp_leak.is_empty(),
            "reopened cold rebuild under retention must not leak Alice's retained Sparse term 77"
        );
        // Historical query at Alice's snapshot after reopen must STILL see Alice!
        let re_alice_hist = reopened
            .query_for_current_principal_at_snapshot(
                "docs",
                &Query::new().and(Condition::FmContains {
                    column_id: 6,
                    pattern: b"secret_alice_retained_needle".to_vec(),
                }),
                None,
                alice_snap,
            )
            .unwrap();
        assert_eq!(re_alice_hist.len(), 1);
    }

    // Part 2: delete + resurrect at same RowId(42) (tombstone superseded by
    // live row) with retention active MUST also be detected as actual reuse!
    {
        let dir = tempdir().unwrap();
        let mut schema = wave3_hybrid_schema(4, None, None);
        for idx in &mut schema.indexes {
            if idx.kind == IndexKind::Ann {
                idx.options.ann = Some(AnnOptions {
                    m: 8,
                    ef_construction: 16,
                    ef_search: 16,
                    quantization: AnnQuantization::Dense,
                    ..AnnOptions::default()
                });
            }
        }
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", schema.clone()).unwrap();
        let table_id = db.table("docs").unwrap().lock().table_id();

        let p1 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![make_staged_row(
                42,
                100,
                Value::Embedding(vec![1.0, 0.0, 0.0, 0.0]),
                &[(1, 1.0)],
                b"alice_pre_delete",
                b"alice",
            )])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            1,
            &[p1],
            HlcTimestamp {
                physical_micros: 1_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        db.checkpoint().unwrap();

        // Delete RowId(42) at epoch 2; turn on history retention BEFORE
        // resurrection so the tombstone stays retained across compaction.
        let del = StagedTxnWrite::Delete {
            table_id,
            row_ids: vec![42],
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            2,
            &[del],
            HlcTimestamp {
                physical_micros: 2_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        db.set_history_retention_epochs(256).unwrap();
        let (_del_snap, del_guard) = db.snapshot();
        db.checkpoint().unwrap();

        // Resurrect RowId(42) as Bob with NULL embedding.
        let p3 = StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![make_staged_row(
                42,
                200,
                Value::Null,
                &[(1, 1.0)],
                b"bob_resurrected",
                b"bob",
            )])
            .unwrap(),
        }
        .encode()
        .unwrap();
        db.apply_staged_txn_writes(
            3,
            &[p3],
            HlcTimestamp {
                physical_micros: 3_000_000,
                logical: 0,
                node_tiebreaker: 1,
            },
        )
        .unwrap();
        db.checkpoint().unwrap();

        let (hits, trace) = QueryTrace::capture(|| {
            db.search_for_current_principal("docs", &rerank_req)
                .unwrap()
        });
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].cells[0].1, Value::Int64(200));
        assert_eq!(hits[0].exact_rerank_score, None);
        assert_eq!(
            trace.exact_vector_ann_reused, 0,
            "tombstone + same-RowId resurrection under active pin must fail closed"
        );
        drop(del_guard);
    }
}

/// Wave 3.5 Fix B: un-checkpointed WAL recovery (shared WAL on `Database::open`,
/// TTL-enabled tables, standalone `Table::open` private WAL, and
/// `ClusterReplica`) MUST validate existing runs page-by-page and compute
/// exact `live_count` via streaming `SYS_*` metadata without materializing
/// full rows into RAM, while still failing closed on any corrupted `.sr` run.
#[test]
fn wave35_uncheckpointed_wal_recovery_streams_without_row_materialization() {
    let mut schema = wave3_hybrid_schema(16, None, None);
    for idx in &mut schema.indexes {
        if idx.kind == IndexKind::Ann {
            idx.options.ann = Some(AnnOptions {
                m: 8,
                ef_construction: 16,
                ef_search: 16,
                quantization: AnnQuantization::Dense,
                ..AnnOptions::default()
            });
        }
    }

    // Part 1: Shared-WAL recovery over a checkpointed >1,024-row run (exercising
    // multiple 1,024-row `StreamingVisibleRowIds` batches) with un-checkpointed
    // puts, PK updates (tombstone + fresh RowId), and deletes.
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", schema.clone()).unwrap();
        let tid = db.table("docs").unwrap().lock().table_id();
        let mut init_rows = Vec::with_capacity(1_200);
        for i in 1..=1_200i64 {
            let body = format!("payload_{i}_").repeat(16);
            init_rows.push(make_row(
                i,
                b"active",
                b"alice",
                unit_vec(16, i as usize),
                &[(1, 1.0), ((i % 32 + 2) as u32, 2.0)],
                body.as_bytes(),
                1,
            ));
        }
        db.bulk_load("docs", init_rows).unwrap();
        db.checkpoint().unwrap();

        // Append un-checkpointed WAL mutations: update 50 PKs, delete 80 rows,
        // insert 70 brand-new rows -> expected logical live_count = 1200 - 80 + 70 = 1190
        // (1,320 total versions spanning multiple 1,024-row streaming batches).
        let delete_rids: Vec<RowId> = (51..=130i64)
            .map(|pk| {
                db.query_for_current_principal(
                    "docs",
                    &Query::new().and(Condition::Pk(Value::Int64(pk).encode_key())),
                    None,
                )
                .unwrap()[0]
                    .row_id
            })
            .collect();
        db.transaction(|txn| {
            for pk in 1..=50i64 {
                txn.put(
                    "docs",
                    make_row(
                        pk,
                        b"updated",
                        b"alice",
                        unit_vec(16, (pk + 3) as usize),
                        &[(1, 3.0)],
                        b"updated_wal_row",
                        1,
                    ),
                )?;
            }
            for rid in &delete_rids {
                txn.delete("docs", *rid)?;
            }
            for pk in 1_201..=1_270i64 {
                txn.put(
                    "docs",
                    make_row(
                        pk,
                        b"new",
                        b"alice",
                        unit_vec(16, pk as usize),
                        &[(1, 4.0)],
                        b"fresh_wal_row",
                        1,
                    ),
                )?;
            }
            Ok(())
        })
        .unwrap();
        // Close WITHOUT checkpointing so reopen replays shared WAL!
        drop(db);

        let (reopened, trace) = QueryTrace::capture(|| Database::open(dir.path()).unwrap());
        assert!(
            !trace.row_materialized,
            "Wave 3.5 Fix B: un-checkpointed shared-WAL recovery must not materialize full rows (trace={trace})"
        );
        let handle = reopened.table("docs").unwrap();
        let expected = handle
            .lock()
            .visible_rows_at_time(Snapshot::unbounded(), i64::MIN)
            .unwrap()
            .len() as u64;
        assert_eq!(expected, 1_190);
        assert_eq!(handle.lock().count(), 1_190);
        let table_dir = dir.path().join("tables").join(tid.to_string());
        let persisted = mongreldb_core::manifest::read(&table_dir, None).unwrap();
        assert_eq!(
            persisted.live_count, 1_190,
            "recovered persisted manifest live_count must match exact multi-batch count"
        );
        assert!(reopened.check().is_empty());

        // Verify updated, deleted, and newly inserted WAL rows are exact.
        let pk5 = reopened
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::Pk(Value::Int64(5).encode_key())),
                None,
            )
            .unwrap();
        assert_eq!(pk5.len(), 1);
        assert_eq!(pk5[0].columns[&2], Value::Bytes(b"updated".to_vec()));
        let pk75 = reopened
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::Pk(Value::Int64(75).encode_key())),
                None,
            )
            .unwrap();
        assert!(pk75.is_empty());
        let pk1250 = reopened
            .query_for_current_principal(
                "docs",
                &Query::new().and(Condition::Pk(Value::Int64(1_250).encode_key())),
                None,
            )
            .unwrap();
        assert_eq!(pk1250.len(), 1);
        assert_eq!(pk1250[0].columns[&2], Value::Bytes(b"new".to_vec()));
    }

    // Part 2: TTL-enabled table with expired rows + un-checkpointed WAL delta:
    // recovery must not materialize full rows AND `live_count` / `count()`
    // semantics stay exact (logical count in manifest, wall-clock expiry at query time).
    {
        let dir = tempdir().unwrap();
        let ttl_schema = Schema {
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
                    name: "ts".into(),
                    ty: TypeId::TimestampNanos,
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
            indexes: Vec::new(),
            clustered: false,
            colocation: vec![],
            constraints: Default::default(),
        };
        let db = Database::create(dir.path()).unwrap();
        db.create_table("ttl_docs", ttl_schema).unwrap();
        // Insert 5 rows with old timestamps (ts = 1) + 5 far-future rows (ts = i64::MAX / 2),
        // checkpoint them into `r-1.sr`, then enable TTL so 5 rows inside `r-1.sr` are
        // wall-clock expired while remaining physically present in the run.
        let far_future = i64::MAX / 2;
        db.transaction(|txn| {
            for i in 1..=5i64 {
                txn.put(
                    "ttl_docs",
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Int64(1)),
                        (3, Value::Bytes(vec![b'x'; 256])),
                    ],
                )?;
            }
            for i in 6..=10i64 {
                txn.put(
                    "ttl_docs",
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Int64(far_future)),
                        (3, Value::Bytes(vec![b'y'; 256])),
                    ],
                )?;
            }
            Ok(())
        })
        .unwrap();
        db.checkpoint().unwrap();
        db.set_table_ttl("ttl_docs", "ts", 1_000).unwrap();

        // Un-checkpointed WAL delta: insert 2 fresh far-future rows + 1 expired row.
        db.transaction(|txn| {
            txn.put(
                "ttl_docs",
                vec![
                    (1, Value::Int64(11)),
                    (2, Value::Int64(far_future)),
                    (3, Value::Bytes(b"fresh_live".to_vec())),
                ],
            )?;
            txn.put(
                "ttl_docs",
                vec![
                    (1, Value::Int64(12)),
                    (2, Value::Int64(far_future)),
                    (3, Value::Bytes(b"fresh_live_2".to_vec())),
                ],
            )?;
            txn.put(
                "ttl_docs",
                vec![
                    (1, Value::Int64(13)),
                    (2, Value::Int64(1)),
                    (3, Value::Bytes(b"fresh_expired".to_vec())),
                ],
            )?;
            Ok(())
        })
        .unwrap();
        drop(db);

        let (reopened, trace) = QueryTrace::capture(|| Database::open(dir.path()).unwrap());
        assert!(
            !trace.row_materialized,
            "TTL table un-checkpointed WAL recovery must not materialize full rows (trace={trace})"
        );
        let handle = reopened.table("ttl_docs").unwrap();
        let ttl_tid = handle.lock().table_id();
        let ttl_dir = dir.path().join("tables").join(ttl_tid.to_string());
        let persisted = mongreldb_core::manifest::read(&ttl_dir, None).unwrap();
        assert_eq!(
            persisted.live_count, 13,
            "recovered TTL manifest live_count must directly record logical non-tombstoned rows (13)"
        );
        // Query-time count excludes wall-clock TTL-expired rows (5 + 2 = 7).
        assert_eq!(handle.lock().count(), 7);
        // Logical non-tombstoned row count includes expired rows (10 + 3 = 13).
        let logical = handle
            .lock()
            .visible_rows_at_time(Snapshot::unbounded(), i64::MIN)
            .unwrap()
            .len();
        assert_eq!(logical, 13);
    }

    // Part 3: Standalone `Table::open` private-WAL recovery (`recovered_manifest_dirty`).
    {
        let dir = tempdir().unwrap();
        let mut table = Table::create(dir.path(), schema.clone(), 1).unwrap();
        for i in 1..=20i64 {
            table
                .put(make_row(
                    i,
                    b"base",
                    b"alice",
                    unit_vec(16, i as usize),
                    &[(1, 1.0)],
                    b"standalone_base",
                    1,
                ))
                .unwrap();
        }
        table.commit().unwrap();
        table.force_flush().unwrap();
        for i in 21..=25i64 {
            table
                .put(make_row(
                    i,
                    b"wal",
                    b"alice",
                    unit_vec(16, i as usize),
                    &[(1, 2.0)],
                    b"standalone_wal",
                    1,
                ))
                .unwrap();
        }
        table.commit().unwrap();
        drop(table);

        let (reopened, trace) = QueryTrace::capture(|| Table::open(dir.path()).unwrap());
        assert!(
            !trace.row_materialized,
            "standalone Table::open WAL recovery must not materialize full rows (trace={trace})"
        );
        assert_eq!(reopened.count(), 25);
    }

    // Part 4: ClusterReplica un-checkpointed WAL recovery streams cleanly.
    {
        let dir = tempdir().unwrap();
        let cluster_id = ClusterId::from_bytes([0x35; 16]);
        let node_id = NodeId::from_bytes([0x36; 16]);
        let database_id = DatabaseId::from_bytes([0x37; 16]);
        let mode = StorageMode::ClusterReplica {
            cluster_id,
            node_id,
            database_id,
        };
        let replica =
            Database::create_cluster_replica(dir.path(), cluster_id, node_id, database_id).unwrap();
        let cat = replica.catalog_snapshot();
        let create = CatalogCommandRecord::next(
            &cat,
            CatalogCommand::CreateTable {
                name: "docs".into(),
                schema: schema.clone(),
                created_epoch: 1,
            },
        );
        replica.apply_replicated_catalog_command(&create).unwrap();
        let tid = replica.table("docs").unwrap().lock().table_id();
        let mut base_rows = Vec::new();
        for i in 1..=20u64 {
            base_rows.push(Row {
                row_id: RowId(i),
                committed_epoch: Epoch(2),
                columns: std::collections::HashMap::from([
                    (1, Value::Int64(i as i64)),
                    (2, Value::Bytes(b"rep".to_vec())),
                    (3, Value::Bytes(b"alice".to_vec())),
                    (4, unit_vec(16, i as usize)),
                    (5, encode_sparse(&[(1, 1.0)])),
                    (6, Value::Bytes(b"replica_base".to_vec())),
                    (7, Value::Int64(1)),
                ]),
                deleted: false,
                commit_ts: None,
            });
        }
        let put_base = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&base_rows).unwrap(),
        }
        .encode()
        .unwrap();
        replica
            .apply_staged_txn_writes(
                2,
                &[put_base],
                HlcTimestamp {
                    physical_micros: 2_000_000,
                    logical: 0,
                    node_tiebreaker: 1,
                },
            )
            .unwrap();
        // Clean close flushes committed ClusterReplica rows into a durable `.sr` run.
        replica.close().unwrap();
        drop(replica);
        let replica = Database::open_cluster_replica(dir.path(), &mode).unwrap();

        // Un-checkpointed replicated WAL put (5 new rows) + drop without close().
        let mut wal_rows = Vec::new();
        for i in 21..=25u64 {
            wal_rows.push(Row {
                row_id: RowId(i),
                committed_epoch: Epoch(3),
                columns: std::collections::HashMap::from([
                    (1, Value::Int64(i as i64)),
                    (2, Value::Bytes(b"rep_wal".to_vec())),
                    (3, Value::Bytes(b"alice".to_vec())),
                    (4, unit_vec(16, i as usize)),
                    (5, encode_sparse(&[(1, 2.0)])),
                    (6, Value::Bytes(b"replica_wal".to_vec())),
                    (7, Value::Int64(1)),
                ]),
                deleted: false,
                commit_ts: None,
            });
        }
        let put_wal = StagedTxnWrite::Put {
            table_id: tid,
            rows: bincode::serialize(&wal_rows).unwrap(),
        }
        .encode()
        .unwrap();
        replica
            .apply_staged_txn_writes(
                3,
                &[put_wal],
                HlcTimestamp {
                    physical_micros: 3_000_000,
                    logical: 0,
                    node_tiebreaker: 1,
                },
            )
            .unwrap();
        drop(replica);

        let (reopened, trace) =
            QueryTrace::capture(|| Database::open_cluster_replica(dir.path(), &mode).unwrap());
        assert!(
            !trace.row_materialized,
            "ClusterReplica un-checkpointed WAL recovery must not materialize full rows (trace={trace})"
        );
        assert_eq!(reopened.table("docs").unwrap().lock().count(), 25);
        assert!(reopened.check().is_empty());
    }

    // Part 5: Negative corruption control: a corrupted `.sr` run combined with
    // un-checkpointed WAL records MUST fail closed and leave manifest untouched.
    {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        db.create_table("docs", schema).unwrap();
        let tid = db.table("docs").unwrap().lock().table_id();
        db.transaction(|txn| {
            for i in 1..=10i64 {
                txn.put(
                    "docs",
                    make_row(
                        i,
                        b"ok",
                        b"alice",
                        unit_vec(16, i as usize),
                        &[(1, 1.0)],
                        b"corrupt_test_base",
                        1,
                    ),
                )?;
            }
            Ok(())
        })
        .unwrap();
        db.checkpoint().unwrap();

        db.transaction(|txn| {
            txn.put(
                "docs",
                make_row(
                    11,
                    b"wal",
                    b"alice",
                    unit_vec(16, 11),
                    &[(1, 2.0)],
                    b"corrupt_test_wal",
                    1,
                ),
            )?;
            Ok(())
        })
        .unwrap();
        drop(db);

        let table_dir = dir.path().join("tables").join(tid.to_string());
        let manifest_path = table_dir.join(mongreldb_core::manifest::MANIFEST_FILENAME);
        let manifest_before = std::fs::read(&manifest_path).unwrap();
        let runs_dir = table_dir.join("_runs");
        let run_path = std::fs::read_dir(&runs_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|ext| ext == "sr"))
            .expect("expected flushed .sr run");
        let mut bytes = std::fs::read(&run_path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&run_path, &bytes).unwrap();

        let err = Database::open(dir.path()).expect_err("corrupted .sr run must fail closed");
        let _ = err;
        let manifest_after = std::fs::read(&manifest_path).unwrap();
        assert_eq!(
            manifest_before, manifest_after,
            "corrupted run recovery failure must leave manifest completely unmodified"
        );
    }

    // Part 6 (P1-01 / P2-01): Encrypted database with a plain unindexed
    // nullable `Bytes` column (encrypted runs omit whole-file SHA-256 and rely
    // on per-page AES-256-GCM AEAD authentication):
    // - Valid un-checkpointed WAL recovery MUST succeed without materializing
    //   full rows (`!trace.row_materialized`).
    // - Flipping a ciphertext byte inside the unindexed `Bytes` column page
    //   MUST fail closed during recovery (`MongrelError::Encryption`) and leave
    //   the table manifest completely unmodified.
    #[cfg(feature = "encryption")]
    {
        let dir = tempdir().unwrap();
        let pass = "Wave35EncryptPass!123";
        let enc_schema = Schema {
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
                    name: "payload".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: Vec::new(),
            clustered: false,
            colocation: vec![],
            constraints: Default::default(),
        };
        let make_pseudo_random = |seed: u64, len: usize| -> Vec<u8> {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                out.push((x >> 24) as u8);
            }
            out
        };

        let db = Database::create_encrypted(dir.path(), pass).unwrap();
        db.create_table("blobs", enc_schema).unwrap();
        let tid = db.table("blobs").unwrap().lock().table_id();
        db.transaction(|txn| {
            for i in 1..=20i64 {
                txn.put(
                    "blobs",
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Bytes(make_pseudo_random(i as u64, 4_096))),
                    ],
                )?;
            }
            Ok(())
        })
        .unwrap();
        db.checkpoint().unwrap();

        // Append un-checkpointed WAL rows and verify valid streaming reopen first.
        db.transaction(|txn| {
            for i in 21..=22i64 {
                txn.put(
                    "blobs",
                    vec![
                        (1, Value::Int64(i)),
                        (2, Value::Bytes(make_pseudo_random(i as u64, 1_024))),
                    ],
                )?;
            }
            Ok(())
        })
        .unwrap();
        drop(db);

        let (reopened_ok, enc_trace) =
            QueryTrace::capture(|| Database::open_encrypted(dir.path(), pass).unwrap());
        assert!(
            !enc_trace.row_materialized,
            "encrypted un-checkpointed WAL recovery must not materialize full rows (trace={enc_trace})"
        );
        assert_eq!(reopened_ok.table("blobs").unwrap().lock().count(), 22);

        // Append one more un-checkpointed WAL row so recovery stage is non-empty,
        // then corrupt a ciphertext byte squarely inside the encrypted `payload`
        // `Bytes` column page (~80 KiB incompressible ciphertext vs <2 KiB headers/sys).
        reopened_ok
            .transaction(|txn| {
                txn.put(
                    "blobs",
                    vec![
                        (1, Value::Int64(23)),
                        (2, Value::Bytes(make_pseudo_random(23, 512))),
                    ],
                )?;
                Ok(())
            })
            .unwrap();
        drop(reopened_ok);

        let table_dir = dir.path().join("tables").join(tid.to_string());
        let manifest_path = table_dir.join(mongreldb_core::manifest::MANIFEST_FILENAME);
        let manifest_before = std::fs::read(&manifest_path).unwrap();
        let runs_dir = table_dir.join("_runs");
        let run_path = std::fs::read_dir(&runs_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().is_some_and(|ext| ext == "sr"))
            .expect("expected flushed encrypted .sr run");
        let mut bytes = std::fs::read(&run_path).unwrap();
        assert!(
            bytes.len() > 64_000,
            "encrypted Bytes payload should dominate the run file (len={})",
            bytes.len()
        );
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&run_path, &bytes).unwrap();

        let err = Database::open_encrypted(dir.path(), pass)
            .expect_err("corrupted encrypted Bytes page ciphertext must fail closed");
        assert!(
            matches!(err, MongrelError::Decryption(_)),
            "expected AES-256-GCM Decryption AEAD failure on corrupted Bytes page, got {err:?}"
        );
        let manifest_after = std::fs::read(&manifest_path).unwrap();
        assert_eq!(
            manifest_before, manifest_after,
            "corrupted encrypted run recovery failure must leave manifest completely unmodified"
        );
    }
}

/// Wave 3.5 P1-02: clustered table with `history_retention_epochs > 0`
/// rebuilds intermediate-epoch historical postings via the metadata-first
/// `only_rids = None` path without losing historical FM visibility or
/// breaking unchanged live rows.
#[test]
fn wave35_clustered_history_retention_metadata_first_rebuild_preserves_intermediate_epochs() {
    let dir = tempdir().unwrap();
    let mut schema = wave3_hybrid_schema(4, None, None);
    schema.clustered = true;
    for idx in &mut schema.indexes {
        if idx.kind == IndexKind::Ann {
            idx.options.ann = Some(AnnOptions {
                m: 8,
                ef_construction: 16,
                ef_search: 16,
                quantization: AnnQuantization::Dense,
                ..AnnOptions::default()
            });
        }
    }

    let db = Database::create(dir.path()).unwrap();
    db.create_table("cdocs", schema).unwrap();
    db.set_history_retention_epochs(256).unwrap();

    // Commit 1 (epoch 1 > history_floor = 0): insert 50 rows.
    db.transaction(|txn| {
        for i in 1..=50i64 {
            let body = if i == 7 {
                b"clustered_hist_v1_unique_tok".to_vec()
            } else {
                format!("clustered_unchanged_{i}").into_bytes()
            };
            txn.put(
                "cdocs",
                make_row(
                    i,
                    b"active",
                    b"alice",
                    unit_vec(4, i as usize),
                    &[(1, 1.0)],
                    &body,
                    1,
                ),
            )?;
        }
        Ok(())
    })
    .unwrap();
    let (snap_v1, _g1) = db.snapshot();
    db.checkpoint().unwrap();

    // Commit 2 (epoch 2): overwrite PK=7 in place on the clustered table.
    db.transaction(|txn| {
        txn.put(
            "cdocs",
            make_row(
                7,
                b"active",
                b"alice",
                unit_vec(4, 3),
                &[(1, 2.0)],
                b"clustered_hist_v2_current_tok",
                1,
            ),
        )?;
        Ok(())
    })
    .unwrap();
    db.checkpoint().unwrap();

    // Force a full cold rebuild from runs under history_retention = 256 (no
    // explicit pin at epoch 1, only history_floor = 0) by removing global.idx
    // and reopening.
    let tid = db.table("cdocs").unwrap().lock().table_id();
    drop(_g1);
    drop(db);
    let idx_path = dir
        .path()
        .join("tables")
        .join(tid.to_string())
        .join("_idx")
        .join("global.idx");
    if idx_path.exists() {
        std::fs::remove_file(&idx_path).unwrap();
    }
    let (db, profile) = OpenProfile::capture(|| Database::open(dir.path()).unwrap());
    assert!(
        profile.index_rebuild_from_runs_ns > 0,
        "reopen without global.idx must trigger rebuild_indexes_from_runs"
    );

    let hist_v1 = db
        .query_for_current_principal_at_snapshot(
            "cdocs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"clustered_hist_v1_unique_tok".to_vec(),
            }),
            None,
            snap_v1,
        )
        .unwrap();
    assert_eq!(hist_v1.len(), 1);
    assert_eq!(hist_v1[0].columns[&1], Value::Int64(7));

    let cur_v1_leak = db
        .query_for_current_principal(
            "cdocs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"clustered_hist_v1_unique_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert!(cur_v1_leak.is_empty());

    let cur_v2 = db
        .query_for_current_principal(
            "cdocs",
            &Query::new().and(Condition::FmContains {
                column_id: 6,
                pattern: b"clustered_hist_v2_current_tok".to_vec(),
            }),
            None,
        )
        .unwrap();
    assert_eq!(cur_v2.len(), 1);
    assert_eq!(cur_v2[0].columns[&1], Value::Int64(7));
}
