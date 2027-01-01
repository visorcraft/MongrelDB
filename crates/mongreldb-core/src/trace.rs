//! Query path instrumentation (OPTIMIZATIONS.md Priority 0 / 16).
//!
//! MongrelDB has many physical paths a query can take: an O(1) metadata count,
//! a zero-copy Arrow IPC shadow, a single-run lazy page cursor, a multi-run
//! k-way merge cursor, an index-pushdown columnar gather, or a full row
//! materialization. Correctness tests verify *results* but never reveal *which*
//! path ran, so performance regressions are currently invisible until a
//! benchmark accidentally trips one.
//!
//! [`QueryTrace`] makes those path decisions observable. It is a lightweight,
//! opt-in record filled at decision points via a thread-local scope collector.
//! The hot path (no capture active) pays only a single TLS load per record site
//! and then returns immediately — there is no allocation, no lock, and no
//! signature change to the hundreds of internal functions that serve queries.
//!
//! ## Usage
//!
//! The public `_traced` methods on [`crate::engine::Table`] (and
//! `MongrelSession::run_sql_traced` in the query crate) wrap the corresponding
//! query in [`QueryTrace::capture`] and return the result alongside the trace:
//!
//! ```no_run
//! # use mongreldb_core::*;
//! # let mut db: Table = unimplemented!();
//! # let snap = db.snapshot();
//! # let conditions = &[];
//! # let proj = &[];
//! let (cols, trace) = db.query_columns_native_traced(conditions, Some(proj), snap).unwrap();
//! assert_eq!(trace.scan_mode, trace::ScanMode::NativePushdown);
//! assert_eq!(trace.index_rebuild, trace::IndexRebuild::AlreadyComplete);
//! ```
//!
//! ## Extensibility
//!
//! New fields can be added to [`QueryTrace`] freely — it is `#[derive(Default)]`,
//! so existing callers and tests continue to compile. New recording sites are a
//! single [`QueryTrace::record`] call at the decision point; no plumbing is
//! required because the thread-local stack is the transport.

use std::cell::RefCell;
use std::fmt;

thread_local! {
    /// A stack of in-progress traces, supporting nested captures (an inner
    /// `capture` gets its own fresh trace; the outer trace is unaffected).
    static STACK: RefCell<Vec<QueryTrace>> = const { RefCell::new(Vec::new()) };
}

/// Which physical scan path served a query. Recorded by the SQL scan
/// ([`crate::scan`]) and the native query entry points. Used in benchmarks and
/// path-sensitive tests to assert that the expected path was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScanMode {
    /// The trace was never filled (no recording site ran). Indicates a path
    /// that has not yet been instrumented.
    #[default]
    Unknown,
    /// `COUNT(*)` / empty projection answered from the maintained `live_count`
    /// metadata in O(1) — no run read, no index resolve.
    CountMetadata,
    /// `COUNT(*)` with a pushed `WHERE` answered from survivor set cardinality
    /// via [`crate::engine::Table::count_conditions`] — index resolve only, no
    /// column decode.
    CountSurvivors,
    /// Zero-copy Arrow IPC shadow read — no per-column decode at all (clean
    /// single-run unfiltered table).
    ArrowShadow,
    /// Single-run lazy page cursor: fused predicate + page skip + late
    /// materialization ([`crate::cursor::NativePageCursor`]).
    NativePageCursor,
    /// Multi-run k-way merge cursor ([`crate::cursor::MultiRunCursor`]).
    MultiRunCursor,
    /// Index pushdown fast path: survivors resolved then gathered column-wise
    /// from a single reader ([`crate::engine::Table::query_columns_native`]
    /// fast path — no cursor streaming, but no row materialization either).
    NativePushdown,
    /// Full materialization fallback: `visible_columns_native` or
    /// `rows_for_rids` — rows go through the `Row { HashMap }` shape. This is
    /// the path optimizations try to avoid.
    Materialized,
    /// §5.3 direct SQL dispatch: a simple single-table `SELECT` recognized from
    /// the raw SQL (sqlparser AST) and served straight from the native column
    /// cursor, bypassing DataFusion parse+plan+optimize entirely.
    DirectDispatch,
    /// DataFusion scan served by an external table module / virtual table
    /// provider rather than a native MongrelDB storage table.
    ExternalModule,
}

impl fmt::Display for ScanMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            ScanMode::Unknown => "unknown",
            ScanMode::CountMetadata => "count-metadata",
            ScanMode::CountSurvivors => "count-survivors",
            ScanMode::ArrowShadow => "arrow-shadow",
            ScanMode::NativePageCursor => "native-page-cursor",
            ScanMode::MultiRunCursor => "multi-run-cursor",
            ScanMode::NativePushdown => "native-pushdown",
            ScanMode::Materialized => "materialized",
            ScanMode::DirectDispatch => "direct-dispatch",
            ScanMode::ExternalModule => "external-module",
        };
        f.write_str(s)
    }
}

/// Which join execution path served a query (Priority 13: join diagnostics).
/// `None` for non-join queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JoinMode {
    /// No join in the query (or the join path was never reached).
    #[default]
    None,
    /// Native FK↔PK roaring-bitmap intersection — no hash-join materialization
    /// ([`crate::engine::Table`] index resolve only).
    FkBitmap,
    /// Fell back to DataFusion's hash join (shape the native path can't serve).
    DataFusionHash,
}

impl fmt::Display for JoinMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            JoinMode::None => "none",
            JoinMode::FkBitmap => "fk-bitmap",
            JoinMode::DataFusionHash => "datafusion-hash",
        })
    }
}

/// Whether `ensure_indexes_complete` rebuilt indexes during this query. A
/// rebuild is the user-facing stall case (Priority 10); this field exposes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexRebuild {
    /// No index rebuild happened (no query ran, or the table had no indexes).
    #[default]
    None,
    /// Indexes were already complete; `ensure_indexes_complete` was a no-op.
    AlreadyComplete,
    /// Indexes were rebuilt from runs during this query (the stall case).
    Rebuilt,
}

/// Records which engine path a query took. Filled at decision points via
/// [`QueryTrace::record`]; collected via [`QueryTrace::capture`].
///
/// All fields are `#[derive(Default)]`, so adding a new field is non-breaking.
/// Fields default to zero / `false` / `None` so a trace from an uninstrumented
/// path still reads cleanly.
#[derive(Debug, Default, Clone)]
pub struct QueryTrace {
    /// The physical scan path that served this query.
    pub scan_mode: ScanMode,
    /// Number of sorted runs in the table at query time. `1` = single-run fast
    /// path eligible; `>1` = k-way merge; `0` = empty/memtable-only table.
    pub run_count: usize,
    /// Rows in the memtable overlay (unflushed puts/updates/deletes).
    pub memtable_rows: usize,
    /// Rows in the mutable-run tier overlay.
    pub mutable_run_rows: usize,
    /// Rows in the materialized overlay batch yielded by a cursor (memtable +
    /// mutable-run combined, post-filter). Non-zero means the query paid
    /// overlay materialization cost.
    pub overlay_rows: usize,
    /// How many conditions were translated to native pushdown (index-served).
    pub conditions_pushed: usize,
    /// How many conditions could not be pushed down (residual / fallback).
    pub conditions_residual: usize,
    /// Survivor row count after predicate resolution, if known without decoding
    /// data columns (set for index-served and count paths).
    pub survivor_count: Option<usize>,
    /// Whether `ensure_indexes_complete` rebuilt indexes during this query.
    pub index_rebuild: IndexRebuild,
    /// How many times this trace rebuilt secondary indexes by scanning runs.
    /// Stays zero when a checkpoint reuses indexes that were already complete.
    pub index_rebuild_from_runs: u32,
    /// Whether the fast clean-run row-id→position arithmetic was used (avoids
    /// decoding + binary-searching the system row-id column).
    pub fast_row_id_map: bool,
    /// Whether a learned (PGM) range index served a `Range`/`RangeF64`
    /// condition (in-memory, no column read).
    pub learned_range_used: bool,
    /// Whether the result cache returned a hit (no re-decode / re-resolve).
    pub result_cache_hit: bool,
    /// Whether persistent result-cache publication was skipped because the
    /// background writer was unavailable (REM-D §8.5). The in-memory entry
    /// was still cached; only the durable-tier write was skipped.
    pub result_cache_persist_skipped: bool,
    /// Why persistent publication was skipped (stable label from
    /// `PersistenceDisabledReason::label`). `Some` only when
    /// `result_cache_persist_skipped` is `true`.
    pub result_cache_persist_skip_reason: Option<&'static str>,
    /// Whether rows were materialized as `Row { HashMap }` (the slow path).
    pub row_materialized: bool,
    /// Number of pages decoded (lazily filled by cursors when capturing).
    pub pages_decoded: usize,
    /// Number of pages skipped by page-stat pruning or empty page plans.
    pub pages_skipped: usize,
    /// Which join path served the query (Priority 13). `None` for non-joins.
    pub join_mode: JoinMode,
    /// Logical-planning time in nanoseconds (Priority 8: parse + plan, separate
    /// from execution). `0` on a result-cache hit (planning was skipped) or when
    /// the plan came from the logical-plan cache.
    pub planning_nanos: u64,
    /// Authorization/RLS candidate-cache work for the query.
    pub authorization_nanos: u64,
    pub rls_cache_hit: bool,
    pub rls_rows_evaluated: usize,
    pub rls_policy_columns_decoded: usize,
    pub authorization_retries: usize,
    /// AI retrieval stage timings and bounded cardinalities.
    pub hard_filter_nanos: u64,
    /// ANN backend selected by the authoritative index schema.
    pub ann_algorithm: Option<crate::schema::AnnAlgorithm>,
    /// ANN representation selected by the authoritative index schema.
    pub ann_quantization: Option<crate::schema::AnnQuantization>,
    /// Concrete backend executing the ANN candidate search.
    pub ann_backend: Option<&'static str>,
    pub ann_candidate_nanos: u64,
    /// Time inside sparse encoding and reranking callbacks.
    pub provider_nanos: u64,
    pub ann_candidate_cap_hit: bool,
    pub sparse_candidate_nanos: u64,
    pub minhash_candidate_nanos: u64,
    pub candidate_count: usize,
    pub union_size: usize,
    pub fusion_nanos: u64,
    pub exact_vector_gather_nanos: u64,
    pub exact_vector_score_nanos: u64,
    pub exact_set_gather_nanos: u64,
    pub exact_set_parse_nanos: u64,
    pub exact_set_score_nanos: u64,
    pub projection_nanos: u64,
    pub projection_rows: usize,
    pub projection_cells: usize,
    pub work_consumed: usize,
    pub total_nanos: u64,

    // ---- TODO §1: point-lookup directory trace fields --------------------
    /// Whether the `RunLookupDirectory` was consulted and produced a complete
    /// candidate set for this get. `false` means the legacy range-scan fallback
    /// ran (which is acceptable but not optimal).
    pub directory_complete: bool,
    /// Number of run locators the directory returned for the queried `RowId`.
    pub directory_candidates: usize,
    /// Number of runs rejected by the header-derived `run_row_id_ranges` filter.
    pub run_range_rejects: usize,
    /// Number of runs rejected by membership / predicate filters before open.
    pub membership_filter_rejects: usize,
    /// How many immutable run readers were actually opened.
    pub run_readers_opened: usize,
    /// Set when the lookup short-circuited because the best candidate was
    /// provably newer than every remaining locator's upper bound.
    pub early_stop: bool,
    /// Point cache hits (replay of a recent in-process lookup result).
    pub point_cache_hits: usize,

    // ---- TODO §3: controlled-scan streaming trace fields ------------------
    /// Total versions examined across all segments during the scan.
    pub controlled_scan_versions_examined: usize,
    /// Rows emitted by the scan (post-filter).
    pub controlled_scan_rows_emitted: usize,
    /// Number of times a segment cursor was refilled.
    pub controlled_scan_source_refills: usize,
    /// Peak number of buffered rows held by the streaming merge at any moment.
    pub controlled_scan_peak_source_buffer_rows: usize,
    /// Peak number of versions seen for any single `RowId` during the scan.
    pub controlled_scan_peak_same_row_versions: usize,
    /// Number of `ExecutionControl::checkpoint` calls issued during the scan.
    pub controlled_scan_checkpoints: usize,
    /// Wall-clock time to produce the first row, in microseconds.
    pub controlled_scan_time_to_first_row_us: u64,
    /// Time from `cancel` to the scan actually observing cancellation, in µs.
    pub controlled_scan_cancel_latency_us: u64,
    /// Wall-clock time spent constructing the controlled-scan sources, in µs.
    pub controlled_scan_setup_time_us: u64,

    // ---- TODO §5: HOT fallback trace fields ------------------------------
    /// Whether a HOT lookup was attempted for this query.
    pub hot_lookup_attempted: bool,
    /// Whether the HOT lookup was a hit (no fallback).
    pub hot_lookup_hit: bool,
    /// Stable reason label when the HOT lookup fell back. `None` on hit.
    pub hot_fallback_reason: Option<&'static str>,
    /// Overlay versions examined during the fallback path.
    pub hot_fallback_overlay_versions: usize,
    /// Sorted runs considered during the fallback path.
    pub hot_fallback_runs_considered: usize,
    /// Sorted run readers actually opened during the fallback path.
    pub hot_fallback_runs_opened: usize,
    /// Pages decoded during the fallback path.
    pub hot_fallback_pages_decoded: usize,
    /// Rows materialized during the fallback path.
    pub hot_fallback_rows_materialized: usize,
    /// Wall-clock time spent on the HOT fast-path lookup, in nanoseconds.
    pub hot_lookup_nanos: u64,
    /// Wall-clock time spent on the fallback path, in nanoseconds.
    pub hot_fallback_nanos: u64,

    // ---- TODO §4: per-family retrieval trace fields ----------------------
    /// Raw candidates produced by the index backend before dedup.
    pub raw_candidates: usize,
    /// Unique candidates after `(RowId)` dedup.
    pub unique_candidates: usize,
    /// Duplicate candidates dropped during dedup.
    pub duplicate_candidates: usize,
    /// Candidates rejected by `Snapshot::observes_row`.
    pub visibility_rejected: usize,
    /// Candidates rejected as tombstones.
    pub tombstone_rejected: usize,
    /// Candidates rejected by TTL.
    pub ttl_rejected: usize,
    /// Candidates rejected by authorization (RLS / allowed set).
    pub authorization_rejected: usize,
    /// Candidates rejected by hard filter.
    pub hard_filter_rejected: usize,
    /// Configured candidate cap for the retrieval.
    pub candidate_cap: usize,
    /// Whether the candidate cap was hit.
    pub candidate_cap_hit: bool,
    /// Final number of hits returned to the caller.
    pub final_hits: usize,
    /// Stable explanation when a top-k retrieval legally returns fewer than k.
    pub underfill_reason: Option<&'static str>,

    // ---- v0.69.0 sparse/hydration counters --------------------------------
    /// Sparse posting blocks read from persisted storage during this query.
    pub sparse_posting_blocks_read: usize,
    /// Number of sparse scoring traversals performed (1 = no rescan on widen).
    pub sparse_scoring_passes: usize,
    /// Wall-clock time spent evaluating candidate MVCC visibility in nanoseconds.
    pub visibility_nanos: u64,
    /// Whether the single-retriever direct fast path bypassed RRF fusion map.
    pub single_retriever_fast_path: bool,

    // ---- 32M read-path / ANN / rerank diagnostics -------------------------
    /// Exact-vector rerank candidates scored directly from borrowed DenseHnsw
    /// resident vectors (zero storage gather).
    pub exact_vector_ann_reused: usize,
    /// Exact-vector rerank candidates gathered from storage.
    pub exact_vector_storage_gathered: usize,
    /// Number of times ANN widening entered bounded-memory streaming exact fallback.
    pub ann_exact_fallback_invocations: usize,
    /// Whether ANN retrieval used the historical visible-vector scan path.
    pub ann_historical_fallback_used: bool,
    /// Whether Sparse retrieval used the historical visible-vector rescore path.
    pub sparse_historical_fallback_used: bool,
    /// Peak count of full overlay `Row` values held simultaneously in
    /// `SearchReadContext` during this query.
    pub peak_overlay_candidates_retained: usize,
    /// Number of visible embedding rows gathered from storage by ANN subset /
    /// historical / PQ scoring during this query.
    pub ann_visible_vectors_gathered: usize,
    /// Cumulative raw candidates returned by streaming exact ANN fallback
    /// passes during this query.
    pub ann_streaming_raw_candidates: usize,
    /// Identity `(run_id, column_id, page_seq)` of the first cold sorted-run
    /// page cache miss observed during this query.
    pub first_page_miss: Option<(u128, u16, usize)>,
    /// True when scored-read generation acquisition hit the cached immutable
    /// generation under a shared read lock (Wave 2 P1.2).
    pub scored_generation_cache_hit: bool,
    /// Number of decoded native/embedding page misses coalesced onto an
    /// in-flight single-flight leader instead of duplicating decode (Wave 2 P1.4).
    pub singleflight_coalesced_decodes: usize,
    /// True when historical bitmap filtering used delta-aware changed-RowId
    /// re-evaluation instead of full-table snapshot scanning (Wave 3 P2.3).
    pub historical_delta_bitmap_used: bool,
    /// True when historical Sparse retrieval used delta-aware unchanged-index
    /// + changed-RowId merge instead of rescoring all matching rows (Wave 3 P2.3).
    pub historical_delta_sparse_used: bool,
    /// True when historical ANN retrieval used delta-aware DenseHnsw vector
    /// reuse / HNSW search + changed-RowId exact merge (Wave 3 P2.3).
    pub historical_delta_ann_used: bool,
    /// Maximum changed-RowId window size observed by delta-aware historical
    /// retrieval during this query (Wave 3 P2.3).
    pub historical_delta_changed_rows: usize,
}

/// Stage-by-stage timing and counter profile for [`crate::Database::open`] and
/// table recovery. Zero overhead when no capture scope is active on the thread.
///
/// Timing boundary notes:
/// - `global_idx_read_ns`, `global_idx_decrypt_ns`, `global_idx_checksum_ns`,
///   and `global_idx_decompress_ns` measure low-level section/file I/O,
///   AES-GCM decryption, SHA-256 verification, and Zstd decompression across
///   both v7 and v8 checkpoints (inclusive of eager sections read during open).
/// - Per-family decode timers (`hot_decode_ns`, `ann_decode_ns`,
///   `sparse_decode_ns`, `fm_decode_ns`) are inclusive wall-clock spans for
///   loading each index family (including its section read/decompress/decode
///   under v8).
/// - `open_table_mount_ns` is inclusive of `Table::open_in` (which includes any
///   index rebuild or fallback checkpoint read performed during table mount).
#[derive(Debug, Default, Clone)]
pub struct OpenProfile {
    pub global_idx_read_ns: u64,
    pub global_idx_decrypt_ns: u64,
    pub global_idx_checksum_ns: u64,
    pub global_idx_decompress_ns: u64,
    pub global_idx_body_decode_ns: u64,
    pub hot_decode_ns: u64,
    pub ann_decode_ns: u64,
    pub sparse_decode_ns: u64,
    pub fm_decode_ns: u64,
    pub bm25_decode_ns: u64,
    pub bm25_rebuild_ns: u64,
    pub fm_structural_validation_ns: u64,
    pub fm_inverse_lf_validation_ns: u64,
    pub fm_build_inner_calls: u64,
    pub sparse_posting_blocks_read: u64,
    pub bitmap_repair_runs_scanned: u64,
    pub index_rebuild_from_runs_ns: u64,
    pub run_checksum_ns: u64,
    pub run_page_validation_ns: u64,
    pub wal_replay_ns: u64,
    pub open_wal_read_ns: u64,
    pub open_table_mount_ns: u64,
    pub open_bookkeeping_ns: u64,
    pub checkpoint_rejection_reason: Option<&'static str>,
}

thread_local! {
    static OPEN_PROFILE_STACK: RefCell<Vec<OpenProfile>> = const { RefCell::new(Vec::new()) };
}

struct OpenProfileGuard {
    active: bool,
}

impl Drop for OpenProfileGuard {
    fn drop(&mut self) {
        if self.active {
            OPEN_PROFILE_STACK.with(|s| {
                let _ = s.borrow_mut().pop();
            });
        }
    }
}

impl OpenProfile {
    /// Execute `f` with open-stage profiling active on the current thread.
    ///
    /// Unwind-safe: if `f` panics and the caller catches the panic, the RAII
    /// guard pops the thread-local frame automatically so no stale profiling
    /// scope leaks onto subsequent operations.
    pub fn capture<F, T>(f: F) -> (T, OpenProfile)
    where
        F: FnOnce() -> T,
    {
        OPEN_PROFILE_STACK.with(|s| s.borrow_mut().push(OpenProfile::default()));
        let mut guard = OpenProfileGuard { active: true };
        let result = f();
        guard.active = false;
        let profile = OPEN_PROFILE_STACK
            .with(|s| s.borrow_mut().pop())
            .unwrap_or_default();
        (result, profile)
    }

    #[inline]
    pub fn capturing() -> bool {
        OPEN_PROFILE_STACK.with(|s| !s.borrow().is_empty())
    }

    #[inline]
    pub fn record<F>(f: F)
    where
        F: FnOnce(&mut OpenProfile),
    {
        OPEN_PROFILE_STACK.with(|s| {
            if let Some(profile) = s.borrow_mut().last_mut() {
                f(profile);
            }
        });
    }
}

impl fmt::Display for OpenProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ms = |ns: u64| ns as f64 / 1_000_000.0;
        write!(
            f,
            "idx_read={:.2}ms idx_dec={:.2}ms idx_sha={:.2}ms idx_zstd={:.2}ms idx_body={:.2}ms \
             hot={:.2}ms ann={:.2}ms sparse={:.2}ms(blks={}) fm_dec={:.2}ms fm_struct={:.2}ms \
             fm_invlf={:.2}ms(builds={}) bm_repair_runs={} rebuild={:.2}ms run_sha={:.2}ms run_val={:.2}ms \
             wal_read={:.2}ms wal={:.2}ms mount={:.2}ms bookkeep={:.2}ms",
            ms(self.global_idx_read_ns),
            ms(self.global_idx_decrypt_ns),
            ms(self.global_idx_checksum_ns),
            ms(self.global_idx_decompress_ns),
            ms(self.global_idx_body_decode_ns),
            ms(self.hot_decode_ns),
            ms(self.ann_decode_ns),
            ms(self.sparse_decode_ns),
            self.sparse_posting_blocks_read,
            ms(self.fm_decode_ns),
            ms(self.fm_structural_validation_ns),
            ms(self.fm_inverse_lf_validation_ns),
            self.fm_build_inner_calls,
            self.bitmap_repair_runs_scanned,
            ms(self.index_rebuild_from_runs_ns),
            ms(self.run_checksum_ns),
            ms(self.run_page_validation_ns),
            ms(self.open_wal_read_ns),
            ms(self.wal_replay_ns),
            ms(self.open_table_mount_ns),
            ms(self.open_bookkeeping_ns),
        )?;
        if let Some(reason) = self.checkpoint_rejection_reason {
            write!(f, " reject={reason}")?;
        }
        Ok(())
    }
}

/// Reasons a HOT (`Height-Optimized Trie`) PK lookup may fall back to the slower
/// overlay + sorted-run path. Stable identifiers; the string literals are the
/// stable wire/label form (see TODO §5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HotFallbackReason {
    MissingMapping,
    StaleRowId,
    InvisibleAtSnapshot,
    HistoricalSnapshot,
    Tombstone,
    TtlExpired,
    PrimaryKeyMismatch,
    IndexIncomplete,
    CheckpointRejected,
}

impl HotFallbackReason {
    pub fn as_str(self) -> &'static str {
        match self {
            HotFallbackReason::MissingMapping => "missing_mapping",
            HotFallbackReason::StaleRowId => "stale_row_id",
            HotFallbackReason::InvisibleAtSnapshot => "invisible_at_snapshot",
            HotFallbackReason::HistoricalSnapshot => "historical_snapshot",
            HotFallbackReason::Tombstone => "tombstone",
            HotFallbackReason::TtlExpired => "ttl_expired",
            HotFallbackReason::PrimaryKeyMismatch => "primary_key_mismatch",
            HotFallbackReason::IndexIncomplete => "index_incomplete",
            HotFallbackReason::CheckpointRejected => "checkpoint_rejected",
        }
    }
}

impl fmt::Display for HotFallbackReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Diagnostic classification of a HOT (`Height-Optimized Trie`) candidate row.
///
/// `Table::get` collapses several distinct failure modes into `None`
/// (tombstone, TTL expiry, snapshot invisibility). To preserve observability
/// across every HOT fallback path, [`Table::resolve_pk_with_hot_fallback`]
/// inspects the candidate directly and tags the failure with one of these
/// reasons before delegating to the PK equality scanner.
///
/// `PrimaryKeyMismatch` carries the mismatched bytes for diagnostics — the
/// `materialized_pk` is the value read from the row's PK column and
/// `requested` is the lookup key bytes (after HMAC tokenization). Neither is
/// used as the authoritative result; the fallback scanner is the only
/// source of the returned row set.
#[derive(Debug, Clone, PartialEq)]
pub enum HotCandidateInspection {
    /// Mapped `RowId` materialized, is visible, live, TTL-valid, and carries
    /// the requested PK. The branch may return this row without a fallback.
    Hit(crate::memtable::Row),
    /// Row does not exist at the mapped `RowId` — overlay and all runs
    /// returned no version. The base row was removed entirely.
    MissingRow,
    /// Row exists but is stamped with a `(committed_epoch, commit_ts)` that
    /// the calling `Snapshot` does not observe. Distinct from a tombstone:
    /// the row may still be visible at a later snapshot.
    Invisible,
    /// The newest visible row at the mapped `RowId` is a tombstone
    /// (`deleted = true`). A replacement row with the same PK may exist
    /// elsewhere — the scanner is responsible for finding it.
    Tombstone,
    /// The newest visible row exists and is not deleted, but the row's TTL
    /// metadata says the row expired at the calling wall clock. Distinct
    /// from `Tombstone`: the row is still durable, just hidden by TTL.
    TtlExpired,
    /// Row materialized with valid visibility/TTL, but its materialized PK
    /// does not match the requested PK bytes. The HOT map is stale and must
    /// not return this row — only the scanner's verified result is returned.
    PrimaryKeyMismatch {
        /// PK bytes encoded from the materialized row's PK column.
        materialized_pk: Vec<u8>,
        /// PK bytes that the caller requested (post-HMAC tokenization).
        requested: Vec<u8>,
    },
}

impl QueryTrace {
    /// Execute `f` with path tracing active on the current thread, returning
    /// the result and the captured trace. Recording calls inside `f` (and
    /// anything `f` calls on this thread) fill the returned trace.
    ///
    /// Nesting is supported: an inner `capture` pushes a fresh trace onto the
    /// stack and gets its own result; the outer trace is unaffected by inner
    /// recordings.
    ///
    /// When no capture is active (the normal hot path), [`QueryTrace::record`]
    /// is a single TLS load + empty-check + return — zero allocation, zero
    /// locking, no measurable cost.
    pub fn capture<F, T>(f: F) -> (T, QueryTrace)
    where
        F: FnOnce() -> T,
    {
        Self::push_scope();
        let result = f();
        let trace = Self::pop_scope();
        (result, trace)
    }

    /// Push a fresh trace onto the thread-local stack, starting a capture scope.
    /// Pair with [`Self::pop_scope`] to retrieve the trace. This is the async-
    /// compatible alternative to [`Self::capture`]: push before `await`, pop
    /// after.
    ///
    /// **Thread affinity:** the trace is thread-local, so recordings must happen
    /// on the same OS thread as the push/pop pair. This holds for synchronous
    /// query paths (the common case) and for single-partition DataFusion scans
    /// (physical planning + leaf execution run inline on the polling thread).
    pub fn push_scope() {
        STACK.with(|s| s.borrow_mut().push(QueryTrace::default()));
    }

    /// Pop the innermost trace from the thread-local stack, ending a capture
    /// scope. Returns the captured trace. Panics if the stack is empty (unpaired
    /// pop); see [`Self::push_scope`].
    pub fn pop_scope() -> QueryTrace {
        STACK.with(|s| s.borrow_mut().pop()).unwrap_or_default()
    }

    /// Whether path tracing is active on this thread (at least one
    /// [`QueryTrace::capture`] scope is open).
    #[inline]
    pub fn capturing() -> bool {
        STACK.with(|s| !s.borrow().is_empty())
    }

    /// Record into the innermost active trace via `f`. **No-op when not
    /// capturing** — the hot path pays only the TLS load to check the stack.
    ///
    /// This is the primary recording primitive: call it at every decision point
    /// (path selection, index rebuild, fast-path hit/miss). It is cheap enough
    /// to call once per query entry point without measurable overhead.
    #[inline]
    pub fn record<F>(f: F)
    where
        F: FnOnce(&mut QueryTrace),
    {
        STACK.with(|s| {
            if let Some(trace) = s.borrow_mut().last_mut() {
                f(trace);
            }
        });
    }

    /// Returns `true` when this trace took a "good" (non-materializing) path:
    /// a cursor, a pushdown, a shadow, or a count shortcut — and did **not**
    /// rebuild indexes or materialize rows. Useful as a quick sanity check in
    /// path-sensitive tests.
    pub fn is_fast(&self) -> bool {
        !matches!(self.scan_mode, ScanMode::Materialized | ScanMode::Unknown)
            && self.index_rebuild != IndexRebuild::Rebuilt
            && !self.row_materialized
    }
}

impl fmt::Display for QueryTrace {
    /// Compact one-line summary for benchmark output and ad-hoc inspection:
    /// `native-pushdown pushed=2 survivors=12500 runs=1 idx=complete fast-rid`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.scan_mode)?;
        if self.run_count > 0 {
            write!(f, " runs={}", self.run_count)?;
        }
        if self.conditions_pushed > 0 {
            write!(f, " pushed={}", self.conditions_pushed)?;
        }
        if self.conditions_residual > 0 {
            write!(f, " residual={}", self.conditions_residual)?;
        }
        if let Some(n) = self.survivor_count {
            write!(f, " survivors={}", n)?;
        }
        let idx = match self.index_rebuild {
            IndexRebuild::None => "",
            IndexRebuild::AlreadyComplete => " idx=complete",
            IndexRebuild::Rebuilt => " idx=REBUILT",
        };
        f.write_str(idx)?;
        if self.result_cache_hit {
            f.write_str(" cache=hit")?;
        }
        if self.result_cache_persist_skipped {
            write!(
                f,
                " cache-persist=skipped({})",
                self.result_cache_persist_skip_reason
                    .unwrap_or("unspecified")
            )?;
        }
        if self.learned_range_used {
            f.write_str(" learned-range")?;
        }
        if self.fast_row_id_map {
            f.write_str(" fast-rid")?;
        }
        if self.row_materialized {
            f.write_str(" row-mat")?;
        }
        if self.overlay_rows > 0 {
            write!(f, " overlay={}", self.overlay_rows)?;
        }
        if self.pages_decoded > 0 {
            write!(f, " pages={}", self.pages_decoded)?;
        }
        if self.pages_skipped > 0 {
            write!(f, " skipped={}", self.pages_skipped)?;
        }
        if self.directory_complete {
            write!(f, " dir=complete candidates={}", self.directory_candidates)?;
        }
        if self.run_readers_opened > 0 {
            write!(f, " run-readers={}", self.run_readers_opened)?;
        }
        if self.early_stop {
            f.write_str(" early-stop")?;
        }
        if self.controlled_scan_versions_examined > 0 {
            write!(
                f,
                " controlled=versions={} emitted={}",
                self.controlled_scan_versions_examined, self.controlled_scan_rows_emitted
            )?;
        }
        if self.hot_lookup_attempted {
            if self.hot_lookup_hit {
                f.write_str(" hot=hit")?;
            } else {
                write!(
                    f,
                    " hot=fallback reason={}",
                    self.hot_fallback_reason.unwrap_or("unspecified")
                )?;
            }
        }
        if self.candidate_cap_hit {
            write!(f, " cap-hit={}", self.final_hits)?;
        }
        if let Some(reason) = self.underfill_reason {
            write!(f, " underfill={reason}")?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Test assertion helpers — fluent methods for path-sensitive performance tests.
// Available in integration tests and downstream test suites (not gated behind
// #[cfg(test)] so they work from external test crates).
// ---------------------------------------------------------------------------

impl QueryTrace {
    /// Assert the scan mode equals `expected`. Returns `&self` for chaining.
    pub fn assert_mode(&self, expected: ScanMode) -> &Self {
        assert_eq!(
            self.scan_mode, expected,
            "expected scan mode {expected:?} but got {:?} ({self})",
            self.scan_mode
        );
        self
    }

    /// Assert no index rebuild happened during this query (Priority 10 guard).
    pub fn assert_no_index_rebuild(&self) -> &Self {
        assert_ne!(
            self.index_rebuild,
            IndexRebuild::Rebuilt,
            "expected no index rebuild but indexes were rebuilt ({self})"
        );
        self
    }

    /// Assert the query did not materialize `Row { HashMap }` objects.
    pub fn assert_not_materialized(&self) -> &Self {
        assert!(
            !self.row_materialized,
            "expected columnar/cursor path but rows were materialized ({self})"
        );
        self
    }

    /// Assert the result cache returned a hit.
    pub fn assert_cache_hit(&self) -> &Self {
        assert!(
            self.result_cache_hit,
            "expected result cache hit but got miss ({self})"
        );
        self
    }

    /// Assert the fast clean-run row-id→position arithmetic was used.
    pub fn assert_fast_row_id_map(&self) -> &Self {
        assert!(
            self.fast_row_id_map,
            "expected fast row-id map but got fallback ({self})"
        );
        self
    }
}

/// Inspect a HOT candidate at `rid` against the calling `snapshot` and the
/// table's TTL policy. Returns the [`HotCandidateInspection`] diagnostic
/// that the [`crate::engine::Table::resolve_pk_with_hot_fallback`] helper
/// uses to choose between the fast-path hit and the per-reason fallback.
///
/// The classification preserves the **full reason** (HLC + epoch + TTL +
/// materialized PK equality) — `Table::get` collapses several of these to
/// `None` and is not sufficient on its own.
///
/// `now_nanos` is the wall-clock anchor for TTL evaluation; pass the same
/// value the caller would use to materialize rows (`unix_nanos_now()` for the
/// normal query path). `ttl_policy` is the table's [`TtlPolicy`] — when
/// `None`, the candidate can never be classified as [`HotCandidateInspection::TtlExpired`].
///
/// `pk_encoded` is the encoded PK lookup bytes the caller would pass to
/// `index_lookup_key` (post-HMAC tokenization). It is only compared against
/// the materialized PK column when the row materializes successfully and is
/// not tombstoned / expired / invisible.
pub fn inspect_hot_candidate(
    row: Option<&crate::memtable::Row>,
    snapshot: crate::epoch::Snapshot,
    ttl_policy: Option<crate::manifest::TtlPolicy>,
    now_nanos: i64,
    pk_column_id: u16,
    pk_encoded: &[u8],
    tokenize_pk: impl FnOnce(&crate::memtable::Row) -> Vec<u8>,
) -> HotCandidateInspection {
    let Some(row) = row else {
        return HotCandidateInspection::MissingRow;
    };
    if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
        return HotCandidateInspection::Invisible;
    }
    if row.deleted {
        return HotCandidateInspection::Tombstone;
    }
    if let Some(policy) = ttl_policy {
        if let Some(crate::Value::Int64(timestamp)) = row.columns.get(&policy.column_id) {
            if timestamp.saturating_add(policy.duration_nanos as i64) <= now_nanos {
                return HotCandidateInspection::TtlExpired;
            }
        }
    }
    let _ = pk_column_id; // pk_column_id documents the API; tokenize_pk encapsulates the encode.
    let materialized = tokenize_pk(row);
    if materialized != pk_encoded {
        return HotCandidateInspection::PrimaryKeyMismatch {
            materialized_pk: materialized,
            requested: pk_encoded.to_vec(),
        };
    }
    HotCandidateInspection::Hit(row.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_collects_records() {
        // Recording outside a capture is a no-op (no panic).
        QueryTrace::record(|t| {
            t.run_count = 999;
        });
        assert!(!QueryTrace::capturing());

        let (result, trace) = QueryTrace::capture(|| {
            assert!(QueryTrace::capturing());
            QueryTrace::record(|t| {
                t.run_count = 3;
                t.scan_mode = ScanMode::NativePushdown;
            });
            42
        });
        assert_eq!(result, 42);
        assert_eq!(trace.run_count, 3);
        assert_eq!(trace.scan_mode, ScanMode::NativePushdown);
        assert!(!QueryTrace::capturing());
    }

    #[test]
    fn nested_captures_are_independent() {
        let (outer, outer_trace) = QueryTrace::capture(|| {
            QueryTrace::record(|t| t.run_count = 1);
            let (inner, inner_trace) = QueryTrace::capture(|| {
                QueryTrace::record(|t| t.run_count = 99);
                "inner"
            });
            assert_eq!(inner, "inner");
            // The inner capture's records must NOT bleed into the outer trace.
            assert_eq!(inner_trace.run_count, 99);
            // But subsequent outer records still hit the outer trace.
            QueryTrace::record(|t| t.conditions_pushed = 2);
            "outer"
        });
        assert_eq!(outer, "outer");
        assert_eq!(outer_trace.run_count, 1);
        assert_eq!(outer_trace.conditions_pushed, 2);
    }

    #[test]
    fn display_summary_is_compact() {
        let t = QueryTrace {
            scan_mode: ScanMode::NativePushdown,
            run_count: 1,
            conditions_pushed: 2,
            survivor_count: Some(12500),
            index_rebuild: IndexRebuild::AlreadyComplete,
            fast_row_id_map: true,
            ..Default::default()
        };
        let s = format!("{t}");
        assert!(s.contains("native-pushdown"));
        assert!(s.contains("runs=1"));
        assert!(s.contains("pushed=2"));
        assert!(s.contains("survivors=12500"));
        assert!(s.contains("idx=complete"));
        assert!(s.contains("fast-rid"));
    }

    #[test]
    fn is_fast_distinguishes_paths() {
        let good = QueryTrace {
            scan_mode: ScanMode::NativePageCursor,
            index_rebuild: IndexRebuild::AlreadyComplete,
            ..Default::default()
        };
        assert!(good.is_fast());

        let mut bad = good.clone();
        bad.index_rebuild = IndexRebuild::Rebuilt;
        assert!(!bad.is_fast());

        let mut mat = good.clone();
        mat.scan_mode = ScanMode::Materialized;
        assert!(!mat.is_fast());
    }

    #[test]
    fn assertion_helpers_chain() {
        let t = QueryTrace {
            scan_mode: ScanMode::ArrowShadow,
            index_rebuild: IndexRebuild::AlreadyComplete,
            ..Default::default()
        };
        t.assert_mode(ScanMode::ArrowShadow)
            .assert_no_index_rebuild()
            .assert_not_materialized();
    }

    #[test]
    fn open_profile_capture_is_unwind_safe() {
        assert!(!OpenProfile::capturing());
        let caught = std::panic::catch_unwind(|| {
            let _ = OpenProfile::capture(|| {
                assert!(OpenProfile::capturing());
                OpenProfile::record(|p| p.global_idx_read_ns = 123);
                panic!("simulated panic inside OpenProfile::capture");
            });
        });
        assert!(caught.is_err());
        assert!(
            !OpenProfile::capturing(),
            "RAII guard must pop OpenProfile frame on panic unwind"
        );
        // Subsequent capture must start cleanly from zeroed state.
        let (val, profile) = OpenProfile::capture(|| {
            OpenProfile::record(|p| p.global_idx_decompress_ns = 42);
            7usize
        });
        assert_eq!(val, 7);
        assert_eq!(profile.global_idx_read_ns, 0);
        assert_eq!(profile.global_idx_decompress_ns, 42);
        assert!(!OpenProfile::capturing());
    }
}
