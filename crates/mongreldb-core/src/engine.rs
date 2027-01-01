//! The engine tying the write and read paths together.
//!
//! Sub-ms writes: [`Table::put`] appends to the WAL **without fsyncing**, upserts
//! the Bε-tree memtable, and updates the in-memory HOT index + secondary
//! indexes. A batch-driven [`Table::commit`] does the group `fsync` and bumps the
//! epoch. [`Table::flush`] commits, drains the memtable into an immutable sorted
//! run, and rotates the WAL. Reads merge versions across the live memtable and
//! all sorted runs ([`Table::get`], [`Table::visible_rows`]).

use crate::columnar;
use crate::cursor::NativePageCursor;
use crate::encryption::Kek;
use crate::encryption::DEK_LEN;
use crate::epoch::{Epoch, EpochAuthority, EpochGuard, MaintenanceReceipt, Snapshot, VersionStamp};
use crate::global_idx;
use crate::index::{
    AnnIndex, BitmapIndex, Bm25Index, ColumnLearnedRange, FmIndex, HotIndex, IndexGeneration,
    MinHashIndex, SparseIndex,
};
use crate::manifest::{self, Manifest, RunRef, TtlPolicy};
use crate::memtable::{Memtable, MemtableVisibleVersionCursor, Row, Value};
use crate::mutable_run::{MutableRun, MutableRunVisibleVersionCursor};
use crate::result_cache::{
    DrainOutcome, PersistContext, PersistenceDisabledReason, PersistentCacheIdentity,
    PersistentPublicationState, FRAME_MAGIC,
};
use crate::row_id_set::RowIdSet;
use crate::rowid::{RowId, RowIdAllocator};
use crate::schema::{AlterColumn, ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId};
use crate::sorted_run::{RunReader, RunVisibleVersion, RunVisibleVersionCursor, RunWriter};
use crate::txn::{GroupCommit, OwnedRow};
use crate::wal::{Op, SharedWal, Wal};
use crate::{MongrelError, Result};
use arc_swap::ArcSwap;
use mongreldb_types::hlc::HlcTimestamp;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;
use zeroize::Zeroizing;

pub const WAL_DIR: &str = "_wal";
pub const RUNS_DIR: &str = "_runs";
pub const CACHE_DIR: &str = "_cache";
pub const META_DIR: &str = "_meta";
pub const RCACHE_DIR: &str = "_rcache";
pub const KEYS_FILENAME: &str = "keys";
pub const SCHEMA_FILENAME: &str = "schema.json";

fn derive_next_run_id(
    dir: &Path,
    runs_root: Option<&crate::durable_file::DurableRoot>,
    active: &[RunRef],
    retiring: &[crate::manifest::RetiredRun],
) -> Result<u64> {
    let mut maximum = 0_u64;
    for run_id in active
        .iter()
        .map(|run| run.run_id)
        .chain(retiring.iter().map(|run| run.run_id))
    {
        let run_id = u64::try_from(run_id)
            .map_err(|_| MongrelError::Full("run-id namespace exhausted".into()))?;
        maximum = maximum.max(run_id);
    }
    let names = match runs_root {
        Some(root) => root.list_regular_files(".")?,
        None => std::fs::read_dir(dir.join(RUNS_DIR))?
            .map(|entry| entry.map(|entry| entry.file_name()))
            .collect::<std::io::Result<Vec<_>>>()?,
    };
    for name in names {
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(digits) = name
            .strip_prefix("r-")
            .and_then(|name| name.strip_suffix(".sr"))
        else {
            continue;
        };
        let Ok(run_id) = digits.parse::<u64>() else {
            continue;
        };
        if name == format!("r-{run_id}.sr") {
            maximum = maximum.max(run_id);
        }
    }
    maximum
        .checked_add(1)
        .map(|next| next.max(1))
        .ok_or_else(|| MongrelError::Full("run-id namespace exhausted".into()))
}

/// Per-operation compression policy for SortedRun flush, checkpoint, and compaction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RunCompression {
    /// Preserve the engine default (`Zstd(3)` for flush, or the table's
    /// configured compaction Zstd level for compaction).
    #[default]
    Default,
    /// Uncompressed pages (`ALGO_PLAIN`). Never disables encryption.
    Plain,
    /// Fast LZ4 block compression (`ALGO_LZ4_*`).
    Lz4,
    /// Zstd compression at an explicit level (`1..=22`).
    Zstd(i32),
}

impl RunCompression {
    pub(crate) fn validate(self) -> Result<()> {
        if let Self::Zstd(level) = self {
            crate::columnar::validate_zstd_level(level)?;
        }
        Ok(())
    }

    pub(crate) fn resolve_for_flush(self) -> Result<crate::columnar::Compress> {
        self.validate()?;
        Ok(match self {
            Self::Default => crate::columnar::Compress::Zstd(3),
            Self::Plain => crate::columnar::Compress::Plain,
            Self::Lz4 => crate::columnar::Compress::Lz4,
            Self::Zstd(level) => crate::columnar::Compress::Zstd(level),
        })
    }

    pub(crate) fn resolve_for_compaction(
        self,
        configured_zstd_level: i32,
    ) -> Result<crate::columnar::Compress> {
        self.validate()?;
        Ok(match self {
            Self::Default => crate::columnar::Compress::Zstd(configured_zstd_level),
            Self::Plain => crate::columnar::Compress::Plain,
            Self::Lz4 => crate::columnar::Compress::Lz4,
            Self::Zstd(level) => crate::columnar::Compress::Zstd(level),
        })
    }
}

/// Operation-scoped options for [`crate::Database::checkpoint_with_options`],
/// [`crate::Database::flush_table_with_options`], [`Table::force_flush_with_options`],
/// and [`Table::compact_with_options`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CheckpointOptions {
    pub compression: RunCompression,
}

#[cfg(test)]
thread_local! {
    static FORCE_GENERIC_SEARCH_PATH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn with_forced_generic_search_path<T>(f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            FORCE_GENERIC_SEARCH_PATH.with(|flag| flag.set(self.0));
        }
    }
    let prev = FORCE_GENERIC_SEARCH_PATH.with(|flag| flag.replace(true));
    let _guard = Reset(prev);
    f()
}

#[inline]
fn force_generic_search_path() -> bool {
    #[cfg(test)]
    {
        FORCE_GENERIC_SEARCH_PATH.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

enum ResolvedCandidate {
    Absent,
    Overlay(Row),
    Run {
        run_idx: usize,
        page_seq: usize,
        local_index: usize,
    },
}

mod hybrid;

type RunPageGroup = ((usize, usize), Vec<(usize, usize)>);
type HydratedRowCells = Vec<(u16, Value)>;

/// Query-local read context shared across retrieval eligibility, RLS policy
/// evaluation, exact-vector reranking, and final projection. Lazily opens
/// `RunReader`s at most once per run and caches resolved visible physical
/// positions so later gathers read pages directly without re-opening readers
/// or re-running MVCC page resolution.
struct SearchReadContext<'a> {
    table: &'a Table,
    snapshot: Snapshot,
    query_time_nanos: i64,
    readers: Vec<Option<RunReader>>,
    resolved: std::collections::HashMap<RowId, ResolvedCandidate>,
    completion: Option<Vec<(RowId, f64)>>,
    overlay_retained: usize,
    peak_overlay_retained: usize,
}

impl Drop for SearchReadContext<'_> {
    fn drop(&mut self) {
        let peak = self.peak_overlay_retained;
        if peak > 0 {
            crate::trace::QueryTrace::record(|trace| {
                trace.peak_overlay_candidates_retained =
                    trace.peak_overlay_candidates_retained.max(peak);
            });
        }
    }
}

impl<'a> SearchReadContext<'a> {
    fn new(table: &'a Table, snapshot: Snapshot, query_time_nanos: i64) -> Self {
        let run_count = table.run_refs.len();
        let mut readers = Vec::with_capacity(run_count);
        readers.resize_with(run_count, || None);
        Self {
            table,
            snapshot,
            query_time_nanos,
            readers,
            resolved: std::collections::HashMap::new(),
            completion: None,
            overlay_retained: 0,
            peak_overlay_retained: 0,
        }
    }

    /// Evict a cached full `Overlay(Row)` for a rejected candidate (such as an
    /// RLS-denied row) so retained overlay memory stays bounded by the active
    /// eligibility batch plus final hits. Removing the map entry preserves
    /// exact semantics if anything later re-resolves `row_id`.
    fn evict_overlay(&mut self, row_id: RowId) {
        if matches!(
            self.resolved.get(&row_id),
            Some(ResolvedCandidate::Overlay(_))
        ) {
            self.resolved.remove(&row_id);
            self.overlay_retained = self.overlay_retained.saturating_sub(1);
        }
    }

    /// Evict any cached resolution (`Overlay`, `Run`, or `Absent`) for a
    /// non-winning candidate so `self.resolved` itself stays strictly `O(batch
    /// + k)` during streaming and broad filtered scans.
    fn evict_candidate(&mut self, row_id: RowId) {
        if let Some(prev) = self.resolved.remove(&row_id) {
            if matches!(prev, ResolvedCandidate::Overlay(_)) {
                self.overlay_retained = self.overlay_retained.saturating_sub(1);
            }
        }
    }

    fn reader(&mut self, run_idx: usize) -> Result<&mut RunReader> {
        if self.readers[run_idx].is_none() {
            let run_id = self.table.run_refs[run_idx].run_id;
            let reader = self.table.open_reader(run_id)?;
            crate::trace::QueryTrace::record(|trace| {
                trace.run_readers_opened = trace.run_readers_opened.saturating_add(1);
            });
            self.readers[run_idx] = Some(reader);
        }
        Ok(self.readers[run_idx].as_mut().expect("reader initialized"))
    }

    /// Resolve a candidate `RowId` against the overlay and sorted runs at
    /// `self.snapshot`, checking tombstones and TTL, and cache its physical
    /// location for subsequent RLS, rerank, and projection gathers.
    fn resolve_live(&mut self, row_id: RowId) -> Result<bool> {
        if let Some(existing) = self.resolved.get(&row_id) {
            return Ok(!matches!(existing, ResolvedCandidate::Absent));
        }
        let lookup_snapshot = self.snapshot;
        let mem = self.table.memtable.get_version_at(row_id, lookup_snapshot);
        let mutable = self
            .table
            .mutable_run
            .get_version_at(row_id, lookup_snapshot);
        let overlay = match (mem, mutable) {
            (Some(left), Some(right)) => Some(
                if crate::epoch::version_supersedes(
                    left.1.committed_epoch,
                    left.1.commit_ts,
                    right.1.committed_epoch,
                    right.1.commit_ts,
                ) {
                    left
                } else {
                    right
                },
            ),
            (Some(value), None) | (None, Some(value)) => Some(value),
            (None, None) => None,
        };
        let mut best: Option<(crate::sorted_run::ResolvedRunVersion, usize)> = None;
        for run_idx in 0..self.table.run_refs.len() {
            let run_id = self.table.run_refs[run_idx].run_id;
            if let Some(&(min_rid, max_rid)) = self.table.run_row_id_ranges.get(&run_id) {
                if row_id.0 < min_rid || row_id.0 > max_rid {
                    continue;
                }
            }
            let resolved = self
                .reader(run_idx)?
                .resolve_visible_position_at(row_id, lookup_snapshot)?;
            if let Some(version) = resolved {
                if best
                    .as_ref()
                    .map(|(current, _)| {
                        crate::epoch::version_supersedes(
                            version.stamp.epoch,
                            version.stamp.commit_ts,
                            current.stamp.epoch,
                            current.stamp.commit_ts,
                        )
                    })
                    .unwrap_or(true)
                {
                    best = Some((version, run_idx));
                }
            }
        }
        if let Some((_, row)) = overlay {
            let overlay_newer = best.as_ref().is_none_or(|(version, _)| {
                !Snapshot::version_is_newer(
                    version.stamp.epoch,
                    version.stamp.commit_ts,
                    row.committed_epoch,
                    row.commit_ts,
                )
            });
            if overlay_newer {
                if !row.deleted && !self.table.row_expired_at(&row, self.query_time_nanos) {
                    self.resolved
                        .insert(row_id, ResolvedCandidate::Overlay(row));
                    self.overlay_retained = self.overlay_retained.saturating_add(1);
                    self.peak_overlay_retained =
                        self.peak_overlay_retained.max(self.overlay_retained);
                    return Ok(true);
                }
                self.resolved.insert(row_id, ResolvedCandidate::Absent);
                return Ok(false);
            }
        }
        let Some((version, run_idx)) = best else {
            self.resolved.insert(row_id, ResolvedCandidate::Absent);
            return Ok(false);
        };
        if version.deleted {
            self.resolved.insert(row_id, ResolvedCandidate::Absent);
            return Ok(false);
        }
        if let Some(ttl) = self.table.ttl {
            if let Some(Value::Int64(timestamp)) = self.reader(run_idx)?.value_at_page_position(
                ttl.column_id,
                version.page_seq,
                version.local_index,
            )? {
                if timestamp.saturating_add(ttl.duration_nanos as i64) <= self.query_time_nanos {
                    self.resolved.insert(row_id, ResolvedCandidate::Absent);
                    return Ok(false);
                }
            }
        }
        self.resolved.insert(
            row_id,
            ResolvedCandidate::Run {
                run_idx,
                page_seq: version.page_seq,
                local_index: version.local_index,
            },
        );
        Ok(true)
    }

    /// Gather one column for `row_ids` using cached resolved positions, grouped
    /// by `(run_idx, page_seq)` so each run page is decoded at most once.
    fn gather_column_for_rids_with_context(
        &mut self,
        row_ids: &[RowId],
        column_id: u16,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<(RowId, Value)>> {
        if row_ids.is_empty() {
            return Ok(Vec::new());
        }
        let mut results: Vec<Option<Value>> = vec![None; row_ids.len()];
        let mut run_groups: Vec<RunPageGroup> = Vec::new();
        let mut group_index: Option<HashMap<(usize, usize), usize>> = None;
        let mut last_group: Option<((usize, usize), usize)> = None;
        for (slot, &row_id) in row_ids.iter().enumerate() {
            if slot & 255 == 0 {
                if let Some(ctx) = context {
                    ctx.checkpoint()?;
                }
            }
            if slot == 0 && mongreldb_fault::inject("hydrate.drop_first_row").is_err() {
                continue;
            }
            if !self.resolved.contains_key(&row_id) {
                let _ = self.resolve_live(row_id)?;
            }
            match self.resolved.get(&row_id) {
                Some(ResolvedCandidate::Overlay(row)) => {
                    // Preserve explicit Value::Null for live rows and normalize
                    // omitted / schema-evolved columns to Value::Null so RLS
                    // policy evaluation matches ordinary row materialization.
                    results[slot] =
                        Some(row.columns.get(&column_id).cloned().unwrap_or(Value::Null));
                }
                Some(ResolvedCandidate::Run {
                    run_idx,
                    page_seq,
                    local_index,
                }) => {
                    let key = (*run_idx, *page_seq);
                    if let Some((prev_key, prev_idx)) = last_group {
                        if prev_key == key {
                            run_groups[prev_idx].1.push((slot, *local_index));
                            continue;
                        }
                    }
                    let idx = if let Some(map) = group_index.as_mut() {
                        if let Some(&existing) = map.get(&key) {
                            run_groups[existing].1.push((slot, *local_index));
                            existing
                        } else {
                            let new_idx = run_groups.len();
                            run_groups.push((key, vec![(slot, *local_index)]));
                            map.insert(key, new_idx);
                            new_idx
                        }
                    } else if let Some(existing) = run_groups.iter().position(|(k, _)| *k == key) {
                        run_groups[existing].1.push((slot, *local_index));
                        existing
                    } else {
                        let new_idx = run_groups.len();
                        run_groups.push((key, vec![(slot, *local_index)]));
                        if run_groups.len() > 8 {
                            let mut map = HashMap::with_capacity(run_groups.len() * 2);
                            for (i, (k, _)) in run_groups.iter().enumerate() {
                                map.insert(*k, i);
                            }
                            group_index = Some(map);
                        }
                        new_idx
                    };
                    last_group = Some((key, idx));
                }
                _ => {}
            }
        }
        let mut local_buf: Vec<usize> = Vec::new();
        for ((run_idx, page_seq), entries) in run_groups {
            if let Some(ctx) = context {
                ctx.checkpoint()?;
            }
            local_buf.clear();
            local_buf.extend(entries.iter().map(|&(_, local_index)| local_index));
            let values = self
                .reader(run_idx)?
                .gather_page_positions(column_id, page_seq, &local_buf)?;
            for ((slot, _), maybe_val) in entries.into_iter().zip(values) {
                // Every entry here is a resolved live run version; `None` from
                // `NativeColumn::value_at` or an absent schema-evolved column
                // means SQL NULL, NOT row absence.
                results[slot] = Some(maybe_val.unwrap_or(Value::Null));
            }
        }
        let mut out = Vec::with_capacity(row_ids.len());
        for (&row_id, maybe_val) in row_ids.iter().zip(results) {
            if let Some(val) = maybe_val {
                out.push((row_id, val));
            }
        }
        Ok(out)
    }

    /// Hydrate a rank-ordered window of `row_ids` into a position-aligned
    /// buffer of projected cells without allocating nested per-row HashMaps.
    ///
    /// Row presence is determined strictly from [`ResolvedCandidate`] so live
    /// rows whose projected columns are all NULL (or whose projection is empty)
    /// are never dropped.
    fn hydrate_window(
        &mut self,
        row_ids: &[RowId],
        projection: &[u16],
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<Option<HydratedRowCells>>> {
        let mut unique_cols: Vec<u16> = Vec::with_capacity(projection.len());
        for &cid in projection {
            if !unique_cols.contains(&cid) {
                unique_cols.push(cid);
            }
        }

        let mut present = vec![false; row_ids.len()];
        let mut grid: Vec<Vec<Value>> = if unique_cols.is_empty() {
            Vec::new()
        } else {
            (0..row_ids.len())
                .map(|_| vec![Value::Null; unique_cols.len()])
                .collect()
        };
        let mut run_groups: Vec<RunPageGroup> = Vec::new();

        for (slot, &row_id) in row_ids.iter().enumerate() {
            if slot & 255 == 0 {
                if let Some(ctx) = context {
                    ctx.checkpoint()?;
                }
            }
            if slot == 0 && mongreldb_fault::inject("hydrate.drop_first_row").is_err() {
                continue;
            }
            if !self.resolved.contains_key(&row_id) {
                let _ = self.resolve_live(row_id)?;
            }
            match self.resolved.get(&row_id) {
                Some(ResolvedCandidate::Overlay(row)) => {
                    present[slot] = true;
                    if !unique_cols.is_empty() {
                        for (col_pos, &cid) in unique_cols.iter().enumerate() {
                            if let Some(val) = row.columns.get(&cid) {
                                grid[slot][col_pos] = val.clone();
                            }
                        }
                    }
                }
                Some(ResolvedCandidate::Run {
                    run_idx,
                    page_seq,
                    local_index,
                }) => {
                    present[slot] = true;
                    if !unique_cols.is_empty() {
                        let key = (*run_idx, *page_seq);
                        if let Some((_, entries)) = run_groups.iter_mut().find(|(k, _)| *k == key) {
                            entries.push((slot, *local_index));
                        } else {
                            run_groups.push((key, vec![(slot, *local_index)]));
                        }
                    }
                }
                _ => {}
            }
        }

        if unique_cols.is_empty() {
            return Ok(present.into_iter().map(|p| p.then(Vec::new)).collect());
        }

        let mut local_buf: Vec<usize> = Vec::new();
        for (col_pos, &cid) in unique_cols.iter().enumerate() {
            for ((run_idx, page_seq), entries) in &run_groups {
                if let Some(ctx) = context {
                    ctx.checkpoint()?;
                }
                local_buf.clear();
                local_buf.extend(entries.iter().map(|&(_, local_index)| local_index));
                let values = self
                    .reader(*run_idx)?
                    .gather_page_positions(cid, *page_seq, &local_buf)?;
                for (&(slot, _), maybe_val) in entries.iter().zip(values) {
                    if let Some(val) = maybe_val {
                        grid[slot][col_pos] = val;
                    }
                }
            }
        }

        let proj_positions: Vec<usize> = projection
            .iter()
            .map(|cid| {
                unique_cols
                    .iter()
                    .position(|u| u == cid)
                    .expect("projected column present in unique_cols")
            })
            .collect();
        let has_duplicate_proj = {
            let mut seen = vec![false; unique_cols.len()];
            let mut dup = false;
            for &pos in &proj_positions {
                if seen[pos] {
                    dup = true;
                    break;
                }
                seen[pos] = true;
            }
            dup
        };

        let mut out = Vec::with_capacity(row_ids.len());
        for (slot, mut row_vals) in grid.into_iter().enumerate() {
            if !present[slot] {
                out.push(None);
                continue;
            }
            let mut cells = Vec::with_capacity(projection.len());
            if !has_duplicate_proj {
                for (&cid, &col_pos) in projection.iter().zip(&proj_positions) {
                    let val = std::mem::replace(&mut row_vals[col_pos], Value::Null);
                    cells.push((cid, val));
                }
            } else {
                for (&cid, &col_pos) in projection.iter().zip(&proj_positions) {
                    cells.push((cid, row_vals[col_pos].clone()));
                }
            }
            out.push(Some(cells));
        }
        Ok(out)
    }
}

/// Bounded-memory k-way streaming iterator yielding deduplicated live `RowId`s
/// visible at `snapshot` across sorted runs, `mutable_run`, and `memtable`.
///
/// Holds at most one PAX system page per run, never allocates a table-wide
/// `HashSet` or `Vec<RowId>`, checkpoints `control` on every page load and
/// every 256 scanned rows, and lets callers stop early the instant
/// `candidate_cap` is exhausted.
struct StreamingVisibleRowIds<'a> {
    runs: Vec<(RunVisibleVersionCursor, Option<RunVisibleVersion>)>,
    mutable_iter: crate::mutable_run::MutableRunVisibleVersionCursor<'a>,
    mutable_head: Option<&'a Row>,
    memtable_iter: crate::memtable::MemtableVisibleVersionCursor<'a>,
    memtable_head: Option<Cow<'a, Row>>,
    exhausted: bool,
}

impl<'a> StreamingVisibleRowIds<'a> {
    fn new(
        table: &'a Table,
        snapshot: Snapshot,
        control: &crate::ExecutionControl,
    ) -> Result<Self> {
        let mut runs = Vec::with_capacity(table.run_refs.len());
        for rr in &table.run_refs {
            control.checkpoint()?;
            let reader = table.open_reader(rr.run_id)?;
            let mut cursor = RunVisibleVersionCursor::new(reader, snapshot)?;
            let head = cursor.next_visible_version(control)?;
            runs.push((cursor, head));
        }
        let mut mutable_iter = table.mutable_run.newest_visible_iter(&snapshot);
        let mutable_head = mutable_iter.next().map(|(_, _, row)| row);
        let mut memtable_iter = table.memtable.newest_visible_iter(&snapshot);
        let memtable_head = memtable_iter
            .next_controlled(control)?
            .map(|(_, _, row)| row);
        Ok(Self {
            runs,
            mutable_iter,
            mutable_head,
            memtable_iter,
            memtable_head,
            exhausted: false,
        })
    }

    fn next_batch(
        &mut self,
        out: &mut Vec<RowId>,
        max_len: usize,
        control: &crate::ExecutionControl,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<bool> {
        out.clear();
        let mut skipped_tombstones = 0usize;
        while out.len() < max_len && !self.exhausted {
            let mut min_rid: Option<RowId> = None;
            for (_, head) in &self.runs {
                if let Some(v) = head {
                    min_rid = Some(min_rid.map_or(v.row_id, |cur| cur.min(v.row_id)));
                }
            }
            if let Some(r) = self.mutable_head {
                min_rid = Some(min_rid.map_or(r.row_id, |cur| cur.min(r.row_id)));
            }
            if let Some(r) = &self.memtable_head {
                min_rid = Some(min_rid.map_or(r.row_id, |cur| cur.min(r.row_id)));
            }
            let Some(rid) = min_rid else {
                self.exhausted = true;
                break;
            };

            let mut best: Option<(Epoch, Option<HlcTimestamp>, bool)> = None;
            let consider = |best: &mut Option<(Epoch, Option<HlcTimestamp>, bool)>,
                            epoch: Epoch,
                            commit_ts: Option<HlcTimestamp>,
                            deleted: bool| {
                if best.is_none_or(|(be, bts, _)| {
                    crate::epoch::version_supersedes(epoch, commit_ts, be, bts)
                }) {
                    *best = Some((epoch, commit_ts, deleted));
                }
            };
            for (cursor, head) in &mut self.runs {
                if let Some(v) = *head {
                    if v.row_id == rid {
                        consider(&mut best, v.committed_epoch, v.commit_ts, v.deleted);
                        *head = cursor.next_visible_version(control)?;
                    }
                }
            }
            if let Some(r) = self.mutable_head {
                if r.row_id == rid {
                    consider(&mut best, r.committed_epoch, r.commit_ts, r.deleted);
                    self.mutable_head = self.mutable_iter.next().map(|(_, _, row)| row);
                }
            }
            if let Some(r) = self.memtable_head.as_ref() {
                if r.row_id == rid {
                    consider(&mut best, r.committed_epoch, r.commit_ts, r.deleted);
                    self.memtable_head = self
                        .memtable_iter
                        .next_controlled(control)?
                        .map(|(_, _, row)| row);
                }
            }
            if let Some((_, _, deleted)) = best {
                if !deleted {
                    out.push(rid);
                } else {
                    skipped_tombstones += 1;
                    if skipped_tombstones.is_multiple_of(256) {
                        control.checkpoint()?;
                        if let Some(ctx) = context {
                            ctx.consume(1)?;
                        }
                    }
                }
            }
        }
        Ok(!out.is_empty())
    }
}

enum ControlledVisibleCandidate<'a> {
    Memory(Row),
    /// Newest-visible overlay row borrowed from the streaming memtable cursor.
    /// The cursor yields `Cow<'a, Row>` (borrowed for leaf and buffered-upsert
    /// rows, owned for buffer tombstones that have to be synthesized on the
    /// fly); this carries the lifetime parameter so the borrowing variant
    /// stays zero-copy.
    Memtable(RowId, Epoch, Cow<'a, Row>),
    /// Newest-visible overlay row borrowed from the streaming mutable-run cursor.
    MutableRun(RowId, Epoch, &'a Row),
    Run(RunVisibleVersion),
}

impl<'a> ControlledVisibleCandidate<'a> {
    fn row_id(&self) -> RowId {
        match self {
            Self::Memory(row) => row.row_id,
            Self::Memtable(rid, _, _) => *rid,
            Self::MutableRun(rid, _, _) => *rid,
            Self::Run(version) => version.row_id,
        }
    }

    fn committed_epoch(&self) -> Epoch {
        match self {
            Self::Memory(row) => row.committed_epoch,
            Self::Memtable(_, epoch, _) => *epoch,
            Self::MutableRun(_, epoch, _) => *epoch,
            Self::Run(version) => version.committed_epoch,
        }
    }

    fn deleted(&self) -> bool {
        match self {
            Self::Memory(row) => row.deleted,
            Self::Memtable(_, _, row) => row.deleted,
            Self::MutableRun(_, _, row) => row.deleted,
            Self::Run(version) => version.deleted,
        }
    }

    fn commit_ts(&self) -> Option<mongreldb_types::hlc::HlcTimestamp> {
        match self {
            Self::Memory(row) => row.commit_ts,
            Self::Memtable(_, _, row) => row.commit_ts,
            Self::MutableRun(_, _, row) => row.commit_ts,
            // Run candidates carry SYS_COMMIT_TS when the cursor loaded it;
            // legacy runs without the column leave this None (epoch fallback).
            Self::Run(version) => version.commit_ts,
        }
    }
}

enum ControlledVisibleCursor<'a> {
    /// Newest-visible overlay rows, ordered by RowId (full source already small).
    Memory(std::vec::IntoIter<Row>),
    /// Batch-bounded overlay drain of a `BTreeMap` of newest-per-rid rows.
    /// Only `batch_cap` rows live in the active merge buffer at once; the
    /// remainder stays in the ordered map iterator (no full intermediate `Vec`).
    MemoryStreaming {
        active: std::vec::IntoIter<Row>,
        rest: std::collections::btree_map::IntoValues<RowId, Row>,
        batch_cap: usize,
        /// Peak active-buffer length observed (for structural tests).
        #[allow(dead_code)]
        peak_active: usize,
        /// Total rows that will be yielded (map size at construction).
        #[allow(dead_code)]
        total: usize,
    },
    /// Streaming cursor over the memtable's newest-visible versions. Yields
    /// `(RowId, Epoch, &Row)` triples borrowing from the underlying memtable
    /// storage — no per-row clone and no full materialisation.
    Memtable(MemtableVisibleVersionCursor<'a>),
    /// Streaming cursor over the mutable run's newest-visible versions.
    MutableRun(MutableRunVisibleVersionCursor<'a>),
    Run(Box<RunVisibleVersionCursor>),
    #[cfg(test)]
    Synthetic {
        next: u64,
        end: u64,
    },
}

/// Default batch size for controlled hot-tier sources (memtable / mutable run).
#[allow(dead_code)] // PR D follow-up: switch hot-tier path to the streaming cursor
const CONTROLLED_HOT_BATCH: usize = 256;

struct ControlledVisibleSource<'a> {
    cursor: ControlledVisibleCursor<'a>,
    current: Option<ControlledVisibleCandidate<'a>>,
}

impl<'a> ControlledVisibleSource<'a> {
    /// Test/helper: wrap a pre-built row list (small fixtures only).
    #[cfg(test)]
    fn memory(rows: Vec<Row>) -> Self {
        Self {
            cursor: ControlledVisibleCursor::Memory(rows.into_iter()),
            current: None,
        }
    }

    /// Stream newest-visible hot-tier rows from an ordered map without first
    /// collecting a full intermediate `Vec`. Only `CONTROLLED_HOT_BATCH` rows
    /// occupy the active merge buffer at a time.
    #[allow(dead_code)] // kept for the legacy map-based callers; new path uses the streaming cursor
    fn memory_from_map(map: BTreeMap<RowId, Row>) -> Self {
        let total = map.len();
        let mut values = map.into_values();
        if total > CONTROLLED_HOT_BATCH {
            let active: Vec<Row> = values.by_ref().take(CONTROLLED_HOT_BATCH).collect();
            let peak = active.len();
            Self {
                cursor: ControlledVisibleCursor::MemoryStreaming {
                    active: active.into_iter(),
                    rest: values,
                    batch_cap: CONTROLLED_HOT_BATCH,
                    peak_active: peak,
                    total,
                },
                current: None,
            }
        } else {
            let active: Vec<Row> = values.collect();
            Self {
                cursor: ControlledVisibleCursor::Memory(active.into_iter()),
                current: None,
            }
        }
    }

    /// Wrap a streaming memtable cursor — preferred hot-tier path when the
    /// memtable carries visible rows. Avoids the full `BTreeMap` materialisation
    /// that the `memory_from_map` fallback performs.
    #[allow(dead_code)] // wired in once the hot tier switches to streaming
    fn memtable_cursor(cursor: MemtableVisibleVersionCursor<'a>) -> Self {
        Self {
            cursor: ControlledVisibleCursor::Memtable(cursor),
            current: None,
        }
    }

    /// Wrap a streaming mutable-run cursor — preferred hot-tier path when the
    /// mutable run carries visible rows. Avoids the full `BTreeMap` clone that
    /// the `memory_from_map` fallback performs.
    #[allow(dead_code)] // wired in once the hot tier switches to streaming
    fn mutable_run_cursor(cursor: MutableRunVisibleVersionCursor<'a>) -> Self {
        Self {
            cursor: ControlledVisibleCursor::MutableRun(cursor),
            current: None,
        }
    }

    fn run(cursor: RunVisibleVersionCursor) -> Self {
        Self {
            cursor: ControlledVisibleCursor::Run(Box::new(cursor)),
            current: None,
        }
    }

    #[cfg(test)]
    fn synthetic(end: u64) -> Self {
        Self {
            cursor: ControlledVisibleCursor::Synthetic { next: 1, end },
            current: None,
        }
    }

    fn advance(&mut self, control: &crate::ExecutionControl) -> Result<()> {
        self.current = match &mut self.cursor {
            ControlledVisibleCursor::Memory(rows) => {
                rows.next().map(ControlledVisibleCandidate::Memory)
            }
            ControlledVisibleCursor::MemoryStreaming {
                active,
                rest,
                batch_cap,
                peak_active,
                total: _,
            } => {
                if let Some(row) = active.next() {
                    Some(ControlledVisibleCandidate::Memory(row))
                } else {
                    control.checkpoint()?;
                    let next_batch: Vec<Row> = rest.by_ref().take(*batch_cap).collect();
                    if next_batch.is_empty() {
                        None
                    } else {
                        *peak_active = (*peak_active).max(next_batch.len());
                        *active = next_batch.into_iter();
                        active.next().map(ControlledVisibleCandidate::Memory)
                    }
                }
            }
            ControlledVisibleCursor::Memtable(iter) => {
                let prev_peak = iter.peak_examined;
                // REM-C: the memtable cursor (and the lazy Bε-tree cursors
                // beneath it) observe cooperative cancellation during
                // traversal and large same-row gathers.
                let next = iter
                    .next_controlled(control)?
                    .map(|(rid, epoch, row)| ControlledVisibleCandidate::Memtable(rid, epoch, row));
                if let Some(peak) = iter.peak_examined.checked_sub(prev_peak) {
                    crate::trace::QueryTrace::record(|t| {
                        t.controlled_scan_peak_same_row_versions = t
                            .controlled_scan_peak_same_row_versions
                            .saturating_add(peak);
                    });
                }
                next
            }
            ControlledVisibleCursor::MutableRun(iter) => {
                let prev_peak = iter.peak_examined;
                let next = iter.next().map(|(rid, epoch, row)| {
                    ControlledVisibleCandidate::MutableRun(rid, epoch, row)
                });
                if let Some(peak) = iter.peak_examined.checked_sub(prev_peak) {
                    crate::trace::QueryTrace::record(|t| {
                        t.controlled_scan_peak_same_row_versions = t
                            .controlled_scan_peak_same_row_versions
                            .saturating_add(peak);
                    });
                }
                next
            }
            ControlledVisibleCursor::Run(cursor) => cursor
                .next_visible_version(control)?
                .map(ControlledVisibleCandidate::Run),
            #[cfg(test)]
            ControlledVisibleCursor::Synthetic { next, end } => {
                if *next > *end {
                    None
                } else {
                    let row = Row::new(RowId(*next), Epoch(1));
                    *next += 1;
                    Some(ControlledVisibleCandidate::Memory(row))
                }
            }
        };
        Ok(())
    }

    fn pop(&mut self, control: &crate::ExecutionControl) -> Result<ControlledVisibleCandidate<'a>> {
        let current = self.current.take().ok_or_else(|| {
            MongrelError::Other("controlled visible source was not primed".into())
        })?;
        self.advance(control)?;
        Ok(current)
    }

    fn materialize(
        &mut self,
        candidate: ControlledVisibleCandidate<'a>,
        control: &crate::ExecutionControl,
    ) -> Result<Row> {
        match candidate {
            ControlledVisibleCandidate::Memory(row) => Ok(row),
            ControlledVisibleCandidate::Memtable(_, _, row) => Ok(row.into_owned()),
            ControlledVisibleCandidate::MutableRun(_, _, row) => Ok(row.clone()),
            ControlledVisibleCandidate::Run(version) => match &mut self.cursor {
                ControlledVisibleCursor::Run(cursor) => cursor.materialize(version, control),
                _ => Err(MongrelError::Other(
                    "run candidate escaped its controlled cursor".into(),
                )),
            },
        }
    }

    #[cfg(test)]
    fn is_streaming_memory(&self) -> bool {
        matches!(self.cursor, ControlledVisibleCursor::MemoryStreaming { .. })
    }

    #[cfg(test)]
    fn streaming_peak_active(&self) -> Option<usize> {
        match &self.cursor {
            ControlledVisibleCursor::MemoryStreaming { peak_active, .. } => Some(*peak_active),
            _ => None,
        }
    }

    #[cfg(test)]
    fn streaming_total(&self) -> Option<usize> {
        match &self.cursor {
            ControlledVisibleCursor::MemoryStreaming { total, .. } => Some(*total),
            _ => None,
        }
    }
}

fn merge_controlled_visible_sources<'a>(
    sources: &mut [ControlledVisibleSource<'a>],
    control: &crate::ExecutionControl,
    mut expired: impl FnMut(&Row) -> bool,
    mut visit: impl FnMut(Row) -> Result<()>,
) -> Result<()> {
    let mut heap = BinaryHeap::new();
    for (source_index, source) in sources.iter_mut().enumerate() {
        source.advance(control)?;
        if let Some(candidate) = &source.current {
            heap.push(Reverse((candidate.row_id(), source_index)));
        }
    }
    let mut merged = 0_usize;
    let mut peak_buffer_rows: usize = heap.len();
    let mut peak_same_row_versions: usize = 0;
    let mut cancel_started: Option<std::time::Instant> = None;
    while let Some(Reverse((row_id, source_index))) = heap.pop() {
        if merged.is_multiple_of(256) {
            control.checkpoint()?;
        }
        merged += 1;
        let mut best_source = source_index;
        let mut best = sources[source_index].pop(control)?;
        if let Some(next) = &sources[source_index].current {
            heap.push(Reverse((next.row_id(), source_index)));
        }
        let mut same_row_versions: usize = 1;
        while heap
            .peek()
            .is_some_and(|Reverse((candidate, _))| *candidate == row_id)
        {
            control.checkpoint()?;
            let Some(Reverse((_, source_index))) = heap.pop() else {
                break;
            };
            let candidate = sources[source_index].pop(control)?;
            same_row_versions += 1;
            // HLC-authoritative: when both candidates carry HLC, the higher
            // HLC wins regardless of local epoch. Falls back to epoch when
            // either side lacks HLC (legacy / sorted-run path).
            if Snapshot::version_is_newer(
                candidate.committed_epoch(),
                candidate.commit_ts(),
                best.committed_epoch(),
                best.commit_ts(),
            ) {
                best = candidate;
                best_source = source_index;
            }
            if let Some(next) = &sources[source_index].current {
                heap.push(Reverse((next.row_id(), source_index)));
            }
        }
        peak_same_row_versions = peak_same_row_versions.max(same_row_versions);
        peak_buffer_rows = peak_buffer_rows.max(heap.len());
        if best.deleted() {
            continue;
        }
        let row = sources[best_source].materialize(best, control)?;
        if !expired(&row) {
            visit(row)?;
        }
        if cancel_started.is_none() && control.is_cancelled() {
            cancel_started = Some(std::time::Instant::now());
        }
    }
    crate::trace::QueryTrace::record(|t| {
        t.controlled_scan_source_refills = t.controlled_scan_source_refills.saturating_add(0); // source refills are counted by each cursor's own advance()
        t.controlled_scan_peak_source_buffer_rows = t
            .controlled_scan_peak_source_buffer_rows
            .saturating_add(peak_buffer_rows);
        t.controlled_scan_peak_same_row_versions = t
            .controlled_scan_peak_same_row_versions
            .saturating_add(peak_same_row_versions);
    });
    control.checkpoint()?;
    Ok(())
}

#[cfg(test)]
mod controlled_visible_cursor_tests {
    use super::*;

    #[test]
    fn streams_more_than_one_million_rows_without_a_source_cap() {
        let control = crate::ExecutionControl::new(None);
        let mut sources = vec![ControlledVisibleSource::synthetic(1_000_001)];
        let mut count = 0_u64;
        let mut last = 0_u64;
        merge_controlled_visible_sources(
            &mut sources,
            &control,
            |_| false,
            |row| {
                count += 1;
                assert!(row.row_id.0 > last);
                last = row.row_id.0;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(count, 1_000_001);
        assert_eq!(last, 1_000_001);
    }

    #[test]
    fn merge_orders_rows_and_honors_newest_tombstones() {
        let control = crate::ExecutionControl::new(None);
        let older = vec![
            Row::new(RowId(1), Epoch(1)),
            Row::new(RowId(2), Epoch(1)).with_column(1, Value::Int64(20)),
            Row::new(RowId(4), Epoch(1)),
        ];
        let mut deleted = Row::new(RowId(1), Epoch(2));
        deleted.deleted = true;
        let newer = vec![
            deleted,
            Row::new(RowId(2), Epoch(2)).with_column(1, Value::Int64(22)),
            Row::new(RowId(3), Epoch(2)),
        ];
        let mut sources = vec![
            ControlledVisibleSource::memory(older),
            ControlledVisibleSource::memory(newer),
        ];
        let mut rows = Vec::new();
        merge_controlled_visible_sources(
            &mut sources,
            &control,
            |_| false,
            |row| {
                rows.push(row);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            rows.iter().map(|row| row.row_id.0).collect::<Vec<_>>(),
            vec![2, 3, 4]
        );
        assert_eq!(rows[0].columns.get(&1), Some(&Value::Int64(22)));
    }

    #[test]
    fn controlled_merge_uses_hlc_authority_when_epochs_inverted() {
        use mongreldb_types::hlc::HlcTimestamp;
        let hlc_old = HlcTimestamp {
            physical_micros: 100,
            logical: 0,
            node_tiebreaker: 1,
        };
        let hlc_new = HlcTimestamp {
            physical_micros: 200,
            logical: 0,
            node_tiebreaker: 1,
        };
        // Source A: high epoch, OLD HLC. Source B: low epoch, NEW HLC.
        // HLC authority should pick B; legacy epoch-only pick would pick A.
        let a =
            vec![Row::new_with_hlc(RowId(1), Epoch(50), hlc_old).with_column(1, Value::Int64(999))];
        let b =
            vec![Row::new_with_hlc(RowId(1), Epoch(1), hlc_new).with_column(1, Value::Int64(11))];
        let control = crate::ExecutionControl::new(None);
        let mut sources = vec![
            ControlledVisibleSource::memory(a),
            ControlledVisibleSource::memory(b),
        ];
        let mut rows = Vec::new();
        merge_controlled_visible_sources(
            &mut sources,
            &control,
            |_| false,
            |row| {
                rows.push(row);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].row_id.0, 1);
        // HLC-newer (source B, value 11) must win despite Epoch(50) on source A.
        assert_eq!(rows[0].columns.get(&1), Some(&Value::Int64(11)));
        assert_eq!(rows[0].commit_ts, Some(hlc_new));
    }

    #[test]
    fn controlled_merge_epoch_wins_when_one_side_lacks_hlc() {
        use mongreldb_types::hlc::HlcTimestamp;
        let hlc_old = HlcTimestamp {
            physical_micros: 100,
            logical: 0,
            node_tiebreaker: 1,
        };
        // Source A: HLC-stamped, higher epoch. Source B: no HLC, lower epoch.
        // Legacy path: epoch wins -> A is newer.
        let a =
            vec![Row::new_with_hlc(RowId(1), Epoch(10), hlc_old).with_column(1, Value::Int64(10))];
        let b = vec![Row::new(RowId(1), Epoch(5)).with_column(1, Value::Int64(5))];
        let control = crate::ExecutionControl::new(None);
        let mut sources = vec![
            ControlledVisibleSource::memory(a),
            ControlledVisibleSource::memory(b),
        ];
        let mut rows = Vec::new();
        merge_controlled_visible_sources(
            &mut sources,
            &control,
            |_| false,
            |row| {
                rows.push(row);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].columns.get(&1), Some(&Value::Int64(10)));
    }

    /// Memory (low epoch, high HLC) vs Run (high epoch, low HLC) must pick the
    /// HLC-newer memory version when the run candidate carries SYS_COMMIT_TS.
    #[test]
    fn controlled_merge_memory_vs_run_uses_hlc_when_run_stamped() {
        use crate::sorted_run::{RunReader, RunWriter};
        use mongreldb_types::hlc::HlcTimestamp;
        use tempfile::tempdir;

        let hlc_old = HlcTimestamp {
            physical_micros: 100,
            logical: 0,
            node_tiebreaker: 1,
        };
        let hlc_new = HlcTimestamp {
            physical_micros: 200,
            logical: 0,
            node_tiebreaker: 1,
        };
        let schema = Schema {
            schema_id: 1,
            columns: vec![ColumnDef {
                id: 1,
                name: "v".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            }],
            indexes: vec![],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        };
        let dir = tempdir().unwrap();
        let path = dir.path().join("r-hlc.sr");
        // High epoch, OLD HLC on disk.
        let run_rows =
            vec![Row::new_with_hlc(RowId(1), Epoch(50), hlc_old).with_column(1, Value::Int64(999))];
        RunWriter::new(&schema, 1, Epoch(50), 0)
            .write(&path, &run_rows)
            .unwrap();
        let reader = RunReader::open(&path, schema, None).unwrap();
        assert!(reader.has_column(crate::sorted_run::SYS_COMMIT_TS));

        // Low epoch, NEW HLC in memory.
        let mem =
            vec![Row::new_with_hlc(RowId(1), Epoch(1), hlc_new).with_column(1, Value::Int64(11))];
        let control = crate::ExecutionControl::new(None);
        let mut sources = vec![
            ControlledVisibleSource::memory(mem),
            ControlledVisibleSource::run(
                reader.into_visible_version_cursor(Epoch(u64::MAX)).unwrap(),
            ),
        ];
        let mut rows = Vec::new();
        merge_controlled_visible_sources(
            &mut sources,
            &control,
            |_| false,
            |row| {
                rows.push(row);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].columns.get(&1),
            Some(&Value::Int64(11)),
            "HLC-newer memory version must beat epoch-newer run"
        );
        assert_eq!(rows[0].commit_ts, Some(hlc_new));
    }

    #[test]
    fn controlled_memory_source_streams_large_overlays_without_full_active_vec() {
        let mut map = BTreeMap::new();
        for i in 1..=500u64 {
            map.insert(
                RowId(i),
                Row::new(RowId(i), Epoch(1)).with_column(1, Value::Int64(i as i64)),
            );
        }
        let source = ControlledVisibleSource::memory_from_map(map);
        assert!(
            source.is_streaming_memory(),
            "overlays larger than CONTROLLED_HOT_BATCH must use streaming cursor"
        );
        assert_eq!(source.streaming_total(), Some(500));
        // Active buffer is capped — never holds the full 500-row set at once.
        assert!(
            source.streaming_peak_active().unwrap_or(usize::MAX) <= CONTROLLED_HOT_BATCH,
            "peak active buffer must be <= CONTROLLED_HOT_BATCH"
        );

        // Drain fully and re-check peak never exceeds the batch cap.
        let control = crate::ExecutionControl::new(None);
        let mut sources = vec![ControlledVisibleSource::memory_from_map({
            let mut m = BTreeMap::new();
            for i in 1..=500u64 {
                m.insert(
                    RowId(i),
                    Row::new(RowId(i), Epoch(1)).with_column(1, Value::Int64(i as i64)),
                );
            }
            m
        })];
        let mut n = 0usize;
        merge_controlled_visible_sources(
            &mut sources,
            &control,
            |_| false,
            |_| {
                n += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(n, 500);
        assert!(
            sources[0].streaming_peak_active().unwrap_or(0) <= CONTROLLED_HOT_BATCH,
            "after full drain peak active still <= batch cap"
        );
    }
}

/// Current UTC time as an ISO-8601 string in bytes (e.g. `b"2024-07-07T14:30:00Z"`).
/// Used by `DefaultExpr::Now` at stage time.
fn iso_now_bytes() -> Vec<u8> {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (hour, minute, second) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z").into_bytes()
}

pub(crate) fn unix_nanos_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

thread_local! {
    static RANGE_QUERY_TIME: std::cell::Cell<Option<i64>> = const { std::cell::Cell::new(None) };
}

/// Exact subset scoring is cheaper and recall-perfect when the hard filter is
/// small. 4096 candidates is the default ceiling; a slightly larger filter
/// still takes the exact path when it is at most 25% of the index.
const ANN_FILTERED_EXACT_MAX_CANDIDATES: usize = 4096;
const ANN_FILTERED_EXACT_WIDE_CANDIDATES: usize = 8192;
const ANN_FILTERED_EXACT_SELECTIVITY_DIVISOR: usize = 4;

fn ann_filtered_exact_path(bound: usize, index_len: usize, k: usize, cap: usize) -> bool {
    bound > 0
        && (bound <= ANN_FILTERED_EXACT_MAX_CANDIDATES
            || (bound <= ANN_FILTERED_EXACT_WIDE_CANDIDATES
                && bound.saturating_mul(ANN_FILTERED_EXACT_SELECTIVITY_DIVISOR) <= index_len)
            || (k >= bound && bound <= cap))
}

fn ann_candidate_cap(
    index_len: usize,
    context: Option<&crate::query::AiExecutionContext>,
) -> usize {
    index_len
        .min(crate::query::MAX_RAW_INDEX_CANDIDATES)
        .min(context.map_or(
            crate::query::MAX_RAW_INDEX_CANDIDATES,
            crate::query::AiExecutionContext::max_fused_candidates,
        ))
}

#[cfg(test)]
mod ann_candidate_cap_tests {
    use super::*;

    #[test]
    fn raw_and_request_candidate_ceilings_are_both_hard_bounds() {
        assert_eq!(
            ann_candidate_cap(crate::query::MAX_RAW_INDEX_CANDIDATES + 1, None),
            crate::query::MAX_RAW_INDEX_CANDIDATES,
        );
        let context = crate::query::AiExecutionContext::with_limits(
            std::time::Duration::from_secs(1),
            usize::MAX,
            17,
        );
        assert_eq!(ann_candidate_cap(1_000_000, Some(&context)), 17);
    }
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Derives the stable physical row id used by clustered (`WITHOUT ROWID`)
/// tables from the encoded primary-key value.
///
/// Replicated tablet bootstrap uses this helper when it constructs the same
/// logical row on every replica without going through the user transaction
/// staging path.
pub fn clustered_row_id(primary_key: &Value) -> RowId {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in primary_key.encode_key() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    // Keep within positive signed i64 range (1..=i64::MAX) because sorted runs
    // store SYS_ROW_ID as non-negative Int64 and require manifest.next_row_id
    // to advance strictly beyond every persisted RowId without reaching u64::MAX.
    RowId((hash & (i64::MAX as u64)).max(1))
}

const DEFAULT_SYNC_BYTE_THRESHOLD: u64 = 0; // manual commit only (pure group commit)
pub(crate) const PAGE_CACHE_CAPACITY: u64 = 64 * 1024 * 1024; // 64 MiB shared page cache
pub(crate) const EMBEDDING_CACHE_CAPACITY: u64 = 128 * 1024 * 1024;
pub(crate) const DECODED_CACHE_CAPACITY: u64 = 64 * 1024 * 1024; // 64 MiB shared decoded-page cache (Phase 15.4)
/// Default byte watermark at which the PMA mutable-run tier spills to an
/// immutable `.sr` sorted run (Phase 11.1). Coalesces many small flushes into
/// one larger run so the read path merges fewer readers.
const DEFAULT_MUTABLE_RUN_SPILL_BYTES: u64 = 8 * 1024 * 1024;

/// Engine-managed `AUTO_INCREMENT` counter state for a table (present iff the
/// schema declares an `AUTO_INCREMENT` primary key).
///
/// `next` is the next value to hand out (1-based, monotonic, never reused). It
/// is `0` while *unseeded* — the counter has never been advanced (fresh table or
/// a legacy manifest predating `auto_inc_next`). When `seeded` is `false` the
/// first allocation scans `max(PK)` over all visible rows so the counter never
/// collides with pre-existing rows; a value of `0` after seeding never happens
/// (ids are never 0). The manifest persists `next` only when `seeded`, so a
/// reopen that reads `auto_inc_next > 0` is authoritative.
///
/// `seeded == false` but `next > 0` is a transient recovery-only state: WAL
/// replay may bump `next` past replayed ids without marking it seeded, so the
/// scan still runs to cover rows that were already flushed to sorted runs.
#[derive(Clone, Copy, Debug)]
struct AutoIncState {
    column_id: u16,
    next: i64,
    seeded: bool,
}

pub(crate) struct RecoveryMetadataPlan {
    live_count: u64,
    auto_inc: Option<AutoIncState>,
    changed: bool,
}

type FilledAutoIncRow = (Vec<(u16, Value)>, Option<i64>);

/// Resolve the auto-increment column (if any) from a schema into initial
/// counter state. Always called after [`crate::schema::Schema::validate_auto_increment`].
fn resolve_auto_inc(schema: &Schema) -> Option<AutoIncState> {
    schema.auto_increment_column().map(|c| AutoIncState {
        column_id: c.id,
        next: 0,
        seeded: false,
    })
}

/// When a bulk load (`bulk_load` / `bulk_load_columns` / `bulk_load_fast`)
/// builds the live in-memory indexes.
///
/// The engine is correct under either policy: with [`Self::Deferred`] the
/// indexes are rebuilt lazily by the first `query`/`flush` (Phase 14.7,
/// `ensure_indexes_complete`), with [`Self::Eager`] they are built — and
/// checkpointed to `_idx/global.idx` — inside the bulk load itself. The trade
/// is *where* the build cost lands: `Deferred` keeps the ingest critical path
/// minimal (write the run, persist the manifest, return); `Eager` gives
/// predictable first-query latency at the price of a slower load. Serving
/// deployments that load then immediately serve point queries (e.g. a warm
/// daemon) may prefer `Eager`; batch/ETL ingest wants `Deferred`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexBuildPolicy {
    /// Defer index building to the first query/flush — fastest ingest (default).
    #[default]
    Deferred,
    /// Build and checkpoint indexes inside the bulk load — fastest first query.
    Eager,
}

#[derive(Clone)]
struct ReversePkSegment {
    values: HashMap<RowId, Vec<u8>>,
    removed: HashSet<RowId>,
}

#[derive(Clone)]
struct ReversePkMap {
    frozen: Arc<Vec<Arc<ReversePkSegment>>>,
    active: ReversePkSegment,
}

impl ReversePkMap {
    fn new() -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: ReversePkSegment {
                values: HashMap::new(),
                removed: HashSet::new(),
            },
        }
    }

    fn from_entries(entries: impl IntoIterator<Item = (RowId, Vec<u8>)>) -> Self {
        let mut map = Self::new();
        map.active.values.extend(entries);
        map
    }

    fn insert(&mut self, row_id: RowId, key: Vec<u8>) {
        self.active.removed.remove(&row_id);
        self.active.values.insert(row_id, key);
    }

    fn get(&self, row_id: &RowId) -> Option<&Vec<u8>> {
        if let Some(key) = self.active.values.get(row_id) {
            return Some(key);
        }
        if self.active.removed.contains(row_id) {
            return None;
        }
        for segment in self.frozen.iter().rev() {
            if let Some(key) = segment.values.get(row_id) {
                return Some(key);
            }
            if segment.removed.contains(row_id) {
                return None;
            }
        }
        None
    }

    fn remove(&mut self, row_id: &RowId) -> Option<Vec<u8>> {
        let previous = self.get(row_id).cloned();
        self.active.values.remove(row_id);
        self.active.removed.insert(*row_id);
        previous
    }

    fn clear(&mut self) {
        *self = Self::new();
    }

    fn entries(&self) -> HashMap<RowId, Vec<u8>> {
        let mut entries = HashMap::new();
        for segment in self
            .frozen
            .iter()
            .map(Arc::as_ref)
            .chain(std::iter::once(&self.active))
        {
            for row_id in &segment.removed {
                entries.remove(row_id);
            }
            entries.extend(
                segment
                    .values
                    .iter()
                    .map(|(row_id, key)| (*row_id, key.clone())),
            );
        }
        entries
    }

    fn seal(&mut self) {
        if self.active.values.is_empty() && self.active.removed.is_empty() {
            return;
        }
        let active = std::mem::replace(
            &mut self.active,
            ReversePkSegment {
                values: HashMap::new(),
                removed: HashSet::new(),
            },
        );
        Arc::make_mut(&mut self.frozen).push(Arc::new(active));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            self.frozen = Arc::new(vec![Arc::new(ReversePkSegment {
                values: self.entries(),
                removed: HashSet::new(),
            })]);
        }
    }
}

/// S1C-001: an immutable, atomically-published table read view — the
/// engine-layer counterpart of `database::TableReadGeneration`. Readers pin
/// an `Arc<ReadGeneration>`; writers publish a replacement with a single
/// `ArcSwap` store ([`Table::publish_read_generation`]) after sealing their
/// active deltas, so no write ever clones the complete table/index set
/// merely because readers exist: every captured piece is either an `Arc`
/// share of immutable frozen layers or a small metadata copy.
///
/// `visible_through` is the engine's commit-epoch watermark (the spec's
/// `HlcTimestamp` maps onto it at the commit-log layer): the view reflects
/// every commit whose epoch is `<= visible_through`, and later writes are
/// invisible through it even though they mutate the publishing [`Table`].
#[derive(Clone)]
pub struct ReadGeneration {
    schema: Arc<Schema>,
    base_runs: Arc<Vec<RunRef>>,
    deltas: TableDeltas,
    indexes: Arc<IndexGeneration>,
    visible_through: Epoch,
}

/// One fully-built secondary index staged outside the publication barrier.
/// The variant carries only the target index. Unrelated live indexes remain
/// structurally shared when this artifact is installed.
pub(crate) enum SecondaryIndexArtifact {
    Bitmap(u16, BitmapIndex),
    LearnedRange(u16, ColumnLearnedRange),
    Fm(u16, Box<FmIndex>),
    Ann(u16, Box<AnnIndex>),
    Sparse(u16, SparseIndex),
    MinHash(u16, MinHashIndex),
    Bm25(u16, Bm25Index),
}

/// The sealed in-memory deltas captured with a [`ReadGeneration`]: memtable,
/// mutable-run tier, HOT primary-key index, and the reverse primary-key map.
/// Each is a post-seal clone — frozen layers are `Arc`-shared with the
/// writer, the active delta is empty — so capturing copies no row data, and
/// pinning the view keeps exactly the frozen layers it captured alive.
#[derive(Clone)]
pub struct TableDeltas {
    memtable: Memtable,
    mutable_run: MutableRun,
    hot: HotIndex,
    pk_by_row: ReversePkMap,
}

impl ReadGeneration {
    /// An empty view over `schema`, used to seed the published cell before
    /// the first [`Table::publish_read_generation`].
    fn empty(schema: &Schema) -> Self {
        Self {
            schema: Arc::new(schema.clone()),
            base_runs: Arc::new(Vec::new()),
            deltas: TableDeltas {
                memtable: Memtable::new(),
                mutable_run: MutableRun::new(),
                hot: HotIndex::new(),
                pk_by_row: ReversePkMap::new(),
            },
            indexes: Arc::new(IndexGeneration::default()),
            visible_through: Epoch(0),
        }
    }

    /// Table schema as of this generation.
    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    /// Immutable base sorted runs (`r-*.sr`) visible in this generation.
    pub fn base_runs(&self) -> &[RunRef] {
        &self.base_runs
    }

    /// The published index generation (all six families).
    pub fn indexes(&self) -> &Arc<IndexGeneration> {
        &self.indexes
    }

    /// Highest commit epoch reflected in this view.
    pub fn visible_through(&self) -> Epoch {
        self.visible_through
    }

    /// The sealed in-memory deltas captured with this view. The view owns an
    /// `Arc` share of every frozen layer, so the layers stay alive (and
    /// unchanged) for as long as the view is pinned.
    pub fn deltas(&self) -> &TableDeltas {
        &self.deltas
    }
}

impl TableDeltas {
    /// Approximate heap bytes held by the captured memtable and mutable-run
    /// frozen deltas (diagnostics).
    pub fn approx_bytes(&self) -> u64 {
        self.memtable
            .approx_bytes()
            .saturating_add(self.mutable_run.approx_bytes())
    }

    /// Row versions held in the captured memtable layers.
    pub fn memtable_len(&self) -> usize {
        self.memtable.len()
    }

    /// Row versions held in the captured mutable-run layers.
    pub fn mutable_run_len(&self) -> usize {
        self.mutable_run.len()
    }

    /// Primary-key entries held in the captured HOT index layers.
    pub fn hot_len(&self) -> usize {
        self.hot.len()
    }

    /// Reverse primary-key entries captured for HOT cleanup on deletes.
    pub fn reverse_pk_len(&self) -> usize {
        self.pk_by_row.entries().len()
    }
}

/// One mutation staged on a mounted (shared-WAL) table prior to `Table::commit`.
/// Preserving the exact put/delete order guarantees live mounted publication
/// and shared-WAL recovery resolve equal-epoch clustered RowIds identically.
#[derive(Clone)]
enum PendingTableOp {
    Put {
        rows: Vec<Row>,
        auto_inc_generated: bool,
    },
    Delete(RowId),
}

/// An open MongrelDB table.
#[derive(Clone)]
pub struct Table {
    dir: PathBuf,
    _root_guard: Option<Arc<crate::durable_file::DurableRoot>>,
    runs_root: Option<Arc<crate::durable_file::DurableRoot>>,
    idx_root: Option<Arc<crate::durable_file::DurableRoot>>,
    table_id: u64,
    /// The table's catalog name, set at mount time. Used by the auth
    /// enforcement layer to check `Select`/`Insert`/`Update`/`Delete`
    /// permissions against this specific table.
    name: String,
    /// Optional auth checker for per-operation enforcement. `None` on
    /// credentialless databases (the default); `Some` when the database has
    /// `require_auth = true`. The checker is shared (via `Arc`) so it sees
    /// live updates to the principal and the `require_auth` flag.
    auth: Option<Arc<dyn crate::auth_state::TableAuthChecker>>,
    /// Logical writes are forbidden when this table belongs to a replication
    /// follower. Replication itself appends through the database WAL API.
    read_only: bool,
    /// A WAL commit reached durable storage but its live publication failed.
    /// Reads may continue for diagnostics, but writes require a clean reopen so
    /// recovery can rebuild one coherent runtime state from the durable WAL.
    durable_commit_failed: bool,
    wal: WalSink,
    memtable: Memtable,
    /// PMA-backed mutable-run LSM tier (Phase 11.1). A flush drains the
    /// memtable into this in-memory sorted tier instead of immediately writing
    /// a `.sr` run; once it crosses `mutable_run_spill_bytes` it spills to an
    /// immutable run. Purely in-memory — rebuilt from WAL replay on reopen.
    mutable_run: MutableRun,
    /// Byte watermark controlling when `mutable_run` spills to a sorted run.
    mutable_run_spill_bytes: u64,
    /// Zstd compression level for compaction output (Phase 18.1: default 3;
    /// higher = better ratio but slower compaction).
    compaction_zstd_level: i32,
    allocator: RowIdAllocator,
    epoch: Arc<EpochAuthority>,
    /// Table-local content generation used by authorization caches. Unlike the
    /// shared MVCC epoch, unrelated table commits do not change this value.
    data_generation: u64,
    /// Table-local highest committed MVCC epoch that mutated this table.
    /// Unrelated table commits advance the shared `epoch` without advancing
    /// `last_committed_epoch`, allowing pinned snapshots to stay on the O(1)
    /// HOT primary-key fast path when this table has not changed since the pin.
    last_committed_epoch: Epoch,
    schema: Schema,
    hot: HotIndex,
    /// Table Key-Encryption Key (Argon2id+HKDF from the passphrase). Each run
    /// stores a fresh DEK wrapped by this KEK (see §7). `None` when plaintext.
    kek: Option<Arc<Kek>>,
    /// Per-column indexable-encryption keys + scheme (Phase 10.2) for every
    /// ENCRYPTED_INDEXABLE column, derived deterministically from the KEK so
    /// tokens are identical across runs. Empty when the table is plaintext.
    column_keys: HashMap<u16, ([u8; 32], u8)>,
    run_refs: Vec<RunRef>,
    /// Runs superseded by compaction, kept on disk for snapshot retention until
    /// `gc()` reaps them (spec §6.4). Persisted in the manifest (`retiring`).
    retiring: Vec<crate::manifest::RetiredRun>,
    next_run_id: u64,
    sync_byte_threshold: u64,
    /// Next transaction id to assign to a single-table auto-commit txn
    /// (`put`/`delete` then `commit`). 0 is reserved for [`wal::SYSTEM_TXN_ID`].
    /// The Database transaction layer (P2.5) assigns these globally; the
    /// single-table path uses this local counter.
    current_txn_id: u64,
    /// True after a standalone table appends a private-WAL mutation and until
    /// `commit_private` has durably sealed and published that transaction.
    /// Mounted tables use `pending_rows` / `pending_dels` instead.
    pending_private_mutations: bool,
    /// Displaced committed bitmap keys recorded while a standalone table has
    /// uncommitted private-WAL mutations, so current-snapshot reads can
    /// recover the committed image with candidate-sized work.
    pending_bitmap_preimages: HashMap<u16, BitmapIndex>,
    bitmap: HashMap<u16, BitmapIndex>,
    ann: HashMap<u16, AnnIndex>,
    fm: HashMap<u16, FmIndex>,
    sparse: HashMap<u16, SparseIndex>,
    minhash: HashMap<u16, MinHashIndex>,
    bm25: HashMap<u16, Bm25Index>,
    /// Per-column learned (PGM) range indexes for `IndexKind::LearnedRange`
    /// columns, built from the single sorted run.
    learned_range: Arc<HashMap<u16, ColumnLearnedRange>>,
    /// Reverse primary-key map for HOT cleanup on row-id deletes.
    pk_by_row: ReversePkMap,
    /// Refcounted pinned read snapshots (epoch → count); compaction must not GC
    /// versions an active snapshot still needs.
    pinned: BTreeMap<Epoch, usize>,
    /// Live (non-deleted) row count — maintained incrementally for O(1)
    /// `Table::count()` without a scan.
    pub(crate) live_count: u64,
    /// Uniform reservoir sample of row ids for approximate analytics
    /// (Phase 8.2). Maintained incrementally on insert; repopulated on open.
    reservoir: crate::reservoir::Reservoir,
    /// False when `reservoir` needs a full rebuild from `visible_rows` before
    /// [`Table::approx_aggregate`] can trust it (same lazy pattern as
    /// [`Table::ensure_indexes_complete`]). Open and WAL-replay leave this
    /// false instead of eagerly materializing every row — a full-table scan
    /// no plain insert/update/delete needs — and the first approximate-
    /// aggregate call pays the rebuild, after which `.offer()` calls maintain
    /// it incrementally.
    reservoir_complete: bool,
    /// True once any row has been deleted. The incremental aggregate cache
    /// (Phase 8.3) is only valid for append-only tables, so a single delete
    /// permanently disables incremental maintenance for this table.
    had_deletes: bool,
    /// Pre-images of pure deletes keyed by encoded PK, retained so a subsequent
    /// Kit-style delete+put (new rid, same PK) can re-point Bitmap secondaries
    /// via [`Self::maintain_indexes_on_pk_replace`] even though HOT no longer
    /// maps the PK. Cleared on successful re-point or index rebuild.
    recent_delete_preimages: HashMap<Vec<u8>, Row>,
    /// In-memory min/max RowId per run for O(1) skip in [`Self::get`]. Populated
    /// from run headers on open/spill; not a manifest field (avoids format bump).
    run_row_id_ranges: HashMap<u128, (u64, u64)>,
    /// Incremental aggregate cache (Phase 8.3): caller-supplied key → the
    /// mergeable aggregate state, the row-id watermark it covers, and the
    /// epoch. A re-query after more inserts processes only the delta and merges.
    agg_cache: Arc<HashMap<u64, CachedAgg>>,
    /// The manifest epoch the on-disk `_idx/global.idx` checkpoint covers (0 if
    /// there is no checkpoint). Updated by [`Table::checkpoint_indexes`]; persisted
    /// in the manifest so reopen loads the checkpoint instead of rebuilding.
    global_idx_epoch: u64,
    /// True when `_idx/global.idx` was loaded from a legacy format (e.g. v7)
    /// and should be rewritten in the current v8 format on the next authorized
    /// checkpoint.
    checkpoint_format_needs_upgrade: bool,
    /// False when the live in-memory indexes are known to be incomplete (e.g.
    /// after [`Table::bulk_load_columns`], which bypasses per-row indexing). A
    /// flush in that state must NOT checkpoint; reopen rebuilds complete indexes
    /// from the runs and resets this to true.
    indexes_complete: bool,
    /// True when a non-clustered table has observed a same-`RowId` overwrite
    /// (for example via replicated / staged transaction apply with a
    /// caller-supplied `RowId`). Disables borrowed `DenseHnsw` exact reranking
    /// and forces storage-visible revalidation across append-only secondary
    /// indexes (ANN, Sparse, FM, MinHash) until a clean single-winner rebuild.
    reused_nonclustered_row_ids: bool,
    /// Where bulk loads put the index-build cost (see [`IndexBuildPolicy`]).
    index_build_policy: IndexBuildPolicy,
    /// False when `pk_by_row` may be missing entries for rows present in
    /// `hot`. Fresh tables start false and puts skip the reverse map — pure
    /// ingest never pays for it. The first delete that needs it rebuilds it
    /// from `hot` (the same lazy pattern as `ensure_indexes_complete`), after
    /// which puts maintain it incrementally so a delete-active workload pays
    /// the build exactly once.
    pk_by_row_complete: bool,
    /// Highest epoch whose data is durable in a sorted run (spec §7.1). Recovery
    /// skips replaying WAL records whose commit epoch is `<= flushed_epoch`.
    flushed_epoch: u64,
    /// Shared, MVCC content-addressed page cache (Phase 9.2). Fed by every
    /// `RunReader::read_page` so all readers share raw (decrypted) page bytes.
    page_cache: Arc<crate::cache::Sharded<crate::cache::PageCache>>,
    /// Global snapshot-retention registry shared across all tables in a
    /// `Database`. Single-table direct opens get a private one.
    snapshots: Arc<crate::retention::SnapshotRegistry>,
    /// Cross-table commit serializer (see [`SharedCtx::commit_lock`]).
    commit_lock: Arc<parking_lot::Mutex<()>>,
    /// Shared decoded-page cache (Phase 15.4): the post-decompress/decrypt typed
    /// page, so repeat scans skip decode. Keyed by `(run_id, column_id, page)`.
    decoded_cache: Arc<crate::cache::Sharded<crate::cache::DecodedPageCache>>,
    embedding_pages: Arc<crate::cache::Sharded<crate::cache::PageCache>>,
    /// `run_id`s whose on-disk footer checksum has already been verified by a
    /// `RunReader` construction in this process. `.sr` runs are immutable once
    /// written, so re-hashing an already-verified run's full body on every
    /// repeat `open_reader` call (every query, every `remove_hot_for_row`) is
    /// pure waste for a warm/long-lived handle — this cache lets
    /// `read_header_cached` skip straight to the cheap header+footer-magic
    /// check after the first open. Scoped per-`Table` (not shared via
    /// `SharedCtx`) since `run_id` is only unique within one table's own
    /// manifest.
    verified_runs: Arc<
        parking_lot::Mutex<std::collections::HashMap<u128, crate::sorted_run::VerifiedRunIdentity>>,
    >,
    /// Open sorted-run readers keyed by run id. Runs are immutable once
    /// written, so a point lookup must not reopen and remap the `.sr` on
    /// every row. Drop the entry before deleting that file (Windows will not
    /// remove a mapped file).
    run_readers: Arc<parking_lot::Mutex<HashMap<u128, RunReader>>>,
    /// Cached per-run maximum HLC `commit_ts` (`None` when a run has no
    /// `SYS_COMMIT_TS` stamps). Immutable per run_id; populated eagerly on run
    /// writes and lazily on first HLC snapshot check for runs loaded from disk.
    run_max_commit_ts:
        Arc<parking_lot::Mutex<HashMap<u128, Option<mongreldb_types::hlc::HlcTimestamp>>>>,
    /// Table-level result cache (Phase 19.1): `canonical_query_key(conditions,
    /// projection, epoch)` → the survivor columns as typed `NativeColumn`s. Shared
    /// by the native `Condition` API and (via `query_cached`) the tool-call path,
    /// which previously had no caching (only the SQL `MongrelSession` cache did).
    /// Hardening (c): epoch is no longer in the key; instead, a `commit()`
    /// invalidates only entries whose footprint or condition-columns intersect
    /// the committed mutations, tracked in `pending_delete_rids` and
    /// `pending_put_cols`.
    result_cache: Arc<parking_lot::Mutex<ResultCache>>,
    /// WAL DEK (for frame-level encryption). None for plaintext tables.
    wal_dek: Option<Zeroizing<[u8; DEK_LEN]>>,
    /// RowIds deleted since the last `commit()` — used by fine-grained cache
    /// invalidation to check footprint intersection.
    pending_delete_rids: roaring::RoaringBitmap,
    /// Column IDs touched by `put`/`put_batch` since the last `commit()` — used
    /// by conservative insert-newly-matches invalidation.
    pending_put_cols: std::collections::HashSet<u16>,
    /// B1/B2: mutations staged by `put`/`put_batch`/`delete` on a mounted
    /// (shared-WAL) table but not yet applied to the memtable. Preserved in
    /// exact recording order and re-stamped to the real assigned epoch in
    /// `commit` (never a speculative `visible+1`), so live publication matches
    /// shared-WAL recovery identically and concurrent readers never see
    /// uncommitted writes. Always empty on a standalone (private-WAL) table.
    pending_ops: Vec<PendingTableOp>,
    /// B1/B2: truncate staged on a mounted table, applied at the assigned epoch
    /// in `commit`; standalone tables also defer the physical clear until after
    /// the private WAL is fsynced.
    pending_truncate: Option<Epoch>,
    /// Engine-managed `AUTO_INCREMENT` counter (`None` for tables without an
    /// auto-increment primary key). See [`AutoIncState`].
    auto_inc: Option<AutoIncState>,
    /// Manifest-backed timestamp retention policy. Its wall-clock cutoff is
    /// evaluated once per read/compaction operation, never cached by epoch.
    ttl: Option<TtlPolicy>,
    /// Unified version-retention pin registry (S1C-004). Read generations
    /// register [`crate::retention::PinSource::ReadGeneration`] pins here;
    /// backup/PITR, replication, and online-index-build wiring from the
    /// `Database` layer is a follow-up (they can share this registry via
    /// [`Table::pin_registry`]). Compaction and version GC consult it through
    /// [`Table::min_active_snapshot`].
    pins: Arc<crate::retention::PinRegistry>,
    /// The atomically-published immutable read view (S1C-001). Writers store
    /// a replacement after sealing their active deltas; readers pin the
    /// loaded `Arc`. Read-generation clones get their own frozen cell so a
    /// later writer publish can never mutate a pinned generation's view.
    published: Arc<ArcSwap<ReadGeneration>>,
    /// The [`crate::retention::PinGuard`] keeping this generation's epoch
    /// retained. `None` on writer tables; `Some` on clones produced by
    /// [`Table::clone_read_generation`], released when the generation drops.
    /// Shared behind an `Arc` so cloning a generation shares one pin.
    read_generation_pin: Option<Arc<crate::retention::PinGuard>>,
    /// Lookup observability counters. HOT hits are the fast-path expectation;
    /// any fallback in a healthy workload is a regression to investigate.
    /// Each clone of `Table` (e.g. `clone_read_generation`) gets its own
    /// counters — readers and writers typically share via `Arc<Table>`.
    pub(crate) lookup_metrics: LookupMetrics,
    /// Per-table row-to-run lookup directory state (spec §1.2 / §8.4). Derived
    /// data only — open must not fail when the checkpoint is missing or stale
    /// (the existing range-scan fallback stays the safety net).
    run_lookup: RunLookupState,
    active_run_fingerprint: u64,
}

/// Per-table row-to-run lookup directory state (Issue 4 / spec §8.4).
///
/// The directory is *derived* state and never authoritative for correctness.
/// `complete == true` means the in-memory `directory` is consistent with the
/// active run set; `false` means the open path found a missing / corrupt /
/// stale checkpoint and the read path should fall back to range scans until
/// a rebuild finishes (or a fresh publish lands).
#[derive(Debug, Default, Clone)]
struct RunLookupState {
    directory: Option<std::sync::Arc<crate::run_lookup::RunLookupDirectory>>,
    fingerprint: u64,
    complete: bool,
}

#[derive(Debug, Default)]
pub struct LookupMetrics {
    hot_lookup_hit: std::sync::atomic::AtomicU64,
    hot_lookup_fallback: std::sync::atomic::AtomicU64,
    hot_lookup_fallback_overlay_rows: std::sync::atomic::AtomicU64,
    hot_lookup_fallback_runs: std::sync::atomic::AtomicU64,
    result_cache_memory_hit: std::sync::atomic::AtomicU64,
    result_cache_disk_hit: std::sync::atomic::AtomicU64,
    result_cache_miss: std::sync::atomic::AtomicU64,
    result_cache_persistent_write_us: std::sync::atomic::AtomicU64,
    /// Point-get run probes: opened vs skipped via `run_row_id_ranges`.
    get_run_opened: std::sync::atomic::AtomicU64,
    get_run_skipped: std::sync::atomic::AtomicU64,
    // ---- TODO §1: point-lookup directory counters ----
    pub(crate) directory_lookup_hit: std::sync::atomic::AtomicU64,
    pub(crate) directory_lookup_fallback: std::sync::atomic::AtomicU64,
    pub(crate) directory_incomplete: std::sync::atomic::AtomicU64,
    pub(crate) directory_run_readers_opened: std::sync::atomic::AtomicU64,
    pub(crate) directory_early_stop_total: std::sync::atomic::AtomicU64,
    /// REM-004: directory returned an empty complete lookup for a row (no
    /// postings at all). Distinct from `directory_lookup_fallback`, which
    /// records only `UnavailableOrStale` (no usable directory). Incremented
    /// alongside `directory_lookup_hit` because the directory itself was
    /// usable; the answer just happened to be "no immutable runs".
    pub(crate) directory_complete_miss_total: std::sync::atomic::AtomicU64,
    // ---- TODO §2: persistent result cache async counters ----
    pub(crate) result_cache_persist_enqueued_total: std::sync::atomic::AtomicU64,
    pub(crate) result_cache_persist_coalesced_total: std::sync::atomic::AtomicU64,
    pub(crate) result_cache_persist_dropped_store_total: std::sync::atomic::AtomicU64,
    pub(crate) result_cache_persist_remove_total: std::sync::atomic::AtomicU64,
    pub(crate) result_cache_persist_stale_store_skipped_total: std::sync::atomic::AtomicU64,
    pub(crate) result_cache_persist_errors_total: std::sync::atomic::AtomicU64,
    pub(crate) result_cache_persist_shutdown_abandoned_total: std::sync::atomic::AtomicU64,
    pub(crate) result_cache_persist_queue_depth: std::sync::atomic::AtomicU64,
    // ---- TODO §5: HOT fallback per-reason counters ----
    pub(crate) hot_fallback_reasons: [std::sync::atomic::AtomicU64; 9],
    pub(crate) hot_fallback_overlay_versions_total: std::sync::atomic::AtomicU64,
    pub(crate) hot_fallback_runs_considered_total: std::sync::atomic::AtomicU64,
    pub(crate) hot_fallback_runs_opened_total: std::sync::atomic::AtomicU64,
    pub(crate) hot_fallback_pages_decoded_total: std::sync::atomic::AtomicU64,
    pub(crate) hot_fallback_rows_materialized_total: std::sync::atomic::AtomicU64,
    pub(crate) hot_lookup_duration_nanos: std::sync::atomic::AtomicU64,
    pub(crate) hot_fallback_duration_nanos: std::sync::atomic::AtomicU64,
    pub(crate) hot_mapping_rebuild_total: std::sync::atomic::AtomicU64,
    pub(crate) hot_checkpoint_rejected_total: std::sync::atomic::AtomicU64,
}

impl Clone for LookupMetrics {
    fn clone(&self) -> Self {
        let mut hot_fallback_reasons = [
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
        ];
        for (dst, src) in hot_fallback_reasons
            .iter_mut()
            .zip(self.hot_fallback_reasons.iter())
        {
            dst.store(
                src.load(std::sync::atomic::Ordering::Relaxed),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let copy_atomic = |src: &std::sync::atomic::AtomicU64| {
            std::sync::atomic::AtomicU64::new(src.load(std::sync::atomic::Ordering::Relaxed))
        };
        Self {
            hot_lookup_hit: copy_atomic(&self.hot_lookup_hit),
            hot_lookup_fallback: copy_atomic(&self.hot_lookup_fallback),
            hot_lookup_fallback_overlay_rows: copy_atomic(&self.hot_lookup_fallback_overlay_rows),
            hot_lookup_fallback_runs: copy_atomic(&self.hot_lookup_fallback_runs),
            result_cache_memory_hit: copy_atomic(&self.result_cache_memory_hit),
            result_cache_disk_hit: copy_atomic(&self.result_cache_disk_hit),
            result_cache_miss: copy_atomic(&self.result_cache_miss),
            result_cache_persistent_write_us: copy_atomic(&self.result_cache_persistent_write_us),
            get_run_opened: copy_atomic(&self.get_run_opened),
            get_run_skipped: copy_atomic(&self.get_run_skipped),
            directory_lookup_hit: copy_atomic(&self.directory_lookup_hit),
            directory_lookup_fallback: copy_atomic(&self.directory_lookup_fallback),
            directory_incomplete: copy_atomic(&self.directory_incomplete),
            directory_run_readers_opened: copy_atomic(&self.directory_run_readers_opened),
            directory_early_stop_total: copy_atomic(&self.directory_early_stop_total),
            directory_complete_miss_total: copy_atomic(&self.directory_complete_miss_total),
            result_cache_persist_enqueued_total: copy_atomic(
                &self.result_cache_persist_enqueued_total,
            ),
            result_cache_persist_coalesced_total: copy_atomic(
                &self.result_cache_persist_coalesced_total,
            ),
            result_cache_persist_dropped_store_total: copy_atomic(
                &self.result_cache_persist_dropped_store_total,
            ),
            result_cache_persist_remove_total: copy_atomic(&self.result_cache_persist_remove_total),
            result_cache_persist_stale_store_skipped_total: copy_atomic(
                &self.result_cache_persist_stale_store_skipped_total,
            ),
            result_cache_persist_errors_total: copy_atomic(&self.result_cache_persist_errors_total),
            result_cache_persist_shutdown_abandoned_total: copy_atomic(
                &self.result_cache_persist_shutdown_abandoned_total,
            ),
            result_cache_persist_queue_depth: copy_atomic(&self.result_cache_persist_queue_depth),
            hot_fallback_reasons,
            hot_fallback_overlay_versions_total: copy_atomic(
                &self.hot_fallback_overlay_versions_total,
            ),
            hot_fallback_runs_considered_total: copy_atomic(
                &self.hot_fallback_runs_considered_total,
            ),
            hot_fallback_runs_opened_total: copy_atomic(&self.hot_fallback_runs_opened_total),
            hot_fallback_pages_decoded_total: copy_atomic(&self.hot_fallback_pages_decoded_total),
            hot_fallback_rows_materialized_total: copy_atomic(
                &self.hot_fallback_rows_materialized_total,
            ),
            hot_lookup_duration_nanos: copy_atomic(&self.hot_lookup_duration_nanos),
            hot_fallback_duration_nanos: copy_atomic(&self.hot_fallback_duration_nanos),
            hot_mapping_rebuild_total: copy_atomic(&self.hot_mapping_rebuild_total),
            hot_checkpoint_rejected_total: copy_atomic(&self.hot_checkpoint_rejected_total),
        }
    }
}

impl LookupMetrics {
    fn snapshot(&self) -> LookupMetricsSnapshot {
        LookupMetricsSnapshot {
            hot_lookup_hit: self
                .hot_lookup_hit
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_lookup_fallback: self
                .hot_lookup_fallback
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_lookup_fallback_overlay_rows: self
                .hot_lookup_fallback_overlay_rows
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_lookup_fallback_runs: self
                .hot_lookup_fallback_runs
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_memory_hit: self
                .result_cache_memory_hit
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_disk_hit: self
                .result_cache_disk_hit
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_miss: self
                .result_cache_miss
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persistent_write_us: self
                .result_cache_persistent_write_us
                .load(std::sync::atomic::Ordering::Relaxed),
            get_run_opened: self
                .get_run_opened
                .load(std::sync::atomic::Ordering::Relaxed),
            get_run_skipped: self
                .get_run_skipped
                .load(std::sync::atomic::Ordering::Relaxed),
            directory_lookup_hit: self
                .directory_lookup_hit
                .load(std::sync::atomic::Ordering::Relaxed),
            directory_lookup_fallback: self
                .directory_lookup_fallback
                .load(std::sync::atomic::Ordering::Relaxed),
            directory_incomplete: self
                .directory_incomplete
                .load(std::sync::atomic::Ordering::Relaxed),
            directory_run_readers_opened: self
                .directory_run_readers_opened
                .load(std::sync::atomic::Ordering::Relaxed),
            directory_early_stop_total: self
                .directory_early_stop_total
                .load(std::sync::atomic::Ordering::Relaxed),
            directory_complete_miss_total: self
                .directory_complete_miss_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_enqueued_total: self
                .result_cache_persist_enqueued_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_coalesced_total: self
                .result_cache_persist_coalesced_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_dropped_store_total: self
                .result_cache_persist_dropped_store_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_remove_total: self
                .result_cache_persist_remove_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_stale_store_skipped_total: self
                .result_cache_persist_stale_store_skipped_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_errors_total: self
                .result_cache_persist_errors_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_shutdown_abandoned_total: self
                .result_cache_persist_shutdown_abandoned_total
                .load(std::sync::atomic::Ordering::Relaxed),
            result_cache_persist_queue_depth: self
                .result_cache_persist_queue_depth
                .load(std::sync::atomic::Ordering::Relaxed),
            // REM-D §8.7: publication-availability counters live on the
            // `ResultCache` itself (not on the writer's metrics), so they
            // are filled in by `Table::lookup_metrics_snapshot`.
            result_cache_persist_unavailable_total: 0,
            result_cache_persist_skipped_total: 0,
            result_cache_worker_spawn_failures_total: 0,
            result_cache_worker_shutdown_total: 0,
            hot_fallback_reasons: [
                self.hot_fallback_reasons[0].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[1].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[2].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[3].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[4].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[5].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[6].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[7].load(std::sync::atomic::Ordering::Relaxed),
                self.hot_fallback_reasons[8].load(std::sync::atomic::Ordering::Relaxed),
            ],
            hot_fallback_overlay_versions_total: self
                .hot_fallback_overlay_versions_total
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_fallback_runs_considered_total: self
                .hot_fallback_runs_considered_total
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_fallback_runs_opened_total: self
                .hot_fallback_runs_opened_total
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_fallback_pages_decoded_total: self
                .hot_fallback_pages_decoded_total
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_fallback_rows_materialized_total: self
                .hot_fallback_rows_materialized_total
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_lookup_duration_nanos: self
                .hot_lookup_duration_nanos
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_fallback_duration_nanos: self
                .hot_fallback_duration_nanos
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_mapping_rebuild_total: self
                .hot_mapping_rebuild_total
                .load(std::sync::atomic::Ordering::Relaxed),
            hot_checkpoint_rejected_total: self
                .hot_checkpoint_rejected_total
                .load(std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// Point-in-time copy of [`LookupMetrics`]. Returned from
/// [`Table::lookup_metrics_snapshot`] for `/metrics` exposure or test assertions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct LookupMetricsSnapshot {
    pub hot_lookup_hit: u64,
    pub hot_lookup_fallback: u64,
    pub hot_lookup_fallback_overlay_rows: u64,
    pub hot_lookup_fallback_runs: u64,
    pub result_cache_memory_hit: u64,
    pub result_cache_disk_hit: u64,
    pub result_cache_miss: u64,
    pub result_cache_persistent_write_us: u64,
    pub get_run_opened: u64,
    pub get_run_skipped: u64,
    // ---- TODO §1 ----
    pub directory_lookup_hit: u64,
    pub directory_lookup_fallback: u64,
    pub directory_incomplete: u64,
    pub directory_run_readers_opened: u64,
    pub directory_early_stop_total: u64,
    pub directory_complete_miss_total: u64,
    // ---- TODO §2 ----
    pub result_cache_persist_enqueued_total: u64,
    pub result_cache_persist_coalesced_total: u64,
    pub result_cache_persist_dropped_store_total: u64,
    pub result_cache_persist_remove_total: u64,
    pub result_cache_persist_stale_store_skipped_total: u64,
    pub result_cache_persist_errors_total: u64,
    pub result_cache_persist_shutdown_abandoned_total: u64,
    pub result_cache_persist_queue_depth: u64,
    // ---- REM-D §8.7: publication-availability counters ----
    /// Number of times persistent publication transitioned to unavailable
    /// (worker spawn failure, worker shutdown, queue unavailable).
    pub result_cache_persist_unavailable_total: u64,
    /// Number of query-path persist operations skipped because publication
    /// was unavailable (the in-memory entry is kept; nothing hits disk).
    pub result_cache_persist_skipped_total: u64,
    /// Number of background-worker spawn / I/O-setup failures.
    pub result_cache_worker_spawn_failures_total: u64,
    /// Number of background-worker shutdowns while the cache was live.
    pub result_cache_worker_shutdown_total: u64,
    // ---- TODO §5 ----
    pub hot_fallback_reasons: [u64; 9],
    pub hot_fallback_overlay_versions_total: u64,
    pub hot_fallback_runs_considered_total: u64,
    pub hot_fallback_runs_opened_total: u64,
    pub hot_fallback_pages_decoded_total: u64,
    pub hot_fallback_rows_materialized_total: u64,
    pub hot_lookup_duration_nanos: u64,
    pub hot_fallback_duration_nanos: u64,
    pub hot_mapping_rebuild_total: u64,
    pub hot_checkpoint_rejected_total: u64,
}

/// Reason label for one HOT fallback. The integer index is the position in
/// `LookupMetrics::hot_fallback_reasons` and MUST stay stable across releases.
pub fn hot_fallback_reason_index(r: crate::trace::HotFallbackReason) -> usize {
    match r {
        crate::trace::HotFallbackReason::MissingMapping => 0,
        crate::trace::HotFallbackReason::StaleRowId => 1,
        crate::trace::HotFallbackReason::InvisibleAtSnapshot => 2,
        crate::trace::HotFallbackReason::HistoricalSnapshot => 3,
        crate::trace::HotFallbackReason::Tombstone => 4,
        crate::trace::HotFallbackReason::TtlExpired => 5,
        crate::trace::HotFallbackReason::PrimaryKeyMismatch => 6,
        crate::trace::HotFallbackReason::IndexIncomplete => 7,
        crate::trace::HotFallbackReason::CheckpointRejected => 8,
    }
}

// `Table` is `Sync`: every field is either plain data, an `Arc`, a `Vec`/`HashMap`
// of `Sync` data, or a thread-safe interior-mutability cell (`parking_lot::Mutex`,
// `crossbeam`/`epoch` Arc-shared caches). The only `RefCell`-based type was
// `FmIndex` (lazy rebuild of the BWT), which now uses a `Mutex`, so a `&Table`
// can be safely shared across read threads (concurrent mutation still requires
// the caller's `Mutex<Table>`).
const _: () = {
    const fn assert_sync<T: ?Sized + Sync>() {}
    assert_sync::<Table>();
};

/// A cached query result — either survivor `Row`s (the tool-call/`query` path)
/// or typed survivor columns (the pushdown/`query_columns_native` path). One
/// canonical key maps to exactly one variant (a `query` with no projection vs a
/// `query_columns_native` with a specific projection produce different keys), so
/// there is no representation collision.
#[derive(Clone)]
enum CachedData {
    Rows(Arc<Vec<Row>>),
    Columns(Arc<Vec<(u16, columnar::NativeColumn)>>),
}

impl CachedData {
    fn approx_bytes(&self) -> u64 {
        match self {
            CachedData::Rows(r) => r.iter().map(|r| r.estimated_bytes()).sum::<u64>(),
            CachedData::Columns(c) => c
                .iter()
                .map(|(_, c)| c.approx_bytes())
                .sum::<u64>()
                .saturating_add(c.len() as u64 * 16),
        }
    }
}

/// A cached entry carrying the survivor `RowId` **footprint** (for precise
/// delete-based invalidation) and the condition column IDs (for conservative
/// insert-based invalidation). Hardening (c).
struct CachedEntry {
    data: CachedData,
    footprint: roaring::RoaringBitmap,
    condition_cols: Vec<u16>,
}

impl CachedEntry {
    /// Cheap clone for handing to the persistent-cache worker. The `data`
    /// is `Arc`-shared (no row/column copy); only the `condition_cols`
    /// vector and the `footprint` bitmap are duplicated. The latter two are
    /// small relative to the cached payload, so this is fine on the query
    /// path.
    fn clone_for_persist(&self) -> Self {
        Self {
            data: self.data.clone(),
            footprint: self.footprint.clone(),
            condition_cols: self.condition_cols.clone(),
        }
    }
}

/// Size-bounded **access-order LRU** result cache (Phase 19.1 + hardening (a)).
/// Every `get_*` assigns a new recency generation; eviction removes the lowest
/// generation (least-recently-used) — a true LRU, not FIFO.
///
/// Hardening (b): an optional on-disk persistent tier (`dir = Some(_)`). On a
/// memory miss, the cache tries disk before falling through to re-resolution.
/// On `insert`, the caller publishes the entry through `persist_entry`, which
/// enqueues the atomic write (temp + fsync + rename) onto the background
/// worker — never synchronously on the query thread (REM-D §8.5). On
/// `invalidate`/`clear`, the matching disk files are deleted. On
/// `Table::open`, existing disk entries are pre-loaded so fine-grained invalidation
/// resumes across restart.
struct ResultCache {
    entries: std::collections::HashMap<u64, CachedEntry>,
    order: BTreeSet<(u64, u64)>,
    generations: HashMap<u64, u64>,
    next_generation: u64,
    /// Reverse index for conservative insert invalidation. Its size is bounded
    /// by cached query-condition metadata, not by survivor rows.
    condition_index: HashMap<u16, HashSet<u64>>,
    /// Entries whose row footprint could not be resolved. Any delete must
    /// conservatively invalidate these entries.
    empty_footprint_entries: HashSet<u64>,
    bytes: u64,
    max_bytes: u64,
    dir: Option<std::path::PathBuf>,
    #[allow(dead_code)]
    cache_dek: Option<Zeroizing<[u8; DEK_LEN]>>,
    /// Cache hit/miss counters (memory vs disk tier) + persistent-write latency.
    /// Independent of `LookupMetrics` on the parent `Table` — the cache may be
    /// queried by paths that don't pass through the table's Pk arm.
    memory_hit: std::sync::atomic::AtomicU64,
    disk_hit: std::sync::atomic::AtomicU64,
    miss: std::sync::atomic::AtomicU64,
    persistent_write_us: std::sync::atomic::AtomicU64,
    /// Minimum entry size (approx bytes) before the persistent tier is written.
    /// Tiny one-row results stay memory-only so a warm miss is not forced to
    /// pay atomic filesystem publish. 0 disables the threshold (always persist
    /// when `dir` is set). Default: 4 KiB.
    persist_min_bytes: u64,
    /// Explicit persistent-publication state (REM-D §8.6). `Async` once the
    /// table has been wired to a background worker (`install_persistent_writer`);
    /// `Disabled(reason)` before then, after a spawn failure, or after worker
    /// shutdown. The query path never performs synchronous disk publication:
    /// when the state is `Disabled`, `persist_entry` keeps the in-memory entry,
    /// skips publication, and increments the skip metric.
    persistence: PersistentPublicationState,
    /// Worker join handle, kept on the cache so `shutdown_persistent_cache`
    /// can wait for drain to finish.
    worker_handle: Option<std::thread::JoinHandle<()>>,
    /// Completion-signal receiver. The worker sends `()` on this channel
    /// immediately before exiting. `shutdown_persistent_cache(deadline)`
    /// uses `recv_timeout(remaining_deadline)` so it can return by its
    /// advertised deadline even if the worker is blocked in filesystem I/O.
    completion_rx: Option<std::sync::mpsc::Receiver<()>>,
    /// Optional DEK for cache payload encryption (binary, not a `Zeroizing`
    /// wrapper). Stored separately from the cache writer so the same cipher
    /// can be reused for both async and sync encode/decode paths.
    cache_payload_cipher: Option<std::sync::Arc<crate::encryption::AesCipher>>,
    // ---- REM-D §8.7: publication-availability counters ----
    /// Transitions of `persistence` to a `Disabled` state while the cache
    /// was expected to publish.
    persist_unavailable_total: std::sync::atomic::AtomicU64,
    /// Query-path persist operations skipped because publication was disabled.
    persist_skipped_total: std::sync::atomic::AtomicU64,
    /// Worker spawn / I/O-setup failures observed at wiring time.
    worker_spawn_failures_total: std::sync::atomic::AtomicU64,
    /// Worker shutdowns observed while the cache was live.
    worker_shutdown_total: std::sync::atomic::AtomicU64,
}

/// Serialised form of a [`CachedEntry`] for the persistent on-disk tier (b).
#[derive(serde::Serialize, serde::Deserialize)]
struct SerializedEntry {
    condition_cols: Vec<u16>,
    footprint_bits: Vec<u32>,
    data: SerializedData,
}

#[derive(serde::Serialize, serde::Deserialize)]
enum SerializedData {
    Rows(Vec<Row>),
    Columns(Vec<(u16, columnar::NativeColumn)>),
}

#[derive(serde::Serialize)]
struct SerializedEntryRef<'a> {
    condition_cols: &'a [u16],
    footprint_bits: Vec<u32>,
    data: SerializedDataRef<'a>,
}

#[derive(serde::Serialize)]
enum SerializedDataRef<'a> {
    Rows(&'a [Row]),
    Columns(&'a [(u16, columnar::NativeColumn)]),
}

impl<'a> SerializedEntryRef<'a> {
    fn from_entry(entry: &'a CachedEntry) -> Self {
        let footprint_bits: Vec<u32> = entry.footprint.iter().collect();
        let data = match &entry.data {
            CachedData::Rows(rows) => SerializedDataRef::Rows(rows.as_slice()),
            CachedData::Columns(columns) => SerializedDataRef::Columns(columns.as_slice()),
        };
        Self {
            condition_cols: &entry.condition_cols,
            footprint_bits,
            data,
        }
    }
}

impl SerializedEntry {
    fn into_entry(self) -> Option<CachedEntry> {
        let footprint: roaring::RoaringBitmap = self.footprint_bits.into_iter().collect();
        let data = match self.data {
            SerializedData::Rows(r) => CachedData::Rows(Arc::new(r)),
            SerializedData::Columns(c) => {
                // Validate deserialized columns (hardening (b)): reject corrupt
                // data instead of panicking on access.
                if !c.iter().all(|(_, col)| col.validate()) {
                    return None;
                }
                CachedData::Columns(Arc::new(c))
            }
        };
        Some(CachedEntry {
            data,
            footprint,
            condition_cols: self.condition_cols,
        })
    }
}

impl ResultCache {
    const DEFAULT_MAX_BYTES: u64 = 256 * 1024 * 1024;

    fn new() -> Self {
        Self::with_max_bytes(Self::DEFAULT_MAX_BYTES)
    }

    fn with_max_bytes(max_bytes: u64) -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            order: BTreeSet::new(),
            generations: HashMap::new(),
            next_generation: 0,
            condition_index: HashMap::new(),
            empty_footprint_entries: HashSet::new(),
            bytes: 0,
            max_bytes,
            dir: None,
            cache_dek: None,
            memory_hit: std::sync::atomic::AtomicU64::new(0),
            disk_hit: std::sync::atomic::AtomicU64::new(0),
            miss: std::sync::atomic::AtomicU64::new(0),
            persistent_write_us: std::sync::atomic::AtomicU64::new(0),
            // Skip synchronous disk publish for tiny results (one-row point
            // queries). Larger analytical results still hit the durable tier.
            persist_min_bytes: 4 * 1024,
            persistence: PersistentPublicationState::Disabled(
                PersistenceDisabledReason::NoDirectory,
            ),
            worker_handle: None,
            completion_rx: None,
            cache_payload_cipher: None,
            persist_unavailable_total: std::sync::atomic::AtomicU64::new(0),
            persist_skipped_total: std::sync::atomic::AtomicU64::new(0),
            worker_spawn_failures_total: std::sync::atomic::AtomicU64::new(0),
            worker_shutdown_total: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn with_dir(mut self, dir: std::path::PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        self.dir = Some(dir);
        if matches!(
            self.persistence,
            PersistentPublicationState::Disabled(PersistenceDisabledReason::NoDirectory)
        ) {
            self.persistence =
                PersistentPublicationState::Disabled(PersistenceDisabledReason::QueueUnavailable);
        }
        self
    }

    fn with_cache_dek(mut self, dek: Option<Zeroizing<[u8; DEK_LEN]>>) -> Self {
        // Build a single cipher for both async and sync paths. The cipher is
        // a thin wrapper around the AES key, so creating it twice (once for
        // the cache, once for the worker's own copy) is cheap. We keep the
        // raw DEK for backward compatibility with `encrypt_cache` /
        // `decrypt_cache`; new code paths should use `cache_payload_cipher`.
        self.cache_dek = dek.clone();
        if let Some(dek) = dek {
            if let Ok(cipher) = crate::encryption::AesCipher::new(&dek[..]) {
                self.cache_payload_cipher = Some(std::sync::Arc::new(cipher));
            }
        }
        self
    }

    /// Install a background writer and its worker. The writer drains the
    /// pending-op queue and publishes through the supplied I/O backend.
    /// `flush_persistent_cache(deadline)` and `shutdown_persistent_cache(deadline)`
    /// rely on the writer being installed.
    fn install_persistent_writer(
        &mut self,
        writer: std::sync::Arc<crate::result_cache::PersistentResultCacheWriter>,
        worker_handle: std::thread::JoinHandle<()>,
        completion_rx: std::sync::mpsc::Receiver<()>,
    ) {
        self.persistence = PersistentPublicationState::Async(writer);
        self.worker_handle = Some(worker_handle);
        self.completion_rx = Some(completion_rx);
    }

    /// Record that the background worker (or its I/O setup) failed to start.
    /// Publication transitions to `Disabled(WorkerSpawnFailed)`; subsequent
    /// query-path persists are skipped with a metric instead of falling back
    /// to synchronous query-thread I/O (REM-D §8.5).
    fn note_worker_spawn_failure(&mut self) {
        self.worker_spawn_failures_total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.persist_unavailable_total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.persistence =
            PersistentPublicationState::Disabled(PersistenceDisabledReason::WorkerSpawnFailed);
    }

    /// Take the worker handle so the caller can join it after shutdown.
    /// Returns `None` if no writer is installed.
    fn take_persistent_worker(&mut self) -> Option<std::thread::JoinHandle<()>> {
        self.worker_handle.take()
    }

    /// Take the completion-signal receiver so the caller can wait on a
    /// bounded deadline. Returns `None` if no writer is installed.
    fn take_persistent_completion(&mut self) -> Option<std::sync::mpsc::Receiver<()>> {
        self.completion_rx.take()
    }

    /// Borrow the writer (when installed). Used by `flush_persistent_cache` /
    /// `shutdown_persistent_cache` to wait for the queue to drain.
    fn persistent_writer(
        &self,
    ) -> Option<&std::sync::Arc<crate::result_cache::PersistentResultCacheWriter>> {
        match &self.persistence {
            PersistentPublicationState::Async(writer) => Some(writer),
            PersistentPublicationState::Disabled(_) => None,
        }
    }

    fn disk_path(&self, key: u64) -> Option<std::path::PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("{key:016x}.bin")))
    }

    /// Persist `entry` to the on-disk tier **synchronously** using the MLCP
    /// frame format (REM-002). The encoding is shared with the async worker —
    /// both paths produce the same frame layout, identity validation, and
    /// payload encryption. Best-effort: silently ignores I/O errors (the
    /// in-memory cache is authoritative; the cache is disposable —
    /// missing/stale files fall through to re-resolution).
    ///
    /// Maintenance-only entry point (REM-D §8.6): migration tools, explicit
    /// administrative flushes, and focused format-parity tests. Never called
    /// from `query_cached` / `query_columns_native_cached` — the query path
    /// uses [`ResultCache::persist_entry`], which never blocks on disk I/O.
    fn persist_entry_synchronously_for_maintenance(
        &self,
        context: PersistContext,
        entry: &CachedEntry,
    ) {
        let Some(path) = self.disk_path(context.key) else {
            return;
        };
        let serialized = match bincode::serialize(&SerializedEntryRef::from_entry(entry)) {
            Ok(s) => s,
            Err(_) => return,
        };
        let bytes = match crate::result_cache::encode_persisted_entry(
            context,
            &serialized,
            self.cache_payload_cipher.as_deref(),
        ) {
            Ok(b) => b,
            Err(_) => return,
        };
        let tmp = path.with_extension("tmp");
        use std::io::Write;
        let write = || -> std::io::Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&bytes)?;
            f.flush()?;
            f.sync_all()?;
            Ok(())
        };
        if write().is_err() {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        if std::fs::rename(&tmp, &path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        if let Ok(dir) = std::fs::File::open(self.dir.as_ref().expect("dir set").clone()) {
            let _ = dir.sync_all();
        }
    }

    /// Try loading `key` from disk. Returns `None` on miss or error.
    /// Decodes the MLCP frame, validates table / schema / key / generation /
    /// format version / CRC, decrypts the payload, and bincode-deserializes
    /// the entry. Legacy unframed files (anything that does not start with
    /// the MLCP magic) are deleted as a safe migration (REM-002 §18.5).
    fn load_from_disk(&self, key: u64, identity: PersistentCacheIdentity) -> Option<CachedEntry> {
        let path = self.disk_path(key)?;
        let bytes = std::fs::read(&path).ok()?;
        // Legacy migration: drop unframed files instead of trying to
        // bincode-deserialize a raw entry. The cache is disposable — a
        // recompute is cheaper than a fragile backward-compat shim.
        if bytes.len() < FRAME_MAGIC.len() || bytes[..FRAME_MAGIC.len()] != FRAME_MAGIC {
            let _ = std::fs::remove_file(&path);
            return None;
        }
        let plaintext = match crate::result_cache::decode_persisted_entry(
            identity,
            key,
            &bytes,
            self.cache_payload_cipher.as_deref(),
        ) {
            Ok(p) => p,
            Err(_) => {
                let _ = std::fs::remove_file(&path);
                return None;
            }
        };
        let serialized: SerializedEntry = match bincode::deserialize(&plaintext) {
            Ok(s) => s,
            Err(_) => {
                let _ = std::fs::remove_file(&path);
                return None;
            }
        };
        serialized.into_entry()
    }

    /// Delete the on-disk file for `key` if it exists. Best-effort.
    fn remove_from_disk(&self, key: u64) {
        if let Some(path) = self.disk_path(key) {
            let _ = std::fs::remove_file(&path);
        }
    }

    /// Scan the cache directory and pre-load all entries into memory. Called
    /// once on `Table::open`. Best-effort: corrupt / unframed / wrong-identity
    /// files are deleted and the corresponding entry is treated as a miss.
    fn load_persistent(&mut self, identity: PersistentCacheIdentity) {
        let Some(dir) = self.dir.as_ref().cloned() else {
            return;
        };
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => return,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            // Clean up orphan .tmp files from crashed atomic-write calls.
            if path.extension().and_then(|e| e.to_str()) == Some("tmp") {
                let _ = std::fs::remove_file(&path);
                continue;
            }
            if path.extension().and_then(|e| e.to_str()) != Some("bin") {
                continue;
            }
            let stem = match path.file_stem().and_then(|s| s.to_str()) {
                Some(s) => s,
                None => continue,
            };
            let key = match u64::from_str_radix(stem, 16) {
                Ok(k) => k,
                Err(_) => continue,
            };
            // Reuse `load_from_disk` so the legacy / corruption / identity
            // rejection path is consistent across the per-key load and the
            // bulk preload. The function deletes bad files itself.
            if let Some(entry) = self.load_from_disk(key, identity) {
                self.bytes = self.bytes.saturating_add(entry.data.approx_bytes());
                self.index_entry(key, &entry);
                self.entries.insert(key, entry);
                self.touch(key);
            }
        }
        self.evict();
    }

    fn set_max_bytes(&mut self, max_bytes: u64) {
        self.max_bytes = max_bytes;
        self.evict();
    }

    /// Promote `key` to most-recently-used position without scanning every
    /// cache entry. The generation-ordered set provides exact LRU in O(log n).
    fn touch(&mut self, key: u64) {
        if !self.entries.contains_key(&key) {
            return;
        }
        if let Some(previous) = self.generations.remove(&key) {
            self.order.remove(&(previous, key));
        }
        let generation = self.allocate_generation();
        self.generations.insert(key, generation);
        self.order.insert((generation, key));
    }

    fn untrack(&mut self, key: u64) {
        if let Some(generation) = self.generations.remove(&key) {
            self.order.remove(&(generation, key));
        }
    }

    fn index_entry(&mut self, key: u64, entry: &CachedEntry) {
        for column in &entry.condition_cols {
            self.condition_index.entry(*column).or_default().insert(key);
        }
        if entry.footprint.is_empty() {
            self.empty_footprint_entries.insert(key);
        }
    }

    fn unindex_entry(&mut self, key: u64, entry: &CachedEntry) {
        for column in &entry.condition_cols {
            let remove_column = self.condition_index.get_mut(column).is_some_and(|keys| {
                keys.remove(&key);
                keys.is_empty()
            });
            if remove_column {
                self.condition_index.remove(column);
            }
        }
        if entry.footprint.is_empty() {
            self.empty_footprint_entries.remove(&key);
        }
    }

    fn allocate_generation(&mut self) -> u64 {
        if self.next_generation == u64::MAX {
            self.rebase_generations();
        }
        let generation = self.next_generation;
        self.next_generation += 1;
        generation
    }

    fn rebase_generations(&mut self) {
        let ordered = std::mem::take(&mut self.order);
        self.generations.clear();
        for (generation, (_, key)) in ordered.into_iter().enumerate() {
            let generation = generation as u64;
            self.generations.insert(key, generation);
            self.order.insert((generation, key));
        }
        self.next_generation = self.order.len() as u64;
    }

    fn get_rows(&mut self, key: u64, identity: PersistentCacheIdentity) -> Option<Arc<Vec<Row>>> {
        let res = self.entries.get(&key).and_then(|e| match &e.data {
            CachedData::Rows(r) => Some(r.clone()),
            CachedData::Columns(_) => None,
        });
        if res.is_some() {
            self.touch(key);
            self.memory_hit
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return res;
        }
        // Memory miss → try the persistent tier (b).
        if let Some(entry) = self.load_from_disk(key, identity) {
            let res = match &entry.data {
                CachedData::Rows(r) => Some(r.clone()),
                CachedData::Columns(_) => None,
            };
            if res.is_some() {
                let approx = entry.data.approx_bytes();
                self.bytes = self.bytes.saturating_add(approx);
                self.index_entry(key, &entry);
                self.entries.insert(key, entry);
                self.touch(key);
                self.evict();
                self.disk_hit
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return res;
            }
        }
        self.miss.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        None
    }

    fn get_columns(
        &mut self,
        key: u64,
        identity: PersistentCacheIdentity,
    ) -> Option<Arc<Vec<(u16, columnar::NativeColumn)>>> {
        let res = self.entries.get(&key).and_then(|e| match &e.data {
            CachedData::Columns(c) => Some(c.clone()),
            CachedData::Rows(_) => None,
        });
        if res.is_some() {
            self.touch(key);
            self.memory_hit
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return res;
        }
        // Memory miss → try the persistent tier (b).
        if let Some(entry) = self.load_from_disk(key, identity) {
            let res = match &entry.data {
                CachedData::Columns(c) => Some(c.clone()),
                CachedData::Rows(_) => None,
            };
            if res.is_some() {
                let approx = entry.data.approx_bytes();
                self.bytes = self.bytes.saturating_add(approx);
                self.index_entry(key, &entry);
                self.entries.insert(key, entry);
                self.touch(key);
                self.evict();
                self.disk_hit
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return res;
            }
        }
        self.miss.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        None
    }

    /// In-memory insert only. Persistent publication is the caller's job —
    /// they call `persist_entry(context, &entry)` (or the legacy
    /// `enqueue_persist` for the async path) before this method so the on-
    /// disk frame and the in-memory copy can never diverge.
    fn insert(&mut self, key: u64, entry: CachedEntry) {
        let approx = entry.data.approx_bytes();
        if let Some(previous) = self.entries.remove(&key) {
            self.bytes = self.bytes.saturating_sub(previous.data.approx_bytes());
            self.unindex_entry(key, &previous);
            self.untrack(key);
        }
        self.bytes = self.bytes.saturating_add(approx);
        self.index_entry(key, &entry);
        self.entries.insert(key, entry);
        self.touch(key);
        self.evict();
    }

    /// Persist `entry` using the MLCP frame format (REM-002 §18.3). When
    /// the async writer is installed the op is enqueued; when publication is
    /// unavailable the entry stays in the in-memory tier and the skip is
    /// counted (REM-D §8.5). The query thread never performs disk I/O here.
    /// No-op when the entry is below the persistence threshold.
    fn persist_entry(&self, context: PersistContext, entry: &CachedEntry) {
        let approx = entry.data.approx_bytes();
        if self.dir.is_none() {
            return;
        }
        if self.persist_min_bytes > 0 && approx < self.persist_min_bytes {
            return;
        }
        match &self.persistence {
            PersistentPublicationState::Async(writer) => {
                // Async path: enqueue a `PersistableEntry`. The worker calls
                // the same `encode_persisted_entry` helper so the on-disk
                // format is byte-for-byte identical to the sync path.
                let entry_clone = entry.clone_for_persist();
                let payload_factory: Box<dyn FnOnce() -> Option<Vec<u8>> + Send + 'static> =
                    Box::new(move || {
                        bincode::serialize(&SerializedEntryRef::from_entry(&entry_clone)).ok()
                    });
                let persistable = crate::result_cache::PersistableEntry {
                    key: context.key,
                    table_id: context.identity.table_id,
                    schema_id: context.identity.schema_id,
                    run_generation: context.identity.logical_generation,
                    entry_generation: context.entry_generation,
                    bytes: approx as usize,
                    payload_factory,
                };
                let write_start = std::time::Instant::now();
                writer.enqueue_store(persistable);
                let write_us = write_start.elapsed().as_micros() as u64;
                self.persistent_write_us
                    .fetch_add(write_us, std::sync::atomic::Ordering::Relaxed);
            }
            PersistentPublicationState::Disabled(reason) => {
                // Publication unavailable: keep the in-memory entry, skip the
                // persistent write, and make the skip observable (REM-D
                // §8.5). The persistent cache is disposable optimization
                // state; the next miss simply recomputes.
                self.persist_skipped_total
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::trace::QueryTrace::record(|trace| {
                    trace.result_cache_persist_skipped = true;
                    trace.result_cache_persist_skip_reason = Some(reason.label());
                });
            }
        }
    }

    /// Allocate a fresh per-key entry generation. The generation is what
    /// the worker compares against the writer's queue to decide whether a
    /// store is still current. A newer invalidation that arrives after the
    /// generation was issued supersedes the queued store.
    fn allocate_persist_generation(&mut self, key: u64) -> u64 {
        if let Some(writer) = self.persistent_writer() {
            // Bump the global per-key generation on the writer so a
            // subsequent store for the same key is observed as fresh.
            let _ = key; // the writer tracks per-key generations internally
            writer.bump_persist_generation(key)
        } else {
            0
        }
    }

    /// Enqueue a `Remove` to the background writer. No-op when no writer is
    /// installed.
    fn enqueue_persist_remove(&self, key: u64) {
        if let Some(writer) = self.persistent_writer() {
            writer.enqueue_remove(key);
        }
    }

    /// Enqueue a `Clear` to the background writer. No-op when no writer is
    /// installed. Bumping the writer's `clear_generation` is the
    /// "shutdown generation" required by REM-002 §18.6 — any in-flight
    /// write that re-checks staleness right before publish is then
    /// observed as stale and dropped instead of becoming a late durable
    /// entry.
    fn enqueue_persist_clear(&self) {
        if let Some(writer) = self.persistent_writer() {
            writer.enqueue_clear();
        }
    }

    /// Drain the writer's queue synchronously until empty or `deadline`
    /// expires. The caller invokes this on `Database::close` or before a
    /// checkpoint; the worker keeps running and the queue depth is checked
    /// between drains. Returns the queue depth at the moment of the call
    /// return.
    fn flush_persistent_cache(&self, deadline: std::time::Duration) -> u64 {
        let Some(writer) = self.persistent_writer() else {
            return 0;
        };
        let start = std::time::Instant::now();
        loop {
            let depth = writer.queue_depth() as u64;
            // Wait until the queue is empty AND no dequeued op is unfinished.
            // The worker counts an op as in flight from the moment it leaves
            // the queue, including the staleness check before I/O. Observing
            // both counters at zero means the directory rename has finished,
            // not merely that the op was popped.
            let in_flight = writer.writes_in_flight();
            if depth == 0 && in_flight == 0 {
                return 0;
            }
            if start.elapsed() >= deadline {
                return depth;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Shut the writer down. The worker drains remaining ops until the
    /// queue is empty or `deadline` expires; any ops still queued are
    /// counted as abandoned. The completion signal is waited on with the
    /// *remaining* deadline (REM-002 §18.6) — if it does not arrive in
    /// time, the timeout counter is bumped and the worker is detached
    /// (its `Arc`-shared state keeps it safe to outlive this method).
    /// Publication transitions to `Disabled(WorkerShutdown)` so subsequent
    /// `persist_entry` calls skip persistent publication with a metric
    /// instead of falling back to synchronous query-thread I/O (REM-D §8.5).
    fn shutdown_persistent_cache(&mut self, deadline: std::time::Duration) {
        let start = Instant::now();
        // Phase 1: wait for the queue to drain or the deadline to expire.
        if let Some(writer) = self.persistent_writer() {
            loop {
                if writer.queue_depth() == 0 {
                    break;
                }
                if start.elapsed() >= deadline {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        // Phase 2: mark the writer closed. `enqueue_clear` advances the
        // global clear_generation so the worker's final staleness check
        // (right before publish) aborts any late in-flight write.
        let writer = self.persistent_writer().cloned();
        if let Some(writer) = writer.as_ref() {
            writer.shutdown();
            let _ = writer.drain_all_as_abandoned();
        }
        // Phase 3: wait for the completion signal with the *remaining*
        // deadline. `JoinHandle::join` has no timed variant, so we use
        // the channel as the deadline-bounded wait point. If the worker
        // is blocked in filesystem I/O, the recv returns Err on timeout
        // and we detach the handle (state is `Arc`-shared, so the worker
        // can still complete safely).
        let mut completion = self.take_persistent_completion();
        let completed = if let (Some(rx), Some(_writer)) = (completion.as_mut(), writer.as_ref()) {
            let elapsed = start.elapsed();
            let remaining = deadline.saturating_sub(elapsed);
            crate::result_cache::recv_completion_with_timeout(rx, remaining)
        } else {
            true
        };
        if completed {
            if let Some(handle) = self.take_persistent_worker() {
                let _ = handle.join();
            }
            // Drain any signal we did not consume.
            drop(completion.take());
        } else {
            // Timeout: bump the abandoned counter and detach the handle.
            // The worker is still running and may eventually finish; the
            // in-flight I/O either completes or fails on its own.
            if let Some(writer) = writer.as_ref() {
                writer.record_outcome(DrainOutcome::Abandoned);
            }
            self.take_persistent_worker(); // drop the handle, do not join
        }
        // Transition publication to `Disabled(WorkerShutdown)`: subsequent
        // inserts keep their in-memory entry and skip persistent publication
        // (REM-D §8.5). The transition and the shutdown are both counted.
        if matches!(self.persistence, PersistentPublicationState::Async(_)) {
            self.worker_shutdown_total
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.persist_unavailable_total
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.persistence =
                PersistentPublicationState::Disabled(PersistenceDisabledReason::WorkerShutdown);
        }
    }

    /// Set the minimum entry size (approx bytes) before the persistent tier
    /// is written. 0 always persists. Exposed as a `pub(crate)` so the test
    /// seam on `Table` can drive sub-4KiB fixtures through the on-disk path.
    pub(crate) fn set_persist_min_bytes(&mut self, min: u64) {
        self.persist_min_bytes = min;
    }

    /// True when the last insert of an entry of size `approx` would hit disk.
    #[cfg(test)]
    fn would_persist(&self, approx: u64) -> bool {
        self.dir.is_some() && (self.persist_min_bytes == 0 || approx >= self.persist_min_bytes)
    }

    /// Read the per-tier counters. Returned as `(memory_hit, disk_hit, miss,
    /// persistent_write_us)` so callers can roll them into their own snapshot.
    fn cache_counters(&self) -> (u64, u64, u64, u64) {
        (
            self.memory_hit.load(std::sync::atomic::Ordering::Relaxed),
            self.disk_hit.load(std::sync::atomic::Ordering::Relaxed),
            self.miss.load(std::sync::atomic::Ordering::Relaxed),
            self.persistent_write_us
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Read the REM-D §8.7 publication-availability counters. Returned as
    /// `(persist_unavailable_total, persist_skipped_total,
    /// worker_spawn_failures_total, worker_shutdown_total)`.
    fn publication_counters(&self) -> (u64, u64, u64, u64) {
        (
            self.persist_unavailable_total
                .load(std::sync::atomic::Ordering::Relaxed),
            self.persist_skipped_total
                .load(std::sync::atomic::Ordering::Relaxed),
            self.worker_spawn_failures_total
                .load(std::sync::atomic::Ordering::Relaxed),
            self.worker_shutdown_total
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Snapshot of the writer's persist counters. `None` when no writer is
    /// installed (publication disabled).
    fn persist_snapshot(&self) -> Option<LookupMetricsSnapshot> {
        self.persistent_writer().map(|w| w.persist_snapshot())
    }

    /// Fine-grained invalidation (hardening (c)). Drop only entries that are
    /// actually affected by the committed mutations:
    /// - **Delete path**: if `delete_rids` intersects an entry's footprint, a
    ///   survivor was deleted → stale. If the footprint is empty (multi-run or
    ///   non-empty memtable — we couldn't resolve it), **any** delete
    ///   conservatively invalidates the entry (correctness over precision).
    /// - **Insert path**: if `put_cols` intersects an entry's `condition_cols`,
    ///   a newly-inserted row might match the query → conservatively stale.
    fn invalidate(
        &mut self,
        delete_rids: &roaring::RoaringBitmap,
        put_cols: &std::collections::HashSet<u16>,
    ) {
        if self.entries.is_empty() {
            return;
        }
        let has_deletes = !delete_rids.is_empty();
        let mut to_remove = HashSet::new();

        // Inserts/updates are the common mutation path. Resolve affected cache
        // keys directly from the condition-column reverse index instead of
        // scanning every cached result on every commit.
        for column in put_cols {
            if let Some(keys) = self.condition_index.get(column) {
                to_remove.extend(keys.iter().copied());
            }
        }

        if has_deletes {
            // Entries with an unknown footprint are conservatively stale after
            // any delete. Known footprints still require a bitmap intersection;
            // this scan is paid only by delete commits, not every insert.
            to_remove.extend(self.empty_footprint_entries.iter().copied());
            for (&key, entry) in &self.entries {
                if !to_remove.contains(&key)
                    && !entry.footprint.is_empty()
                    && entry.footprint.intersection_len(delete_rids) > 0
                {
                    to_remove.insert(key);
                }
            }
        }

        for key in to_remove {
            if let Some(entry) = self.entries.remove(&key) {
                self.bytes = self.bytes.saturating_sub(entry.data.approx_bytes());
                self.unindex_entry(key, &entry);
            }
            // When a background writer is installed, the on-disk file is
            // removed asynchronously by the worker; otherwise, fall back to
            // the legacy synchronous `remove_from_disk` so early test paths
            // (which build a `ResultCache` directly) keep working.
            if self.persistent_writer().is_some() {
                self.enqueue_persist_remove(key);
            } else {
                self.remove_from_disk(key);
            }
            self.untrack(key);
        }
    }

    fn clear(&mut self) {
        // Delete all persistent files (b). When a background writer is
        // installed, the on-disk files are removed asynchronously by the
        // worker; otherwise, fall back to the legacy synchronous scan.
        if self.dir.is_some() {
            if self.persistent_writer().is_some() {
                self.enqueue_persist_clear();
            } else if let Some(dir) = &self.dir {
                if let Ok(entries) = std::fs::read_dir(dir) {
                    for entry in entries.flatten() {
                        let path = entry.path();
                        if path.extension().and_then(|e| e.to_str()) == Some("bin") {
                            let _ = std::fs::remove_file(&path);
                        }
                    }
                }
            }
        }
        self.entries.clear();
        self.order.clear();
        self.generations.clear();
        self.next_generation = 0;
        self.condition_index.clear();
        self.empty_footprint_entries.clear();
        self.bytes = 0;
    }

    fn evict(&mut self) {
        while self.bytes > self.max_bytes {
            let Some((_, key)) = self.order.pop_first() else {
                break;
            };
            self.generations.remove(&key);
            if let Some(entry) = self.entries.remove(&key) {
                self.bytes = self.bytes.saturating_sub(entry.data.approx_bytes());
                self.unindex_entry(key, &entry);
                // The on-disk file is left in place. The persistent
                // loader validates the frame's `logical_generation` on
                // every load (REM-002 §18.4), so a stale file from a
                // pre-commit epoch is rejected as `GenerationMismatch` and
                // deleted on read. Deleting the file at eviction time
                // would defeat the "memory eviction → disk hit" path
                // exercised by the production tests.
            }
        }
    }
}

/// Set up the persistent-publication writer for a fresh `ResultCache`. The
/// returned tuple is `(writer, worker_join_handle, completion_receiver)`;
/// pass `writer` and `worker_join_handle` to
/// [`ResultCache::install_persistent_writer`], and the `completion_receiver`
/// to the cache so `shutdown_persistent_cache(deadline)` can wait on a
/// bounded deadline. The caller is responsible for joining the worker on
/// `shutdown_persistent_cache(deadline)`.
fn spawn_persistent_cache_worker(
    dir: std::path::PathBuf,
    cache_dek: Option<Zeroizing<[u8; DEK_LEN]>>,
    metrics: LookupMetrics,
) -> std::io::Result<(
    std::sync::Arc<crate::result_cache::PersistentResultCacheWriter>,
    std::thread::JoinHandle<()>,
    std::sync::mpsc::Receiver<()>,
)> {
    use crate::result_cache::{
        spawn_persistent_cache_worker as spawn, RealPersistentCacheIo, StalenessGuard,
        WorkerConfig, WriterStalenessGuard,
    };
    // Test seam (REM-D §8.8): force worker startup failure through the real
    // `Table::create` / `Table::open` wiring. Thread-local so parallel tests
    // in the same process are unaffected.
    if PERSISTENT_WORKER_SPAWN_FAILURE.with(|flag| flag.get()) {
        return Err(std::io::Error::other(
            "persistent-cache worker spawn failure forced by test seam",
        ));
    }
    let io: std::sync::Arc<dyn crate::result_cache::PersistentCacheIo> =
        std::sync::Arc::new(RealPersistentCacheIo::new(dir)?);
    let cipher = match cache_dek {
        Some(dek) => {
            let cipher = crate::encryption::AesCipher::new(&dek[..])
                .map_err(|e| std::io::Error::other(format!("aes: {e}")))?;
            Some(std::sync::Arc::new(cipher))
        }
        None => None,
    };
    let writer = std::sync::Arc::new(crate::result_cache::PersistentResultCacheWriter::new(
        metrics,
        crate::result_cache::WriterLimits::default(),
    ));
    let staleness: std::sync::Arc<dyn StalenessGuard> =
        std::sync::Arc::new(WriterStalenessGuard::new(writer.clone()));
    let (completion_tx, completion_rx) = std::sync::mpsc::channel();
    let config = WorkerConfig {
        writer: writer.clone(),
        io,
        cipher,
        staleness,
        max_staleness_retries: 8,
        completion: Some(completion_tx),
    };
    let handle = spawn(config);
    Ok((writer, handle, completion_rx))
}

thread_local! {
    /// Thread-local test seam (REM-D §8.8): when set,
    /// [`spawn_persistent_cache_worker`] fails deterministically so tests can
    /// exercise the "worker startup failure" path through the real
    /// `Table::create` / `Table::open` wiring. Thread-local so concurrently
    /// running tests are unaffected. Reset by
    /// [`Table::_force_persistent_worker_spawn_failure_for_test`].
    static PERSISTENT_WORKER_SPAWN_FAILURE: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod result_cache_lru_tests {
    use super::*;

    fn row_entry(row_id: u64) -> CachedEntry {
        CachedEntry {
            data: CachedData::Rows(Arc::new(vec![Row::new(RowId(row_id), Epoch(1))])),
            footprint: std::iter::once(row_id as u32).collect(),
            condition_cols: vec![1],
        }
    }

    #[test]
    fn hits_update_recency_without_growing_an_order_queue() {
        let mut cache = ResultCache::with_max_bytes(u64::MAX);
        let identity = PersistentCacheIdentity {
            table_id: 0,
            schema_id: 0,
            logical_generation: 0,
        };
        cache.insert(1, row_entry(1));
        cache.insert(2, row_entry(2));
        assert_eq!(cache.order.len(), cache.entries.len());

        for _ in 0..1_000 {
            assert!(cache.get_rows(1, identity).is_some());
        }

        assert_eq!(cache.order.len(), cache.entries.len());
        assert_eq!(cache.order.first().map(|(_, key)| *key), Some(2));

        let one_entry = cache.entries[&1].data.approx_bytes();
        cache.set_max_bytes(one_entry);
        assert!(cache.entries.contains_key(&1));
        assert!(!cache.entries.contains_key(&2));
        assert_eq!(cache.order.len(), cache.entries.len());
    }

    #[test]
    fn tiny_entries_skip_persistent_tier_by_default() {
        let dir = tempfile::tempdir().unwrap();
        let mut cache = ResultCache::with_max_bytes(u64::MAX).with_dir(dir.path().to_path_buf());
        let tiny = row_entry(1).data.approx_bytes();
        assert!(
            tiny < 4 * 1024,
            "row_entry fixture must be below default 4KiB threshold"
        );
        assert!(
            !cache.would_persist(tiny),
            "tiny entry must not force synchronous disk publish"
        );
        assert!(
            cache.would_persist(8 * 1024),
            "large entry must still persist when dir is set"
        );
        cache.set_persist_min_bytes(0);
        assert!(
            cache.would_persist(tiny),
            "persist_min_bytes=0 restores always-persist policy"
        );
    }

    #[test]
    fn insert_invalidation_uses_the_condition_reverse_index() {
        let mut cache = ResultCache::with_max_bytes(u64::MAX);
        let mut first = row_entry(1);
        first.condition_cols = vec![1];
        let mut second = row_entry(2);
        second.condition_cols = vec![2];
        cache.insert(1, first);
        cache.insert(2, second);

        let put_cols = std::iter::once(1_u16).collect();
        cache.invalidate(&roaring::RoaringBitmap::new(), &put_cols);

        assert!(!cache.entries.contains_key(&1));
        assert!(cache.entries.contains_key(&2));
        assert!(!cache
            .condition_index
            .get(&1)
            .is_some_and(|keys| keys.contains(&1)));
        assert!(cache
            .condition_index
            .get(&2)
            .is_some_and(|keys| keys.contains(&2)));
        assert_eq!(cache.order.len(), cache.entries.len());
    }

    #[test]
    fn delete_invalidation_preserves_known_and_unknown_footprint_semantics() {
        let mut cache = ResultCache::with_max_bytes(u64::MAX);
        cache.insert(1, row_entry(1));
        cache.insert(2, row_entry(2));
        let mut unknown = row_entry(3);
        unknown.footprint.clear();
        cache.insert(3, unknown);

        let delete_rids: roaring::RoaringBitmap = std::iter::once(1_u32).collect();
        cache.invalidate(&delete_rids, &HashSet::new());

        assert!(!cache.entries.contains_key(&1));
        assert!(cache.entries.contains_key(&2));
        assert!(!cache.entries.contains_key(&3));
        assert!(cache.empty_footprint_entries.is_empty());
        assert_eq!(cache.order.len(), cache.entries.len());
    }

    #[test]
    fn borrowed_persistence_encoding_matches_the_existing_owned_format() {
        let entry = row_entry(7);
        let borrowed = bincode::serialize(&SerializedEntryRef::from_entry(&entry)).unwrap();
        let owned = bincode::serialize(&SerializedEntry {
            condition_cols: entry.condition_cols.clone(),
            footprint_bits: entry.footprint.iter().collect(),
            data: match &entry.data {
                CachedData::Rows(rows) => SerializedData::Rows((**rows).clone()),
                CachedData::Columns(columns) => SerializedData::Columns((**columns).clone()),
            },
        })
        .unwrap();
        assert_eq!(borrowed, owned);
    }
}

/// Derive per-column indexable-encryption keys (Phase 10.2) for every
/// ENCRYPTED_INDEXABLE column from the KEK. Scheme is `OPE_RANGE` if the column
/// has a `LearnedRange` index, else `HMAC_EQ` (equality). Keys are derived
/// deterministically from the KEK so tokens are stable across runs. Empty when
/// the table is plaintext (no KEK).
/// Derive WAL and cache DEKs from the KEK (None when no encryption).
type DekaOpt = Option<Zeroizing<[u8; DEK_LEN]>>;

fn derive_subkeys(kek: Option<&Kek>, _table_id: u64) -> (DekaOpt, DekaOpt) {
    let _ = kek;
    {
        if let Some(k) = kek {
            return (
                Some(k.derive_table_wal_key(_table_id)),
                Some(k.derive_cache_key()),
            );
        }
    }
    (None, None)
}

fn read_table_encryption_salt_root(
    root: &crate::durable_file::DurableRoot,
) -> Result<[u8; crate::encryption::SALT_LEN]> {
    use std::io::Read;

    let mut file = root
        .open_regular(Path::new(META_DIR).join(KEYS_FILENAME))
        .map_err(|error| MongrelError::NotFound(format!("encryption salt file: {error}")))?;
    let length = file.metadata()?.len();
    if length != crate::encryption::SALT_LEN as u64 {
        return Err(MongrelError::InvalidArgument(format!(
            "salt file is {length} bytes, expected {}",
            crate::encryption::SALT_LEN
        )));
    }
    let mut salt = [0_u8; crate::encryption::SALT_LEN];
    file.read_exact(&mut salt)?;
    Ok(salt)
}

/// Create a boxed cipher from a DEK.
fn make_cipher(dek: &Zeroizing<[u8; DEK_LEN]>) -> Box<dyn crate::encryption::Cipher> {
    Box::new(crate::encryption::AesCipher::new(&dek[..]).expect("DEK is 32 bytes"))
}

fn build_column_keys(kek: Option<&Kek>, schema: &Schema) -> HashMap<u16, ([u8; 32], u8)> {
    let Some(kek) = kek else {
        return HashMap::new();
    };
    {
        use crate::encryption::{SCHEME_HMAC_EQ, SCHEME_OPE_RANGE};
        schema
            .columns
            .iter()
            .filter(|c| c.flags.contains(ColumnFlags::ENCRYPTED_INDEXABLE))
            .map(|c| {
                let scheme = if schema
                    .indexes
                    .iter()
                    .any(|i| i.column_id == c.id && i.kind == IndexKind::LearnedRange)
                {
                    SCHEME_OPE_RANGE
                } else {
                    SCHEME_HMAC_EQ
                };
                let key: [u8; 32] = *kek.derive_column_key(c.id);
                (c.id, (key, scheme))
            })
            .collect()
    }
}

/// Shared services injected into every `Table` owned by a `Database`: one epoch
/// authority (single commit clock), one raw-page cache, one decoded-page cache,
/// one snapshot-retention registry, and the DB-wide KEK. A directly-opened
/// single table builds a private `SharedCtx` of its own.
pub(crate) struct SharedCtx {
    pub root_guard: Option<Arc<crate::durable_file::DurableRoot>>,
    pub epoch: Arc<EpochAuthority>,
    pub page_cache: Arc<crate::cache::Sharded<crate::cache::PageCache>>,
    pub decoded_cache: Arc<crate::cache::Sharded<crate::cache::DecodedPageCache>>,
    pub embedding_pages: Arc<crate::cache::Sharded<crate::cache::PageCache>>,
    pub snapshots: Arc<crate::retention::SnapshotRegistry>,
    pub kek: Option<Arc<Kek>>,
    /// Serializes the commit critical section across all tables sharing this
    /// context so the dual-counter's in-order-publish invariant holds: the
    /// assigned ticket is reserved, the WAL fsynced, the manifest persisted,
    /// and `visible` published as one atomic unit. P3 replaces this with the
    /// bounded validate-first sequencer + group commit (overlapping fsync).
    pub commit_lock: Arc<parking_lot::Mutex<()>>,
    /// B1: when `Some`, the table is mounted in a `Database` and routes every
    /// write through the one shared WAL (no private `_wal/` dir is created).
    /// `None` for a directly-opened standalone table, which keeps a private WAL.
    pub shared: Option<SharedWalCtx>,
    /// The table's catalog name (for auth enforcement). `None` on standalone
    /// direct-open tables that have no catalog entry.
    pub table_name: Option<String>,
    /// Auth checker for per-operation enforcement. `None` on credentialless
    /// databases; cloned from the `Database`'s `auth_state` wrapper.
    pub auth: Option<Arc<dyn crate::auth_state::TableAuthChecker>>,
    /// Whether logical writes must be rejected for a replica database.
    pub read_only: bool,
    /// Optional already-validated global index checkpoint loaded during
    /// recovery preflight, eliminating redundant reads/decodes on open.
    /// `None` means not preloaded; `Some(loaded)` supplies the exact result.
    pub preloaded_idx: Option<Option<global_idx::LoadedIndexes>>,
    /// Sorted runs already checksum-verified and page-validated during recovery
    /// preflight, mapping `run_id -> (VerifiedRunIdentity, (min_row_id, max_row_id))`.
    /// Seeds `verified_runs` (bound to immutable file identity) and
    /// `run_row_id_ranges` so `Table::open_in` skips re-hashing unchanged files
    /// while forcing full reverification if any file was swapped or modified.
    pub preverified_runs: HashMap<u128, (crate::sorted_run::VerifiedRunIdentity, (u64, u64))>,
}

/// Handles a mounted table needs to write to the database's single shared WAL
/// (B1): the WAL itself, the group-commit coordinator + poison flag (so a
/// single-table commit honors the same durability/§9.3e semantics as a cross-
/// table txn), and the shared txn-id allocator (so auto-commit ids never alias
/// cross-table ones in the merged log).
#[derive(Clone)]
pub(crate) struct SharedWalCtx {
    pub wal: Arc<parking_lot::Mutex<SharedWal>>,
    pub group: Arc<GroupCommit>,
    pub poisoned: Arc<AtomicBool>,
    pub txn_ids: Arc<parking_lot::Mutex<u64>>,
    pub change_wake: tokio::sync::broadcast::Sender<()>,
    /// S1A-004: the owning core's lifecycle, poisoned at every fsync-error
    /// site so the whole core rejects later operations.
    pub lifecycle: Arc<crate::core::LifecycleController>,
    /// Database HLC clock used to stamp single-table commit row versions (P0.5).
    pub hlc: Arc<mongreldb_types::hlc::HlcClock>,
}

/// Where a table's WAL records go. A standalone table owns a `Private` WAL; a
/// `Database`-mounted table writes to the one `Shared` WAL (B1).
enum WalSink {
    Private(Wal),
    Shared(SharedWalCtx),
    ReadOnly,
}

impl Clone for WalSink {
    fn clone(&self) -> Self {
        match self {
            Self::Shared(shared) => Self::Shared(shared.clone()),
            Self::Private(_) | Self::ReadOnly => Self::ReadOnly,
        }
    }
}

impl SharedCtx {
    /// Build a fresh private (standalone) context. `cache_dir = Some(_)` enables
    /// on-disk page cache persistence (single-table direct open); `None` keeps
    /// it in-memory (shared across tables in a `Database`).
    pub(crate) fn new(kek: Option<Arc<Kek>>, cache_dir: Option<PathBuf>) -> Self {
        // §5.8: shard the caches to reduce lock contention under parallel
        // rayon scans. The persistent (single-table) path uses 1 shard (no
        // contention) so its on-disk load/spill stays simple.
        let n_shards = if cache_dir.is_some() {
            1
        } else {
            crate::cache::CACHE_SHARDS
        };
        let per_shard = PAGE_CACHE_CAPACITY / n_shards as u64;
        let page_cache = if let Some(d) = cache_dir {
            Arc::new(crate::cache::Sharded::new(1, || {
                crate::cache::PageCache::new(PAGE_CACHE_CAPACITY).with_persistence(d.clone())
            }))
        } else {
            Arc::new(crate::cache::Sharded::new(n_shards, || {
                crate::cache::PageCache::new(per_shard)
            }))
        };
        let embedding_pages = Arc::new(crate::cache::Sharded::new(1, || {
            crate::cache::PageCache::new(EMBEDDING_CACHE_CAPACITY)
        }));
        let decoded_cache = Arc::new(crate::cache::Sharded::new(1, || {
            crate::cache::DecodedPageCache::new(DECODED_CACHE_CAPACITY)
        }));
        Self {
            root_guard: None,
            epoch: Arc::new(EpochAuthority::new(0)),
            page_cache,
            decoded_cache,
            embedding_pages,
            snapshots: Arc::new(crate::retention::SnapshotRegistry::new()),
            kek,
            commit_lock: Arc::new(parking_lot::Mutex::new(())),
            shared: None,
            table_name: None,
            auth: None,
            read_only: false,
            preloaded_idx: None,
            preverified_runs: HashMap::new(),
        }
    }
}

/// §5.5: estimated per-condition resolution cost for cheap-first conjunction
/// ordering. Lower is resolved first so a selective O(1) index lookup can
/// short-circuit an expensive range/FM/vector scan.
fn condition_cost_rank(c: &crate::query::Condition) -> u8 {
    use crate::query::Condition;
    match c {
        // O(1) primary-key lookup — resolve first.
        Condition::Pk(_) => 0,
        // Indexed bitmap/prefix lookups — resolve second.
        Condition::BitmapEq { .. } | Condition::BitmapIn { .. } | Condition::BytesPrefix { .. } => {
            1
        }
        // Page-pruned scans or LSH candidate lookups — can be candidate-restricted
        // when earlier PK/bitmap predicates narrow the universe.
        Condition::Range { .. }
        | Condition::RangeF64 { .. }
        | Condition::IsNull { .. }
        | Condition::IsNotNull { .. }
        | Condition::MinHashSimilar { .. } => 2,
        // FM locate / vector scans — most expensive, resolve last.
        Condition::FmContains { .. }
        | Condition::FmContainsAll { .. }
        | Condition::Ann { .. }
        | Condition::SparseMatch { .. } => 3,
    }
}

/// Candidate threshold below which `Range` / `RangeF64` / `IsNull` / `IsNotNull`
/// predicates evaluate directly against the already-narrowed survivor `RowIdSet`
/// via `SearchReadContext` instead of scanning the full table.
const CANDIDATE_RESTRICTED_FILTER_THRESHOLD: usize = 4_096;

impl Table {
    /// Build one hidden secondary index from authoritative visible rows.
    /// Callers run this against a pinned read generation, outside the final
    /// publication barrier. `checkpoint` supplies cooperative cancellation,
    /// resource checks, and progress reporting without coupling the engine to
    /// the jobs framework.
    pub(crate) fn build_secondary_index_artifact<F>(
        &self,
        definition: &IndexDef,
        rows: &[Row],
        mut checkpoint: F,
    ) -> Result<SecondaryIndexArtifact>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        if definition.kind == IndexKind::Bm25 {
            let index = self.build_bm25_index(definition, || checkpoint(0, rows.len()))?;
            checkpoint(rows.len(), rows.len())?;
            return Ok(SecondaryIndexArtifact::Bm25(definition.column_id, index));
        }
        let mut build_schema = self.schema.clone();
        build_schema.indexes = vec![definition.clone()];
        let (mut bitmap, mut ann, mut fm, mut sparse, mut minhash, _) =
            empty_indexes(&build_schema);
        let name_to_id: HashMap<&str, u16> = self
            .schema
            .columns
            .iter()
            .map(|column| (column.name.as_str(), column.id))
            .collect();
        let mut hot = HotIndex::new();
        let mut accepted = Vec::with_capacity(rows.len());

        // P1-06: preserve an already-bound ANN semantic identity (or bind
        // deterministically to the earliest committed eligible `Ready`
        // generated embedding) so online CREATE/REPLACE INDEX never mixes
        // incompatible providers or indexes Pending/Failed vectors.
        if definition.kind == IndexKind::Ann {
            if let Some(index) = ann.get_mut(&definition.column_id) {
                if let Some(existing_id) = self
                    .ann
                    .get(&definition.column_id)
                    .and_then(|existing| existing.semantic_identity())
                {
                    let _ = index.bind_or_check_semantic_identity(existing_id);
                } else if let Some(earliest_id) = Self::earliest_ready_semantic_identity(
                    rows.iter().map(|row| {
                        (
                            row.row_id,
                            VersionStamp {
                                epoch: row.committed_epoch,
                                commit_ts: row.commit_ts,
                            },
                            row,
                        )
                    }),
                    definition.column_id,
                    definition.predicate.as_deref(),
                    &name_to_id,
                ) {
                    let _ = index.bind_or_check_semantic_identity(&earliest_id);
                }
            }
        }

        for (offset, row) in rows.iter().enumerate() {
            checkpoint(offset, rows.len())?;
            if row.deleted {
                continue;
            }
            if let Some(predicate) = &definition.predicate {
                let columns: HashMap<u16, &Value> =
                    row.columns.iter().map(|(id, value)| (*id, value)).collect();
                if !eval_partial_predicate(predicate, &columns, &name_to_id) {
                    continue;
                }
            }
            accepted.push(row);
            if definition.kind == IndexKind::LearnedRange {
                continue;
            }
            let effective = if self.column_keys.is_empty() {
                row.clone()
            } else {
                self.tokenized_for_indexes(row)
            };
            if definition.kind == IndexKind::Ann {
                if let (Some(index), Some(val)) = (
                    ann.get_mut(&definition.column_id),
                    effective.columns.get(&definition.column_id),
                ) {
                    if let Some(vector) = val.as_embedding() {
                        let mut eligible = true;
                        if let Some(meta) = val.generated_embedding_metadata() {
                            if !crate::embedding_jobs::embedding_status_is_ann_eligible(meta.status)
                                || index
                                    .bind_or_check_semantic_identity(&meta.semantic_identity)
                                    .is_err()
                            {
                                eligible = false;
                            }
                        }
                        if eligible {
                            index.insert_validated_with_checkpoint(
                                vector,
                                effective.row_id,
                                || checkpoint(offset, rows.len()),
                            )?;
                        }
                    }
                }
            } else {
                index_into_single(
                    definition,
                    &build_schema,
                    &effective,
                    &mut hot,
                    &mut bitmap,
                    &mut ann,
                    &mut fm,
                    &mut sparse,
                    &mut minhash,
                );
            }
        }
        checkpoint(rows.len(), rows.len())?;

        if let Some(index) = ann.get_mut(&definition.column_id) {
            index.seal_with_checkpoint(|| checkpoint(rows.len(), rows.len()))?;
        }

        let column_id = definition.column_id;
        match definition.kind {
            IndexKind::Bitmap => bitmap
                .remove(&column_id)
                .map(|index| SecondaryIndexArtifact::Bitmap(column_id, index)),
            IndexKind::Ann => ann
                .remove(&column_id)
                .map(|index| SecondaryIndexArtifact::Ann(column_id, Box::new(index))),
            IndexKind::FmIndex => fm
                .remove(&column_id)
                .map(|index| SecondaryIndexArtifact::Fm(column_id, Box::new(index))),
            IndexKind::Sparse => sparse
                .remove(&column_id)
                .map(|index| SecondaryIndexArtifact::Sparse(column_id, index)),
            IndexKind::MinHash => minhash
                .remove(&column_id)
                .map(|index| SecondaryIndexArtifact::MinHash(column_id, index)),
            IndexKind::Bm25 => unreachable!("built from retained versions above"),
            IndexKind::LearnedRange => {
                let epsilon = definition
                    .options
                    .learned_range
                    .as_ref()
                    .map(|options| options.epsilon)
                    .unwrap_or(16);
                let column = self
                    .schema
                    .columns
                    .iter()
                    .find(|column| column.id == column_id)
                    .ok_or_else(|| {
                        MongrelError::Schema(format!(
                            "index {} references unknown column {column_id}",
                            definition.name
                        ))
                    })?;
                let index = match column.ty {
                    TypeId::Int64 | TypeId::TimestampNanos | TypeId::Date32 => {
                        let pairs: Vec<_> = accepted
                            .iter()
                            .filter_map(|row| match row.columns.get(&column_id) {
                                Some(Value::Int64(value)) if !row.deleted => {
                                    Some((*value, row.row_id.0))
                                }
                                _ => None,
                            })
                            .collect();
                        ColumnLearnedRange::build_i64_with_epsilon(&pairs, epsilon)
                    }
                    TypeId::Float32 | TypeId::Float64 => {
                        let pairs: Vec<_> = accepted
                            .iter()
                            .filter_map(|row| match row.columns.get(&column_id) {
                                Some(Value::Float64(value)) if !row.deleted => {
                                    Some((*value, row.row_id.0))
                                }
                                _ => None,
                            })
                            .collect();
                        ColumnLearnedRange::build_f64_with_epsilon(&pairs, epsilon)
                    }
                    ref ty => {
                        return Err(MongrelError::Schema(format!(
                            "LearnedRange index {} does not support {ty:?}",
                            definition.name
                        )));
                    }
                };
                Some(SecondaryIndexArtifact::LearnedRange(column_id, index))
            }
        }
        .ok_or_else(|| {
            MongrelError::Other(format!(
                "failed to construct hidden index {}",
                definition.name
            ))
        })
    }

    pub fn create(dir: impl AsRef<Path>, schema: Schema, table_id: u64) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        // Use std::fs (no eager parent-fsync) — the deferred root's finalize
        // pass makes the entry durable at the end of create.
        std::fs::create_dir_all(&dir)?;
        let root = Arc::new(crate::durable_file::DurableRoot::open_deferred(&dir)?);
        let pinned = root.io_path()?;
        let mut ctx = SharedCtx::new(None, Some(pinned.join(CACHE_DIR)));
        ctx.root_guard = Some(root.clone());
        let table = Self::create_in(&pinned, schema, table_id, ctx)?;
        // Shallow finalize: root-level files (schema, manifest) are
        // data-durable, root + immediate subdirs are entry-durable. Files
        // inside `_wal/` and `_runs/` rely on the first commit/flush (same
        // contract as the pre-hardening path). Encrypted tables use the full
        // recursive `finalize_deferred_sync` via `create_encrypted`.
        root.finalize_deferred_sync_shallow()?;
        Ok(table)
    }

    /// Create a new encrypted table, deriving the table Key-Encryption Key
    /// (KEK) from `passphrase` via Argon2id + HKDF (§7). A fresh random salt is
    /// generated and persisted under `_meta/keys` so the same passphrase
    /// recreates the KEK on reopen. Each run gets its own wrapped DEK.
    ///
    /// **Scope (§7):** encryption is *page-granular* — only sorted-run page
    /// payloads are encrypted. The live WAL (`_wal/`) holds rows as plaintext
    /// between `put` and `flush`; call `flush()` (which rotates the WAL) before
    /// treating sensitive data as fully at-rest-protected. Full WAL encryption
    /// is deferred.
    pub fn create_encrypted(
        dir: impl AsRef<Path>,
        schema: Schema,
        table_id: u64,
        passphrase: &str,
    ) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let root = Arc::new(crate::durable_file::DurableRoot::open_deferred(&dir)?);
        root.create_directory_all(META_DIR)?;
        let salt = crate::encryption::random_salt()?;
        root.write_atomic(Path::new(META_DIR).join(KEYS_FILENAME), &salt)?;
        let kek: Arc<Kek> = Arc::new(Kek::derive(passphrase, &salt)?);
        let pinned = root.io_path()?;
        let mut ctx = SharedCtx::new(Some(kek), Some(pinned.join(CACHE_DIR)));
        ctx.root_guard = Some(root.clone());
        let table = Self::create_in(&pinned, schema, table_id, ctx)?;
        root.finalize_deferred_sync()?;
        Ok(table)
    }

    /// Create a new encrypted table using a raw key (e.g. from a key file)
    /// instead of a passphrase. Skips Argon2id — the key must already be
    /// high-entropy (>= 32 bytes of random data). ~0.1ms vs ~50ms for the
    /// passphrase path.
    pub fn create_with_key(
        dir: impl AsRef<Path>,
        schema: Schema,
        table_id: u64,
        key: &[u8],
    ) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir)?;
        let root = Arc::new(crate::durable_file::DurableRoot::open_deferred(&dir)?);
        root.create_directory_all(META_DIR)?;
        let salt = crate::encryption::random_salt()?;
        root.write_atomic(Path::new(META_DIR).join(KEYS_FILENAME), &salt)?;
        let kek: Arc<Kek> = Arc::new(Kek::from_raw_key(key, &salt)?);
        let pinned = root.io_path()?;
        let mut ctx = SharedCtx::new(Some(kek), Some(pinned.join(CACHE_DIR)));
        ctx.root_guard = Some(root.clone());
        let table = Self::create_in(&pinned, schema, table_id, ctx)?;
        root.finalize_deferred_sync()?;
        Ok(table)
    }

    /// Open an existing encrypted table using a raw key.
    pub fn open_with_key(dir: impl AsRef<Path>, key: &[u8]) -> Result<Self> {
        let root = Arc::new(crate::durable_file::DurableRoot::open(dir.as_ref())?);
        let salt = read_table_encryption_salt_root(&root)?;
        let kek = Arc::new(Kek::from_raw_key(key, &salt)?);
        let pinned = root.io_path()?;
        let mut ctx = SharedCtx::new(Some(kek), Some(pinned.join(CACHE_DIR)));
        ctx.root_guard = Some(root);
        Self::open_in(&pinned, ctx)
    }

    pub(crate) fn create_in(
        dir: impl AsRef<Path>,
        schema: Schema,
        table_id: u64,
        ctx: SharedCtx,
    ) -> Result<Self> {
        schema.validate_auto_increment()?;
        schema.validate_defaults()?;
        schema.validate_ai()?;
        for index in &schema.indexes {
            index.validate_options()?;
        }
        let dir = dir.as_ref().to_path_buf();
        let runs_root = match ctx.root_guard.as_ref() {
            Some(root) => Some(Arc::new(root.create_directory_all_pinned(RUNS_DIR)?)),
            None => {
                crate::durable_file::create_directory_all(&dir)?;
                crate::durable_file::create_directory_all(&dir.join(RUNS_DIR))?;
                None
            }
        };
        match ctx.root_guard.as_deref() {
            Some(root) => write_schema_durable(root, &schema)?,
            None => write_schema(&dir, &schema)?,
        }
        let (wal_dek, cache_dek) = derive_subkeys(ctx.kek.as_deref(), table_id);
        // B1: a mounted table routes writes through the shared WAL and never
        // creates its own `_wal/` dir. A standalone table owns a private WAL.
        let (wal, current_txn_id) = match ctx.shared.clone() {
            Some(s) => (WalSink::Shared(s), 0),
            None => {
                let pinned_wal_root = match ctx.root_guard.as_deref() {
                    Some(root) => Some(root.create_directory_all_pinned(WAL_DIR)?),
                    None => None,
                };
                let wal_dir = if let Some(root) = pinned_wal_root.as_ref() {
                    root.io_path()?
                } else {
                    let wal_dir = dir.join(WAL_DIR);
                    std::fs::create_dir_all(&wal_dir)?;
                    wal_dir
                };
                let mut w = match (pinned_wal_root.as_ref(), wal_dek.as_ref()) {
                    (Some(root), Some(dk)) => {
                        Wal::create_in_root(root, 0, Epoch(0), Some(make_cipher(dk)))?
                    }
                    (Some(root), None) => Wal::create_in_root(root, 0, Epoch(0), None)?,
                    (None, Some(dk)) => Wal::create_with_cipher(
                        wal_dir.join("seg-000000.wal"),
                        Epoch(0),
                        Some(make_cipher(dk)),
                        0,
                    )?,
                    (None, None) => Wal::create(wal_dir.join("seg-000000.wal"), Epoch(0))?,
                };
                w.set_sync_byte_threshold(DEFAULT_SYNC_BYTE_THRESHOLD);
                (WalSink::Private(w), 1)
            }
        };
        let mut manifest = Manifest::new(table_id, schema.schema_id);
        // Seal the create-time manifest with the meta DEK so an encrypted table
        // reopens even if no write/flush ever re-persists it (otherwise the
        // reopen's encrypted manifest read fails to authenticate a plaintext
        // blob — see `manifest_meta_dek`).
        let manifest_meta_dek = crate::encryption::meta_dek_for(ctx.kek.as_deref());
        match ctx.root_guard.as_deref() {
            Some(root) => manifest::write_durable(root, &mut manifest, manifest_meta_dek.as_ref())?,
            None => manifest::write_atomic(&dir, &mut manifest, manifest_meta_dek.as_ref())?,
        }
        let (bitmap, ann, fm, sparse, minhash, bm25) = empty_indexes(&schema);
        let column_keys = build_column_keys(ctx.kek.as_deref(), &schema);
        let auto_inc = resolve_auto_inc(&schema);
        let rcache_dir = dir.join(RCACHE_DIR);
        let initial_view = ReadGeneration::empty(&schema);
        Ok(Self {
            dir,
            _root_guard: ctx.root_guard,
            runs_root,
            idx_root: None,
            table_id,
            name: ctx.table_name.unwrap_or_default(),
            auth: ctx.auth,
            read_only: ctx.read_only,
            durable_commit_failed: false,
            wal,
            memtable: Memtable::new(),
            mutable_run: MutableRun::new(),
            mutable_run_spill_bytes: DEFAULT_MUTABLE_RUN_SPILL_BYTES,
            compaction_zstd_level: 3,
            allocator: RowIdAllocator::new(0),
            epoch: ctx.epoch,
            data_generation: 0,
            last_committed_epoch: Epoch(0),
            schema,
            hot: HotIndex::new(),
            kek: ctx.kek,
            column_keys,
            run_refs: Vec::new(),
            retiring: Vec::new(),
            next_run_id: 1,
            sync_byte_threshold: DEFAULT_SYNC_BYTE_THRESHOLD,
            current_txn_id,
            pending_private_mutations: false,
            pending_bitmap_preimages: HashMap::new(),
            bitmap,
            ann,
            fm,
            sparse,
            minhash,
            bm25,
            learned_range: Arc::new(HashMap::new()),
            pk_by_row: ReversePkMap::new(),
            pinned: BTreeMap::new(),
            live_count: 0,
            reservoir: crate::reservoir::Reservoir::default(),
            reservoir_complete: true,
            had_deletes: false,
            recent_delete_preimages: HashMap::new(),
            run_row_id_ranges: HashMap::new(),
            agg_cache: Arc::new(HashMap::new()),
            global_idx_epoch: 0,
            checkpoint_format_needs_upgrade: false,
            indexes_complete: true,
            reused_nonclustered_row_ids: false,
            index_build_policy: IndexBuildPolicy::default(),
            pk_by_row_complete: false,
            flushed_epoch: 0,
            page_cache: ctx.page_cache,
            decoded_cache: ctx.decoded_cache,
            embedding_pages: ctx.embedding_pages,
            verified_runs: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            run_readers: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            run_max_commit_ts: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            snapshots: ctx.snapshots,
            commit_lock: ctx.commit_lock,
            // Build the persistent-cache result cache. We attempt to spawn a
            // background writer; if that fails (e.g. the OS won't let us
            // create the temp file), publication is marked
            // `Disabled(WorkerSpawnFailed)` — the table still opens and
            // query-path persists are skipped with a metric, never performed
            // synchronously on the query thread (REM-D §8.5).
            result_cache: {
                let cache = ResultCache::new()
                    .with_dir(rcache_dir.clone())
                    .with_cache_dek(cache_dek.clone());
                // Reuse a per-table `LookupMetrics` so the writer's
                // enqueue/coalesce/drop counters are visible through
                // `Table::lookup_metrics_snapshot`.
                let metrics = Arc::new(LookupMetrics::default());
                let cache_arc = Arc::new(parking_lot::Mutex::new(cache));
                match spawn_persistent_cache_worker(
                    rcache_dir.clone(),
                    cache_dek.clone(),
                    (*metrics).clone(),
                ) {
                    Ok((writer, handle, completion_rx)) => {
                        cache_arc
                            .lock()
                            .install_persistent_writer(writer, handle, completion_rx);
                    }
                    Err(_) => cache_arc.lock().note_worker_spawn_failure(),
                }
                cache_arc
            },
            pending_delete_rids: roaring::RoaringBitmap::new(),
            pending_put_cols: std::collections::HashSet::new(),
            pending_ops: Vec::new(),
            pending_truncate: None,
            wal_dek,
            auto_inc,
            ttl: None,
            pins: Arc::new(crate::retention::PinRegistry::new()),
            published: Arc::new(ArcSwap::from_pointee(initial_view)),
            read_generation_pin: None,
            lookup_metrics: LookupMetrics::default(),
            run_lookup: RunLookupState::default(),
            active_run_fingerprint: 0,
        })
    }

    /// Open an existing table: load the manifest, replay the active WAL segment
    /// into the memtable, and rebuild the HOT + secondary indexes from the runs
    /// and replayed rows.
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let root = Arc::new(crate::durable_file::DurableRoot::open(dir.as_ref())?);
        let pinned = root.io_path()?;
        let mut ctx = SharedCtx::new(None, Some(pinned.join(CACHE_DIR)));
        ctx.root_guard = Some(root);
        Self::open_in(&pinned, ctx)
    }

    /// Open an existing encrypted table. `passphrase` must match the one used at
    /// create time (combined with the persisted salt to re-derive the KEK).
    pub fn open_encrypted(dir: impl AsRef<Path>, passphrase: &str) -> Result<Self> {
        let root = Arc::new(crate::durable_file::DurableRoot::open(dir.as_ref())?);
        let salt = read_table_encryption_salt_root(&root)?;
        let kek: Arc<Kek> = Arc::new(Kek::derive(passphrase, &salt)?);
        let pinned = root.io_path()?;
        let mut ctx = SharedCtx::new(Some(kek), Some(pinned.join(CACHE_DIR)));
        ctx.root_guard = Some(root);
        let t = Self::open_in(&pinned, ctx)?;
        Ok(t)
    }

    pub(crate) fn open_in(dir: impl AsRef<Path>, ctx: SharedCtx) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
        let manifest_meta_dek = crate::encryption::meta_dek_for(ctx.kek.as_deref());
        let mut manifest = match ctx.root_guard.as_ref() {
            Some(root) => manifest::read_durable(root, "", manifest_meta_dek.as_ref())?,
            None => manifest::read(&dir, manifest_meta_dek.as_ref())?,
        };
        let schema: Schema = match ctx.root_guard.as_ref() {
            Some(root) => read_schema_file(root.open_regular(SCHEMA_FILENAME)?)?,
            None => read_schema(&dir)?,
        };
        // A standalone schema change publishes the schema before its matching
        // manifest. If the process dies in that narrow window, the newer,
        // fully validated schema is authoritative and the manifest identity is
        // repaired only after the rest of open has passed preflight. A manifest
        // claiming a schema newer than the durable schema remains corruption.
        let schema_manifest_repair = manifest.schema_id < schema.schema_id;
        let runs_root = match ctx.root_guard.as_ref() {
            Some(root) => Some(Arc::new(root.open_directory(RUNS_DIR)?)),
            None => None,
        };
        let idx_root = match ctx.root_guard.as_ref() {
            Some(root) => match root.open_directory(global_idx::IDX_DIR) {
                Ok(root) => Some(Arc::new(root)),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => return Err(error.into()),
            },
            None => None,
        };
        schema.validate_auto_increment()?;
        schema.validate_defaults()?;
        schema.validate_ai()?;
        for index in &schema.indexes {
            index.validate_options()?;
        }
        let replay_epoch = Epoch(manifest.current_epoch);
        let (wal_dek, cache_dek) = derive_subkeys(ctx.kek.as_deref(), manifest.table_id);
        let private_replayed = if ctx.shared.is_none() {
            match latest_wal_segment(&dir.join(WAL_DIR))? {
                Some(path) => {
                    let cipher = wal_dek.as_ref().map(|dk| make_cipher(dk));
                    crate::wal::replay_with_cipher(path, cipher)?
                }
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let preverified_runs = ctx.preverified_runs;
        let preloaded_idx = if ctx.shared.is_none() {
            Some(preflight_standalone_open(
                &dir,
                runs_root.as_deref(),
                idx_root.as_deref(),
                &manifest,
                &schema,
                &private_replayed,
                ctx.kek.clone(),
            )?)
        } else {
            ctx.preloaded_idx
        };
        let next_run_id = derive_next_run_id(
            &dir,
            runs_root.as_deref(),
            &manifest.runs,
            &manifest.retiring,
        )?;
        // B1: a mounted table has no private WAL — its committed records live in
        // the shared WAL and are replayed by `Database::recover_shared_wal`. A
        // standalone table replays + reopens its own `_wal/` segment here.
        let (wal, replayed, current_txn_id) = match ctx.shared.clone() {
            Some(s) => (WalSink::Shared(s), Vec::new(), 0),
            None => {
                let replayed = private_replayed;
                // Never truncate the only durable recovery source. Re-encode
                // every valid frame into a synced staging segment, then publish
                // it atomically under the next segment number. A crash before
                // publication leaves the old segment authoritative; a crash
                // afterward finds the complete replacement as the latest WAL.
                let wal_dir = dir.join(WAL_DIR);
                crate::durable_file::create_directory_all(&wal_dir)?;
                let segment = next_wal_segment(&wal_dir)?;
                let segment_no = wal_segment_number(&segment).unwrap_or(0);
                let temporary = wal_dir.join(format!(
                    ".recovery-{}-{}-{segment_no:06}.tmp",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_nanos()
                ));
                let mut w = Wal::create_with_cipher(
                    &temporary,
                    replay_epoch,
                    wal_dek.as_ref().map(|dk| make_cipher(dk)),
                    segment_no,
                )?;
                for record in &replayed {
                    w.append_txn(record.txn_id, record.op.clone())?;
                }
                let mut w = w.publish_as(segment)?;
                w.set_sync_byte_threshold(DEFAULT_SYNC_BYTE_THRESHOLD);
                let next_txn_id = replayed
                    .iter()
                    .map(|record| record.txn_id)
                    .filter(|txn_id| *txn_id != crate::wal::SYSTEM_TXN_ID)
                    .max()
                    .map(|txn_id| txn_id.checked_add(1).unwrap_or(0))
                    .unwrap_or(1);
                (WalSink::Private(w), replayed, next_txn_id)
            }
        };

        let mut memtable = Memtable::new();
        let mut allocator = RowIdAllocator::new(manifest.next_row_id);
        let persisted_epoch = manifest.current_epoch;
        // Seed the auto-increment counter from the manifest. `auto_inc_next == 0`
        // means unseeded (fresh table, or a legacy manifest migrated forward) —
        // the first allocation scans `max(PK)` to avoid colliding with existing
        // rows. WAL replay (below) and `recover_apply` additionally bump `next`
        // past replayed ids without marking it seeded, so the scan still covers
        // any rows that were already flushed to sorted runs.
        let mut auto_inc = resolve_auto_inc(&schema).map(|mut s| {
            s.next = manifest.auto_inc_next;
            s.seeded = manifest.auto_inc_next > 0;
            s
        });

        // 1. Replay is two-phase and TxnCommit-gated: data records (Put/Delete)
        //    are staged per `txn_id` and only applied when a durable
        //    `TxnCommit{epoch}` for that txn is seen. Uncommitted / aborted /
        //    torn-tail txns are discarded. Indexing happens AFTER loading any
        //    checkpoint / run data (below) so the newer replayed versions
        //    overwrite the older run versions in the HOT index.
        let committed_epochs: HashMap<u64, u64> = replayed
            .iter()
            .filter_map(|record| match record.op {
                Op::TxnCommit { epoch, .. } => Some((record.txn_id, epoch)),
                _ => None,
            })
            .collect();
        let mut staged_puts: HashMap<u64, Vec<Row>> = HashMap::new();
        let mut staged_deletes: HashMap<u64, Vec<RowId>> = HashMap::new();
        let mut staged_truncates: std::collections::HashSet<u64> = std::collections::HashSet::new();
        let mut replayed_puts: std::collections::BTreeMap<Epoch, Vec<Row>> =
            std::collections::BTreeMap::new();
        let mut replayed_deletes: Vec<(RowId, Epoch)> = Vec::new();
        let mut recovered_epoch = manifest.current_epoch;
        let mut recovered_manifest_dirty = schema_manifest_repair;
        let mut saw_delete = false;
        for record in replayed {
            let txn_id = record.txn_id;
            match record.op {
                Op::Put { rows, .. } => {
                    // Skip payloads for uncommitted/aborted transactions and
                    // for committed transactions already covered by durable
                    // runs in `manifest` (their allocator high-water marks are
                    // already persisted in `manifest.next_row_id` /
                    // `manifest.auto_inc_next`).
                    if committed_epochs
                        .get(&txn_id)
                        .is_none_or(|&ce| ce <= manifest.flushed_epoch)
                    {
                        continue;
                    }
                    let rows: Vec<Row> = bincode::deserialize(&rows)?;
                    for row in &rows {
                        allocator.advance_to(row.row_id)?;
                        if let Some(ai) = auto_inc.as_mut() {
                            if let Some(Value::Int64(n)) = row.columns.get(&ai.column_id) {
                                let next = n.checked_add(1).ok_or_else(|| {
                                    MongrelError::Full("AUTO_INCREMENT namespace exhausted".into())
                                })?;
                                if next > ai.next {
                                    ai.next = next;
                                }
                            }
                        }
                    }
                    staged_puts.entry(txn_id).or_default().extend(rows);
                }
                Op::Delete { row_ids, .. } => {
                    staged_deletes.entry(txn_id).or_default().extend(row_ids);
                }
                Op::TxnCommit { epoch, .. } => {
                    let commit_epoch = Epoch(epoch);
                    recovered_epoch = recovered_epoch.max(epoch);
                    if staged_truncates.remove(&txn_id) && commit_epoch.0 > manifest.flushed_epoch {
                        memtable = Memtable::new();
                        replayed_puts.clear();
                        replayed_deletes.clear();
                        manifest.runs.clear();
                        manifest.retiring.clear();
                        manifest.live_count = 0;
                        manifest.global_idx_epoch = 0;
                        manifest.current_epoch = manifest.current_epoch.max(epoch);
                        recovered_manifest_dirty = true;
                        saw_delete = true;
                    }
                    if let Some(puts) = staged_puts.remove(&txn_id) {
                        if commit_epoch.0 > manifest.flushed_epoch {
                            for row in &puts {
                                memtable.upsert(row.clone());
                            }
                            replayed_puts.entry(commit_epoch).or_default().extend(puts);
                        }
                    }
                    if let Some(dels) = staged_deletes.remove(&txn_id) {
                        saw_delete = true;
                        if commit_epoch.0 > manifest.flushed_epoch {
                            for rid in dels {
                                memtable.tombstone(rid, commit_epoch);
                                replayed_deletes.push((rid, commit_epoch));
                            }
                        }
                    }
                }
                Op::TxnAbort => {
                    staged_puts.remove(&txn_id);
                    staged_deletes.remove(&txn_id);
                    staged_truncates.remove(&txn_id);
                }
                Op::TruncateTable { .. } => {
                    staged_puts.remove(&txn_id);
                    staged_deletes.remove(&txn_id);
                    staged_truncates.insert(txn_id);
                }
                Op::ExternalTableState { .. }
                | Op::Flush { .. }
                | Op::Ddl(_)
                | Op::BeforeImage { .. }
                | Op::CommitTimestamp { .. }
                | Op::SpilledRows { .. } => {}
            }
        }

        let rcache_dir = dir.join(RCACHE_DIR);
        let column_keys = build_column_keys(ctx.kek.as_deref(), &schema);
        let initial_view = ReadGeneration::empty(&schema);
        let mut db = Self {
            dir,
            _root_guard: ctx.root_guard,
            runs_root,
            idx_root,
            table_id: manifest.table_id,
            name: ctx.table_name.unwrap_or_default(),
            auth: ctx.auth,
            read_only: ctx.read_only,
            durable_commit_failed: false,
            wal,
            memtable,
            mutable_run: MutableRun::new(),
            mutable_run_spill_bytes: DEFAULT_MUTABLE_RUN_SPILL_BYTES,
            compaction_zstd_level: 3,
            allocator,
            epoch: ctx.epoch,
            data_generation: persisted_epoch,
            last_committed_epoch: Epoch(recovered_epoch),
            schema,
            hot: HotIndex::new(),
            kek: ctx.kek,
            column_keys,
            run_refs: manifest.runs.clone(),
            retiring: manifest.retiring.clone(),
            next_run_id,
            sync_byte_threshold: DEFAULT_SYNC_BYTE_THRESHOLD,
            current_txn_id,
            pending_private_mutations: false,
            pending_bitmap_preimages: HashMap::new(),
            bitmap: HashMap::new(),
            ann: HashMap::new(),
            fm: HashMap::new(),
            sparse: HashMap::new(),
            minhash: HashMap::new(),
            bm25: HashMap::new(),
            learned_range: Arc::new(HashMap::new()),
            pk_by_row: ReversePkMap::new(),
            pinned: BTreeMap::new(),
            live_count: manifest.live_count,
            reservoir: crate::reservoir::Reservoir::default(),
            reservoir_complete: false,
            had_deletes: saw_delete
                || manifest.runs.iter().map(|run| run.row_count).sum::<u64>()
                    != manifest.live_count,
            recent_delete_preimages: HashMap::new(),
            run_row_id_ranges: preverified_runs
                .iter()
                .map(|(&rid, &(_, range))| (rid, range))
                .collect(),
            agg_cache: Arc::new(HashMap::new()),
            global_idx_epoch: manifest.global_idx_epoch,
            checkpoint_format_needs_upgrade: false,
            indexes_complete: true,
            reused_nonclustered_row_ids: false,
            index_build_policy: IndexBuildPolicy::default(),
            pk_by_row_complete: false,
            flushed_epoch: manifest.flushed_epoch,
            page_cache: ctx.page_cache,
            decoded_cache: ctx.decoded_cache,
            embedding_pages: ctx.embedding_pages,
            verified_runs: Arc::new(parking_lot::Mutex::new(
                preverified_runs
                    .iter()
                    .map(|(&rid, &(identity, _))| (rid, identity))
                    .collect(),
            )),
            run_readers: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            run_max_commit_ts: Arc::new(parking_lot::Mutex::new(HashMap::new())),
            snapshots: ctx.snapshots,
            commit_lock: ctx.commit_lock,
            result_cache: {
                let cache = ResultCache::new()
                    .with_dir(rcache_dir.clone())
                    .with_cache_dek(cache_dek.clone());
                let metrics = LookupMetrics::default();
                let cache_arc = Arc::new(parking_lot::Mutex::new(cache));
                match spawn_persistent_cache_worker(rcache_dir.clone(), cache_dek.clone(), metrics)
                {
                    Ok((writer, handle, completion_rx)) => {
                        cache_arc
                            .lock()
                            .install_persistent_writer(writer, handle, completion_rx);
                    }
                    // Spawn / I/O-setup failure: publication is disabled and
                    // query-path persists are skipped with a metric (REM-D
                    // §8.5) — never a synchronous query-thread write.
                    Err(_) => cache_arc.lock().note_worker_spawn_failure(),
                }
                cache_arc
            },
            pending_delete_rids: roaring::RoaringBitmap::new(),
            pending_put_cols: std::collections::HashSet::new(),
            pending_ops: Vec::new(),
            pending_truncate: None,
            wal_dek,
            auto_inc,
            ttl: manifest.ttl,
            pins: Arc::new(crate::retention::PinRegistry::new()),
            published: Arc::new(ArcSwap::from_pointee(initial_view)),
            read_generation_pin: None,
            lookup_metrics: LookupMetrics::default(),
            run_lookup: RunLookupState::default(),
            active_run_fingerprint: 0,
        };

        // Advance the (possibly shared) epoch authority to this table's manifest
        // epoch so rebuild/index reads below observe the recovered watermark.
        db.epoch.advance_recovered(Epoch(recovered_epoch));

        // 2. Fast path: install the persisted global-index checkpoint (Phase 9.1).
        //    Reuses the preflight-validated checkpoint when provided so open
        //    reads, decrypts, hashes, and decodes `_idx/global.idx` once.
        let checkpoint = match preloaded_idx {
            Some(loaded) => loaded,
            None => match db.idx_root.as_deref() {
                Some(root) => {
                    global_idx::read_root(root, db.table_id, &db.schema, db.idx_dek().as_deref())?
                }
                None => {
                    global_idx::read(&db.dir, db.table_id, &db.schema, db.idx_dek().as_deref())?
                }
            },
        };
        let newest_run_epoch = manifest
            .runs
            .iter()
            .map(|r| r.epoch_created)
            .max()
            .unwrap_or(0);
        let endorsement = global_idx::evaluate_endorsement(
            manifest.global_idx_epoch,
            newest_run_epoch,
            checkpoint.as_ref().map(|c| c.epoch_built),
        );
        let checkpoint_valid = matches!(endorsement, global_idx::CheckpointEndorsement::Accepted);
        let mut loaded_bitmap_current_only = false;
        let mut loaded_bm25 = false;
        if let Some(loaded) = checkpoint {
            if checkpoint_valid {
                loaded_bitmap_current_only = loaded.bitmap_current_only;
                loaded_bm25 = loaded.bm25_loaded;
                db.hot = loaded.hot;
                db.bitmap = loaded.bitmap;
                db.ann = loaded.ann;
                db.fm = loaded.fm;
                db.sparse = loaded.sparse;
                db.minhash = loaded.minhash;
                db.learned_range = Arc::new(loaded.learned_range);
                if loaded_bm25 {
                    db.bm25 = loaded.bm25;
                }
                let needs_learned_rebuild = db.run_refs.len() == 1
                    && db.schema.indexes.iter().any(|idx| {
                        idx.kind == IndexKind::LearnedRange
                            && !db.learned_range.contains_key(&idx.column_id)
                    });
                if needs_learned_rebuild {
                    db.build_learned_ranges()?;
                }
                // Checkpoints omit empty secondary indexes (e.g. ANN with no
                // vectors yet). Re-seed any schema-declared maps that were
                // skipped so retrievers like ANN do not fail with "has no
                // ANN index" after reopen.
                let (bitmap0, ann0, fm0, sparse0, minhash0, bm250) = empty_indexes(&db.schema);
                for (cid, idx) in bitmap0 {
                    db.bitmap.entry(cid).or_insert(idx);
                }
                for (cid, idx) in ann0 {
                    db.ann.entry(cid).or_insert(idx);
                }
                for (cid, idx) in fm0 {
                    db.fm.entry(cid).or_insert(idx);
                }
                for (cid, idx) in sparse0 {
                    db.sparse.entry(cid).or_insert(idx);
                }
                for (cid, idx) in minhash0 {
                    db.minhash.entry(cid).or_insert(idx);
                }
                for (cid, idx) in bm250 {
                    db.bm25.entry(cid).or_insert(idx);
                }
                let has_non_bitmap_secondary = db.schema.indexes.iter().any(|idx| {
                    matches!(
                        idx.kind,
                        IndexKind::Ann
                            | IndexKind::FmIndex
                            | IndexKind::Sparse
                            | IndexKind::MinHash
                    )
                });
                // P0-01: pre-flag (v7 or legacy v8) checkpoints do not carry
                // `V8_FLAG_CLEAN_SECONDARY_INDEXES` and may contain stale
                // non-clustered secondary postings from staged same-RowId
                // overwrites. Fail closed until the next clean checkpoint
                // rebuilds and writes the flag.
                let needs_secondary_upgrade = !db.schema.clustered
                    && has_non_bitmap_secondary
                    && !loaded.clean_secondary_indexes;
                if needs_secondary_upgrade {
                    db.reused_nonclustered_row_ids = true;
                }
                db.checkpoint_format_needs_upgrade = loaded.format_version
                    < global_idx::IDX_VERSION
                    || (!db.bitmap.is_empty() && !loaded_bitmap_current_only)
                    || (!db.bm25.is_empty() && !loaded_bm25)
                    || needs_secondary_upgrade;
                // `pk_by_row` stays lazy (`pk_by_row_complete == false`): the
                // first delete rebuilds it from the loaded HOT.
            }
        }
        if !checkpoint_valid {
            crate::trace::OpenProfile::record(|p| {
                if p.checkpoint_rejection_reason.is_none() {
                    p.checkpoint_rejection_reason = Some(if manifest.global_idx_epoch == 0 {
                        "manifest_global_idx_epoch_zero"
                    } else {
                        "checkpoint_epoch_stale_or_missing"
                    });
                }
            });
            let t_rebuild = crate::trace::OpenProfile::capturing().then(std::time::Instant::now);
            let (bitmap, ann, fm, sparse, minhash, bm25) = empty_indexes(&db.schema);
            db.bitmap = bitmap;
            db.ann = ann;
            db.fm = fm;
            db.sparse = sparse;
            db.minhash = minhash;
            db.bm25 = bm25;
            db.rebuild_indexes_from_runs()?;
            db.build_learned_ranges()?;
            if let Some(t) = t_rebuild {
                crate::trace::OpenProfile::record(|p| {
                    p.index_rebuild_from_runs_ns = p
                        .index_rebuild_from_runs_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                });
            }
        }

        // 3. Replay overlay: PK winner/loser tombstone maintenance always
        //    runs (rebuild is per-RowId and does not apply same-PK replace
        //    tombstones). Index the replayed rows only when the checkpoint
        //    was loaded — a full rebuild already folded the memtable, which
        //    already contains these rows. Re-inserting would double Sparse
        //    scores and duplicate ANN nodes.
        let mut touched_rids: HashSet<RowId> = HashSet::new();
        let mut seen_in_private_replay: HashSet<RowId> = HashSet::new();
        let replayed_delete_rids: HashSet<RowId> =
            replayed_deletes.iter().map(|(rid, _)| *rid).collect();
        for (epoch, group) in &replayed_puts {
            let (losers, winner_pks) = db.partition_pk_winners(group);
            for (key, &row_id) in &winner_pks {
                if let Some(old_rid) = db.hot.get(key) {
                    if old_rid != row_id {
                        touched_rids.insert(old_rid);
                        db.tombstone_row(old_rid, *epoch, None, false);
                    } else if !db.schema.clustered {
                        db.reused_nonclustered_row_ids = true;
                    }
                }
            }
            for &loser_rid in &losers {
                db.tombstone_row(loser_rid, *epoch, None, false);
            }
            for (key, row_id) in winner_pks {
                db.insert_hot_pk(key, row_id);
            }
            if db.schema.primary_key().is_none() {
                for r in group {
                    db.hot.insert(r.row_id.0.to_be_bytes().to_vec(), r.row_id);
                }
            }
            for r in group {
                // P0-01: tombstone-aware, fail-closed reuse probe during
                // private-WAL reopen replay so flushed tombstones or run read
                // errors cannot leave `reused_nonclustered_row_ids == false`
                // and let a subsequent checkpoint stamp clean secondary flags.
                if !db.schema.clustered
                    && (!seen_in_private_replay.insert(r.row_id)
                        || replayed_delete_rids.contains(&r.row_id)
                        || db.ann.values().any(|a| a.contains_row(r.row_id))
                        || db.row_id_exists_in_runs_skipping(r.row_id, None))
                {
                    db.reused_nonclustered_row_ids = true;
                }
                if checkpoint_valid {
                    touched_rids.insert(r.row_id);
                    if !losers.contains(&r.row_id) {
                        db.index_non_bitmap_secondary_only(r);
                    }
                }
            }
        }
        // Apply replayed deletes after the puts: a delete targets a specific row
        // id and only removes the HOT entry if it still points to that id, so a
        // newer upsert for the same PK is not accidentally erased.
        for (rid, epoch) in &replayed_deletes {
            db.remove_hot_for_row(*rid, *epoch);
        }
        if checkpoint_valid && !db.bitmap.is_empty() {
            if !loaded_bitmap_current_only {
                // One-time repair for checkpoints written before v0.70.4's
                // clean-bitmap guarantee.
                db.repair_current_bitmap_membership()?;
            } else if !touched_rids.is_empty() {
                db.reconcile_replayed_bitmap_rows_from_runs(&touched_rids)?;
            }
        }

        let needs_bm25_rebuild = (checkpoint_valid && !loaded_bm25)
            || !replayed_puts.is_empty()
            || !replayed_deletes.is_empty();
        if needs_bm25_rebuild {
            let t_bm25 = crate::trace::OpenProfile::capturing().then(std::time::Instant::now);
            db.rebuild_bm25(None)?;
            if let Some(t) = t_bm25 {
                crate::trace::OpenProfile::record(|p| {
                    p.bm25_rebuild_ns = p
                        .bm25_rebuild_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                });
            }
        }
        if recovered_manifest_dirty {
            let rows = db.visible_rows(Snapshot::unbounded())?;
            db.live_count = rows.len() as u64;
            db.persist_manifest(Epoch(recovered_epoch))?;
        }

        // The reservoir stays lazy (`reservoir_complete == false`, set above):
        // rebuilding it means materializing every visible row, which no plain
        // open/insert/update/delete needs. `ensure_reservoir_complete` pays
        // that cost on the first `approx_aggregate` call instead.
        // Load the persistent result-cache tier (hardening (b)) so fine-grained
        // invalidation resumes across restart.
        let identity = crate::result_cache::PersistentCacheIdentity {
            table_id: db.table_id,
            schema_id: db.schema.schema_id,
            logical_generation: db.epoch.visible().0,
        };
        db.result_cache.lock().load_persistent(identity);
        // Populate RowId range directory so point get can skip irrelevant runs.
        // Skip re-opening runs that recovery preflight already verified and
        // recorded in `run_row_id_ranges`.
        if db
            .run_refs
            .iter()
            .any(|rr| !db.run_row_id_ranges.contains_key(&rr.run_id))
        {
            db.refresh_run_row_id_ranges();
        }
        // Issue 4 / spec §8.4 step 3 — try to install the row-to-run lookup
        // directory from the sharded checkpoint. Failure is non-fatal: the
        // open succeeds, the read path falls back to range scans, and the
        // next flush/compaction rebuilds + publishes a fresh directory.
        db.load_run_lookup_directory();
        Ok(db)
    }

    fn refresh_active_run_fingerprint(&mut self) {
        let active_ids: Vec<u128> = self.run_refs.iter().map(|r| r.run_id).collect();
        self.active_run_fingerprint = crate::run_lookup::compute_fingerprint(
            &active_ids,
            self.schema.schema_id,
            self.global_idx_epoch,
            active_ids.len() as u64,
            crate::run_lookup::DIRECTORY_FORMAT_VERSION,
        );
    }

    /// Best-effort load of the run-lookup directory on open. Tries the
    /// sharded checkpoint first; if it's missing, corrupt, or stale, the
    /// in-memory state is left in `complete = false` and the existing
    /// range-scan fallback stays the read path's safety net.
    fn load_run_lookup_directory(&mut self) {
        let active_runs = self.run_refs.clone();
        let schema_id = self.schema.schema_id;
        let run_generation = active_runs.len() as u64;
        let index_generation = self.global_idx_epoch;
        let fingerprint = crate::run_lookup::compute_fingerprint(
            &active_runs.iter().map(|r| r.run_id).collect::<Vec<_>>(),
            schema_id,
            index_generation,
            run_generation,
            crate::run_lookup::DIRECTORY_FORMAT_VERSION,
        );
        self.active_run_fingerprint = fingerprint;
        // Build a candidate from the sharded checkpoint in `_runs/`.
        let runs_dir = match self.runs_root.as_deref() {
            Some(root) => match root.io_path() {
                Ok(p) => p,
                Err(_) => self.dir.join(RUNS_DIR),
            },
            None => self.dir.join(RUNS_DIR),
        };
        match crate::run_lookup::RunLookupDirectory::read_checkpoint_sharded(&runs_dir, fingerprint)
        {
            Ok(dir) => {
                self.run_lookup = RunLookupState {
                    directory: Some(std::sync::Arc::new(dir)),
                    fingerprint,
                    complete: true,
                };
            }
            Err(error) => {
                self.lookup_metrics
                    .directory_incomplete
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.lookup_metrics
                    .directory_lookup_fallback
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.run_lookup = RunLookupState {
                    directory: None,
                    fingerprint,
                    complete: false,
                };
                // Trace the load failure so smoke tests catch silent fallbacks
                // during the closure audit. The error kind is enough; full
                // path is preserved by the trace.
                let _ = error;
            }
        }
    }

    /// Rebuild `reservoir` from every visible row if it isn't already
    /// complete (lazy — same pattern as [`Self::ensure_indexes_complete`]).
    /// Open and WAL replay leave the reservoir stale rather than eagerly
    /// paying a full-table scan; this pays it once, on the first
    /// [`Self::approx_aggregate`] call.
    fn ensure_reservoir_complete(&mut self) -> Result<()> {
        if self.reservoir_complete {
            return Ok(());
        }
        self.rebuild_reservoir()?;
        self.reservoir_complete = true;
        Ok(())
    }

    /// Repopulate the reservoir sample from all visible rows (used on open so a
    /// reopened table has an analytics sample without further inserts).
    fn rebuild_reservoir(&mut self) -> Result<()> {
        let snap = self.snapshot();
        let rows = self.visible_rows(snap)?;
        self.reservoir.reset();
        for r in rows {
            self.reservoir.offer(r.row_id.0);
        }
        Ok(())
    }

    /// Rebuild HOT + every secondary index from durable runs, the mutable run,
    /// and the memtable. Safe to call online; used by recovery tooling and the
    /// public [`crate::Database::rebuild_indexes`] path after index desync.
    pub fn rebuild_indexes(&mut self) -> Result<()> {
        self.rebuild_indexes_from_runs_inner(None)
    }

    /// Test-only fault-injection seam: install an arbitrary HOT mapping.
    ///
    /// Bypasses the per-row index maintenance path so regression tests for the
    /// HOT fallback (issue 2) can deliberately corrupt the HOT map and assert
    /// that the [`Self::resolve_pk_with_hot_fallback`] path still returns the
    /// correct, scanned row instead of the mismatched mapped one.
    ///
    /// Always public so integration tests in `tests/` can reach it; the
    /// `__` prefix + the explicit "for_test" name is the convention used
    /// elsewhere in the codebase to discourage production callers.
    pub fn __force_hot_map_for_test(&mut self, pk_bytes: &[u8], row_id: RowId) {
        self.hot.insert(pk_bytes.to_vec(), row_id);
    }

    /// Test-only helper: drop a single HOT mapping so a test can simulate
    /// the missing-mapping fallback path without tearing down the table.
    pub fn hot_for_test_remove(&mut self, pk_bytes: &[u8]) {
        self.hot.remove(pk_bytes);
    }

    /// Test-only helper: force the `indexes_complete` flag to `false` so a
    /// test can drive the `IndexIncomplete` branch of the fallback path.
    pub fn set_indexes_incomplete_for_test(&mut self) {
        self.indexes_complete = false;
    }

    /// Test-only helper: bump the `hot_checkpoint_rejected_total` counter by
    /// one so a test can drive the `CheckpointRejected` path. The counter
    /// is `pub(crate)` so the helper bumps it directly.
    pub fn bump_hot_checkpoint_rejected_for_test(&self) {
        self.lookup_metrics
            .hot_checkpoint_rejected_total
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// Test-only seam: write `rows` as a synthetic immutable run and link it
    /// into the active run set so point-directory tests can control exact
    /// (epoch, HLC) stamps and run topology — the public write path stamps
    /// every commit with `hlc.now()`, so neither is injectable otherwise.
    /// Rows are sorted by `(RowId, epoch)` before writing (sorted-run layout
    /// requires ascending `RowId`); returns the allocated run id.
    pub fn __install_run_for_test(&mut self, rows: &[Row]) -> Result<u128> {
        let mut rows = rows.to_vec();
        rows.sort_by_key(|r| (r.row_id, r.committed_epoch));
        let epoch = rows
            .iter()
            .map(|r| r.committed_epoch)
            .max()
            .unwrap_or(Epoch::ZERO);
        let run_id = self.alloc_run_id()?;
        let path = self.run_path(run_id);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| MongrelError::Other(format!("create runs dir: {e}")))?;
        }
        let mut writer = RunWriter::new(&self.schema, run_id as u128, epoch, 0);
        if let Some(kek) = &self.kek {
            writer = writer.with_encryption(kek.as_ref(), self.indexable_column_specs());
        }
        let header = match self.create_run_file(run_id)? {
            Some(file) => writer.write_file(file, &rows)?,
            None => writer.write(&path, &rows)?,
        };
        self.run_refs.push(RunRef {
            run_id: run_id as u128,
            level: 0,
            epoch_created: epoch.0,
            row_count: header.row_count,
        });
        self.record_run_max_commit_ts(
            run_id as u128,
            rows.iter().filter_map(|r| r.commit_ts).max(),
        );
        self.refresh_active_run_fingerprint();
        self.run_row_id_ranges
            .insert(run_id as u128, (header.min_row_id, header.max_row_id));
        Ok(run_id as u128)
    }

    /// Test-only seam: rebuild and publish the run-lookup directory over the
    /// current active run set so directory-assisted `Table::get` tests can
    /// drive the synthetic topologies installed via
    /// [`Self::__install_run_for_test`].
    pub fn __rebuild_run_lookup_for_test(&mut self) -> Result<()> {
        self.publish_run_lookup_directory()
    }

    /// Test-only seam: toggle the directory-assisted point-lookup path. With
    /// `complete == false`, `Table::get` takes the `UnavailableOrStale`
    /// branch and opens every active run — the forced full-run oracle the
    /// point-directory correctness tests compare against. The installed
    /// directory is kept, so `complete == true` restores the
    /// directory-assisted path.
    pub fn __set_run_lookup_complete_for_test(&mut self, complete: bool) {
        self.run_lookup.complete = complete;
    }

    pub(crate) fn rebuild_indexes_from_runs(&mut self) -> Result<()> {
        self.rebuild_indexes_from_runs_inner(None)
    }

    /// Scan overlay + runs for a live row whose PK encode matches `lookup`.
    /// Used when the HOT map misses a key that may still exist on disk.
    ///
    /// Returns `(result, reason)`. The caller in `resolve_condition_with_allowed`
    /// is the sole authority for `record_hot_fallback_reason` so that the HOT
    /// hit branch (which already recorded e.g. `HistoricalSnapshot`) does not
    /// double-bookkeep when it delegates the actual scan here. The returned
    /// reason is always set:
    ///   - tombstone observed at `snapshot` -> `Tombstone`
    ///   - live row found on disk              -> `MissingMapping`
    ///   - nothing found                       -> `MissingMapping` (a genuine
    ///     miss is still a HOT-fallback event for observability).
    ///
    /// Correctness contract:
    ///   - obeys the full `Snapshot` (epoch + HLC) through `visible_*`
    ///     iterators and `range_scan_i64`;
    ///   - ignores deleted rows in the overlay and durable runs;
    ///   - ignores TTL-expired rows via [`Self::row_expired_at`];
    ///   - compares the **materialized** PK against the requested encoded
    ///     key (post-HMAC tokenization) so that HMAC-eq columns and bytes
    ///     PKs both produce exact matches;
    ///   - dedups the resulting `RowId` set so a row referenced from
    ///     multiple paths (overlay + run, multi-run) is reported once;
    ///   - works across the memtable, mutable-run, and every sorted run;
    ///   - preserves historical snapshots — pinned-snapshot readers see the
    ///     historical row, not the latest.
    fn pk_in_overlay(&self, pk_column_id: u16, lookup: &[u8], snapshot: Snapshot) -> Option<u64> {
        let now_nanos = unix_nanos_now();
        let mut matched = None;
        let _ = self.for_each_newest_overlay_row_at(snapshot, |row| {
            if matched.is_some() || row.deleted || self.row_expired_at(row, now_nanos) {
                return Ok(());
            }
            if let Some(pk_val) = row.columns.get(&pk_column_id) {
                if self.index_lookup_key(pk_column_id, pk_val) == lookup {
                    matched = Some(row.row_id.0);
                }
            }
            Ok(())
        });
        matched
    }

    fn pk_equality_fallback(
        &self,
        pk_column_id: u16,
        lookup: &[u8],
        snapshot: Snapshot,
    ) -> Result<(RowIdSet, crate::trace::HotFallbackReason)> {
        let mut tombstone_hit = false;
        let mut overlay_versions = 0u64;
        let now_nanos = unix_nanos_now();
        // Zero-clone overlay scan: inspect borrowed newest overlay versions
        // without deep-cloning unrelated columns (e.g., dense embeddings).
        let newer_in_run = if self.run_refs.is_empty() {
            HashSet::new()
        } else {
            let mut stamps = Vec::new();
            self.for_each_newest_overlay_row_at(snapshot, |row| {
                stamps.push((row.row_id, row.committed_epoch, row.commit_ts));
                Ok(())
            })?;
            self.rids_with_newer_run_version_stamps(&stamps, snapshot)?
        };
        let mut overlay_match: Option<u64> = None;
        self.for_each_newest_overlay_row_at(snapshot, |row| {
            if overlay_match.is_some() {
                return Ok(());
            }
            overlay_versions += 1;
            self.lookup_metrics
                .hot_lookup_fallback_overlay_rows
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if newer_in_run.contains(&row.row_id.0) {
                return Ok(());
            }
            if row.deleted {
                tombstone_hit = true;
                return Ok(());
            }
            if self.row_expired_at(row, now_nanos) {
                return Ok(());
            }
            if let Some(pk_val) = row.columns.get(&pk_column_id) {
                if self.index_lookup_key(pk_column_id, pk_val) == lookup {
                    overlay_match = Some(row.row_id.0);
                }
            }
            Ok(())
        })?;
        if let Some(rid) = overlay_match {
            self.lookup_metrics
                .hot_fallback_overlay_versions_total
                .fetch_add(overlay_versions, std::sync::atomic::Ordering::Relaxed);
            return Ok((
                RowIdSet::one(rid),
                crate::trace::HotFallbackReason::MissingMapping,
            ));
        }
        // Durable runs: prefer int64 point range when the encoded key is 8
        // bytes of big-endian i64 (the common Kit PK shape).
        if lookup.len() == 8 {
            if let Ok(arr) = <[u8; 8]>::try_from(lookup) {
                let n = i64::from_be_bytes(arr);
                let result = self.range_scan_i64(pk_column_id, n, n, snapshot, None)?;
                self.lookup_metrics
                    .hot_lookup_fallback_runs
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Count this as a considered run for the lookup-metrics
                // invariant (every HOT fallback must record exactly one reason
                // and advance the run accounting by at least one).
                self.lookup_metrics
                    .hot_fallback_runs_considered_total
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.lookup_metrics
                    .hot_fallback_overlay_versions_total
                    .fetch_add(overlay_versions, std::sync::atomic::Ordering::Relaxed);
                let reason = if result.is_empty() {
                    if tombstone_hit {
                        crate::trace::HotFallbackReason::Tombstone
                    } else {
                        crate::trace::HotFallbackReason::MissingMapping
                    }
                } else {
                    crate::trace::HotFallbackReason::MissingMapping
                };
                return Ok((result, reason));
            }
        }
        // Bytes / other PK types: a HOT miss still has to look at durable
        // runs, but only the primary-key column. Materializing every payload
        // column here makes a normal "key does not exist" probe (a new
        // insert's duplicate check) rescan every stored blob.
        let mut found: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
        let overlay = self.overlay_rid_set(snapshot)?;
        let ttl_column = self.ttl.map(|policy| policy.column_id);
        let mut runs_considered = 0u64;
        for rr in &self.run_refs {
            runs_considered += 1;
            self.lookup_metrics
                .hot_lookup_fallback_runs
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Reuse the table's reader so the primary-key column stays decoded
            // across the many negative probes an insert batch performs.
            let matched = self.with_run_reader(rr.run_id, |reader| -> Result<Vec<u64>> {
                let (positions, row_ids) = reader.visible_positions_with_rids_at(snapshot)?;
                let pk_column = if reader.has_column(pk_column_id) {
                    reader.column_values(pk_column_id)?
                } else {
                    Vec::new()
                };
                let ttl_column_values = match ttl_column {
                    Some(column_id) if reader.has_column(column_id) => {
                        Some(reader.column_values(column_id)?)
                    }
                    _ => None,
                };
                let mut matched = Vec::new();
                for (position, row_id) in positions.into_iter().zip(row_ids) {
                    let row_id = row_id as u64;
                    if overlay.contains(&row_id) {
                        continue;
                    }
                    if let Some(values) = ttl_column_values.as_ref() {
                        if let Some(Value::Int64(timestamp)) = values.get(position) {
                            if let Some(policy) = self.ttl {
                                if timestamp.saturating_add(policy.duration_nanos as i64)
                                    <= now_nanos
                                {
                                    continue;
                                }
                            }
                        }
                    }
                    if let Some(pk_val) = pk_column.get(position) {
                        if self.index_lookup_key(pk_column_id, pk_val) == lookup {
                            matched.push(row_id);
                        }
                    }
                }
                Ok(matched)
            })??;
            found.extend(matched);
        }
        let reason = if tombstone_hit {
            crate::trace::HotFallbackReason::Tombstone
        } else {
            // Found or not: the HOT entry was missing, so this is a mapping
            // miss regardless of whether the row exists on disk.
            crate::trace::HotFallbackReason::MissingMapping
        };
        self.lookup_metrics
            .hot_fallback_overlay_versions_total
            .fetch_add(overlay_versions, std::sync::atomic::Ordering::Relaxed);
        self.lookup_metrics
            .hot_fallback_runs_considered_total
            .fetch_add(runs_considered, std::sync::atomic::Ordering::Relaxed);
        Ok((RowIdSet::from_unsorted(found.into_iter().collect()), reason))
    }

    /// TODO §5.1/§5.2 — record a HOT fallback reason. Increments the
    /// per-reason counter, the global `hot_lookup_fallback` total, the
    /// per-query trace, and the active-call duration bucket.
    fn record_hot_fallback_reason(&self, reason: crate::trace::HotFallbackReason) {
        let idx = hot_fallback_reason_index(reason);
        self.lookup_metrics.hot_fallback_reasons[idx]
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.lookup_metrics
            .hot_lookup_fallback
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::trace::QueryTrace::record(|t| {
            t.hot_lookup_attempted = true;
            t.hot_lookup_hit = false;
            t.hot_fallback_reason = Some(reason.as_str());
        });
    }

    fn rebuild_indexes_from_runs_inner(
        &mut self,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<()> {
        crate::trace::QueryTrace::record(|trace| {
            trace.index_rebuild = crate::trace::IndexRebuild::Rebuilt;
            trace.index_rebuild_from_runs = trace.index_rebuild_from_runs.saturating_add(1);
        });
        // Capture external reader/retention pins BEFORE taking our own
        // `OnlineIndexBuild` GC-prevention pin below; otherwise our own pin
        // would always trigger a full historical re-scan of every run.
        let pin_epochs = self.active_pin_epochs_for_rebuild();
        // S1C-004: online index rebuild pins the current visible epoch so
        // version GC cannot reclaim rows while the rebuild scans them.
        let _index_build_pin = Arc::clone(self.pin_registry()).pin(
            crate::retention::PinSource::OnlineIndexBuild,
            self.current_epoch(),
        );
        // P1-01 + P1-06: build replacement indexes into local temporaries so
        // any fallible run read / decode / cancellation leaves live indexes
        // completely intact, and preserve each ANN column's already-bound
        // generated-embedding semantic identity across rebuilds.
        let mut next_hot = HotIndex::new();
        let (
            mut next_bitmap,
            mut next_ann,
            mut next_fm,
            mut next_sparse,
            mut next_minhash,
            _empty_bm25,
        ) = empty_indexes(&self.schema);
        for (cid, existing_ann) in &self.ann {
            if let Some(identity) = existing_ann.semantic_identity() {
                if let Some(fresh_ann) = next_ann.get_mut(cid) {
                    let _ = fresh_ann.bind_or_check_semantic_identity(identity);
                }
            }
        }
        // REM-001: rebuild the current-state index from a *globally merged*
        // candidate set rather than indexing each run's visible versions in
        // iteration order. For every RowId we collect the candidate from each
        // run + the overlay tiers, select the winner using full version
        // authority (HLC when both sides are stamped), and index the winner
        // exactly once. Tombstones drop the entry entirely. Physical run
        // order is no longer a substitute for HLC authority.
        //
        // TTL-expired rows ARE indexed (HOT and every secondary), matching
        // what incremental maintenance would have produced had the rows been
        // written after the rebuild: expiry is a query-time eligibility
        // filter ([`Self::row_expired_at`]), not an index-content rule.
        // Skipping them here would lose the HOT entry a later same-PK put
        // needs to tombstone the old row, and would strand the row's
        // secondary postings if the TTL policy is ever cleared or relaxed —
        // both observed as stale rows resurfacing after `clear_ttl`.
        //
        // Visibility spans every epoch — a row just upserted in the memtable
        // lives at `pending_epoch = visible + 1` (no commit yet) so a snapshot
        // pinned at `visible` would silently hide it. Use [`Snapshot::unbounded`]
        // so the fold observes every durable row, regardless of whether the
        // caller has committed since the upsert.
        let snapshot = Snapshot::unbounded();
        let ttl_now = unix_nanos_now();
        let mut scanned = 0_usize;
        let mut winners: HashMap<RowId, (VersionStamp, Row)> = HashMap::new();
        let fold =
            |row: Row, winners: &mut HashMap<RowId, (VersionStamp, Row)>, scanned: &mut usize| {
                *scanned += 1;
                let stamp = VersionStamp {
                    epoch: row.committed_epoch,
                    commit_ts: row.commit_ts,
                };
                winners
                    .entry(row.row_id)
                    .and_modify(|entry| {
                        // Physical write order (runs -> mutable_run -> memtable):
                        // exact stamp ties go to the later write.
                        if crate::epoch::version_supersedes(
                            stamp.epoch,
                            stamp.commit_ts,
                            entry.0.epoch,
                            entry.0.commit_ts,
                        ) {
                            *entry = (stamp, row.clone());
                        }
                    })
                    .or_insert((stamp, row));
            };
        for rr in self.run_refs.clone() {
            if let Some(control) = control {
                control.checkpoint()?;
            }
            let mut reader = self.open_reader(rr.run_id)?;
            for row in reader.visible_versions_at(snapshot)? {
                if scanned.is_multiple_of(256) {
                    if let Some(control) = control {
                        control.checkpoint()?;
                    }
                }
                // Tombstones are still folded: a tombstone's stamp may beat an
                // older live row's stamp and clear the entry; folding both
                // lets the merge decide the final state per RowId.
                fold(row, &mut winners, &mut scanned);
            }
        }
        for (index, row) in self
            .mutable_run
            .visible_versions_at(snapshot)
            .into_iter()
            .enumerate()
        {
            if index & 255 == 0 {
                if let Some(control) = control {
                    control.checkpoint()?;
                }
            }
            fold(row, &mut winners, &mut scanned);
        }
        for (index, row) in self
            .memtable
            .visible_versions_at(snapshot)
            .into_iter()
            .enumerate()
        {
            if index & 255 == 0 {
                if let Some(control) = control {
                    control.checkpoint()?;
                }
            }
            fold(row, &mut winners, &mut scanned);
        }
        // Partial-index predicates filter the rebuild the same way they
        // filter incremental puts (`index_row`): a winner row enters only
        // the indexes whose predicate it matches. The HOT map is the
        // primary-key map, not a partial index, and is always populated.
        let any_predicate = self
            .schema
            .indexes
            .iter()
            .any(|idx| idx.predicate.is_some());
        // Index in ascending `RowId` order. `HashMap` iteration order is
        // randomly seeded per process, and the graph-backed ANN backends
        // (HNSW, DiskANN) and the PQ/IVF trainers are insertion-order
        // sensitive: draining the map directly made `rebuild_indexes` produce
        // a different graph — and different recall — in every process,
        // defeating the backends' fixed-seed RNGs. A canonical order makes a
        // rebuild of the same table state byte-for-byte reproducible.
        let mut winners: Vec<(RowId, (VersionStamp, Row))> = winners.into_iter().collect();
        winners.sort_by_key(|(rid, _)| *rid);
        let has_non_bitmap_secondary = self.schema.indexes.iter().any(|idx| {
            matches!(
                idx.kind,
                IndexKind::Ann | IndexKind::FmIndex | IndexKind::Sparse | IndexKind::MinHash
            )
        });
        let track_current_stamps = !pin_epochs.is_empty() && has_non_bitmap_secondary;
        let mut current_winner_stamps: HashMap<RowId, (Epoch, Option<HlcTimestamp>)> =
            if track_current_stamps {
                HashMap::with_capacity(winners.len())
            } else {
                HashMap::new()
            };
        let mut pending_rids: Vec<RowId> = Vec::new();
        let visible_epoch = self.epoch.visible();
        let mut any_dropped_at_current = false;
        for (rid, (stamp, row)) in &winners {
            if self.pending_private_mutations && stamp.epoch > visible_epoch {
                pending_rids.push(*rid);
            }
            if row.deleted {
                // Tombstone: nothing to index. Anything that was about to be
                // promoted under this rid is suppressed by the merge above.
                any_dropped_at_current = true;
                continue;
            }
            if !pin_epochs.is_empty() {
                if self.row_expired_at(row, ttl_now) {
                    any_dropped_at_current = true;
                }
                if track_current_stamps {
                    current_winner_stamps.insert(*rid, (stamp.epoch, stamp.commit_ts));
                }
            }
        }
        // Pin-aware historical discovery for EVERY active external pin source
        // that compact honors via min_active_snapshot — local pin_snapshot
        // pins, Database SnapshotRegistry pins, PinRegistry (backup/replication/
        // read-generation/…), and history_floor.
        //
        // Historical bitmap queries always scan visible rows at the pin
        // snapshot (`bitmap_needs_snapshot_scan`), so we NEVER restore
        // historical bitmap keys into `self.bitmap`. Non-bitmap secondaries
        // (ANN, FM, Sparse, MinHash) still rely on indexed historical postings
        // and receive every pin winner whose exact `(epoch, commit_ts)` version
        // differs from the already-indexed current winner — including when the
        // current winner is TTL-expired or was replaced in place.
        //
        // Restore historical non-bitmap postings BEFORE indexing live current
        // winners so every ANN backend (HNSW/DiskANN/PQ/IVF) keeps each live
        // row's CURRENT vector as its latest representative, while deleted
        // rows still retain their newest historical vector for pinned readers.
        if has_non_bitmap_secondary
            && !pin_epochs.is_empty()
            && (any_dropped_at_current || self.schema.clustered || self.reused_nonclustered_row_ids)
        {
            type HistoricalKey = (RowId, Epoch, Option<HlcTimestamp>);
            let mut historical: HashMap<HistoricalKey, Row> = HashMap::new();
            for &pin_epoch in &pin_epochs {
                if let Some(control) = control {
                    control.checkpoint()?;
                }
                let pin_snap = Snapshot::at(pin_epoch);
                let mut pin_winners: HashMap<RowId, (VersionStamp, Row)> = HashMap::new();
                let mut pin_scanned = 0usize;
                for rr in self.run_refs.clone() {
                    if let Some(control) = control {
                        control.checkpoint()?;
                    }
                    let mut reader = self.open_reader(rr.run_id)?;
                    for row in reader.visible_versions_at(pin_snap)? {
                        if pin_scanned.is_multiple_of(256) {
                            if let Some(control) = control {
                                control.checkpoint()?;
                            }
                        }
                        fold(row, &mut pin_winners, &mut pin_scanned);
                    }
                }
                for row in self
                    .mutable_run
                    .visible_versions_at(pin_snap)
                    .into_iter()
                    .chain(self.memtable.visible_versions_at(pin_snap))
                {
                    fold(row, &mut pin_winners, &mut pin_scanned);
                }
                for (rid, (stamp, row)) in pin_winners {
                    if row.deleted || self.row_expired_at(&row, ttl_now) {
                        continue;
                    }
                    if current_winner_stamps.get(&rid) == Some(&(stamp.epoch, stamp.commit_ts)) {
                        continue;
                    }
                    historical
                        .entry((rid, stamp.epoch, stamp.commit_ts))
                        .or_insert(row);
                }
            }
            // Same canonical order as the winner loop below so order-sensitive
            // ANN graphs stay deterministic.
            let mut historical: Vec<(HistoricalKey, Row)> = historical.into_iter().collect();
            historical.sort_by_key(|(key, _)| *key);
            for (_, row) in historical {
                self.index_non_bitmap_secondary_into(
                    &row,
                    &mut next_hot,
                    &mut next_bitmap,
                    &mut next_ann,
                    &mut next_fm,
                    &mut next_sparse,
                    &mut next_minhash,
                );
            }
        }
        let name_to_id: HashMap<&str, u16> = self
            .schema
            .columns
            .iter()
            .map(|c| (c.name.as_str(), c.id))
            .collect();
        // P1-06: on a cold reopen with no endorsed checkpoint, `self.ann`
        // starts unbound. Deterministically pre-bind each unbound ANN column
        // to the earliest committed eligible `Ready` generated embedding
        // (matching live first-commit binding) instead of whichever mismatched
        // row happens to have the lowest `RowId`.
        for idef in &self.schema.indexes {
            if idef.kind != IndexKind::Ann {
                continue;
            }
            if let Some(fresh_ann) = next_ann.get_mut(&idef.column_id) {
                if fresh_ann.semantic_identity().is_none() {
                    if let Some(earliest_id) = Self::earliest_ready_semantic_identity(
                        winners
                            .iter()
                            .map(|(rid, (stamp, row))| (*rid, *stamp, row)),
                        idef.column_id,
                        idef.predicate.as_deref(),
                        &name_to_id,
                    ) {
                        let _ = fresh_ann.bind_or_check_semantic_identity(&earliest_id);
                    }
                }
            }
        }
        for (_rid, (_stamp, row)) in winners {
            if row.deleted {
                continue;
            }
            // See the rebuild comment above: TTL-expired winners are indexed
            // on purpose; expiry is applied at query time.
            let tok_row = self.tokenized_for_indexes(&row);
            if !any_predicate {
                index_into(
                    &self.schema,
                    &tok_row,
                    &mut next_hot,
                    &mut next_bitmap,
                    &mut next_ann,
                    &mut next_fm,
                    &mut next_sparse,
                    &mut next_minhash,
                );
                continue;
            }
            if let Some(pk_col) = self.schema.primary_key() {
                if let Some(pk_val) = tok_row.columns.get(&pk_col.id) {
                    next_hot.insert(pk_val.encode_key(), tok_row.row_id);
                }
            }
            let columns_map: HashMap<u16, &Value> =
                row.columns.iter().map(|(k, v)| (*k, v)).collect();
            for idef in &self.schema.indexes {
                if let Some(pred) = &idef.predicate {
                    if !eval_partial_predicate(pred, &columns_map, &name_to_id) {
                        if idef.kind == IndexKind::Ann {
                            if let Some(a) = next_ann.get_mut(&idef.column_id) {
                                a.invalidate_row(row.row_id);
                            }
                        }
                        continue;
                    }
                }
                index_into_single(
                    idef,
                    &self.schema,
                    &tok_row,
                    &mut next_hot,
                    &mut next_bitmap,
                    &mut next_ann,
                    &mut next_fm,
                    &mut next_sparse,
                    &mut next_minhash,
                );
            }
        }
        let mut next_pending_bitmap_preimages: HashMap<u16, BitmapIndex> = HashMap::new();
        if self.pending_private_mutations && !next_bitmap.is_empty() {
            let current_snap = self.snapshot();
            for rid in pending_rids {
                if let Some(committed) = self
                    .inspect_row_at(rid, current_snap)
                    .filter(|row| !row.deleted)
                {
                    self.record_pending_bitmap_preimage_into(
                        &committed,
                        &mut next_pending_bitmap_preimages,
                    );
                }
            }
        }
        // P1-01 / P2-05: fault injection point AFTER reading runs, folding
        // winners, and populating local `next_*` indexes (right before BM25
        // build and atomic publication) so tests verify mid-rebuild failure
        // leaves all live index families untouched.
        crate::catalog::inject_hook("index.rebuild.read")?;
        let next_bm25 = self.build_all_bm25_indexes(control)?;

        // All fallible reads and builds succeeded — atomically publish the
        // replacement indexes onto `self`.
        self.hot = next_hot;
        self.pk_by_row.clear();
        self.bitmap = next_bitmap;
        self.ann = next_ann;
        self.fm = next_fm;
        self.sparse = next_sparse;
        self.minhash = next_minhash;
        self.bm25 = next_bm25;
        self.pending_bitmap_preimages = next_pending_bitmap_preimages;
        self.recent_delete_preimages.clear();
        self.refresh_pk_by_row_from_hot();
        if pin_epochs.is_empty() {
            self.reused_nonclustered_row_ids = false;
        }
        Ok(())
    }

    /// Pick the earliest committed live `Ready` generated-embedding semantic
    /// identity for `column_id` (matching `predicate` when present) using
    /// `(committed_epoch, commit_ts, row_id)` ordering so cold rebuilds and
    /// online ANN DDL match live first-commit binding deterministically.
    fn earliest_ready_semantic_identity<'a>(
        rows: impl IntoIterator<Item = (RowId, VersionStamp, &'a Row)>,
        column_id: u16,
        predicate: Option<&str>,
        name_to_id: &HashMap<&str, u16>,
    ) -> Option<crate::embedding::EmbeddingProviderRef> {
        let mut best: Option<(VersionStamp, RowId, crate::embedding::EmbeddingProviderRef)> = None;
        for (rid, stamp, row) in rows {
            if row.deleted {
                continue;
            }
            if let Some(pred) = predicate {
                let columns_map: HashMap<u16, &Value> =
                    row.columns.iter().map(|(k, v)| (*k, v)).collect();
                if !eval_partial_predicate(pred, &columns_map, name_to_id) {
                    continue;
                }
            }
            let Some(val) = row.columns.get(&column_id) else {
                continue;
            };
            if val.as_embedding().is_none() {
                continue;
            }
            let Some(meta) = val.generated_embedding_metadata() else {
                continue;
            };
            if !crate::embedding_jobs::embedding_status_is_ann_eligible(meta.status) {
                continue;
            }
            let is_earlier = match &best {
                None => true,
                Some((cur_stamp, cur_rid, _)) => {
                    let cur_supersedes_new = crate::epoch::version_supersedes(
                        cur_stamp.epoch,
                        cur_stamp.commit_ts,
                        stamp.epoch,
                        stamp.commit_ts,
                    );
                    let new_supersedes_cur = crate::epoch::version_supersedes(
                        stamp.epoch,
                        stamp.commit_ts,
                        cur_stamp.epoch,
                        cur_stamp.commit_ts,
                    );
                    if cur_supersedes_new && !new_supersedes_cur {
                        true
                    } else if cur_supersedes_new && new_supersedes_cur {
                        rid < *cur_rid
                    } else {
                        false
                    }
                }
            };
            if is_earlier {
                best = Some((stamp, rid, meta.semantic_identity.clone()));
            }
        }
        best.map(|(_, _, id)| id)
    }

    /// Index non-Bitmap secondaries for `row` into caller-supplied maps without
    /// touching HOT or Bitmap.
    #[allow(clippy::too_many_arguments)]
    fn index_non_bitmap_secondary_into(
        &self,
        row: &Row,
        hot: &mut HotIndex,
        bitmap: &mut HashMap<u16, BitmapIndex>,
        ann: &mut HashMap<u16, AnnIndex>,
        fm: &mut HashMap<u16, FmIndex>,
        sparse: &mut HashMap<u16, SparseIndex>,
        minhash: &mut HashMap<u16, MinHashIndex>,
    ) {
        if row.deleted {
            return;
        }
        let effective = if self.column_keys.is_empty() {
            None
        } else {
            Some(self.tokenized_for_indexes(row))
        };
        let source = effective.as_ref().unwrap_or(row);
        let columns_map: HashMap<u16, &Value> = row.columns.iter().map(|(k, v)| (*k, v)).collect();
        let name_to_id: HashMap<&str, u16> = self
            .schema
            .columns
            .iter()
            .map(|c| (c.name.as_str(), c.id))
            .collect();
        for idef in &self.schema.indexes {
            if idef.kind == crate::schema::IndexKind::Bitmap {
                continue;
            }
            if let Some(pred) = &idef.predicate {
                if !eval_partial_predicate(pred, &columns_map, &name_to_id) {
                    if idef.kind == IndexKind::Ann {
                        if let Some(a) = ann.get_mut(&idef.column_id) {
                            a.invalidate_row(row.row_id);
                        }
                    }
                    continue;
                }
            }
            index_into_single(
                idef,
                &self.schema,
                source,
                hot,
                bitmap,
                ann,
                fm,
                sparse,
                minhash,
            );
        }
    }

    /// Index non-Bitmap secondaries for `row` without touching HOT or Bitmap.
    /// Used to restore pin-needed historical retrieval postings and during WAL
    /// replay where Bitmap membership is reconciled once at the end.
    fn index_non_bitmap_secondary_only(&mut self, row: &Row) {
        if row.deleted {
            return;
        }
        let effective = if self.column_keys.is_empty() {
            None
        } else {
            Some(self.tokenized_for_indexes(row))
        };
        let source = effective.as_ref().unwrap_or(row);
        let columns_map: HashMap<u16, &Value> = row.columns.iter().map(|(k, v)| (*k, v)).collect();
        let name_to_id: HashMap<&str, u16> = self
            .schema
            .columns
            .iter()
            .map(|c| (c.name.as_str(), c.id))
            .collect();
        for idef in &self.schema.indexes {
            if idef.kind == crate::schema::IndexKind::Bitmap {
                continue;
            }
            if let Some(pred) = &idef.predicate {
                if !eval_partial_predicate(pred, &columns_map, &name_to_id) {
                    if idef.kind == crate::schema::IndexKind::Ann {
                        if let Some(a) = self.ann.get_mut(&idef.column_id) {
                            a.invalidate_row(row.row_id);
                        }
                    }
                    continue;
                }
            }
            index_into_single(
                idef,
                &self.schema,
                source,
                &mut self.hot,
                &mut self.bitmap,
                &mut self.ann,
                &mut self.fm,
                &mut self.sparse,
                &mut self.minhash,
            );
        }
    }

    fn refresh_pk_by_row_from_hot(&mut self) {
        self.pk_by_row_complete = true;
        if self.schema.primary_key().is_none() {
            self.pk_by_row.clear();
            return;
        }
        // `.collect()` drives `HashMap`'s bulk-build `FromIterator` (reserves
        // once from the exact-size iterator), instead of growing-and-rehashing
        // through a one-at-a-time `insert()` loop — same fix as
        // `HotIndex::from_entries`, same hot path (first delete after a put
        // streak rebuilds this from the full HOT index).
        self.pk_by_row = ReversePkMap::from_entries(
            self.hot
                .entries()
                .into_iter()
                .map(|(key, row_id)| (row_id, key)),
        );
    }

    fn insert_hot_pk(&mut self, key: Vec<u8>, row_id: RowId) {
        if self.schema.primary_key().is_some() {
            self.pk_by_row.insert(row_id, key.clone());
        }
        self.hot.insert(key, row_id);
    }

    /// (Re)build per-column learned (PGM) range indexes for `LearnedRange`
    /// columns from the single sorted run. Serves `Condition::Range` sub-linearly
    /// on the fast path; no-op when there isn't exactly one run.
    pub(crate) fn build_learned_ranges(&mut self) -> Result<()> {
        self.build_learned_ranges_inner(None)
    }

    fn build_learned_ranges_inner(
        &mut self,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<()> {
        self.learned_range = Arc::new(HashMap::new());
        if self.run_refs.len() != 1 {
            return Ok(());
        }
        let cols: Vec<(u16, usize)> = self
            .schema
            .indexes
            .iter()
            .filter(|i| i.kind == IndexKind::LearnedRange)
            .map(|i| {
                (
                    i.column_id,
                    i.options
                        .learned_range
                        .as_ref()
                        .map(|options| options.epsilon)
                        .unwrap_or(16),
                )
            })
            .collect();
        if cols.is_empty() {
            return Ok(());
        }
        // Build the PGM from the newest *visible* (non-tombstoned, snapshot-
        // eligible) row per RowId. The run's raw column pages also hold prior
        // versions and tombstones (deletes are physical, not logical); feeding
        // those into the PGM would surface stale rids from `ColumnLearnedRange::
        // range` that the engine's overlay merge cannot strip — a leaked
        // tombstone is a wrong hit (tested by `churn_oracle_learned_range`).
        // REM-001: route through the full-Snapshot visibility API so HLC-pinned
        // tables pick the HLC-newer winner across run versions instead of the
        // higher-epoch legacy fallback. Same `unbounded` rationale as the
        // rebuild — every durable run row must be eligible for the PGM input.
        let snapshot = Snapshot::unbounded();
        let mut reader = self.open_reader(self.run_refs[0].run_id)?;
        let (visible_positions, visible_rids) = reader.visible_positions_with_rids_at(snapshot)?;
        let row_ids: Vec<u64> = visible_rids.iter().map(|r| *r as u64).collect();
        for (column_index, (cid, epsilon)) in cols.into_iter().enumerate() {
            if column_index % 256 == 0 {
                if let Some(control) = control {
                    control.checkpoint()?;
                }
            }
            let ty = self
                .schema
                .columns
                .iter()
                .find(|c| c.id == cid)
                .map(|c| c.ty.clone())
                .unwrap_or(TypeId::Int64);
            match ty {
                TypeId::Int64 | TypeId::TimestampNanos | TypeId::Date32 => {
                    if let columnar::NativeColumn::Int64 { data, validity } =
                        reader.column_native(cid)?
                    {
                        let pairs: Vec<(i64, u64)> = visible_positions
                            .iter()
                            .zip(row_ids.iter())
                            .filter_map(|(&p, &r)| {
                                columnar::validity_bit(&validity, p).then_some((data[p], r))
                            })
                            .collect();
                        Arc::make_mut(&mut self.learned_range).insert(
                            cid,
                            ColumnLearnedRange::build_i64_with_epsilon(&pairs, epsilon),
                        );
                    }
                }
                TypeId::Float64 => {
                    if let columnar::NativeColumn::Float64 { data, validity } =
                        reader.column_native(cid)?
                    {
                        let pairs: Vec<(f64, u64)> = visible_positions
                            .iter()
                            .zip(row_ids.iter())
                            .filter_map(|(&p, &r)| {
                                columnar::validity_bit(&validity, p).then_some((data[p], r))
                            })
                            .collect();
                        Arc::make_mut(&mut self.learned_range).insert(
                            cid,
                            ColumnLearnedRange::build_f64_with_epsilon(&pairs, epsilon),
                        );
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Phase 14.7: if the live indexes are known incomplete (after a bulk
    /// ingest that deferred index building — see [`IndexBuildPolicy`]),
    /// rebuild them from the runs now. Called lazily by `query` /
    /// `query_columns_native` / `flush`; public so external index consumers
    /// (SQL scans, joins, PK point lookups on a shared handle) can pay the
    /// one-time build before reading a `&self` index view.
    pub fn ensure_indexes_complete(&mut self) -> Result<()> {
        if self.indexes_complete {
            crate::trace::QueryTrace::record(|t| {
                t.index_rebuild = crate::trace::IndexRebuild::AlreadyComplete;
            });
            return Ok(());
        }
        crate::trace::QueryTrace::record(|t| {
            t.index_rebuild = crate::trace::IndexRebuild::Rebuilt;
        });
        self.rebuild_indexes_from_runs()?;
        self.build_learned_ranges()?;
        self.indexes_complete = true;
        let epoch = self.current_epoch();
        self.checkpoint_indexes(epoch);
        Ok(())
    }

    /// Rebuild derived indexes cooperatively, publishing their checkpoint only
    /// after `before_publish` succeeds.
    #[doc(hidden)]
    pub fn ensure_indexes_complete_controlled<F>(
        &mut self,
        control: &crate::ExecutionControl,
        before_publish: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> bool,
    {
        self.ensure_indexes_complete_controlled_with_receipt(control, before_publish)
            .map(|(changed, _)| changed)
    }

    /// Rebuild derived indexes cooperatively and return the exact table
    /// snapshot used by the rebuild. No receipt is returned for a no-op.
    #[doc(hidden)]
    pub fn ensure_indexes_complete_controlled_with_receipt<F>(
        &mut self,
        control: &crate::ExecutionControl,
        before_publish: F,
    ) -> Result<(bool, Option<MaintenanceReceipt>)>
    where
        F: FnOnce() -> bool,
    {
        if self.indexes_complete {
            crate::trace::QueryTrace::record(|trace| {
                trace.index_rebuild = crate::trace::IndexRebuild::AlreadyComplete;
            });
            return Ok((false, None));
        }
        crate::trace::QueryTrace::record(|trace| {
            trace.index_rebuild = crate::trace::IndexRebuild::Rebuilt;
        });
        control.checkpoint()?;
        let maintenance_epoch = self.current_epoch();
        self.rebuild_indexes_from_runs_inner(Some(control))?;
        self.build_learned_ranges_inner(Some(control))?;
        control.checkpoint()?;
        if !before_publish() {
            return Err(MongrelError::Cancelled);
        }
        self.indexes_complete = true;
        self.checkpoint_indexes(maintenance_epoch);
        Ok((
            true,
            Some(MaintenanceReceipt {
                epoch: maintenance_epoch,
            }),
        ))
    }

    fn pending_epoch(&self) -> Epoch {
        Epoch(self.epoch.visible().0 + 1)
    }

    /// True when this table is mounted in a `Database` (writes route through the
    /// shared WAL).
    fn is_shared(&self) -> bool {
        matches!(self.wal, WalSink::Shared(_))
    }

    /// Return the current auto-commit txn id, allocating a fresh one from the
    /// shared allocator on a mounted table when a new span starts (sentinel 0).
    /// A standalone table uses its private monotonic counter (never 0).
    fn ensure_txn_id(&mut self) -> Result<u64> {
        if self.current_txn_id == 0 {
            let id = match &self.wal {
                WalSink::Shared(s) => crate::txn::allocate_txn_id(&s.txn_ids)?,
                WalSink::Private(_) => {
                    return Err(MongrelError::Full(
                        "standalone transaction id namespace exhausted".into(),
                    ))
                }
                WalSink::ReadOnly => return Err(MongrelError::ReadOnlyReplica),
            };
            self.current_txn_id = id;
        }
        Ok(self.current_txn_id)
    }

    /// Append a data record (`Put`/`Delete`) for the current auto-commit txn to
    /// whichever WAL backs this table.
    fn wal_append_data(&mut self, op: Op) -> Result<()> {
        self.ensure_writable()?;
        let txn_id = self.ensure_txn_id()?;
        let table_id = self.table_id;
        match &mut self.wal {
            WalSink::Private(w) => {
                w.append_txn(txn_id, op)?;
                self.pending_private_mutations = true;
            }
            WalSink::Shared(s) => {
                s.wal.lock().append(txn_id, table_id, op)?;
            }
            WalSink::ReadOnly => return Err(MongrelError::ReadOnlyReplica),
        }
        Ok(())
    }

    fn ensure_writable(&self) -> Result<()> {
        if self.read_only || matches!(self.wal, WalSink::ReadOnly) {
            return Err(MongrelError::ReadOnlyReplica);
        }
        if self.durable_commit_failed {
            return Err(MongrelError::Other(
                "table poisoned by post-commit failure; reopen required".into(),
            ));
        }
        Ok(())
    }

    /// Upsert a row. Allocates a [`RowId`], appends a (non-fsynced) WAL record,
    /// and updates the memtable + indexes. Returns the new row id. Durability
    /// arrives at the next [`Table::commit`] (or [`Table::flush`]).
    ///
    /// For an `AUTO_INCREMENT` primary key, omit the column (or pass
    /// Auth enforcement helpers. Each delegates to the optional
    /// [`TableAuthChecker`] (set at mount time from the `Database`'s auth
    /// state). On a credentialless database (`auth = None`), these are
    /// no-ops. The `name` field provides the table name for the permission
    /// check without needing a reference back to `Database`.
    fn require(&self, perm: crate::auth_state::RequiredPermission) -> Result<()> {
        match &self.auth {
            Some(checker) => checker.check(&self.name, perm),
            None => Ok(()),
        }
    }
    /// Check `Select` permission on this table. Public so that read entry
    /// points that don't go through `Table::query` (e.g. `MongrelProvider::scan`,
    /// `Table::count`) can enforce before reading. On a credentialless database
    /// this is a no-op.
    pub fn require_select(&self) -> Result<()> {
        self.require(crate::auth_state::RequiredPermission::Select)
    }
    fn require_insert(&self) -> Result<()> {
        self.require(crate::auth_state::RequiredPermission::Insert)
    }
    /// Currently unused on `Table` directly (updates go through `Transaction`),
    /// but kept for API completeness — the four `require_*` helpers mirror the
    /// four table-level permission kinds.
    #[allow(dead_code)]
    fn require_update(&self) -> Result<()> {
        self.require(crate::auth_state::RequiredPermission::Update)
    }
    fn require_delete(&self) -> Result<()> {
        self.require(crate::auth_state::RequiredPermission::Delete)
    }

    /// [`Value::Null`]) and the engine assigns the next counter value; use
    /// [`Table::put_returning`] to learn that assigned value.
    pub fn put(&mut self, columns: Vec<(u16, Value)>) -> Result<RowId> {
        self.require_insert()?;
        Ok(self.put_returning(columns)?.0)
    }

    /// Like [`Table::put`] but also returns the engine-assigned `AUTO_INCREMENT`
    /// value (`Some` only when the column was omitted/null and the engine filled
    /// it; `None` when the table has no auto-increment column or the caller
    /// supplied an explicit value).
    pub fn put_returning(
        &mut self,
        mut columns: Vec<(u16, Value)>,
    ) -> Result<(RowId, Option<i64>)> {
        self.require_insert()?;
        crate::schema::validate_no_duplicate_columns(&columns)?;
        let assigned = self.fill_auto_inc(&mut columns)?;
        self.apply_defaults(&mut columns)?;
        self.schema.validate_embedding_inputs(&columns, None)?;
        self.schema.validate_values(&columns)?;
        // For clustered (WITHOUT ROWID) tables, derive RowId deterministically
        // from the PK value so the same PK always maps to the same row, while
        // advancing the allocator high-water mark so manifest validation stays
        // consistent after flush/reopen. For standard tables, allocate monotonically.
        let row_id = self.assign_row_id_for_cells(&columns)?;
        let epoch = self.pending_epoch();
        let mut row = Row::new(row_id, epoch);
        for (col_id, val) in columns {
            row.columns.insert(col_id, val);
        }
        self.commit_rows(vec![row], assigned.is_some())?;
        Ok((row_id, assigned))
    }

    /// Bulk upsert: many rows under a single WAL record + one index pass. Far
    /// cheaper than `put` in a loop for batch ingest.
    pub fn put_batch(&mut self, batch: Vec<Vec<(u16, Value)>>) -> Result<Vec<RowId>> {
        self.require_insert()?;
        Ok(self
            .put_batch_returning(batch)?
            .into_iter()
            .map(|(r, _)| r)
            .collect())
    }

    /// Like [`Table::put_batch`] but each entry is paired with the engine-
    /// assigned `AUTO_INCREMENT` value (`Some` only when filled by the engine).
    pub fn put_batch_returning(
        &mut self,
        batch: Vec<Vec<(u16, Value)>>,
    ) -> Result<Vec<(RowId, Option<i64>)>> {
        self.require_insert()?;
        for cols in &batch {
            crate::schema::validate_no_duplicate_columns(cols)?;
        }
        let mut filled: Vec<FilledAutoIncRow> = Vec::with_capacity(batch.len());
        for mut cols in batch {
            let assigned = self.fill_auto_inc(&mut cols)?;
            self.apply_defaults(&mut cols)?;
            filled.push((cols, assigned));
        }
        for (cols, _) in &filled {
            self.schema.validate_embedding_inputs(cols, None)?;
            self.schema.validate_values(cols)?;
        }
        let epoch = self.pending_epoch();
        let mut rows = Vec::with_capacity(filled.len());
        let mut ids = Vec::with_capacity(filled.len());
        let first_row_id = if self.schema.clustered {
            None
        } else {
            let count = u64::try_from(filled.len())
                .map_err(|_| MongrelError::Full("row-id allocation request is too large".into()))?;
            Some(self.allocator.alloc_range(count)?.0)
        };
        for (row_index, (cols, assigned)) in filled.into_iter().enumerate() {
            let row_id = match first_row_id {
                Some(first) => RowId(first + row_index as u64),
                None => {
                    let rid = self.derive_clustered_row_id(&cols)?;
                    self.allocator.advance_to(rid)?;
                    rid
                }
            };
            let mut row = Row::new(row_id, epoch);
            for (c, v) in cols {
                row.columns.insert(c, v);
            }
            ids.push((row_id, assigned));
            rows.push(row);
        }
        let all_auto_generated = ids.iter().all(|(_, assigned)| assigned.is_some());
        self.commit_rows(rows, all_auto_generated)?;
        Ok(ids)
    }

    /// Fill the `AUTO_INCREMENT` column for an upcoming row. When the column is
    /// omitted or [`Value::Null`] the next counter value is allocated and the
    /// cell is appended/replaced in `columns`; an explicit `Int64` is honored
    /// and advances the counter past it. Returns `Some(value)` when the engine
    /// allocated (so the caller can surface it), `None` otherwise.
    pub fn fill_auto_inc(&mut self, columns: &mut Vec<(u16, Value)>) -> Result<Option<i64>> {
        self.ensure_writable()?;
        let Some(cid) = self.auto_inc.as_ref().map(|a| a.column_id) else {
            return Ok(None);
        };
        let pos = columns.iter().position(|(c, _)| *c == cid);
        let assigned = match pos {
            Some(i) => match &columns[i].1 {
                Value::Null => {
                    let next = self.alloc_auto_inc_value()?;
                    columns[i].1 = Value::Int64(next);
                    Some(next)
                }
                Value::Int64(n) => {
                    self.advance_auto_inc_past(*n)?;
                    None
                }
                other => {
                    return Err(MongrelError::InvalidArgument(format!(
                        "AUTO_INCREMENT column {cid} must be Int64 or NULL, got {:?}",
                        other
                    )))
                }
            },
            None => {
                let next = self.alloc_auto_inc_value()?;
                columns.push((cid, Value::Int64(next)));
                Some(next)
            }
        };
        Ok(assigned)
    }

    /// Apply column default expressions to `columns` at stage time (before
    /// NOT NULL validation). For each column carrying a `default_value`, if the
    /// column is omitted or explicitly `Null`, the default is applied. Explicit
    /// values are never overridden. Called after [`fill_auto_inc`](Self::fill_auto_inc)
    /// and before `validate_not_null`.
    pub fn apply_defaults(&self, columns: &mut Vec<(u16, Value)>) -> Result<()> {
        for col in &self.schema.columns {
            let Some(expr) = &col.default_value else {
                continue;
            };
            // Skip AUTO_INCREMENT columns — handled by fill_auto_inc.
            if col.flags.contains(ColumnFlags::AUTO_INCREMENT) {
                continue;
            }
            let pos = columns.iter().position(|(c, _)| *c == col.id);
            let needs_default = match pos {
                None => true,
                Some(i) => matches!(columns[i].1, Value::Null),
            };
            if !needs_default {
                continue;
            }
            let v = match expr {
                crate::schema::DefaultExpr::Static(v) => v.clone(),
                crate::schema::DefaultExpr::Now => Value::Bytes(iso_now_bytes()),
                crate::schema::DefaultExpr::Uuid => {
                    let mut buf = [0u8; 16];
                    getrandom::fill(&mut buf)
                        .map_err(|e| MongrelError::Other(format!("UUID generation failed: {e}")))?;
                    Value::Uuid(buf)
                }
            };
            match pos {
                None => columns.push((col.id, v)),
                Some(i) => columns[i].1 = v,
            }
        }
        Ok(())
    }

    /// Allocate the next identity value, seeding the counter first if needed.
    fn alloc_auto_inc_value(&mut self) -> Result<i64> {
        self.ensure_auto_inc_seeded()?;
        // Borrow checker: re-read after the mutable `ensure` call returns.
        let ai = self.auto_inc.as_mut().expect("auto-inc column present");
        let v = ai.next;
        ai.next = ai
            .next
            .checked_add(1)
            .ok_or_else(|| MongrelError::Full("AUTO_INCREMENT namespace exhausted".into()))?;
        Ok(v)
    }

    /// Advance the counter past an explicit id, seeding first if needed so a
    /// pre-existing higher id elsewhere is never ignored.
    fn advance_auto_inc_past(&mut self, used: i64) -> Result<()> {
        self.ensure_auto_inc_seeded()?;
        let ai = self.auto_inc.as_mut().expect("auto-inc column present");
        let floor = used
            .checked_add(1)
            .ok_or_else(|| MongrelError::Full("AUTO_INCREMENT namespace exhausted".into()))?
            .max(1);
        if ai.next < floor {
            ai.next = floor;
        }
        Ok(())
    }

    /// Seed the counter on first use by scanning `max(PK)` over all visible
    /// rows, so an upgraded table (legacy client-assigned ids, or a manifest
    /// migrated from `auto_inc_next == 0`) never hands out a colliding id.
    /// Idempotent: a no-op once seeded.
    fn ensure_auto_inc_seeded(&mut self) -> Result<()> {
        let needs_seed = match self.auto_inc {
            Some(ai) => !ai.seeded,
            None => return Ok(()),
        };
        if !needs_seed {
            return Ok(());
        }
        if self.seed_empty_auto_inc() {
            return Ok(());
        }
        let cid = self
            .auto_inc
            .as_ref()
            .expect("auto-inc column present")
            .column_id;
        let max = self.scan_max_int64(cid)?;
        let ai = self.auto_inc.as_mut().expect("auto-inc column present");
        let floor = max
            .checked_add(1)
            .ok_or_else(|| MongrelError::Full("AUTO_INCREMENT namespace exhausted".into()))?
            .max(1);
        if ai.next < floor {
            ai.next = floor;
        }
        ai.seeded = true;
        Ok(())
    }

    fn alloc_auto_inc_range(&mut self, n: usize) -> Result<Option<i64>> {
        if n == 0 || self.auto_inc.is_none() {
            return Ok(None);
        }
        self.ensure_auto_inc_seeded()?;
        let ai = self.auto_inc.as_mut().expect("auto-inc column present");
        let start = ai.next;
        let count = i64::try_from(n)
            .map_err(|_| MongrelError::Full("AUTO_INCREMENT range is too large".into()))?;
        ai.next = ai
            .next
            .checked_add(count)
            .ok_or_else(|| MongrelError::Full("AUTO_INCREMENT namespace exhausted".into()))?;
        Ok(Some(start))
    }

    /// One-time `max(Int64 column)` over all MVCC-visible rows. Used to seed the
    /// auto-increment counter. Runs at most once per table (the manifest then
    /// checkpoints the seeded counter).
    fn scan_max_int64(&mut self, column_id: u16) -> Result<i64> {
        let mut max: i64 = 0;
        for r in self.memtable.visible_versions_at(Snapshot::unbounded()) {
            if let Some(Value::Int64(n)) = r.columns.get(&column_id) {
                if *n > max {
                    max = *n;
                }
            }
        }
        for r in self.mutable_run.visible_versions(Epoch(u64::MAX)) {
            if let Some(Value::Int64(n)) = r.columns.get(&column_id) {
                if *n > max {
                    max = *n;
                }
            }
        }
        for rr in self.run_refs.clone() {
            let reader = self.open_reader(rr.run_id)?;
            if let Some(stats) = reader.column_page_stats(column_id) {
                for s in stats {
                    if let Some(n) = crate::sorted_run::be_i64(s.max.as_deref()) {
                        if n > max {
                            max = n;
                        }
                    }
                }
            } else if reader.has_column(column_id) {
                if let columnar::NativeColumn::Int64 { data, validity } =
                    reader.column_native_shared(column_id)?
                {
                    for (i, n) in data.iter().enumerate() {
                        if (validity.is_empty() || columnar::validity_bit(&validity, i)) && *n > max
                        {
                            max = *n;
                        }
                    }
                }
            }
        }
        Ok(max)
    }

    fn seed_empty_auto_inc(&mut self) -> bool {
        let Some(ai) = self.auto_inc.as_mut() else {
            return false;
        };
        if ai.seeded || self.live_count != 0 {
            return false;
        }
        if ai.next < 1 {
            ai.next = 1;
        }
        ai.seeded = true;
        true
    }

    fn advance_auto_inc_from_native_columns(
        &mut self,
        columns: &[(u16, columnar::NativeColumn)],
        n: usize,
        live_before: u64,
    ) -> Result<()> {
        let Some(ai) = self.auto_inc.as_mut() else {
            return Ok(());
        };
        let Some((_, col)) = columns.iter().find(|(cid, _)| *cid == ai.column_id) else {
            return Ok(());
        };
        let columnar::NativeColumn::Int64 { data, validity } = col else {
            return Err(MongrelError::InvalidArgument(format!(
                "AUTO_INCREMENT column {} must be Int64",
                ai.column_id
            )));
        };
        let max = if native_int64_strictly_increasing(col, n) {
            data.get(n.saturating_sub(1)).copied()
        } else {
            data.iter()
                .take(n)
                .enumerate()
                .filter_map(|(i, v)| {
                    if validity.is_empty() || columnar::validity_bit(validity, i) {
                        Some(*v)
                    } else {
                        None
                    }
                })
                .max()
        };
        if let Some(max) = max {
            let floor = max
                .checked_add(1)
                .ok_or_else(|| MongrelError::Full("AUTO_INCREMENT namespace exhausted".into()))?
                .max(1);
            if ai.next < floor {
                ai.next = floor;
            }
            if ai.seeded || live_before == 0 {
                ai.seeded = true;
            }
        }
        Ok(())
    }

    fn fill_auto_inc_native_columns(
        &mut self,
        columns: &mut Vec<(u16, columnar::NativeColumn)>,
        n: usize,
    ) -> Result<()> {
        let Some(cid) = self.auto_inc.as_ref().map(|a| a.column_id) else {
            return Ok(());
        };
        let Some(pos) = columns.iter().position(|(id, _)| *id == cid) else {
            if let Some(start) = self.alloc_auto_inc_range(n)? {
                columns.push((
                    cid,
                    columnar::NativeColumn::Int64 {
                        data: (start..start.saturating_add(n as i64)).collect(),
                        validity: vec![0xFF; n.div_ceil(8)],
                    },
                ));
            }
            return Ok(());
        };

        let columnar::NativeColumn::Int64 { data, validity } = &mut columns[pos].1 else {
            return Err(MongrelError::InvalidArgument(format!(
                "AUTO_INCREMENT column {cid} must be Int64"
            )));
        };
        if data.len() < n {
            return Err(MongrelError::InvalidArgument(format!(
                "AUTO_INCREMENT column {cid} has {} rows, expected {n}",
                data.len()
            )));
        }
        if columnar::all_non_null(validity, n) {
            return Ok(());
        }
        if validity.iter().all(|b| *b == 0) {
            if let Some(start) = self.alloc_auto_inc_range(n)? {
                for (i, slot) in data.iter_mut().take(n).enumerate() {
                    *slot = start.saturating_add(i as i64);
                }
                *validity = vec![0xFF; n.div_ceil(8)];
            }
            return Ok(());
        }

        let new_validity = vec![0xFF; data.len().div_ceil(8)];
        for (i, slot) in data.iter_mut().enumerate().take(n) {
            if columnar::validity_bit(validity, i) {
                self.advance_auto_inc_past(*slot)?;
            } else {
                *slot = self.alloc_auto_inc_value()?;
            }
        }
        *validity = new_validity;
        Ok(())
    }

    /// Reserve (but do not insert) the next `AUTO_INCREMENT` value, advancing
    /// the in-memory counter. Returns `None` when the table has no
    /// auto-increment column.
    ///
    /// This is the escape hatch for callers that stage the row with an explicit
    /// id inside a cross-table [`crate::Transaction`] — where the engine cannot
    /// fill the column on the `put` path (the row id + cells are only assembled
    /// at commit). Unlike the old Kit `__kit_sequences` sequence row, the
    /// reservation is a pure in-memory counter bump: no hot row, no second
    /// commit. It becomes durable when a row carrying the reserved id commits
    /// (the counter is checkpointed to the manifest in the same commit); an
    /// aborted reservation simply leaves a gap, which the never-reuse rule
    /// permits.
    pub fn reserve_auto_inc(&mut self) -> Result<Option<i64>> {
        self.ensure_writable()?;
        if self.auto_inc.is_none() {
            return Ok(None);
        }
        Ok(Some(self.alloc_auto_inc_value()?))
    }

    /// Append `rows` under one WAL record. On a standalone table they are folded
    /// into the memtable + indexes immediately (single clock — no speculative-
    /// epoch hazard). On a mounted table (B1/B2) they are staged in
    /// `pending_rows` and applied at the real assigned epoch in `commit`, so a
    /// concurrent reader can never see them before their commit epoch.
    fn commit_rows(&mut self, rows: Vec<Row>, auto_inc_generated: bool) -> Result<()> {
        let payload = bincode::serialize(&rows)?;
        self.wal_append_data(Op::Put {
            table_id: self.table_id,
            rows: payload,
        })?;
        if self.is_shared() {
            self.pending_ops.push(PendingTableOp::Put {
                rows,
                auto_inc_generated,
            });
        } else {
            self.apply_put_rows_inner(rows, !auto_inc_generated)?;
        }
        Ok(())
    }

    /// Complete every fallible read/index preparation before a WAL commit can
    /// become durable. After this succeeds, row application is in-memory only.
    pub(crate) fn prepare_durable_publish(&mut self) -> Result<()> {
        self.ensure_indexes_complete()
    }

    pub(crate) fn prepare_durable_publish_controlled(
        &mut self,
        control: &crate::ExecutionControl,
    ) -> Result<()> {
        self.ensure_indexes_complete_controlled(control, || true)?;
        Ok(())
    }

    pub(crate) fn apply_put_rows_prepared(&mut self, rows: Vec<Row>) {
        self.apply_put_rows_inner_prepared(rows, true);
    }

    fn apply_put_rows_inner(&mut self, rows: Vec<Row>, check_existing_pk: bool) -> Result<()> {
        if check_existing_pk {
            self.ensure_indexes_complete()?;
        }
        self.apply_put_rows_inner_prepared(rows, check_existing_pk);
        Ok(())
    }

    /// Apply rows after [`Self::ensure_indexes_complete`] has succeeded. Every
    /// operation below is in-memory and infallible, so durable publication can
    /// never stop halfway through a batch on an I/O error.
    fn apply_put_rows_inner_prepared(&mut self, rows: Vec<Row>, check_existing_pk: bool) {
        // Single-row puts — the hot operational path — cannot contain an
        // intra-batch duplicate, so the winner/loser partition maps are pure
        // overhead. Same semantics as the batch path below with `losers = ∅`.
        if rows.len() == 1 {
            let row = rows.into_iter().next().expect("len checked");
            self.apply_put_row_single(row, check_existing_pk);
            return;
        }
        // One pass per row: track mutated columns, tombstone the previous
        // owner of the row's PK, index (which places the HOT entry), sample,
        // and materialize. Each row is applied completely — including its
        // memtable upsert — before the next row processes, so "the last row
        // wins" falls out naturally for an intra-batch duplicate PK: the
        // earlier row is already materialized and gets tombstoned like any
        // other displaced owner (same visible state as pre-partitioning the
        // batch into winners and losers, without materializing a winner map
        // over the whole batch).
        //
        // Upsert probing is skipped entirely when no PK owner can be
        // displaced: `check_existing_pk == false` means every PK is a fresh
        // engine-assigned AUTO_INCREMENT value; an empty HOT index plus
        // strictly-increasing batch PKs (the append-style batch, mirroring
        // `bulk_pk_winner_indices`' fast path) rules out both pre-existing
        // owners and intra-batch duplicates.
        let pk_id = self.schema.primary_key().map(|c| c.id);
        let probe = match pk_id {
            Some(pid) => {
                check_existing_pk
                    && !(self.hot.is_empty()
                        && !self.schema.clustered
                        && rows_pk_strictly_increasing(&rows, pid))
            }
            None => false,
        };
        // The PK reverse map is maintained inline only once a delete has built
        // it (`pk_by_row_complete`); ingest-only tables never pay for it.
        let maintain_pk_by_row = pk_id.is_some() && self.pk_by_row_complete;
        for r in rows {
            for &cid in r.columns.keys() {
                self.pending_put_cols.insert(cid);
            }
            let mut replaced_image: Option<Row> = None;
            let mut in_place_replace = false;
            match pk_id {
                Some(pid) if probe || maintain_pk_by_row => {
                    if let Some(pk_val) = r.columns.get(&pid) {
                        let key = self.index_lookup_key(pid, pk_val);
                        if probe {
                            // Prefer `recent_delete_preimages` (Kit
                            // delete+put: the pre-image is needed to drive
                            // Bitmap delta maintenance). Fall back to the
                            // stale HOT entry when the preimage was cleared
                            // (e.g., after a rebuild). `apply_delete_at`
                            // preserves the HOT entry so the stale-entry
                            // branch is the common one for a same-PK Kit
                            // delete+put.
                            if let Some(old) = self.recent_delete_preimages.remove(&key) {
                                replaced_image = Some(old);
                                if let Some(old_rid) = self.hot.get(&key) {
                                    if old_rid != r.row_id {
                                        self.tombstone_row(
                                            old_rid,
                                            r.committed_epoch,
                                            r.commit_ts,
                                            true,
                                        );
                                    }
                                }
                            } else if let Some(old_rid) = self.hot.get(&key) {
                                if old_rid != r.row_id {
                                    replaced_image = self
                                        .inspect_row_at(old_rid, Snapshot::unbounded())
                                        .filter(|old| !old.deleted);
                                    self.tombstone_row(
                                        old_rid,
                                        r.committed_epoch,
                                        r.commit_ts,
                                        true,
                                    );
                                } else {
                                    let current = self
                                        .inspect_row_at(old_rid, Snapshot::unbounded())
                                        .filter(|old| !old.deleted);
                                    in_place_replace = current.is_some();
                                    if !self.schema.clustered {
                                        self.reused_nonclustered_row_ids = true;
                                    }
                                    replaced_image = match current {
                                        Some(old) => Some(old),
                                        None if self.schema.clustered
                                            && !self.bitmap.is_empty() =>
                                        {
                                            match self.previous_live_image(&r, None) {
                                                Ok(prev) => prev,
                                                Err(_) => {
                                                    self.indexes_complete = false;
                                                    None
                                                }
                                            }
                                        }
                                        None => None,
                                    };
                                }
                            } else if self.schema.clustered {
                                replaced_image = match self.previous_live_image(&r, None) {
                                    Ok(prev) => prev,
                                    Err(_) => {
                                        self.indexes_complete = false;
                                        None
                                    }
                                };
                                in_place_replace = self.get(r.row_id, self.snapshot()).is_some();
                            }
                        }
                        if maintain_pk_by_row {
                            self.pk_by_row.insert(r.row_id, key);
                        }
                    }
                }
                Some(_) => {}
                None => {
                    self.hot.insert(r.row_id.0.to_be_bytes().to_vec(), r.row_id);
                }
            }
            self.note_nonclustered_row_id_reuse(r.row_id, replaced_image.as_ref(), None);
            if let Some(old) = replaced_image {
                self.maintain_indexes_on_pk_replace(&old, &r);
            } else {
                self.index_row(&r);
            }
            self.reservoir.offer(r.row_id.0);
            let row_epoch = r.committed_epoch;
            self.memtable.upsert(r);
            self.note_table_epoch(row_epoch);
            // Count as each row lands so a later duplicate's tombstone
            // decrement (in `tombstone_row`) sees an up-to-date value.
            if !in_place_replace {
                self.live_count = self.live_count.saturating_add(1);
            }
        }
        self.data_generation = self.data_generation.wrapping_add(1);
    }

    /// One-row specialization of [`Table::apply_put_rows_inner`]: identical
    /// upsert semantics (tombstone the previous PK owner, insert into HOT,
    /// index, sample, materialize) without the per-batch winner/loser maps.
    ///
    /// When a same-PK put replaces an older live row (the product update path
    /// after delete+put normalize, or a direct upsert), Bitmap secondary indexes
    /// are maintained via [`crate::index::maintain_bitmap_secondary_on_replace`]
    /// so unchanged equality keys only re-point row ids and changed keys move —
    /// rather than leaving tombstoned row ids permanently in the bitmaps.
    fn apply_put_row_single(&mut self, row: Row, check_existing_pk: bool) {
        for &cid in row.columns.keys() {
            self.pending_put_cols.insert(cid);
        }
        let epoch = row.committed_epoch;
        let mut replaced_image: Option<Row> = None;
        let mut in_place_replace = false;
        if let Some(pk_col) = self.schema.primary_key() {
            let pk_id = pk_col.id;
            if let Some(pk_val) = row.columns.get(&pk_id) {
                // `index_row` / HOT-only path below writes the HOT entry. The
                // reverse map is maintained inline only once a delete has built
                // it; ingest-only tables never pay for it.
                let maintain_pk_by_row = self.pk_by_row_complete;
                if check_existing_pk || maintain_pk_by_row {
                    let key = self.index_lookup_key(pk_id, pk_val);
                    if check_existing_pk {
                        // Prefer `recent_delete_preimages` (Kit delete+put:
                        // the pre-image is needed to drive Bitmap delta
                        // maintenance). Fall back to the stale HOT entry for
                        // cases where `recent_delete_preimages` was cleared
                        // (e.g., after a rebuild) but HOT still maps to the
                        // old rid. `apply_delete_at` preserves the HOT entry
                        // so the stale-entry branch is the common one for a
                        // same-PK Kit delete+put.
                        if let Some(old) = self.recent_delete_preimages.remove(&key) {
                            replaced_image = Some(old);
                            if let Some(old_rid) = self.hot.get(&key) {
                                if old_rid != row.row_id {
                                    self.tombstone_row(old_rid, epoch, row.commit_ts, true);
                                }
                            }
                        } else if let Some(old_rid) = self.hot.get(&key) {
                            if old_rid != row.row_id {
                                // Capture the pre-image while it is still live so
                                // secondary-index delta maintenance can drop the
                                // old row-id from Bitmap keys.
                                replaced_image = self
                                    .inspect_row_at(old_rid, Snapshot::unbounded())
                                    .filter(|old| !old.deleted);
                                self.tombstone_row(old_rid, epoch, row.commit_ts, true);
                            } else {
                                let current = self
                                    .inspect_row_at(old_rid, Snapshot::unbounded())
                                    .filter(|old| !old.deleted);
                                in_place_replace = current.is_some();
                                if !self.schema.clustered {
                                    self.reused_nonclustered_row_ids = true;
                                }
                                replaced_image = match current {
                                    Some(old) => Some(old),
                                    None if self.schema.clustered && !self.bitmap.is_empty() => {
                                        match self.previous_live_image(&row, None) {
                                            Ok(prev) => prev,
                                            Err(_) => {
                                                self.indexes_complete = false;
                                                None
                                            }
                                        }
                                    }
                                    None => None,
                                };
                            }
                        } else if self.schema.clustered {
                            replaced_image = match self.previous_live_image(&row, None) {
                                Ok(prev) => prev,
                                Err(_) => {
                                    self.indexes_complete = false;
                                    None
                                }
                            };
                            in_place_replace = self.get(row.row_id, self.snapshot()).is_some();
                        }
                    }
                    if maintain_pk_by_row {
                        self.pk_by_row.insert(row.row_id, key);
                    }
                }
            }
        } else {
            self.hot
                .insert(row.row_id.0.to_be_bytes().to_vec(), row.row_id);
        }
        self.note_nonclustered_row_id_reuse(row.row_id, replaced_image.as_ref(), None);
        if let Some(old) = replaced_image {
            self.maintain_indexes_on_pk_replace(&old, &row);
        } else {
            self.index_row(&row);
        }
        self.reservoir.offer(row.row_id.0);
        self.memtable.upsert(row);
        self.note_table_epoch(epoch);
        if !in_place_replace {
            self.live_count = self.live_count.saturating_add(1);
        }
        self.data_generation = self.data_generation.wrapping_add(1);
    }

    /// Centralized non-clustered `RowId` reuse detector (P2-02) covering
    /// same-PK, changed-PK, delete+reinsert (`recent_delete_preimages`),
    /// no-PK, and skipped-probe prepared ingestion paths without cloning rows
    /// or touching disk when `row_id` lies outside every existing run's range.
    fn note_nonclustered_row_id_reuse(
        &mut self,
        row_id: RowId,
        replaced_image: Option<&Row>,
        skip_run: Option<u128>,
    ) {
        if self.schema.clustered || self.reused_nonclustered_row_ids {
            return;
        }
        if replaced_image.is_some_and(|old| old.row_id == row_id)
            || self.memtable.contains_row_id(row_id)
            || self.mutable_run.contains_row_id(row_id)
            || self.ann.values().any(|a| a.contains_row(row_id))
            || self.row_id_exists_in_runs_skipping(row_id, skip_run)
        {
            self.reused_nonclustered_row_ids = true;
        }
    }

    /// Tombstone-aware probe checking whether `row_id` exists (as a live row OR
    /// tombstone) in any sorted run other than `skip_run`, reading ONLY system
    /// version metadata (zero user column I/O) and propagating run read errors.
    fn row_id_exists_in_runs_result(&self, row_id: RowId, skip_run: Option<u128>) -> Result<bool> {
        for rr in &self.run_refs {
            if Some(rr.run_id) == skip_run {
                continue;
            }
            if let Some((min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id).copied() {
                if row_id.0 < min_rid || row_id.0 > max_rid {
                    continue;
                }
            }
            crate::catalog::inject_hook("reuse.run_probe")?;
            let mut reader = self.open_reader(rr.run_id)?;
            if reader
                .find_version_page_at(row_id, Snapshot::unbounded())?
                .is_some()
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Tombstone-aware, fail-closed probe checking whether `row_id` exists
    /// (as a live row OR tombstone) in any sorted run other than `skip_run`.
    /// Any run open/read error fails closed (`true`) so transient I/O errors
    /// can never leave `reused_nonclustered_row_ids == false` and let a later
    /// checkpoint certify contaminated secondary indexes.
    fn row_id_exists_in_runs_skipping(&self, row_id: RowId, skip_run: Option<u128>) -> bool {
        self.row_id_exists_in_runs_result(row_id, skip_run)
            .unwrap_or(true)
    }

    /// Record displaced committed bitmap keys so current-snapshot reads can
    /// recover the committed image while private-WAL writes are uncommitted.
    fn record_pending_bitmap_preimage(&mut self, old: &Row) {
        if old.deleted || self.bitmap.is_empty() {
            return;
        }
        let mut target = std::mem::take(&mut self.pending_bitmap_preimages);
        self.record_pending_bitmap_preimage_into(old, &mut target);
        self.pending_bitmap_preimages = target;
    }

    fn record_pending_bitmap_preimage_into(
        &self,
        old: &Row,
        target: &mut HashMap<u16, BitmapIndex>,
    ) {
        if old.deleted {
            return;
        }
        let columns_map: HashMap<u16, &Value> = old.columns.iter().map(|(k, v)| (*k, v)).collect();
        let name_to_id: HashMap<&str, u16> = self
            .schema
            .columns
            .iter()
            .map(|c| (c.name.as_str(), c.id))
            .collect();
        for idef in &self.schema.indexes {
            if idef.kind != crate::schema::IndexKind::Bitmap {
                continue;
            }
            if let Some(pred) = &idef.predicate {
                if !eval_partial_predicate(pred, &columns_map, &name_to_id) {
                    continue;
                }
            }
            if let Some(key) = crate::index::maintain::bitmap_key_for_column(old, idef.column_id) {
                let lookup = self.index_lookup_key_bytes(idef.column_id, &key);
                target
                    .entry(idef.column_id)
                    .or_default()
                    .insert(lookup, old.row_id);
            }
        }
    }

    /// Reconcile bitmap membership for rows touched by WAL replay on top of a
    /// clean v0.70.4+ checkpoint: drop each touched row's newest pre-replay
    /// run image (O(1) key removal) and insert its final live winner.
    fn reconcile_replayed_bitmap_rows_from_runs(
        &mut self,
        touched_rids: &HashSet<RowId>,
    ) -> Result<()> {
        if self.bitmap.is_empty() || touched_rids.is_empty() {
            return Ok(());
        }
        for &row_id in touched_rids {
            if let Some(old) = self.newest_live_image_in_runs(row_id)? {
                self.unindex_bitmap_membership(&old);
            }
            if let Some(row) = self
                .inspect_row_at_result(row_id, Snapshot::unbounded())?
                .filter(|row| !row.deleted)
            {
                self.index_bitmap_row(&row);
            }
        }
        Ok(())
    }

    /// Rebuild current bitmap membership from the visible table image. Used
    /// once when opening a legacy checkpoint (v7 or pre-v0.70.4 v8) that may
    /// still carry stale keys from an older engine.
    fn repair_current_bitmap_membership(&mut self) -> Result<()> {
        if self.bitmap.is_empty() {
            return Ok(());
        }
        for bitmap in self.bitmap.values_mut() {
            *bitmap = BitmapIndex::new();
        }
        let mut selected_cols: Vec<u16> = Vec::new();
        for idef in &self.schema.indexes {
            if idef.kind != crate::schema::IndexKind::Bitmap {
                continue;
            }
            if !selected_cols.contains(&idef.column_id) {
                selected_cols.push(idef.column_id);
            }
            if let Some(pred_col) = self.index_predicate_column(IndexKind::Bitmap, idef.column_id) {
                if !selected_cols.contains(&pred_col) {
                    selected_cols.push(pred_col);
                }
            }
        }
        selected_cols.sort_unstable();
        let mut newest: HashMap<u64, Row> = HashMap::new();
        let mut fold = |row: Row| {
            newest
                .entry(row.row_id.0)
                .and_modify(|existing| {
                    // Physical write order (runs -> mutable_run -> memtable):
                    // exact stamp ties go to the later write.
                    if crate::epoch::version_supersedes(
                        row.committed_epoch,
                        row.commit_ts,
                        existing.committed_epoch,
                        existing.commit_ts,
                    ) {
                        *existing = row.clone();
                    }
                })
                .or_insert(row);
        };
        let runs_scanned = self.run_refs.len() as u64;
        for rr in &self.run_refs {
            let mut reader = self.open_reader(rr.run_id)?;
            for row in
                reader.visible_versions_columns_at(Snapshot::unbounded(), Some(&selected_cols))?
            {
                fold(row);
            }
        }
        crate::trace::OpenProfile::record(|p| {
            p.bitmap_repair_runs_scanned =
                p.bitmap_repair_runs_scanned.saturating_add(runs_scanned);
        });
        for row in self.mutable_run.visible_versions_at(Snapshot::unbounded()) {
            fold(row);
        }
        for row in self.memtable.visible_versions_at(Snapshot::unbounded()) {
            fold(row);
        }
        for row in newest.into_values() {
            if !row.deleted {
                self.index_bitmap_row(&row);
            }
        }
        Ok(())
    }

    fn index_bitmap_row(&mut self, row: &Row) {
        let columns_map: HashMap<u16, &Value> = row.columns.iter().map(|(k, v)| (*k, v)).collect();
        let name_to_id: HashMap<&str, u16> = self
            .schema
            .columns
            .iter()
            .map(|c| (c.name.as_str(), c.id))
            .collect();
        for idef in &self.schema.indexes {
            if idef.kind != crate::schema::IndexKind::Bitmap {
                continue;
            }
            if let Some(pred) = &idef.predicate {
                if !eval_partial_predicate(pred, &columns_map, &name_to_id) {
                    continue;
                }
            }
            if let Some(key) = crate::index::maintain::bitmap_key_for_column(row, idef.column_id) {
                let lookup = self.index_lookup_key_bytes(idef.column_id, &key);
                if let Some(bitmap) = self.bitmap.get_mut(&idef.column_id) {
                    bitmap.insert(lookup, row.row_id);
                }
            }
        }
    }

    fn index_replaced_or_new_row_skipping(
        &mut self,
        row: &Row,
        skip_run: Option<u128>,
    ) -> Result<()> {
        let previous = self.previous_live_image(row, skip_run)?;
        if let Some(old) = previous {
            self.maintain_indexes_on_pk_replace(&old, row);
        } else {
            self.index_row(row);
        }
        Ok(())
    }

    /// PK-replace index maintenance: Bitmap secondaries via delta plan; other
    /// secondary kinds + HOT via the existing full path for those families.
    fn maintain_indexes_on_pk_replace(&mut self, old: &Row, new: &Row) {
        if self.pending_private_mutations {
            self.record_pending_bitmap_preimage(old);
        }
        let has_partial = self
            .schema
            .indexes
            .iter()
            .any(|idx| idx.predicate.is_some());
        if has_partial {
            // Partial predicates make selective unindex subtle; drop old Bitmap
            // memberships then full-index the new image (still cleans tombstone
            // pollution for Bitmap keys on the replace path only).
            self.unindex_bitmap_membership(old);
            self.index_row(new);
            return;
        }

        let old_keys = self.tokenized_for_indexes(old);
        let new_keys = self.tokenized_for_indexes(new);
        crate::index::maintain_bitmap_secondary_on_replace(
            &self.schema,
            &mut self.bitmap,
            &old_keys,
            &new_keys,
        );
        self.index_row_non_bitmap(new);
    }

    /// Index HOT + every non-Bitmap secondary for `row`. Bitmap secondaries are
    /// assumed already maintained by a delta plan on the replace path.
    fn index_row_non_bitmap(&mut self, row: &Row) {
        self.index_bm25_row(row);
        if row.deleted {
            return;
        }
        let effective = if self.column_keys.is_empty() {
            None
        } else {
            Some(self.tokenized_for_indexes(row))
        };
        let source = effective.as_ref().unwrap_or(row);
        for idef in &self.schema.indexes {
            if idef.kind == crate::schema::IndexKind::Bitmap {
                continue;
            }
            index_into_single(
                idef,
                &self.schema,
                source,
                &mut self.hot,
                &mut self.bitmap,
                &mut self.ann,
                &mut self.fm,
                &mut self.sparse,
                &mut self.minhash,
            );
        }
        if let Some(pk_col) = self.schema.primary_key() {
            if let Some(pk_val) = source.columns.get(&pk_col.id) {
                let key = if self.column_keys.is_empty() {
                    pk_val.encode_key()
                } else {
                    self.index_lookup_key(pk_col.id, pk_val)
                };
                self.hot.insert(key, source.row_id);
            }
        }
    }

    /// Allocate or derive the physical row id for a put row (advancing the
    /// table's allocator). For clustered (`WITHOUT ROWID`) tables this derives
    /// the deterministic PK-hashed `RowId` and advances the allocator past it;
    /// for standard tables it allocates the next monotonic `RowId`.
    pub(crate) fn assign_row_id_for_cells(&mut self, columns: &[(u16, Value)]) -> Result<RowId> {
        if self.schema.clustered {
            let rid = self.derive_clustered_row_id(columns)?;
            self.allocator.advance_to(rid)?;
            Ok(rid)
        } else {
            self.allocator.alloc()
        }
    }

    /// For clustered (WITHOUT ROWID) tables: derive a deterministic `RowId`
    /// from the primary-key value so the same PK always maps to the same row.
    /// Uses a stable hash of the PK's `encode_key()` bytes, cast to `u64`.
    /// This gives WITHOUT ROWID tables idempotent upsert semantics (same PK →
    /// same RowId, no allocator waste) without changing the storage format.
    fn derive_clustered_row_id(&self, columns: &[(u16, Value)]) -> Result<RowId> {
        let pk = self.schema.primary_key().ok_or_else(|| {
            MongrelError::Schema("clustered table requires a single-column primary key".into())
        })?;
        let pk_val = columns
            .iter()
            .find(|(id, _)| *id == pk.id)
            .map(|(_, v)| v)
            .ok_or_else(|| {
                MongrelError::Schema(format!(
                    "clustered table missing primary key column {} ({})",
                    pk.id, pk.name
                ))
            })?;
        Ok(clustered_row_id(pk_val))
    }

    /// Apply the metadata for rows that were spilled to a linked uniform-epoch
    /// run (P3.4): update the HOT + secondary indexes, the reservoir, the
    /// allocator high-water mark, and `live_count` — but **do NOT** insert the
    /// rows into the memtable. The rows are served from the linked run (which the
    /// scan/merge path reads at the run's commit epoch), so materializing them in
    /// the memtable too would defeat the point of spilling (peak memory stays
    /// bounded). Caller must have linked the run before reads can resolve indexes.
    pub(crate) fn apply_run_metadata_prepared(&mut self, rows: &[Row]) -> Result<()> {
        if rows.iter().any(|row| row.row_id.0 >= u64::MAX - 1) {
            return Err(MongrelError::Full("row-id namespace exhausted".into()));
        }
        let n = rows.len();
        for r in rows {
            for &cid in r.columns.keys() {
                self.pending_put_cols.insert(cid);
            }
        }
        let (losers, winner_pks) = self.partition_pk_winners(rows);
        let epoch = rows.first().map(|r| r.committed_epoch).unwrap_or(Epoch(0));
        // Tombstone pre-existing rows that conflict with winners.
        let group_ts = rows.first().and_then(|r| r.commit_ts);
        let mut replaced_same_rid = 0usize;
        for (key, &row_id) in &winner_pks {
            if let Some(old_rid) = self.hot.get(key) {
                if old_rid != row_id {
                    self.tombstone_row(old_rid, epoch, group_ts, true);
                } else {
                    if !self.schema.clustered {
                        self.reused_nonclustered_row_ids = true;
                    }
                    if self
                        .inspect_row_at_skipping_run(
                            old_rid,
                            Snapshot::unbounded(),
                            self.run_refs.last().map(|run| run.run_id),
                        )
                        .is_some_and(|old| !old.deleted)
                    {
                        replaced_same_rid += 1;
                    }
                }
            }
        }
        // Hide duplicate-PK rows inside this uniform-epoch run by tombstoning
        // their row ids in the memtable overlay (the overlay wins over the run).
        for &loser_rid in &losers {
            self.tombstone_row(loser_rid, epoch, group_ts, false);
        }
        // Insert the winners into HOT.
        for (key, row_id) in winner_pks {
            self.insert_hot_pk(key, row_id);
        }
        if self.schema.primary_key().is_none() {
            for r in rows {
                self.hot.insert(r.row_id.0.to_be_bytes().to_vec(), r.row_id);
            }
        }
        let skip_run = self.run_refs.last().map(|run| run.run_id);
        let mut batch_seen_rids: HashSet<RowId> = HashSet::with_capacity(rows.len());
        for r in rows {
            self.allocator.advance_to(r.row_id)?;
            if !self.schema.clustered && !batch_seen_rids.insert(r.row_id) {
                self.reused_nonclustered_row_ids = true;
            }
            if !losers.contains(&r.row_id) {
                if let Some(pk_col) = self.schema.primary_key() {
                    if let Some(pk_val) = r.columns.get(&pk_col.id) {
                        let key = self.index_lookup_key(pk_col.id, pk_val);
                        if let Some(old) = self.recent_delete_preimages.remove(&key) {
                            self.note_nonclustered_row_id_reuse(r.row_id, Some(&old), skip_run);
                            self.maintain_indexes_on_pk_replace(&old, r);
                            continue;
                        }
                    }
                }
                self.note_nonclustered_row_id_reuse(r.row_id, None, skip_run);
                self.index_replaced_or_new_row_skipping(r, skip_run)?;
            }
        }
        for r in rows {
            if !losers.contains(&r.row_id) {
                self.reservoir.offer(r.row_id.0);
            }
        }
        self.live_count = self
            .live_count
            .saturating_add((n - losers.len()).saturating_sub(replaced_same_rid) as u64);
        self.note_table_epoch(epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(())
    }

    /// Apply already-committed puts + tombstones during shared-WAL recovery
    /// (spec §15 pass 2) in exact WAL record order. Advances the allocator,
    /// upserts/tombstones the memtable, and indexes the rows — but does NOT
    /// touch `live_count` (caller recomputes it from visible rows) and does
    /// NOT append to the WAL.
    pub(crate) fn recover_apply(&mut self, ops: Vec<crate::database::RecoveryOp>) -> Result<()> {
        let mut touched_rids: HashSet<RowId> = HashSet::new();
        let mut seen_in_recovery: HashSet<RowId> = HashSet::new();
        let mut max_replayed_epoch = Epoch(0);
        let track_bitmap_preimage =
            |this: &mut Self, touched: &mut HashSet<RowId>, row_id: RowId| -> Result<()> {
                if !this.bitmap.is_empty() && touched.insert(row_id) {
                    if let Some(old) = this.newest_live_image(row_id)? {
                        this.unindex_bitmap_membership(&old);
                    }
                }
                Ok(())
            };
        for op in ops {
            match op {
                crate::database::RecoveryOp::Put(group) => {
                    for row in &group {
                        if row.committed_epoch > max_replayed_epoch {
                            max_replayed_epoch = row.committed_epoch;
                        }
                        if row.row_id.0 >= u64::MAX - 1 {
                            return Err(MongrelError::Full("row-id namespace exhausted".into()));
                        }
                        self.allocator.advance_to(row.row_id)?;
                        // Mirror the row-id advance for the AUTO_INCREMENT counter: WAL
                        // replay must not hand out an id a recovered row already claimed.
                        // `seeded` is intentionally left untouched so a still-unseeded
                        // counter still scans `max(PK)` to cover already-flushed rows.
                        if let Some(ai) = self.auto_inc.as_mut() {
                            if let Some(Value::Int64(n)) = row.columns.get(&ai.column_id) {
                                let next = n.checked_add(1).ok_or_else(|| {
                                    MongrelError::Full("AUTO_INCREMENT namespace exhausted".into())
                                })?;
                                if next > ai.next {
                                    ai.next = next;
                                }
                            }
                        }
                    }
                    let Some(epoch) = group.first().map(|r| r.committed_epoch) else {
                        continue;
                    };
                    let (losers, winner_pks) = self.partition_pk_winners(&group);
                    // Tombstone pre-existing PK owners.
                    let group_ts = group.first().and_then(|r| r.commit_ts);
                    for (key, &row_id) in &winner_pks {
                        if let Some(old_rid) = self.hot.get(key) {
                            if old_rid != row_id {
                                track_bitmap_preimage(self, &mut touched_rids, old_rid)?;
                                self.tombstone_row(old_rid, epoch, group_ts, false);
                            }
                        }
                    }
                    for (key, row_id) in winner_pks {
                        self.insert_hot_pk(key, row_id);
                    }
                    if self.schema.primary_key().is_none() {
                        for r in &group {
                            self.hot.insert(r.row_id.0.to_be_bytes().to_vec(), r.row_id);
                        }
                    }
                    for r in &group {
                        if !losers.contains(&r.row_id) {
                            if !self.schema.clustered
                                && (!seen_in_recovery.insert(r.row_id)
                                    || self.memtable.contains_row_id(r.row_id)
                                    || self.mutable_run.contains_row_id(r.row_id)
                                    || self.ann.values().any(|a| a.contains_row(r.row_id))
                                    || self.row_id_exists_in_runs_result(r.row_id, None)?)
                            {
                                self.reused_nonclustered_row_ids = true;
                            }
                            track_bitmap_preimage(self, &mut touched_rids, r.row_id)?;
                            self.index_non_bitmap_secondary_only(r);
                            self.index_bm25_row(r);
                            self.memtable.upsert(r.clone());
                        }
                    }
                }
                crate::database::RecoveryOp::Delete { row_ids, epoch } => {
                    if epoch > max_replayed_epoch {
                        max_replayed_epoch = epoch;
                    }
                    if !row_ids.is_empty() {
                        self.had_deletes = true;
                        self.agg_cache = Arc::new(HashMap::new());
                    }
                    for rid in row_ids {
                        for index in self.bm25.values_mut() {
                            index.insert_version(
                                rid,
                                VersionStamp {
                                    epoch,
                                    commit_ts: None,
                                },
                                None,
                            );
                        }
                        self.memtable.tombstone(rid, epoch);
                        self.remove_hot_for_row(rid, epoch);
                    }
                }
            }
        }
        if !self.bitmap.is_empty() {
            for rid in touched_rids {
                if let Some(final_row) = self
                    .inspect_row_at_result(rid, Snapshot::unbounded())?
                    .filter(|row| !row.deleted)
                {
                    self.index_bitmap_row(&final_row);
                }
            }
        }
        // Reservoir stays lazy — see `ensure_reservoir_complete` — rather than
        // eagerly materializing every row on every WAL-replay batch.
        self.reservoir_complete = false;
        self.note_table_epoch(max_replayed_epoch);
        Ok(())
    }

    /// Highest epoch whose data is durable in a sorted run (spec §7.1).
    pub(crate) fn flushed_epoch(&self) -> u64 {
        self.flushed_epoch
    }

    /// Highest `epoch_created` among active runs. A spill can stamp a run
    /// ahead of `flushed_epoch`; the index checkpoint has to cover that run
    /// or open treats it as stale and rebuilds.
    pub(crate) fn newest_run_epoch(&self) -> u64 {
        self.run_refs
            .iter()
            .map(|run| run.epoch_created)
            .max()
            .unwrap_or(0)
    }

    /// Highest epoch covered by the durable `_idx/global.idx` checkpoint.
    pub(crate) fn global_idx_epoch(&self) -> u64 {
        self.global_idx_epoch
    }

    /// True when the loaded `_idx/global.idx` came from an older format or
    /// lacks current-engine safety flags (bitmap current-only, persisted BM25,
    /// or clean non-clustered secondary indexes) and should be rewritten on
    /// the next checkpoint.
    pub(crate) fn checkpoint_format_needs_upgrade(&self) -> bool {
        self.checkpoint_format_needs_upgrade
    }

    /// True when the on-disk global index is missing, rejected, or not the
    /// checkpoint open would trust. A matching manifest epoch is not enough:
    /// a file that fails verification leaves the epoch stamped while open
    /// rebuilds indexes only in memory, so the next checkpoint must rewrite it.
    pub(crate) fn durable_global_index_needs_rewrite(&self) -> bool {
        let dek = self.idx_dek();
        match crate::global_idx::verify_exhaustive(
            &self.dir,
            self.table_id,
            &self.schema,
            dek.as_deref(),
        ) {
            Ok(Some(loaded)) => {
                let newest_run_epoch = self
                    .run_refs
                    .iter()
                    .map(|run| run.epoch_created)
                    .max()
                    .unwrap_or(0);
                let endorsement = crate::global_idx::evaluate_endorsement(
                    self.global_idx_epoch,
                    newest_run_epoch,
                    Some(loaded.epoch_built),
                );
                !matches!(
                    endorsement,
                    crate::global_idx::CheckpointEndorsement::Accepted
                        | crate::global_idx::CheckpointEndorsement::NotEndorsed
                ) || loaded.format_version < crate::global_idx::IDX_VERSION
                    || (!self.bitmap.is_empty() && !loaded.bitmap_current_only)
            }
            Ok(None) | Err(_) => true,
        }
    }

    pub(crate) fn set_flushed_epoch(&mut self, epoch: Epoch) {
        self.flushed_epoch = self.flushed_epoch.max(epoch.0);
    }

    /// Validate that `cells` satisfy the schema's NOT NULL constraints.
    pub(crate) fn validate_cells_not_null(&self, cells: &[(u16, Value)]) -> Result<()> {
        self.schema.validate_values(cells)
    }

    /// Column-major NOT NULL validation for the bulk-load paths. Every schema
    /// column that is not marked NULLABLE must be present in `columns` and have
    /// no null validity bits over its first `n` rows.
    fn validate_columns_not_null(
        &self,
        columns: &[(u16, columnar::NativeColumn)],
        n: usize,
    ) -> Result<()> {
        let by_id: HashMap<u16, &columnar::NativeColumn> =
            columns.iter().map(|(id, c)| (*id, c)).collect();
        for col in &self.schema.columns {
            if !col.flags.contains(ColumnFlags::NULLABLE) {
                match by_id.get(&col.id) {
                    None => {
                        return Err(MongrelError::InvalidArgument(format!(
                            "column '{}' ({}) is NOT NULL but was omitted from the bulk load",
                            col.name, col.id
                        )));
                    }
                    Some(c) => {
                        if c.null_count(n) != 0 {
                            return Err(MongrelError::InvalidArgument(format!(
                                "column '{}' ({}) is NOT NULL but the bulk load contains nulls",
                                col.name, col.id
                            )));
                        }
                    }
                }
            }
            if let TypeId::Enum { variants } = &col.ty {
                let Some(columnar::NativeColumn::Bytes { .. }) = by_id.get(&col.id).copied() else {
                    if by_id.contains_key(&col.id) {
                        return Err(MongrelError::InvalidArgument(format!(
                            "column '{}' ({}) enum requires a bytes column",
                            col.name, col.id
                        )));
                    }
                    continue;
                };
                for index in 0..n {
                    let Some(value) = columnar::native_bytes_at(by_id[&col.id], index) else {
                        continue;
                    };
                    if !variants.iter().any(|variant| variant.as_bytes() == value) {
                        return Err(MongrelError::InvalidArgument(format!(
                            "column '{}' ({}) enum value {:?} is not one of {:?}",
                            col.name,
                            col.id,
                            String::from_utf8_lossy(value),
                            variants
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// For a bulk-loaded batch, compute the row indices that survive primary-
    /// key upsert: for each PK value the last occurrence wins, earlier
    /// duplicates are dropped. Rows with a null PK value are always kept. Returns
    /// `None` when there is no primary key or no compaction is needed.
    fn bulk_pk_winner_indices(
        &self,
        columns: &[(u16, columnar::NativeColumn)],
        n: usize,
    ) -> Option<Vec<usize>> {
        let pk_col = self.schema.primary_key()?;
        let pk_id = pk_col.id;
        let pk_ty = pk_col.ty.clone();
        let by_id: HashMap<u16, &columnar::NativeColumn> =
            columns.iter().map(|(id, c)| (*id, c)).collect();
        let pk_native = by_id.get(&pk_id)?;
        if native_int64_strictly_increasing(pk_native, n) {
            return None;
        }
        // key -> index of the last row that carried that PK value.
        let mut last: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut null_pk_rows: Vec<usize> = Vec::new();
        for i in 0..n {
            match bulk_index_key(&self.column_keys, pk_id, pk_ty.clone(), pk_native, i) {
                Some(key) => {
                    last.insert(key, i);
                }
                None => null_pk_rows.push(i),
            }
        }
        let mut winners: HashSet<usize> = last.values().copied().collect();
        for i in null_pk_rows {
            winners.insert(i);
        }
        Some((0..n).filter(|i| winners.contains(i)).collect())
    }

    /// Logically delete `row_id` (effective at the next commit).
    pub fn delete(&mut self, row_id: RowId) -> Result<()> {
        self.require_delete()?;
        let epoch = self.pending_epoch();
        self.wal_append_data(Op::Delete {
            table_id: self.table_id,
            row_ids: vec![row_id],
        })?;
        if self.is_shared() {
            self.pending_ops.push(PendingTableOp::Delete(row_id));
        } else {
            self.apply_delete(row_id, epoch);
        }
        Ok(())
    }

    pub fn delete_returning(&mut self, row_id: RowId) -> Result<Option<OwnedRow>> {
        let pre = self.get(row_id, self.snapshot());
        self.delete(row_id)?;
        Ok(pre.map(|row| {
            let mut columns: Vec<_> = row.columns.into_iter().collect();
            columns.sort_by_key(|(id, _)| *id);
            OwnedRow { columns }
        }))
    }

    /// Durably remove every row in the table once the current write span commits.
    pub fn truncate(&mut self) -> Result<()> {
        self.require_delete()?;
        let epoch = self.pending_epoch();
        self.wal_append_data(Op::TruncateTable {
            table_id: self.table_id,
        })?;
        self.pending_ops.clear();
        self.pending_truncate = Some(epoch);
        Ok(())
    }

    /// Apply an already-durable truncate without appending to the WAL.
    pub(crate) fn apply_truncate(&mut self, epoch: Epoch) {
        // Unlink active topology in the next manifest before removing any run
        // file. A crash before that manifest is durable must still be able to
        // open the old manifest and replay the durable truncate from WAL.
        // Unreferenced files are safe orphans and `gc()` removes them later.
        self.run_refs.clear();
        self.retiring.clear();
        self.run_max_commit_ts = Arc::new(parking_lot::Mutex::new(HashMap::new()));
        self.memtable = Memtable::new();
        self.mutable_run = MutableRun::new();
        self.hot = HotIndex::new();
        let (bitmap, ann, fm, sparse, minhash, bm25) = empty_indexes(&self.schema);
        self.bitmap = bitmap;
        self.ann = ann;
        self.fm = fm;
        self.sparse = sparse;
        self.minhash = minhash;
        self.bm25 = bm25;
        self.learned_range = Arc::new(HashMap::new());
        self.pk_by_row.clear();
        self.pk_by_row_complete = false;
        self.live_count = 0;
        self.reservoir = crate::reservoir::Reservoir::default();
        self.reservoir_complete = true;
        self.had_deletes = true;
        self.agg_cache = Arc::new(HashMap::new());
        self.global_idx_epoch = 0;
        self.checkpoint_format_needs_upgrade = false;
        self.refresh_active_run_fingerprint();
        self.indexes_complete = true;
        self.reused_nonclustered_row_ids = false;
        self.pending_delete_rids.clear();
        self.pending_put_cols.clear();
        self.pending_ops.clear();
        self.pending_bitmap_preimages.clear();
        self.clear_result_cache();
        self.invalidate_index_checkpoint();
        self.note_table_epoch(epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
    }

    /// Apply a tombstone (already-durable on the WAL) at `epoch` without
    /// appending to the per-table WAL. Used by the cross-table `Transaction`.
    pub(crate) fn apply_delete(&mut self, row_id: RowId, epoch: Epoch) {
        self.apply_delete_at(row_id, epoch, None);
    }

    /// Apply a tombstone stamped with an optional HLC commit timestamp (P0.5).
    pub(crate) fn apply_delete_at(
        &mut self,
        row_id: RowId,
        epoch: Epoch,
        commit_ts: Option<mongreldb_types::hlc::HlcTimestamp>,
    ) {
        // Capture pre-image before the tombstone lands so (1) Kit delete+put
        // can re-point Bitmap keys via `recent_delete_preimages` (the subsequent
        // put finds a stale HOT entry, and `index_row` reads the preimage from
        // `recent_delete_preimages` to drive delta maintenance), and (2) the
        // HOT entry is preserved so a `Condition::Pk` lookup can observe the
        // tombstone via `self.get(r, snap) == None` and record
        // `HotFallbackReason::Tombstone` (and so a pinned-snapshot lookup
        // records `HistoricalSnapshot` on the HOT-hit branch instead of
        // degrading to `MissingMapping` on the HOT-miss branch).
        let preimage = self
            .inspect_row_at(row_id, Snapshot::unbounded())
            .filter(|row| !row.deleted);
        if let Some(row) = preimage {
            if let Some(pk_col) = self.schema.primary_key() {
                if let Some(pk_val) = row.columns.get(&pk_col.id) {
                    let key = self.index_lookup_key(pk_col.id, pk_val);
                    self.recent_delete_preimages.insert(key, row);
                }
            }
        }
        self.tombstone_row(row_id, epoch, commit_ts, true);
        self.note_table_epoch(epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
    }

    /// Drop this row's membership from every Bitmap secondary (best-effort).
    /// Used on replace / partial-predicate paths that must re-point equality
    /// keys; pure deletes keep membership so historical snapshots can still
    /// discover the rid via BitmapEq (see [`Self::apply_delete_at`]).
    fn unindex_bitmap_membership(&mut self, row: &Row) {
        if row.deleted {
            return;
        }
        for idef in &self.schema.indexes {
            if idef.kind != crate::schema::IndexKind::Bitmap {
                continue;
            }
            if let Some(key) = crate::index::maintain::bitmap_key_for_column(row, idef.column_id) {
                let lookup = self.index_lookup_key_bytes(idef.column_id, &key);
                if let Some(b) = self.bitmap.get_mut(&idef.column_id) {
                    b.remove(&lookup, row.row_id);
                }
            }
        }
    }

    /// Union Bitmap membership for a point (`lo == hi`) int64 range query into
    /// `set`, then re-merge overlay so pure-memtable rows still win. No-op when
    /// the column has no Bitmap index. Snapshot visibility, tombstones, and TTL
    /// are applied after the union so a stale bitmap entry cannot restore a
    /// future, deleted, or expired row.
    fn union_bitmap_point_i64(
        &self,
        set: &mut RowIdSet,
        column_id: u16,
        value: i64,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<()> {
        let Some(b) = self.bitmap.get(&column_id) else {
            return Ok(());
        };
        let encoded = Value::Int64(value).encode_key();
        let lookup = self.index_lookup_key_bytes(column_id, &encoded);
        for rid in b.get_row_id_set(&lookup).into_sorted_vec() {
            set.insert(rid);
        }
        // Drop rids whose newest overlay version is a tombstone (append-only
        // leftovers). Live overlay versions for this value are re-inserted by
        // the overlay range scan.
        set.remove_many(self.overlay_tombstoned_rids(snapshot)?);
        self.range_scan_overlay_i64(set, column_id, value, value, snapshot)?;
        self.retain_eligible_row_ids(set, column_id, snapshot, context)?;
        self.retain_visible_i64_range(set, column_id, value, value, snapshot, context)?;
        set.remove_many(self.pending_tombstoned_rids(snapshot)?);
        Ok(())
    }

    fn retain_visible_i64_range(
        &self,
        set: &mut RowIdSet,
        column_id: u16,
        lo: i64,
        hi: i64,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<()> {
        if set.is_empty() {
            return Ok(());
        }
        let candidates: Vec<RowId> = set.to_sorted_vec().into_iter().map(RowId).collect();
        let mut read_ctx = SearchReadContext::new(self, snapshot, self.range_query_time_nanos());
        let gathered =
            read_ctx.gather_column_for_rids_with_context(&candidates, column_id, context)?;
        let kept: Vec<u64> = gathered
            .into_iter()
            .filter_map(|(row_id, value)| match value {
                Value::Int64(v) if v >= lo && v <= hi => Some(row_id.0),
                _ => None,
            })
            .collect();
        *set = RowIdSet::from_unsorted(kept);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn retain_visible_f64_range(
        &self,
        set: &mut RowIdSet,
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<()> {
        if set.is_empty() {
            return Ok(());
        }
        let candidates: Vec<RowId> = set.to_sorted_vec().into_iter().map(RowId).collect();
        let mut read_ctx = SearchReadContext::new(self, snapshot, self.range_query_time_nanos());
        let gathered =
            read_ctx.gather_column_for_rids_with_context(&candidates, column_id, context)?;
        let kept: Vec<u64> = gathered
            .into_iter()
            .filter_map(|(row_id, value)| match value {
                Value::Float64(v)
                    if (if lo_inclusive { v >= lo } else { v > lo })
                        && (if hi_inclusive { v <= hi } else { v < hi }) =>
                {
                    Some(row_id.0)
                }
                _ => None,
            })
            .collect();
        *set = RowIdSet::from_unsorted(kept);
        Ok(())
    }

    fn retain_eligible_row_ids(
        &self,
        set: &mut RowIdSet,
        column_id: u16,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<()> {
        self.retain_eligible_row_ids_at(
            set,
            column_id,
            snapshot,
            self.range_query_time_nanos(),
            context,
        )
    }

    fn retain_eligible_row_ids_at(
        &self,
        set: &mut RowIdSet,
        column_id: u16,
        snapshot: Snapshot,
        query_time_nanos: i64,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<()> {
        if set.is_empty() {
            return Ok(());
        }
        let candidates: Vec<RowId> = set.to_sorted_vec().into_iter().map(RowId).collect();
        let mut read_ctx = SearchReadContext::new(self, snapshot, query_time_nanos);
        let eligible =
            self.eligible_candidate_ids_with_ctx(&candidates, column_id, context, &mut read_ctx)?;
        *set = RowIdSet::from_unsorted(eligible.into_iter().map(|row_id| row_id.0).collect());
        Ok(())
    }

    fn range_query_time_nanos(&self) -> i64 {
        RANGE_QUERY_TIME.with(|slot| slot.get().unwrap_or_else(unix_nanos_now))
    }

    fn pending_tombstoned_rids(&self, snapshot: Snapshot) -> Result<Vec<u64>> {
        if self.is_shared()
            || (self.pending_put_cols.is_empty() && self.pending_delete_rids.is_empty())
            || snapshot.epoch.0 != self.epoch.visible().0
        {
            return Ok(Vec::new());
        }
        self.overlay_tombstoned_rids(Snapshot::at(self.pending_epoch()))
    }

    fn ann_partial_predicate_allows(
        &self,
        column_id: u16,
        row_id: RowId,
        read_ctx: &mut SearchReadContext<'_>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<bool> {
        let Some(predicate) = self.schema.indexes.iter().find_map(|index| {
            (index.kind == crate::schema::IndexKind::Ann && index.column_id == column_id)
                .then_some(index.predicate.as_deref())
                .flatten()
        }) else {
            return Ok(true);
        };
        let lower = predicate.trim().to_ascii_lowercase();
        let column_name = lower
            .strip_suffix(" is not null")
            .or_else(|| lower.strip_suffix(" is null"))
            .map(str::trim);
        let Some(column_name) = column_name else {
            return Ok(true);
        };
        let Some(pred_column) = self
            .schema
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(column_name))
        else {
            return Ok(true);
        };
        let gathered =
            read_ctx.gather_column_for_rids_with_context(&[row_id], pred_column.id, context)?;
        let value = gathered
            .into_iter()
            .next()
            .map(|(_, value)| value)
            .unwrap_or(Value::Null);
        let pred_name = pred_column.name.to_ascii_lowercase();
        let names = HashMap::from([(pred_name.as_str(), pred_column.id)]);
        let columns = HashMap::from([(pred_column.id, &value)]);
        Ok(eval_partial_predicate(predicate, &columns, &names))
    }

    fn ann_subset_needs_visible_vectors(&self, snapshot: Snapshot) -> Result<bool> {
        Ok(self.schema.clustered
            || self.reused_nonclustered_row_ids
            || self.has_pending_mutations()
            || self.table_snapshot_is_historical(snapshot, None)?)
    }

    /// Strict eligibility contract for reusing resident borrowed `DenseHnsw`
    /// `[f32]` vectors during `Rerank::ExactVector`:
    /// - non-clustered table with proven unique monotonic RowIds (no reused
    ///   non-clustered RowIds via replicated/staged apply)
    /// - complete, coherent ANN generation with no pending mutations
    /// - table-local non-historical snapshot (including HLC watermarks)
    /// - exact lossless Dense HNSW backend matching column and dimension
    /// - no partial ANN predicate on this column
    /// - no generated embedding source or bound semantic identity
    ///
    /// Any candidate missing from the ANN index or failing length verification
    /// still falls back to storage gather.
    fn eligible_dense_hnsw_for_exact_rerank(
        &self,
        embedding_column: u16,
        dim: usize,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Option<&AnnIndex>> {
        if self.schema.clustered
            || self.reused_nonclustered_row_ids
            || !self.indexes_complete
            || self.has_pending_mutations()
            || self.table_snapshot_is_historical(snapshot, context)?
        {
            return Ok(None);
        }
        let Some(column) = self
            .schema
            .columns
            .iter()
            .find(|col| col.id == embedding_column)
        else {
            return Ok(None);
        };
        if column.embedding_source.is_some() {
            return Ok(None);
        }
        let mut has_full_ann = false;
        for idef in &self.schema.indexes {
            if idef.kind == IndexKind::Ann && idef.column_id == embedding_column {
                if idef.predicate.is_some() {
                    return Ok(None);
                }
                has_full_ann = true;
            }
        }
        if !has_full_ann {
            return Ok(None);
        }
        let Some(ann) = self.ann.get(&embedding_column) else {
            return Ok(None);
        };
        if !ann.is_exact_dense_hnsw() || ann.dim() != dim || ann.semantic_identity().is_some() {
            return Ok(None);
        }
        Ok(Some(ann))
    }

    /// Reference `f64` exact-vector rerank arithmetic shared identically by
    /// both the borrowed `DenseHnsw` fast path and the storage-gather path.
    fn score_exact_rerank_vector(
        query: &[f32],
        query_norm: f64,
        vector: &[f32],
        metric: crate::query::VectorMetric,
        vector_work: usize,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<f32> {
        let score = match metric {
            crate::query::VectorMetric::DotProduct => {
                if let Some(context) = context {
                    context.consume(vector_work)?;
                }
                query
                    .iter()
                    .zip(vector)
                    .map(|(left, right)| f64::from(*left) * f64::from(*right))
                    .sum::<f64>()
            }
            crate::query::VectorMetric::Cosine => {
                if let Some(context) = context {
                    context.consume(vector_work.saturating_mul(2))?;
                }
                let dot = query
                    .iter()
                    .zip(vector)
                    .map(|(left, right)| f64::from(*left) * f64::from(*right))
                    .sum::<f64>();
                let norm = vector
                    .iter()
                    .map(|value| f64::from(*value).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if query_norm == 0.0 || norm == 0.0 {
                    0.0
                } else {
                    dot / (query_norm * norm)
                }
            }
            crate::query::VectorMetric::Euclidean => {
                if let Some(context) = context {
                    context.consume(vector_work)?;
                }
                query
                    .iter()
                    .zip(vector)
                    .map(|(left, right)| (f64::from(*left) - f64::from(*right)).powi(2))
                    .sum::<f64>()
                    .sqrt()
            }
        };
        if !score.is_finite() {
            return Err(MongrelError::InvalidArgument(
                "exact rerank score must be finite".into(),
            ));
        }
        Ok(score as f32)
    }

    fn charge_run_scan(&self, context: Option<&crate::query::AiExecutionContext>) -> Result<()> {
        if let Some(context) = context {
            let scanned = self
                .run_refs
                .iter()
                .map(|run| run.row_count as usize)
                .sum::<usize>();
            context.consume(scanned.max(1))?;
        }
        Ok(())
    }

    /// Table-local historical check: identical to `snapshot_is_historical` for
    /// HLC watermark comparisons, but compares `snapshot.epoch` against this
    /// table's own `last_committed_epoch` so unrelated commits on other tables
    /// do not evict pinned snapshots from HOT or current bitmap indexes.
    fn table_snapshot_is_historical(
        &self,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<bool> {
        if snapshot.epoch.0 < self.last_committed_epoch.0 {
            return Ok(true);
        }
        if !snapshot.uses_hlc_authority() {
            return Ok(false);
        }
        if snapshot.commit_ts == mongreldb_types::hlc::HlcTimestamp::MAX {
            return Ok(false);
        }
        if snapshot.epoch.0 > self.epoch.visible().0 {
            return Ok(true);
        }
        if self
            .memtable
            .max_commit_ts()
            .is_some_and(|ts| ts > snapshot.commit_ts)
            || self
                .mutable_run
                .max_commit_ts()
                .is_some_and(|ts| ts > snapshot.commit_ts)
        {
            return Ok(true);
        }
        for rr in &self.run_refs {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let cached = self.run_max_commit_ts.lock().get(&rr.run_id).copied();
            let max_ts = match cached {
                Some(ts) => ts,
                None => {
                    let ts = self.open_reader(rr.run_id)?.max_commit_ts()?;
                    self.run_max_commit_ts.lock().insert(rr.run_id, ts);
                    ts
                }
            };
            if max_ts.is_some_and(|ts| ts > snapshot.commit_ts) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn bitmap_needs_snapshot_scan(
        &self,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<bool> {
        self.table_snapshot_is_historical(snapshot, context)
    }

    fn effective_query_time_nanos(
        &self,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> i64 {
        RANGE_QUERY_TIME
            .with(|slot| slot.get())
            .or_else(|| context.map(|ctx| ctx.query_time_nanos()))
            .unwrap_or_else(unix_nanos_now)
    }

    /// Validate bitmap candidate row IDs against the visible cell and any
    /// partial-index predicate at `snapshot` in bounded 256-row chunks so
    /// historical scans never retain the whole overlay simultaneously.
    fn filter_bitmap_candidates_at(
        &self,
        column_id: u16,
        candidates: &[RowId],
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
        matcher: impl Fn(&[u8]) -> bool,
    ) -> Result<RowIdSet> {
        const BITMAP_VALIDATE_BATCH: usize = 256;
        if candidates.is_empty() {
            return Ok(RowIdSet::empty());
        }
        let mut read_ctx =
            SearchReadContext::new(self, snapshot, self.effective_query_time_nanos(context));
        let predicate_column = self.index_predicate_column(IndexKind::Bitmap, column_id);
        let mut kept: Vec<u64> = Vec::new();
        for chunk in candidates.chunks(BITMAP_VALIDATE_BATCH) {
            if let Some(ctx) = context {
                ctx.checkpoint()?;
            }
            let gathered =
                read_ctx.gather_column_for_rids_with_context(chunk, column_id, context)?;
            let predicate_values: HashMap<RowId, Value> =
                if let Some(pred_column) = predicate_column {
                    read_ctx
                        .gather_column_for_rids_with_context(chunk, pred_column, context)?
                        .into_iter()
                        .collect()
                } else {
                    HashMap::new()
                };
            for (row_id, cell) in gathered {
                if let Some(pred_column) = predicate_column {
                    let pred = predicate_values.get(&row_id).unwrap_or(&Value::Null);
                    if !self.index_predicate_value_allows(
                        IndexKind::Bitmap,
                        column_id,
                        pred_column,
                        pred,
                    ) {
                        continue;
                    }
                }
                let lookup = self.index_lookup_key_bytes(column_id, &cell.encode_key());
                if matcher(&lookup) {
                    kept.push(row_id.0);
                }
            }
            for &row_id in chunk {
                read_ctx.evict_overlay(row_id);
            }
        }
        Ok(RowIdSet::from_unsorted(kept))
    }

    /// Resolve `BitmapEq` / `BitmapIn` keys using the live index on current
    /// committed snapshots, candidate-sized preimage union + revalidation on
    /// uncommitted private-WAL mutations, and snapshot scan on historical reads.
    fn resolve_bitmap_keys(
        &self,
        column_id: u16,
        values: &[Vec<u8>],
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if self.bitmap_needs_snapshot_scan(snapshot, context)? {
            return self.scan_visible_bitmap_keys(column_id, values, snapshot, context);
        }
        let lookups: Vec<Vec<u8>> = values
            .iter()
            .map(|v| self.index_lookup_key_bytes(column_id, v))
            .collect();
        let mut set = if let Some(b) = self.bitmap.get(&column_id) {
            if lookups.len() == 1 {
                b.get_row_id_set(&lookups[0])
            } else {
                b.union_keys_row_id_set(lookups.iter().map(Vec::as_slice))
            }
        } else {
            RowIdSet::empty()
        };
        if !self.pending_private_mutations {
            return Ok(set);
        }
        if let Some(preimages) = self.pending_bitmap_preimages.get(&column_id) {
            let pending_set = if lookups.len() == 1 {
                preimages.get_row_id_set(&lookups[0])
            } else {
                preimages.union_keys_row_id_set(lookups.iter().map(Vec::as_slice))
            };
            for rid in pending_set.into_sorted_vec() {
                set.insert(rid);
            }
        }
        if set.is_empty() {
            return Ok(set);
        }
        let candidates: Vec<RowId> = set.into_sorted_vec().into_iter().map(RowId).collect();
        if let Some(ctx) = context {
            ctx.checkpoint()?;
            ctx.consume(candidates.len().max(1))?;
        }
        let lookup_set: HashSet<Vec<u8>> = lookups.into_iter().collect();
        self.filter_bitmap_candidates_at(column_id, &candidates, snapshot, context, |lookup| {
            lookup_set.contains(lookup)
        })
    }

    /// Resolve `BytesPrefix` using the live bitmap on current committed
    /// snapshots, candidate-sized preimage union + revalidation on uncommitted
    /// private-WAL mutations, and snapshot scan on historical reads.
    fn resolve_bytes_prefix(
        &self,
        column_id: u16,
        prefix: &[u8],
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if self.bitmap_needs_snapshot_scan(snapshot, context)? {
            return self.scan_visible_bytes_prefix(column_id, prefix, snapshot, context);
        }
        let lookup_prefix = self.index_lookup_key_bytes(column_id, prefix);
        let mut set = if let Some(b) = self.bitmap.get(&column_id) {
            let matching: Vec<Vec<u8>> = b
                .keys()
                .into_iter()
                .filter(|key| key.starts_with(&lookup_prefix))
                .collect();
            b.union_keys_row_id_set(matching.iter().map(Vec::as_slice))
        } else {
            RowIdSet::empty()
        };
        if !self.pending_private_mutations {
            return Ok(set);
        }
        if let Some(preimages) = self.pending_bitmap_preimages.get(&column_id) {
            let matching: Vec<Vec<u8>> = preimages
                .keys()
                .into_iter()
                .filter(|key| key.starts_with(&lookup_prefix))
                .collect();
            let pending_set = preimages.union_keys_row_id_set(matching.iter().map(Vec::as_slice));
            for rid in pending_set.into_sorted_vec() {
                set.insert(rid);
            }
        }
        if set.is_empty() {
            return Ok(set);
        }
        let candidates: Vec<RowId> = set.into_sorted_vec().into_iter().map(RowId).collect();
        if let Some(ctx) = context {
            ctx.checkpoint()?;
            ctx.consume(candidates.len().max(1))?;
        }
        self.filter_bitmap_candidates_at(column_id, &candidates, snapshot, context, |lookup| {
            lookup.starts_with(&lookup_prefix)
        })
    }

    fn scan_visible_bitmap_keys(
        &self,
        column_id: u16,
        keys: &[Vec<u8>],
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if let Some(context) = context {
            context.checkpoint()?;
            context.consume(self.historical_scan_work_estimate())?;
        }
        let lookups: std::collections::HashSet<Vec<u8>> = keys
            .iter()
            .map(|key| self.index_lookup_key_bytes(column_id, key))
            .collect();
        // Any retained version can nominate a row. Resolve only those candidates
        // against the full snapshot, including newer nonmatches and tombstones.
        let candidates = if !self.column_keys.contains_key(&column_id)
            && self
                .schema
                .columns
                .iter()
                .any(|c| c.id == column_id && c.ty == TypeId::Bytes)
        {
            let mut ids = Vec::new();
            for run in &self.run_refs {
                self.with_run_reader(run.run_id, |reader| -> Result<()> {
                    let mut read = |id| {
                        if reader.has_mmap() {
                            reader.column_native_shared(id)
                        } else {
                            reader.column_native(id)
                        }
                    };
                    let column = read(column_id)?;
                    let columnar::NativeColumn::Int64 { data, .. } =
                        read(crate::sorted_run::SYS_ROW_ID)?
                    else {
                        return Err(MongrelError::InvalidArgument("sys row_id not int64".into()));
                    };
                    for (i, rid) in data.into_iter().enumerate() {
                        if i % 1024 == 0 {
                            if let Some(ctx) = context {
                                ctx.checkpoint()?;
                            }
                        }
                        if lookups
                            .contains(columnar::native_bytes_at(&column, i).unwrap_or_default())
                        {
                            ids.push(RowId(rid as u64));
                        }
                    }
                    Ok(())
                })??;
            }
            ids.extend(
                self.newest_overlay_rows(snapshot)
                    .into_values()
                    .filter(|row| {
                        !row.deleted
                            && lookups.contains(
                                &row.columns
                                    .get(&column_id)
                                    .unwrap_or(&Value::Null)
                                    .encode_key(),
                            )
                    })
                    .map(|row| row.row_id),
            );
            ids.sort_unstable();
            ids.dedup();
            ids
        } else {
            self.snapshot_visible_row_ids(snapshot, context)?
        };
        self.filter_bitmap_candidates_at(column_id, &candidates, snapshot, context, |lookup| {
            lookups.contains(lookup)
        })
    }

    fn scan_visible_bytes_prefix(
        &self,
        column_id: u16,
        prefix: &[u8],
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if let Some(context) = context {
            context.checkpoint()?;
            context.consume(self.historical_scan_work_estimate())?;
        }
        let lookup_prefix = self.index_lookup_key_bytes(column_id, prefix);
        let candidates = self.snapshot_visible_row_ids(snapshot, context)?;
        self.filter_bitmap_candidates_at(column_id, &candidates, snapshot, context, |lookup| {
            lookup.starts_with(&lookup_prefix)
        })
    }

    /// Resolve `FmContains` / `FmContainsAll`. Clustered, pending, and
    /// historical reads revalidate candidate cells against the requested
    /// snapshot so append-only FM postings cannot return replaced text.
    fn resolve_fm_patterns(
        &self,
        column_id: u16,
        patterns: &[&[u8]],
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if patterns.is_empty() || patterns.iter().any(|pat| pat.is_empty()) {
            return Ok(RowIdSet::empty());
        }
        let Some(f) = self.fm.get(&column_id) else {
            return Ok(RowIdSet::empty());
        };
        let set = if patterns.len() == 1 {
            RowIdSet::from_unsorted(
                f.try_locate(patterns[0])?
                    .into_iter()
                    .map(|r| r.0)
                    .collect(),
            )
        } else {
            let mut sets = Vec::with_capacity(patterns.len());
            for pat in patterns {
                sets.push(RowIdSet::from_unsorted(
                    f.try_locate(pat)?.into_iter().map(|r| r.0).collect(),
                ));
            }
            RowIdSet::intersect_many(sets)
        };
        if set.is_empty() {
            return Ok(set);
        }
        let needs_visible = self.schema.clustered
            || self.reused_nonclustered_row_ids
            || self.has_pending_mutations()
            || self.table_snapshot_is_historical(snapshot, context)?;
        if !needs_visible {
            return Ok(set);
        }
        let candidates: Vec<RowId> = set.into_sorted_vec().into_iter().map(RowId).collect();
        if let Some(ctx) = context {
            ctx.checkpoint()?;
            ctx.consume(candidates.len().max(1))?;
        }
        let mut read_ctx =
            SearchReadContext::new(self, snapshot, self.effective_query_time_nanos(context));
        let gathered =
            read_ctx.gather_column_for_rids_with_context(&candidates, column_id, context)?;
        let predicate_column = self.index_predicate_column(IndexKind::FmIndex, column_id);
        let predicate_values: HashMap<RowId, Value> = if let Some(pred_column) = predicate_column {
            read_ctx
                .gather_column_for_rids_with_context(&candidates, pred_column, context)?
                .into_iter()
                .collect()
        } else {
            HashMap::new()
        };
        let kept: Vec<u64> = gathered
            .into_iter()
            .filter_map(|(row_id, cell)| {
                if let Some(pred_column) = predicate_column {
                    let pred = predicate_values.get(&row_id).unwrap_or(&Value::Null);
                    if !self.index_predicate_value_allows(
                        IndexKind::FmIndex,
                        column_id,
                        pred_column,
                        pred,
                    ) {
                        return None;
                    }
                }
                let Value::Bytes(bytes) = cell else {
                    return None;
                };
                let ok = patterns.iter().all(|pat| {
                    !pat.is_empty() && bytes.windows(pat.len()).any(|window| window == *pat)
                });
                ok.then_some(row_id.0)
            })
            .collect();
        Ok(RowIdSet::from_unsorted(kept))
    }

    fn resolve_minhash_similar(
        &self,
        column_id: u16,
        query: &[u64],
        k: usize,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<RowIdSet> {
        let Some(index) = self.minhash.get(&column_id) else {
            return Ok(RowIdSet::empty());
        };
        let candidates = index.candidate_row_ids(query);
        let eligible = self.eligible_candidate_ids(&candidates, column_id, snapshot, None)?;
        let needs_visible = self.schema.clustered
            || self.reused_nonclustered_row_ids
            || self.has_pending_mutations()
            || self.table_snapshot_is_historical(snapshot, None)?;
        if !needs_visible {
            return Ok(RowIdSet::from_unsorted(
                index
                    .search_filtered(query, k, |row_id| {
                        eligible.contains(&row_id)
                            && allowed.is_none_or(|allowed| allowed.contains(&row_id))
                    })
                    .into_iter()
                    .map(|(row_id, _)| row_id.0)
                    .collect(),
            ));
        }
        let Some(qsig) = index.query_signature_with_context(query, None)? else {
            return Ok(RowIdSet::empty());
        };
        let eligible_vec: Vec<RowId> = eligible
            .into_iter()
            .filter(|row_id| allowed.is_none_or(|allowed| allowed.contains(row_id)))
            .collect();
        if eligible_vec.is_empty() {
            return Ok(RowIdSet::empty());
        }
        let mut read_ctx =
            SearchReadContext::new(self, snapshot, self.effective_query_time_nanos(None));
        let gathered =
            read_ctx.gather_column_for_rids_with_context(&eligible_vec, column_id, None)?;
        let predicate_column = self.index_predicate_column(IndexKind::MinHash, column_id);
        let predicate_values: HashMap<RowId, Value> = if let Some(pred_column) = predicate_column {
            read_ctx
                .gather_column_for_rids_with_context(&eligible_vec, pred_column, None)?
                .into_iter()
                .collect()
        } else {
            HashMap::new()
        };
        let mut scored: Vec<(RowId, f32)> = Vec::with_capacity(gathered.len());
        for (row_id, cell) in gathered {
            if let Some(pred_column) = predicate_column {
                let pred = predicate_values.get(&row_id).unwrap_or(&Value::Null);
                if !self.index_predicate_value_allows(
                    IndexKind::MinHash,
                    column_id,
                    pred_column,
                    pred,
                ) {
                    continue;
                }
            }
            if let Value::Bytes(bytes) = cell {
                if let Some(score) =
                    index.score_visible_bytes_with_sig_and_context(&qsig, &bytes, None)?
                {
                    scored.push((row_id, score));
                }
            }
        }
        scored.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        scored.truncate(k);
        Ok(RowIdSet::from_unsorted(
            scored.into_iter().map(|(row_id, _)| row_id.0).collect(),
        ))
    }

    fn snapshot_visible_row_ids(
        &self,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<RowId>> {
        let mut ids = std::collections::HashSet::new();
        for rr in &self.run_refs {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let mut reader = self.open_reader(rr.run_id)?;
            let (_positions, rids) = reader.visible_positions_with_rids_at(snapshot)?;
            ids.extend(rids.into_iter().map(|rid| rid as u64));
        }
        for row in self.memtable.visible_versions_at(snapshot) {
            ids.insert(row.row_id.0);
        }
        for row in self.mutable_run.visible_versions_at(snapshot) {
            ids.insert(row.row_id.0);
        }
        let mut candidates: Vec<RowId> = ids.into_iter().map(RowId).collect();
        candidates.sort_unstable();
        let mut read_ctx =
            SearchReadContext::new(self, snapshot, self.effective_query_time_nanos(context));
        let mut live = Vec::with_capacity(candidates.len());
        for (idx, row_id) in candidates.into_iter().enumerate() {
            if idx & 255 == 0 {
                if let Some(context) = context {
                    context.checkpoint()?;
                }
            }
            if let Some(context) = context {
                context.consume(1)?;
            }
            if read_ctx.resolve_live(row_id)? {
                live.push(row_id);
            }
            read_ctx.evict_overlay(row_id);
        }
        Ok(live)
    }

    fn index_predicate_column(&self, kind: IndexKind, column_id: u16) -> Option<u16> {
        let predicate = self.schema.indexes.iter().find_map(|index| {
            (index.kind == kind && index.column_id == column_id)
                .then_some(index.predicate.as_deref())
                .flatten()
        })?;
        let lower = predicate.trim().to_ascii_lowercase();
        let column_name = lower
            .strip_suffix(" is not null")
            .or_else(|| lower.strip_suffix(" is null"))
            .map(str::trim)?;
        self.schema
            .columns
            .iter()
            .find(|column| column.name.eq_ignore_ascii_case(column_name))
            .map(|column| column.id)
    }

    fn index_predicate_value_allows(
        &self,
        kind: IndexKind,
        column_id: u16,
        pred_column: u16,
        value: &Value,
    ) -> bool {
        let Some(predicate) = self.schema.indexes.iter().find_map(|index| {
            (index.kind == kind && index.column_id == column_id)
                .then_some(index.predicate.as_deref())
                .flatten()
        }) else {
            return true;
        };
        let columns = HashMap::from([(pred_column, value)]);
        let pred_name = self
            .schema
            .columns
            .iter()
            .find(|column| column.id == pred_column)
            .map(|column| column.name.to_ascii_lowercase())
            .unwrap_or_default();
        let names = HashMap::from([(pred_name.as_str(), pred_column)]);
        eval_partial_predicate(predicate, &columns, &names)
    }

    fn historical_scan_work_estimate(&self) -> usize {
        let run_rows = self
            .run_refs
            .iter()
            .map(|run| run.row_count as usize)
            .sum::<usize>();
        run_rows.saturating_add(self.live_count as usize).max(1)
    }

    fn charge_ann_vector_work(
        index: &AnnIndex,
        row_count: usize,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<()> {
        if row_count == 0 {
            return Ok(());
        }
        let binary = matches!(
            index.quantization(),
            crate::schema::AnnQuantization::BinarySign
        );
        if let Some(context) = context {
            let per_row = crate::query::work_units(index.dim(), crate::query::FLOAT_WORK_QUANTUM)
                .saturating_mul(if binary { 2 } else { 1 });
            context.consume(row_count.saturating_mul(per_row).max(1))?;
        }
        Ok(())
    }

    /// Score a caller-supplied subset of visible row ids from storage (used by
    /// Z-score fusion completion in `engine/hybrid.rs` on historical/clustered
    /// snapshots).
    fn score_visible_ann_subset(
        &self,
        index: &AnnIndex,
        query: &[f32],
        column_id: u16,
        row_ids: &[RowId],
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<Vec<(RowId, crate::index::AnnDistance)>> {
        if row_ids.is_empty() {
            return Ok(Vec::new());
        }
        Self::charge_ann_vector_work(index, row_ids.len(), context)?;
        let gathered_raw =
            read_ctx.gather_column_for_rids_with_context(row_ids, column_id, context)?;
        crate::trace::QueryTrace::record(|trace| {
            trace.ann_visible_vectors_gathered = trace
                .ann_visible_vectors_gathered
                .saturating_add(gathered_raw.len());
        });
        let mut eligible_vecs = Vec::with_capacity(gathered_raw.len());
        for (row_id, value) in gathered_raw {
            if let Some(meta) = value.generated_embedding_metadata() {
                if !crate::embedding_jobs::embedding_status_is_ann_eligible(meta.status) {
                    continue;
                }
                if index
                    .semantic_identity()
                    .is_some_and(|bound| bound != &meta.semantic_identity)
                {
                    continue;
                }
            }
            if value.as_embedding().is_none() {
                continue;
            }
            if !self.ann_partial_predicate_allows(column_id, row_id, read_ctx, context)? {
                continue;
            }
            eligible_vecs.push((row_id, value));
        }
        self.score_visible_ann_gathered(index, query, eligible_vecs, row_ids.len(), context)
    }

    /// Score a pre-filtered, pre-charged batch of eligible visible embeddings
    /// gathered from storage (callers already charged vector work via
    /// [`Self::charge_ann_vector_work`] and validated partial predicates and
    /// generated-embedding eligibility).
    fn score_visible_ann_gathered(
        &self,
        index: &AnnIndex,
        query: &[f32],
        gathered: Vec<(RowId, Value)>,
        k: usize,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<(RowId, crate::index::AnnDistance)>> {
        if k == 0 || gathered.is_empty() {
            return Ok(Vec::new());
        }
        let binary = matches!(
            index.quantization(),
            crate::schema::AnnQuantization::BinarySign
        );
        let product = matches!(
            index.quantization(),
            crate::schema::AnnQuantization::Product { .. }
        );
        let query_bits = if binary {
            Some(index.quantize(query)?)
        } else {
            None
        };
        let mut scored = Vec::with_capacity(gathered.len());
        for (row_id, value) in gathered {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let Some(vector) = value.as_embedding() else {
                continue;
            };
            let distance = if let Some(query_bits) = query_bits.as_ref() {
                let bits = index.quantize(vector)?;
                let distance = query_bits
                    .iter()
                    .zip(bits.iter())
                    .map(|(left, right)| (left ^ right).count_ones())
                    .sum();
                crate::index::AnnDistance::Hamming(distance)
            } else if product {
                let mut sum = 0.0f32;
                for (left, right) in query.iter().zip(vector.iter()) {
                    let delta = left - right;
                    sum += delta * delta;
                }
                crate::index::AnnDistance::Cosine(sum)
            } else {
                crate::index::AnnDistance::Cosine(crate::index::hnsw::cosine_distance(
                    query, vector,
                ))
            };
            scored.push((row_id, distance));
        }
        scored.sort_by(|left, right| left.1.cmp_rank(&right.1).then_with(|| left.0.cmp(&right.0)));
        scored.truncate(k);
        Ok(scored)
    }

    /// Tombstone `row_id` at `epoch`. When `adjust_live_count` is true the
    /// table's `live_count` is decremented (used on the live write path); during
    /// recovery the manifest is authoritative so the flag is false.
    ///
    /// `live_count` is decremented only when the prior visible version of
    /// `row_id` was a live row. A prior tombstone (either from earlier in this
    /// commit or from a previous commit) means the live-count adjustment has
    /// already happened — the cross-table `Transaction` path can call
    /// `tombstone_row` on the same rid twice in one commit (Delete + the
    /// Put's stale HOT tombstone), and standalone callers can hit the same
    /// rid twice across commits. Without this guard `live_count` drifts
    /// negative (saturating to 0) and `Table::count()` returns a value below
    /// the true live-row count.
    fn tombstone_row(
        &mut self,
        row_id: RowId,
        epoch: Epoch,
        commit_ts: Option<mongreldb_types::hlc::HlcTimestamp>,
        adjust_live_count: bool,
    ) {
        let prev_was_live = if adjust_live_count {
            match self.memtable.get_version(row_id, epoch) {
                Some((_, prev)) => !prev.deleted,
                None => true,
            }
        } else {
            false
        };
        let tombstone = Row {
            row_id,
            committed_epoch: epoch,
            columns: std::collections::HashMap::new(),
            deleted: true,
            commit_ts,
        };
        self.index_bm25_row(&tombstone);
        self.memtable.upsert(tombstone);
        self.pk_by_row.remove(&row_id);
        if prev_was_live {
            self.live_count = self.live_count.saturating_sub(1);
        }
        // Track for fine-grained cache invalidation (c).
        self.pending_delete_rids.insert(row_id.0 as u32);
        // A delete makes the incremental aggregate cache (row-id watermark
        // delta) unsafe — permanently disable it for this table.
        self.had_deletes = true;
        self.agg_cache = Arc::new(HashMap::new());
    }

    /// If `row_id` has a primary-key value and the HOT index currently maps
    /// that PK to this row id, remove the entry. Keeps the PK→RowId mapping
    /// consistent after deletes and before upserts.
    fn remove_hot_for_row(&mut self, row_id: RowId, epoch: Epoch) {
        let Some(pk_col) = self.schema.primary_key() else {
            return;
        };
        // Warm path: a prior delete in this process already paid the
        // reverse-map rebuild below, so it's kept up to date — O(1).
        if self.pk_by_row_complete {
            if let Some(key) = self.pk_by_row.remove(&row_id) {
                if self.hot.get(&key) == Some(row_id) {
                    self.hot.remove(&key);
                }
            }
            return;
        }
        // Cold path (the common case: a short-lived process — CLI,
        // NAPI-per-call — that deletes once and exits): derive the PK
        // straight from the row's own pre-delete version via a targeted
        // get_version lookup (memtable -> mutable_run -> runs, the same
        // page-pruned lookup `Table::get` uses) instead of paying
        // `refresh_pk_by_row_from_hot`'s O(table-size) rebuild for a single
        // delete. `pk_by_row` is deliberately left incomplete here — same
        // "puts leave the reverse map stale" tradeoff, extended to this path.
        //
        // Look up at `epoch - 1`, not `epoch`: on the live-delete call site
        // this delete's own tombstone hasn't landed yet either way, but on
        // the WAL-replay call sites (`recover_apply`, `open_in`) the
        // memtable tombstone for this exact row/epoch is already applied
        // before this runs. Querying `epoch` would see that tombstone
        // (empty columns) and fall through to the full rebuild every time a
        // replayed delete exists; `epoch - 1` is still >= any real prior
        // version's committed_epoch (epochs are unique and monotonic), so it
        // finds the same pre-delete row either way.
        let lookup_epoch = Epoch(epoch.0.saturating_sub(1));
        if self.indexes_complete {
            let pk_val = self
                .memtable
                .get_version(row_id, lookup_epoch)
                .and_then(|(_, r)| r.columns.get(&pk_col.id).cloned())
                .or_else(|| {
                    self.mutable_run
                        .get_version(row_id, lookup_epoch)
                        .filter(|(_, r)| !r.deleted)
                        .and_then(|(_, r)| r.columns.get(&pk_col.id).cloned())
                })
                .or_else(|| {
                    self.run_refs.iter().find_map(|rr| {
                        let mut reader = self.open_reader(rr.run_id).ok()?;
                        let (_, deleted, val) = reader
                            .get_version_column(row_id, lookup_epoch, pk_col.id)
                            .ok()??;
                        if deleted {
                            return None;
                        }
                        val
                    })
                });
            if let Some(pk_val) = pk_val {
                let key = self.index_lookup_key(pk_col.id, &pk_val);
                if self.hot.get(&key) == Some(row_id) {
                    self.hot.remove(&key);
                }
                return;
            }
        }
        // Fallback: full reverse-map rebuild, guaranteed correct. Reached
        // when indexes aren't complete yet, or the row was already gone by
        // the time this ran (e.g. already tombstoned in an overlay ahead of
        // this HOT cleanup, as `rebuild_indexes_from_runs` does).
        self.refresh_pk_by_row_from_hot();
        if let Some(key) = self.pk_by_row.remove(&row_id) {
            if self.hot.get(&key) == Some(row_id) {
                self.hot.remove(&key);
            }
        }
    }

    /// For a batch of rows that share the same commit epoch, decide which rows
    /// win for each primary-key value. Returns the set of "loser" row ids that
    /// must be skipped/overwritten, and a map from PK lookup key to the winning
    /// row id. Rows without a PK value are always winners.
    fn partition_pk_winners(
        &self,
        rows: &[Row],
    ) -> (
        std::collections::HashSet<RowId>,
        std::collections::HashMap<Vec<u8>, RowId>,
    ) {
        let mut losers = std::collections::HashSet::new();
        let Some(pk_col) = self.schema.primary_key() else {
            return (losers, std::collections::HashMap::new());
        };
        let pk_id = pk_col.id;
        let mut winners: std::collections::HashMap<Vec<u8>, RowId> =
            std::collections::HashMap::new();
        for r in rows {
            let Some(pk_val) = r.columns.get(&pk_id) else {
                continue;
            };
            let key = self.index_lookup_key(pk_id, pk_val);
            if let Some(&old_rid) = winners.get(&key) {
                if old_rid != r.row_id {
                    losers.insert(old_rid);
                }
            }
            winners.insert(key, r.row_id);
        }
        (losers, winners)
    }

    fn index_row(&mut self, row: &Row) {
        self.index_bm25_row(row);
        if row.deleted {
            return;
        }
        // Partial index filtering: skip rows that don't match any index's
        // predicate. The predicate is a SQL WHERE clause string evaluated
        // against the row's column values. For now, we support a simple
        // "column_name IS NOT NULL" and "column_name = value" syntax that
        // covers the common partial-index patterns (e.g. WHERE deleted_at
        // IS NULL). More complex predicates require a full expression
        // evaluator in core (future work).
        let any_predicate = self
            .schema
            .indexes
            .iter()
            .any(|idx| idx.predicate.is_some());
        if any_predicate {
            let effective = if self.column_keys.is_empty() {
                None
            } else {
                Some(self.tokenized_for_indexes(row))
            };
            let source = effective.as_ref().unwrap_or(row);
            let columns_map: HashMap<u16, &Value> =
                row.columns.iter().map(|(k, v)| (*k, v)).collect();
            let name_to_id: HashMap<&str, u16> = self
                .schema
                .columns
                .iter()
                .map(|c| (c.name.as_str(), c.id))
                .collect();
            for idx in &self.schema.indexes {
                if let Some(pred) = &idx.predicate {
                    if !eval_partial_predicate(pred, &columns_map, &name_to_id) {
                        if idx.kind == IndexKind::Ann {
                            if let Some(a) = self.ann.get_mut(&idx.column_id) {
                                a.invalidate_row(row.row_id);
                            }
                        }
                        continue; // skip this index for this row
                    }
                }
                // Index the row into this specific index only.
                index_into_single(
                    idx,
                    &self.schema,
                    source,
                    &mut self.hot,
                    &mut self.bitmap,
                    &mut self.ann,
                    &mut self.fm,
                    &mut self.sparse,
                    &mut self.minhash,
                );
            }
            if let Some(pk_col) = self.schema.primary_key() {
                if let Some(pk_val) = source.columns.get(&pk_col.id) {
                    let key = if self.column_keys.is_empty() {
                        pk_val.encode_key()
                    } else {
                        self.index_lookup_key(pk_col.id, pk_val)
                    };
                    self.hot.insert(key, source.row_id);
                }
            }
            return;
        }
        // Plaintext tables index the row as-is; only ENCRYPTED_INDEXABLE
        // columns need the tokenized copy (`tokenized_for_indexes` clones the
        // whole row, which would tax every put on unencrypted tables).
        if self.column_keys.is_empty() {
            index_into(
                &self.schema,
                row,
                &mut self.hot,
                &mut self.bitmap,
                &mut self.ann,
                &mut self.fm,
                &mut self.sparse,
                &mut self.minhash,
            );
            return;
        }
        let effective_row = self.tokenized_for_indexes(row);
        index_into(
            &self.schema,
            &effective_row,
            &mut self.hot,
            &mut self.bitmap,
            &mut self.ann,
            &mut self.fm,
            &mut self.sparse,
            &mut self.minhash,
        );
    }

    /// Produce the row view that indexes should see. For ENCRYPTED_INDEXABLE
    /// equality (HMAC-eq) columns the plaintext value is replaced by its token,
    /// so the bitmap/HOT indexes store tokens. OPE-range columns keep their raw
    /// value (their range index is rebuilt from runs over plaintext). Plaintext
    /// tables return the row unchanged.
    fn tokenized_for_indexes(&self, row: &Row) -> Row {
        if self.column_keys.is_empty() {
            return row.clone();
        }
        {
            use crate::encryption::SCHEME_HMAC_EQ;
            let mut tok = row.clone();
            for (&cid, &(_, scheme)) in &self.column_keys {
                if scheme != SCHEME_HMAC_EQ {
                    continue;
                }
                if let Some(v) = tok.columns.get(&cid).cloned() {
                    if let Some(t) = self.tokenize_value(cid, &v) {
                        tok.columns.insert(cid, t);
                    }
                }
            }
            tok
        }
    }

    /// Group-commit: make all pending writes durable, advance the epoch so they
    /// become visible, and persist the manifest. Dispatches on the WAL sink: a
    /// standalone table fsyncs its private WAL; a mounted table seals into the
    /// shared WAL and defers the fsync to the group-commit coordinator (B1).
    pub fn commit(&mut self) -> Result<Epoch> {
        self.commit_inner(None)
    }

    /// Prepare a pending commit cooperatively, then invoke `before_commit`
    /// immediately before the durable transaction marker is appended.
    #[doc(hidden)]
    pub fn commit_controlled<F>(
        &mut self,
        control: &crate::ExecutionControl,
        mut before_commit: F,
    ) -> Result<Epoch>
    where
        F: FnMut() -> Result<()>,
    {
        self.commit_inner(Some((control, &mut before_commit)))
    }

    fn commit_inner(
        &mut self,
        controlled: Option<(&crate::ExecutionControl, &mut dyn FnMut() -> Result<()>)>,
    ) -> Result<Epoch> {
        self.ensure_writable()?;
        if !self.has_pending_mutations() {
            if self.current_txn_id == 0 && matches!(&self.wal, WalSink::Private(_)) {
                return Err(MongrelError::Full(
                    "standalone transaction id namespace exhausted".into(),
                ));
            }
            return Ok(self.epoch.visible());
        }
        let epoch = self.commit_new_epoch_inner(controlled)?;
        self.compact_ann_deltas();
        Ok(epoch)
    }

    pub(crate) fn compact_ann_deltas(&mut self) {
        let shared = self.is_shared();
        for index in self.ann.values_mut() {
            // Keep full-rebuild backends out of transaction preparation.
            if !shared || index.backend_name() == "hnsw" {
                index.compact_if_needed(false);
            }
        }
    }

    /// Seal a real logical write at a fresh epoch. Bulk-load paths publish
    /// their run directly rather than staging rows in the WAL, so they call
    /// this after proving the input is non-empty.
    fn commit_new_epoch(&mut self) -> Result<Epoch> {
        self.commit_new_epoch_inner(None)
    }

    fn commit_new_epoch_inner(
        &mut self,
        controlled: Option<(&crate::ExecutionControl, &mut dyn FnMut() -> Result<()>)>,
    ) -> Result<Epoch> {
        self.ensure_writable()?;
        if self.is_shared() {
            self.commit_shared(controlled)
        } else {
            self.commit_private(controlled)
        }
    }

    /// Standalone commit: fsync the private WAL under the commit lock.
    fn commit_private(
        &mut self,
        controlled: Option<(&crate::ExecutionControl, &mut dyn FnMut() -> Result<()>)>,
    ) -> Result<Epoch> {
        // Serialize the assign→fsync→publish critical section across all tables
        // sharing the epoch authority so `visible` is published strictly in
        // assigned order (the dual-counter invariant).
        let commit_lock = Arc::clone(&self.commit_lock);
        let _g = commit_lock.lock();
        // Validate the private transaction namespace before allocating an
        // epoch or appending any terminal WAL record.
        let txn_id = self.ensure_txn_id()?;
        if let Some((control, before_commit)) = controlled {
            control.checkpoint()?;
            before_commit()?;
        }
        let new_epoch = self.epoch.bump_assigned();
        let epoch_authority = Arc::clone(&self.epoch);
        let mut epoch_guard = EpochGuard::new(epoch_authority.as_ref(), new_epoch);
        // Seal the staged records under a TxnCommit marker carrying the commit
        // epoch, then a single group fsync. Recovery applies only records whose
        // txn has a durable TxnCommit (uncommitted/torn tails are discarded).
        let wal_result = match &mut self.wal {
            WalSink::Private(w) => w
                .append_txn(
                    txn_id,
                    Op::TxnCommit {
                        epoch: new_epoch.0,
                        added_runs: Vec::new(),
                    },
                )
                .and_then(|_| w.sync()),
            WalSink::Shared(_) => unreachable!("commit_private on a shared sink"),
            WalSink::ReadOnly => Err(MongrelError::ReadOnlyReplica),
        };
        if let Err(error) = wal_result {
            self.durable_commit_failed = true;
            return Err(MongrelError::CommitOutcomeUnknown {
                epoch: new_epoch.0,
                message: error.to_string(),
            });
        }
        // The commit marker is durable. Resolve the assigned epoch even when a
        // live publish/checkpoint step fails, and report the exact outcome.
        if let Some(epoch) = self.pending_truncate.take() {
            self.apply_truncate(epoch);
        }
        self.invalidate_pending_cache();
        let publish_result = self.persist_manifest(new_epoch);
        // Publish through the shared in-order gate so a `Table::commit` can never
        // advance the watermark past an in-flight cross-table transaction's
        // lower assigned epoch whose writes are not yet applied (spec §9.3e).
        self.epoch.publish_in_order(new_epoch);
        epoch_guard.disarm();
        if let Err(error) = publish_result {
            self.durable_commit_failed = true;
            return Err(MongrelError::DurableCommit {
                epoch: new_epoch.0,
                message: error.to_string(),
            });
        }
        self.current_txn_id = txn_id.checked_add(1).unwrap_or(0);
        self.pending_private_mutations = false;
        self.pending_bitmap_preimages.clear();
        self.note_table_epoch(new_epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(new_epoch)
    }

    /// Mounted commit (B1/B2): mirror the cross-table sequencer. Seal a
    /// `TxnCommit` into the shared WAL under the WAL lock (assigning the epoch in
    /// WAL-append order), make it durable via the group-commit coordinator (one
    /// leader fsync for the whole batch), then apply the staged rows at the
    /// assigned epoch and publish in order. Honors the shared poison flag.
    fn commit_shared(
        &mut self,
        controlled: Option<(&crate::ExecutionControl, &mut dyn FnMut() -> Result<()>)>,
    ) -> Result<Epoch> {
        use std::sync::atomic::Ordering;
        let s = match &self.wal {
            WalSink::Shared(s) => s.clone(),
            WalSink::Private(_) => unreachable!("commit_shared on a private sink"),
            WalSink::ReadOnly => return Err(MongrelError::ReadOnlyReplica),
        };
        if s.poisoned.load(Ordering::Relaxed) {
            return Err(MongrelError::Other(
                "database poisoned by fsync error".into(),
            ));
        }
        // Serialize the whole single-table commit critical section (assign →
        // durable → publish) under the shared commit lock so concurrent
        // `Table::commit`s publish strictly in assigned order and each returns
        // only once its epoch is visible (read-your-writes after commit). The
        // fsync still defers to the group-commit coordinator, which can batch a
        // held commit with concurrent cross-table `transaction()` committers.
        let commit_lock = Arc::clone(&self.commit_lock);
        let _g = commit_lock.lock();
        if self
            .pending_ops
            .iter()
            .any(|op| matches!(op, PendingTableOp::Put { .. }))
        {
            match controlled.as_ref() {
                Some((control, _)) => self.prepare_durable_publish_controlled(control)?,
                None => self.prepare_durable_publish()?,
            }
        }
        // Always seal a txn (allocating an id if this span had no writes) so the
        // epoch advances monotonically like the standalone path.
        let txn_id = self.ensure_txn_id()?;
        let mut wal = s.wal.lock();
        if let Some((control, before_commit)) = controlled {
            control.checkpoint()?;
            before_commit()?;
        }
        let new_epoch = self.epoch.bump_assigned();
        let epoch_authority = Arc::clone(&self.epoch);
        let mut epoch_guard = EpochGuard::new(epoch_authority.as_ref(), new_epoch);
        // P0.5: stamp every row version with the database HLC so visibility is
        // HLC-authoritative on the single-table commit path too.
        let commit_ts = s.hlc.now().map_err(|skew| {
            MongrelError::Other(format!(
                "clock skew rejected commit timestamp allocation: {skew}"
            ))
        })?;
        let commit_seq = match wal.append_commit_at(
            txn_id,
            new_epoch,
            &[],
            commit_ts.physical_micros.saturating_mul(1_000),
        ) {
            Ok(commit_seq) => commit_seq,
            Err(error) => {
                s.poisoned.store(true, Ordering::Relaxed);
                s.lifecycle.poison();
                return Err(MongrelError::CommitOutcomeUnknown {
                    epoch: new_epoch.0,
                    message: error.to_string(),
                });
            }
        };
        drop(wal);
        if let Err(error) = s.group.await_durable(&s.wal, commit_seq) {
            s.poisoned.store(true, Ordering::Relaxed);
            s.lifecycle.poison();
            return Err(MongrelError::CommitOutcomeUnknown {
                epoch: new_epoch.0,
                message: error.to_string(),
            });
        }

        // Apply staged state after durability, but never lose the durable
        // outcome if a live apply or manifest checkpoint fails.
        if self.pending_truncate.take().is_some() {
            self.apply_truncate(new_epoch);
        }
        for op in std::mem::take(&mut self.pending_ops) {
            match op {
                PendingTableOp::Put {
                    mut rows,
                    auto_inc_generated,
                } => {
                    if !rows.is_empty() {
                        for r in &mut rows {
                            r.committed_epoch = new_epoch;
                            r.commit_ts = Some(commit_ts);
                        }
                        self.apply_put_rows_inner_prepared(rows, !auto_inc_generated);
                    }
                }
                PendingTableOp::Delete(rid) => {
                    self.apply_delete_at(rid, new_epoch, Some(commit_ts));
                }
            }
        }

        self.invalidate_pending_cache();
        let publish_result = self.persist_manifest(new_epoch);
        self.epoch.publish_in_order(new_epoch);
        epoch_guard.disarm();
        let _ = s.change_wake.send(());
        if let Err(error) = publish_result {
            self.durable_commit_failed = true;
            s.poisoned.store(true, Ordering::Relaxed);
            s.lifecycle.poison();
            return Err(MongrelError::DurableCommit {
                epoch: new_epoch.0,
                message: error.to_string(),
            });
        }
        // Next auto-commit span allocates a fresh shared txn id.
        self.current_txn_id = 0;
        self.note_table_epoch(new_epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(new_epoch)
    }

    /// Commit, then drain the memtable into the mutable-run LSM tier (Phase
    /// 11.1). The tier absorbs flushes in place and only spills to an immutable
    /// `.sr` sorted run once it crosses the spill watermark — coalescing many
    /// small flushes into fewer, larger runs. While the tier holds un-spilled
    /// data the WAL is **not** rotated: the Flush marker / WAL rotation is
    /// deferred until the data is durably in a run, so crash recovery replays
    /// those rows back into the memtable (the tier rebuilds from replay).
    pub fn flush(&mut self) -> Result<Epoch> {
        self.flush_with_outcome().map(|(epoch, _)| epoch)
    }

    /// Flush and report whether this call published pending logical mutations.
    pub fn flush_with_outcome(&mut self) -> Result<(Epoch, bool)> {
        self.flush_with_outcome_inner(None, crate::columnar::Compress::Zstd(3), false)
    }

    /// Cooperatively prepare a flush, entering the commit fence immediately
    /// before its transaction marker can become durable.
    #[doc(hidden)]
    pub fn flush_with_outcome_controlled<F>(
        &mut self,
        control: &crate::ExecutionControl,
        mut before_commit: F,
    ) -> Result<(Epoch, bool)>
    where
        F: FnMut() -> Result<()>,
    {
        self.flush_with_outcome_inner(
            Some((control, &mut before_commit)),
            crate::columnar::Compress::Zstd(3),
            false,
        )
    }

    fn flush_with_outcome_inner(
        &mut self,
        controlled: Option<(&crate::ExecutionControl, &mut dyn FnMut() -> Result<()>)>,
        compression: crate::columnar::Compress,
        defer_index_checkpoint: bool,
    ) -> Result<(Epoch, bool)> {
        match controlled.as_ref() {
            Some((control, _)) => {
                self.ensure_indexes_complete_controlled(control, || true)?;
            }
            None => self.ensure_indexes_complete()?,
        }
        let committed = self.has_pending_mutations();
        let epoch = self.commit_inner(controlled)?;
        let finish: Result<(Epoch, bool)> = (|| {
            let rows = self.memtable.drain_sorted();
            if !rows.is_empty() {
                self.mutable_run.insert_many(rows);
            }
            if self.mutable_run.approx_bytes() >= self.mutable_run_spill_bytes {
                self.spill_mutable_run(epoch, compression)?;
                // The tier is now empty and its data is durably in a run → safe to
                // mark the WAL flushed (and, for a private WAL, rotate to a fresh
                // segment so the flushed records aren't replayed). If either
                // publication step fails after the mutable run was cleared and
                // replaced by a live `RunRef`, poison the table so a subsequent
                // checkpoint cannot reset the WAL around an uncertain manifest.
                let publish_res: Result<()> = (|| {
                    self.mark_flushed(epoch)?;
                    self.persist_manifest(epoch)?;
                    Ok(())
                })();
                if let Err(err) = publish_res {
                    self.poison_after_maintenance_publish_failure();
                    return Err(err);
                }
                if !defer_index_checkpoint {
                    self.build_learned_ranges()?;
                    // Memtable is drained and runs are stable → checkpoint the indexes so
                    // the next open skips the full run scan (Phase 9.1).
                    self.checkpoint_indexes(epoch);
                    // Issue 4: rebuild + publish the run-lookup directory so the
                    // next open fast-paths point lookups. Failure is non-fatal —
                    // the manifest is already durable so the table reopens and
                    // rebuilds the directory lazily.
                    let _ = self.publish_run_lookup_directory();
                }
            }
            // else: data coalesced in the in-memory tier; the WAL still covers it
            // and the manifest epoch was already persisted by `commit`.
            Ok((epoch, committed))
        })();
        let outcome = match finish {
            Err(error) if committed => Err(MongrelError::DurableCommit {
                epoch: epoch.0,
                message: error.to_string(),
            }),
            result => result,
        };
        if outcome.is_ok() {
            // S1C-001: the base changed (the memtable drained into the
            // mutable-run tier and may have spilled to a new run) — publish a
            // fresh immutable view for generation readers. Indexes were
            // ensured complete above, so publishing cannot fail; if it ever
            // did, the previous (still valid) view stays published.
            let _ = self.publish_read_generation();
        }
        outcome
    }

    pub(crate) fn has_pending_mutations(&self) -> bool {
        self.pending_private_mutations
            || !self.pending_ops.is_empty()
            || self.pending_truncate.is_some()
    }

    pub fn has_pending_writes(&self) -> bool {
        self.has_pending_mutations()
    }

    /// Force a full flush to a `.sr` sorted run regardless of the spill
    /// threshold. Temporarily lowers `mutable_run_spill_bytes` to 1 so the
    /// threshold check in [`Self::flush`] always fires. Used by
    /// [`Self::close`] and the Kit's flush-on-close path (§4.4) so a
    /// short-lived process (CLI, one-shot script) leaves all pending writes
    /// durable in a run — keeping WAL segment count bounded across repeated
    /// invocations. Best-effort: errors are propagated but the threshold is
    /// always restored.
    pub fn force_flush(&mut self) -> Result<Epoch> {
        self.force_flush_with_options(CheckpointOptions::default())
    }

    /// Force a full flush to a `.sr` sorted run using the operation-scoped
    /// compression policy in `options`.
    pub fn force_flush_with_options(&mut self, options: CheckpointOptions) -> Result<Epoch> {
        self.force_flush_internal(options, false)
    }

    /// Checkpoint-internal force flush that defers derived-index checkpointing
    /// and run-lookup publication when the caller will immediately compact or
    /// publish them once on the final stable run set.
    pub(crate) fn force_flush_for_checkpoint(
        &mut self,
        options: CheckpointOptions,
        defer_index_checkpoint: bool,
    ) -> Result<Epoch> {
        self.force_flush_internal(options, defer_index_checkpoint)
    }

    fn force_flush_internal(
        &mut self,
        options: CheckpointOptions,
        defer_index_checkpoint: bool,
    ) -> Result<Epoch> {
        let compression = options.compression.resolve_for_flush()?;
        let saved = self.mutable_run_spill_bytes;
        self.mutable_run_spill_bytes = 1;
        let result = self
            .flush_with_outcome_inner(None, compression, defer_index_checkpoint)
            .map(|(epoch, _)| epoch);
        self.mutable_run_spill_bytes = saved;
        result
    }

    /// Best-effort close: force-flush any pending writes to a sorted run so
    /// the WAL segments can be reaped on the next open. Never panics — a
    /// flush error is logged and returned but the threshold is always
    /// restored. Call this as the last action before a short-lived process
    /// exits (CLI, one-shot script). Not needed for the daemon (its
    /// background auto-compactor handles run management). (§4.4)
    pub fn close(&mut self) -> Result<()> {
        if self.memtable_len() > 0 || self.mutable_run_len() > 0 {
            self.force_flush()?;
        }
        // Drain the persistent result cache: best-effort, deadline-bounded
        // shutdown of the background writer. Closing the table should not
        // block forever; ops still queued at the deadline are abandoned
        // (counted on the writer's `result_cache_persist_shutdown_abandoned_total`
        // metric) but the queue lock is released.
        self.result_cache
            .lock()
            .shutdown_persistent_cache(std::time::Duration::from_secs(5));
        Ok(())
    }

    /// Mark `epoch` as flushed: append a `Flush` marker to the WAL, advance
    /// `flushed_epoch`, and — for a private WAL only — rotate to a fresh segment
    /// so the now-durable-in-a-run records are not replayed. A mounted table's
    /// shared WAL is never rotated per-table; recovery skips its already-flushed
    /// records via the manifest `flushed_epoch` gate, and segment GC (B3c) reaps
    /// them once every table has flushed past them.
    /// True when this table has no WAL replay gate to advance (read-only
    /// replica sink). Compaction consults this before advancing
    /// `flushed_epoch`.
    pub(crate) fn wal_is_read_only(&self) -> bool {
        matches!(self.wal, WalSink::ReadOnly)
    }

    /// Move committed memtable rows (committed at or below `epoch`) into the
    /// mutable run, leaving pending, uncommitted rows (which sit at
    /// `pending_epoch = visible + 1`) in the memtable. Compaction calls this
    /// before snapshotting the merge input so publishing can advance the WAL
    /// replay gate without stranding committed rows outside the runs.
    pub(crate) fn drain_committed_memtable_rows(&mut self, epoch: Epoch) {
        if self.memtable_len() == 0 {
            return;
        }
        let rows = self.memtable.drain_sorted();
        let mut pending = Vec::new();
        let mut committed = Vec::new();
        for row in rows {
            if row.committed_epoch > epoch {
                pending.push(row);
            } else {
                committed.push(row);
            }
        }
        if !committed.is_empty() {
            self.mutable_run.insert_many(committed);
        }
        for row in pending {
            self.memtable.upsert(row);
        }
    }

    pub(crate) fn mark_flushed(&mut self, epoch: Epoch) -> Result<()> {
        let op = Op::Flush {
            table_id: self.table_id,
            flushed_epoch: epoch.0,
        };
        match &mut self.wal {
            WalSink::Private(w) => {
                w.append_system(op)?;
                w.sync()?;
            }
            WalSink::Shared(s) => {
                // Informational in the shared log (recovery gates on the manifest
                // `flushed_epoch`); not separately fsynced — the run + manifest
                // are the durability point and the underlying rows were already
                // fsynced at their commit.
                s.wal.lock().append_system(op)?;
            }
            WalSink::ReadOnly => return Err(MongrelError::ReadOnlyReplica),
        }
        self.flushed_epoch = epoch.0;
        if matches!(self.wal, WalSink::Private(_)) {
            self.rotate_wal(epoch)?;
        }
        Ok(())
    }

    /// Spill the mutable-run tier to a new immutable level-0 sorted run. The
    /// caller owns the Flush-marker / WAL-rotation / manifest steps (only valid
    /// once all in-flight data is in runs). No-op when the tier is empty.
    ///
    /// Writes from a non-destructive snapshot and clears `self.mutable_run`
    /// only after the replacement run is durably written and synced, so any
    /// creation, encoding, write, or sync error leaves all committed rows
    /// intact for a retry without reopening.
    fn spill_mutable_run(
        &mut self,
        epoch: Epoch,
        compression: crate::columnar::Compress,
    ) -> Result<()> {
        if self.mutable_run.is_empty() {
            return Ok(());
        }
        let rows = self.mutable_run.snapshot_sorted();
        if rows.is_empty() {
            return Ok(());
        }
        let run_id = self.alloc_run_id()?;
        let path = self.run_path(run_id);
        let mut writer =
            RunWriter::new(&self.schema, run_id as u128, epoch, 0).with_compression(compression);
        if let Some(kek) = &self.kek {
            writer = writer.with_encryption(kek.as_ref(), self.indexable_column_specs());
        }
        crate::catalog::inject_hook("spill.create.before")?;
        let created = self.create_run_file(run_id)?;
        let write_result = match created {
            Some(file) => writer.write_file(file, &rows),
            None => writer.write(&path, &rows),
        };
        let header = match write_result {
            Ok(header) => header,
            Err(err) => {
                // Clean up any partial file best-effort; `self.mutable_run`
                // still holds every committed row so retries stay lossless.
                if let Some(root) = self.runs_root.as_deref() {
                    let _ = root.remove_file(format!("r-{run_id}.sr"));
                } else {
                    let _ = std::fs::remove_file(&path);
                }
                return Err(err);
            }
        };
        let run_max_ts = rows.iter().filter_map(|r| r.commit_ts).max();
        self.mutable_run.clear();
        self.run_refs.push(RunRef {
            run_id: run_id as u128,
            level: 0,
            epoch_created: epoch.0,
            row_count: header.row_count,
        });
        self.record_run_max_commit_ts(run_id as u128, run_max_ts);
        self.refresh_active_run_fingerprint();
        self.run_row_id_ranges
            .insert(run_id as u128, (header.min_row_id, header.max_row_id));
        Ok(())
    }

    /// Tune the mutable-run spill watermark (bytes). A smaller threshold spills
    /// sooner (more, smaller runs — closer to the pre-Phase-11.1 behavior); a
    /// larger one coalesces more flushes in memory.
    pub fn set_mutable_run_spill_bytes(&mut self, bytes: u64) {
        self.mutable_run_spill_bytes = bytes.max(1);
    }

    /// Set the zstd compression level for compaction output (Phase 18.1).
    /// Default 3; higher values give better compression ratio at the cost of
    /// slower compaction.
    pub fn set_compaction_zstd_level(&mut self, level: i32) {
        self.compaction_zstd_level = level;
    }

    /// Set the result-cache byte budget (Phase 19.1 hardening (a)). Entries are
    /// evicted in access-order LRU past this limit. Takes effect immediately
    /// (may evict entries if the new limit is smaller than the current footprint).
    pub fn set_result_cache_max_bytes(&mut self, max_bytes: u64) {
        self.result_cache.lock().set_max_bytes(max_bytes);
    }

    /// Wait for the persistent-cache writer to drain the pending queue, up
    /// to `deadline_ms` milliseconds. Returns the queue depth observed at
    /// the moment of the return (0 if fully drained). Tests use this to
    /// observe on-disk state without sleeping.
    pub fn flush_persistent_cache(&self, deadline_ms: u64) -> u64 {
        self.result_cache
            .lock()
            .flush_persistent_cache(std::time::Duration::from_millis(deadline_ms))
    }

    /// Shut down the persistent-cache writer, draining pending ops until
    /// either the queue is empty or `deadline_ms` milliseconds have passed.
    /// The worker thread is joined on return. Tests and `Database::close`
    /// use this.
    pub fn shutdown_persistent_cache(&mut self, deadline_ms: u64) {
        self.result_cache
            .lock()
            .shutdown_persistent_cache(std::time::Duration::from_millis(deadline_ms));
    }

    /// Test-only: set the minimum cache entry size (approx bytes) below
    /// which the persistent tier is skipped. A value of `0` always
    /// publishes to disk. Used by the REM-002 production tests so small
    /// fixtures can exercise the on-disk path without 4 KiB of data.
    #[doc(hidden)]
    pub fn _set_persist_min_bytes_for_test(&mut self, min: u64) {
        self.result_cache.lock().set_persist_min_bytes(min);
    }

    /// Test seam (REM-D §8.8): when `enabled`, the next
    /// `Table::create` / `Table::open` on **this thread** fails its
    /// persistent-cache worker spawn and marks publication
    /// `Disabled(WorkerSpawnFailed)`. Thread-local, so concurrently running
    /// tests are unaffected. Callers should reset it with
    /// `_force_persistent_worker_spawn_failure_for_test(false)` after use.
    #[doc(hidden)]
    pub fn _force_persistent_worker_spawn_failure_for_test(enabled: bool) {
        PERSISTENT_WORKER_SPAWN_FAILURE.with(|flag| flag.set(enabled));
    }

    /// Explicit administrative flush (REM-D §8.6): synchronously persist the
    /// in-memory cached entry for `q` through the maintenance path
    /// (`persist_entry_synchronously_for_maintenance`), even when the
    /// background writer is unavailable. Returns `true` when an in-memory
    /// entry existed and a frame write was attempted. Never used by the
    /// query path; intended for migration tools and format-parity tests.
    #[doc(hidden)]
    pub fn _persist_cached_entry_synchronously_for_maintenance(
        &mut self,
        q: &crate::query::Query,
    ) -> bool {
        let key = crate::query::canonical_query_key(&q.conditions, None, 0)
            ^ (q.limit.unwrap_or(usize::MAX) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (q.offset as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        let identity = PersistentCacheIdentity {
            table_id: self.table_id(),
            schema_id: self.schema.schema_id,
            logical_generation: self.current_epoch().0,
        };
        let mut cache = self.result_cache.lock();
        let Some(entry) = cache.entries.get(&key).map(|e| e.clone_for_persist()) else {
            return false;
        };
        let entry_generation = cache.allocate_persist_generation(key);
        let context = PersistContext {
            identity,
            key,
            entry_generation,
        };
        cache.persist_entry_synchronously_for_maintenance(context, &entry);
        true
    }

    /// Drop every cached result (used by compaction, schema evolution, and bulk
    /// load — paths that change run layout or data without going through the
    /// fine-grained `pending_*` tracking).
    pub(crate) fn clear_result_cache(&mut self) {
        self.result_cache.lock().clear();
    }

    /// Number of versions currently held in the mutable-run tier.
    pub fn mutable_run_len(&self) -> usize {
        self.mutable_run.len()
    }

    /// Drain every version from the mutable-run tier (ascending `(RowId,
    /// Epoch)` order). Used by compaction to fold the tier into its merge.
    pub(crate) fn drain_mutable_run(&mut self) -> Vec<Row> {
        self.mutable_run.drain_sorted()
    }

    /// Snapshot the mutable-run tier without changing live table state.
    pub(crate) fn snapshot_mutable_run(&self) -> Vec<Row> {
        let mut snapshot = self.mutable_run.clone();
        snapshot.drain_sorted()
    }

    /// Bulk-load: write `batch` directly to a new sorted run, bypassing the WAL
    /// and the memtable entirely (no per-row bincode, no skip-list inserts). The
    /// run + a rotated WAL + the manifest are fsynced once — the fast ingest
    /// path for large analytical and AI loads. All indexes (including ANN,
    /// Sparse, FM, Bitmap, MinHash, LearnedRange, and HOT) are maintained.
    pub fn bulk_load(&mut self, batch: Vec<Vec<(u16, Value)>>) -> Result<Epoch> {
        self.ensure_writable()?;
        if self.is_shared() {
            return Err(MongrelError::InvalidArgument(
                "direct bulk loading on mounted tables requires Database::bulk_load".into(),
            ));
        }
        if self.schema.clustered {
            return Err(MongrelError::InvalidArgument(
                "direct Table::bulk_load is not supported on WITHOUT ROWID clustered tables; use Database::bulk_load or transactions"
                    .into(),
            ));
        }
        if self.has_pending_writes() {
            return Err(MongrelError::Conflict(
                "cannot bulk_load while uncommitted writes are pending; commit or abort first"
                    .into(),
            ));
        }
        let n = batch.len();
        if n == 0 {
            return Ok(self.current_epoch());
        }
        for row in &batch {
            self.schema.validate_embedding_inputs(row, None)?;
            self.schema.validate_values(row)?;
        }
        let use_native_bulk = self.schema.columns.iter().all(|c| {
            matches!(
                c.ty,
                TypeId::Int64
                    | TypeId::TimestampNanos
                    | TypeId::Date64
                    | TypeId::Time64
                    | TypeId::Float64
                    | TypeId::Bool
                    | TypeId::Bytes
                    | TypeId::Enum { .. }
            )
        }) && !self
            .schema
            .indexes
            .iter()
            .any(|idx| idx.predicate.is_some());
        if !use_native_bulk {
            return self.bulk_load_rows(batch);
        }
        // Durably flush any committed memtable or mutable-run rows BEFORE
        // advancing `flushed_epoch` past the bulk load so crash recovery never
        // discards previously committed in-memory rows.
        if !self.memtable.is_empty() || !self.mutable_run.is_empty() {
            self.force_flush()?;
        }
        let epoch = self.commit_new_epoch()?;
        let live_before = self.live_count;
        let eager_index_build = self.index_build_policy == IndexBuildPolicy::Eager
            && !self
                .schema
                .indexes
                .iter()
                .any(|idx| idx.predicate.is_some())
            && self.indexes_complete
            && self.run_refs.is_empty()
            && self.memtable.is_empty()
            && self.mutable_run.is_empty();
        // Phase 14.7: route the legacy Value API through the same parallel
        // encode + typed batch-index path as `bulk_load_columns`. Transpose the
        // row-major sparse batch → column-major typed columns (in parallel),
        // then `write_native` + `index_columns_bulk`, instead of per-row
        // `Row { HashMap }` + `index_into` + the sequential `Value` writer.
        let mut user_columns: Vec<(u16, columnar::NativeColumn)> = {
            use rayon::prelude::*;
            self.schema
                .columns
                .par_iter()
                .map(|cdef| {
                    (
                        cdef.id,
                        columnar::rows_to_native(cdef.ty.clone(), &batch, cdef.id),
                    )
                })
                .collect::<Vec<_>>()
        };
        drop(batch);
        // Enforce NOT NULL constraints and primary-key upsert semantics before
        // any row id is allocated or bytes hit the run file. Losers of a
        // duplicate primary key are dropped from the encoded run entirely so
        // the dedup survives reopen (no ephemeral memtable tombstone).
        self.fill_auto_inc_native_columns(&mut user_columns, n)?;
        self.validate_columns_not_null(&user_columns, n)?;
        let winner_idx = self
            .bulk_pk_winner_indices(&user_columns, n)
            .filter(|idx| idx.len() != n);
        let (write_columns, write_n): (Vec<(u16, columnar::NativeColumn)>, usize) =
            match winner_idx.as_deref() {
                Some(idx) => {
                    let compacted = user_columns
                        .iter()
                        .map(|(id, c)| (*id, c.gather(idx)))
                        .collect();
                    (compacted, idx.len())
                }
                None => (std::mem::take(&mut user_columns), n),
            };
        self.advance_auto_inc_from_native_columns(&write_columns, write_n, live_before)?;
        let first = self.allocator.alloc_range(write_n as u64)?.0;
        for rid in first..first + write_n as u64 {
            self.reservoir.offer(rid);
        }
        let run_id = self.alloc_run_id()?;
        let path = self.run_path(run_id);
        let mut writer = RunWriter::new(&self.schema, run_id as u128, epoch, 0)
            .clean(true)
            .with_lz4()
            .with_native_endian();
        if let Some(kek) = &self.kek {
            writer = writer.with_encryption(kek.as_ref(), self.indexable_column_specs());
        }
        let header = match self.create_run_file(run_id)? {
            Some(file) => writer.write_native_file(file, &write_columns, write_n, first)?,
            None => writer.write_native(&path, &write_columns, write_n, first)?,
        };
        self.run_refs.push(RunRef {
            run_id: run_id as u128,
            level: 0,
            epoch_created: epoch.0,
            row_count: header.row_count,
        });
        self.record_run_max_commit_ts(run_id as u128, None);
        self.refresh_active_run_fingerprint();
        self.run_row_id_ranges
            .insert(run_id as u128, (header.min_row_id, header.max_row_id));
        self.live_count = self.live_count.saturating_add(write_n as u64);
        if eager_index_build {
            let row_ids: Vec<u64> = (first..first + write_n as u64).collect();
            self.index_columns_bulk(&write_columns, &row_ids, epoch);
            self.indexes_complete = true;
            self.build_learned_ranges()?;
        } else {
            self.indexes_complete = false;
        }
        self.mark_flushed(epoch)?;
        self.persist_manifest(epoch)?;
        if eager_index_build {
            self.checkpoint_indexes(epoch);
        }
        self.clear_result_cache();
        self.note_table_epoch(epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
        let _ = self.publish_run_lookup_directory();
        if eager_index_build {
            let _ = self.publish_read_generation();
        }
        Ok(epoch)
    }

    /// General bulk-load path for schemas with non-native columns (e.g.
    /// `TypeId::Embedding` with ANN indexes, `Decimal128`, `Uuid`, etc.) or
    /// partial index predicates. Writes a clean compressed `.sr` directly
    /// (bypassing per-row WAL and memtable) and builds all secondary indexes
    /// including ANN, Sparse, FM, Bitmap, MinHash, LearnedRange, and HOT.
    fn bulk_load_rows(&mut self, mut batch: Vec<Vec<(u16, Value)>>) -> Result<Epoch> {
        let mut prepared = Vec::with_capacity(batch.len());
        for mut cols in batch.drain(..) {
            self.fill_auto_inc(&mut cols)?;
            self.apply_defaults(&mut cols)?;
            self.schema.validate_values(&cols)?;
            prepared.push(cols);
        }
        // Resolve within-batch primary-key winners (last writer wins).
        let winners: Vec<Vec<(u16, Value)>> = if let Some(pk_col) = self.schema.primary_key() {
            let pk_id = pk_col.id;
            let mut last_pos: HashMap<Vec<u8>, usize> = HashMap::with_capacity(prepared.len());
            for (idx, cols) in prepared.iter().enumerate() {
                if let Some((_, val)) = cols.iter().find(|(id, _)| *id == pk_id) {
                    let key = self.index_lookup_key(pk_id, val);
                    last_pos.insert(key, idx);
                }
            }
            if last_pos.len() == prepared.len() {
                prepared
            } else {
                let mut keep: Vec<usize> = last_pos.into_values().collect();
                keep.sort_unstable();
                let mut slots: Vec<Option<Vec<(u16, Value)>>> =
                    prepared.into_iter().map(Some).collect();
                keep.into_iter().filter_map(|i| slots[i].take()).collect()
            }
        } else {
            prepared
        };
        let write_n = winners.len();
        if !self.memtable.is_empty() || !self.mutable_run.is_empty() {
            self.force_flush()?;
        }
        let epoch = self.commit_new_epoch()?;
        let eager_index_build = self.index_build_policy == IndexBuildPolicy::Eager
            && self.indexes_complete
            && self.run_refs.is_empty()
            && self.memtable.is_empty()
            && self.mutable_run.is_empty();
        let first = self.allocator.alloc_range(write_n as u64)?.0;
        let mut rows = Vec::with_capacity(write_n);
        for (i, cols) in winners.into_iter().enumerate() {
            let rid = RowId(first + i as u64);
            self.reservoir.offer(rid.0);
            let mut row = Row::new(rid, epoch);
            for (cid, val) in cols {
                row.columns.insert(cid, val);
            }
            rows.push(row);
        }
        let run_id = self.alloc_run_id()?;
        let path = self.run_path(run_id);
        let mut writer = RunWriter::new(&self.schema, run_id as u128, epoch, 0).clean(true);
        if let Some(kek) = &self.kek {
            writer = writer.with_encryption(kek.as_ref(), self.indexable_column_specs());
        }
        let header = match self.create_run_file(run_id)? {
            Some(file) => writer.write_file(file, &rows)?,
            None => writer.write(&path, &rows)?,
        };
        self.run_refs.push(RunRef {
            run_id: run_id as u128,
            level: 0,
            epoch_created: epoch.0,
            row_count: header.row_count,
        });
        self.record_run_max_commit_ts(
            run_id as u128,
            rows.iter().filter_map(|r| r.commit_ts).max(),
        );
        self.refresh_active_run_fingerprint();
        self.run_row_id_ranges
            .insert(run_id as u128, (header.min_row_id, header.max_row_id));
        self.live_count = self.live_count.saturating_add(write_n as u64);
        if eager_index_build {
            if let Some(pk_col) = self.schema.primary_key() {
                let pk_id = pk_col.id;
                for row in &rows {
                    if let Some(val) = row.columns.get(&pk_id) {
                        let key = self.index_lookup_key(pk_id, val);
                        self.insert_hot_pk(key, row.row_id);
                    }
                }
            } else {
                for row in &rows {
                    self.hot
                        .insert(row.row_id.0.to_be_bytes().to_vec(), row.row_id);
                }
            }
            for row in &rows {
                self.index_row(row);
            }
            self.indexes_complete = true;
            self.build_learned_ranges()?;
        } else {
            self.indexes_complete = false;
        }
        self.mark_flushed(epoch)?;
        self.persist_manifest(epoch)?;
        if eager_index_build {
            self.checkpoint_indexes(epoch);
        }
        self.clear_result_cache();
        self.note_table_epoch(epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
        let _ = self.publish_run_lookup_directory();
        if eager_index_build {
            let _ = self.publish_read_generation();
        }
        Ok(epoch)
    }

    /// Rotate the private WAL to a fresh segment. Only valid for a standalone
    /// table — a mounted table never rotates the shared WAL per-table.
    fn rotate_wal(&mut self, epoch: Epoch) -> Result<()> {
        let segment = next_wal_segment(&self.dir.join(WAL_DIR))?;
        let cipher = self.wal_dek.as_ref().map(|dk| make_cipher(dk));
        // The segment number (from the filename) namespaces nonces under the
        // constant WAL DEK — pass it through to the writer.
        let segment_no = segment
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("seg-"))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let mut wal = Wal::create_with_cipher(segment, epoch, cipher, segment_no)?;
        wal.set_sync_byte_threshold(self.sync_byte_threshold);
        wal.sync()?;
        self.wal = WalSink::Private(wal);
        Ok(())
    }

    /// Fine-grained result-cache invalidation (hardening (c)): drop only
    /// entries whose footprint intersects a deleted RowId or whose
    /// condition-columns intersect a mutated column, then clear the pending
    /// sets. Called by `commit` and the cross-table transaction path.
    pub(crate) fn invalidate_pending_cache(&mut self) {
        self.result_cache
            .lock()
            .invalidate(&self.pending_delete_rids, &self.pending_put_cols);
        self.pending_delete_rids.clear();
        self.pending_put_cols.clear();
    }

    pub(crate) fn persist_manifest(&self, epoch: Epoch) -> Result<()> {
        let mut m = Manifest::new(self.table_id, self.schema.schema_id);
        m.current_epoch = epoch.0;
        m.next_row_id = self.allocator.current().0;
        m.runs = self.run_refs.clone();
        m.live_count = self.live_count;
        m.global_idx_epoch = self.global_idx_epoch;
        m.flushed_epoch = self.flushed_epoch;
        m.retiring = self.retiring.clone();
        // Persist the authoritative counter only when seeded; otherwise write 0
        // so the next open still scans `max(PK)` on first use (an unseeded
        // lower bound from WAL replay is not safe to trust across a flush).
        m.auto_inc_next = match self.auto_inc {
            Some(ai) if ai.seeded => ai.next,
            _ => 0,
        };
        m.ttl = self.ttl;
        let meta_dek = self.manifest_meta_dek();
        match self._root_guard.as_deref() {
            Some(root) => manifest::write_durable(root, &mut m, meta_dek.as_ref())?,
            None => manifest::write_atomic(&self.dir, &mut m, meta_dek.as_ref())?,
        }
        Ok(())
    }

    /// Rebuild the row-to-run lookup directory from the active run set and
    /// publish it as a sharded checkpoint in `_runs/`. Failure is non-fatal:
    /// the manifest is the authoritative source, the next open falls back to
    /// the range-scan path, and a subsequent flush rebuilds + republishes.
    /// Returns the resulting directory state so callers can keep the
    /// in-memory state in sync.
    pub(crate) fn publish_run_lookup_directory(&mut self) -> Result<()> {
        // Fire the `manifest.publication` fault hook so tests can simulate a
        // crash after the manifest is durable but before the directory
        // checkpoint lands.
        mongreldb_fault::inject("manifest.publication")
            .map_err(|e| MongrelError::Other(format!("manifest.publication fault: {e}")))?;
        let active_runs = self.run_refs.clone();
        let schema_id = self.schema.schema_id;
        let index_generation = self.global_idx_epoch;
        let run_generation = active_runs.len() as u64;
        let fingerprint = crate::run_lookup::compute_fingerprint(
            &active_runs.iter().map(|r| r.run_id).collect::<Vec<_>>(),
            schema_id,
            index_generation,
            run_generation,
            crate::run_lookup::DIRECTORY_FORMAT_VERSION,
        );
        self.active_run_fingerprint = fingerprint;
        let dir = match crate::run_lookup::RunLookupDirectory::rebuild_from_runs(&active_runs, self)
        {
            Ok(d) => d,
            Err(error) => {
                // Failure to rebuild is non-fatal: the manifest is durable
                // and the next open will retry.
                self.run_lookup.complete = false;
                self.lookup_metrics
                    .directory_incomplete
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return Err(error);
            }
        };
        // Stamp the fingerprint on the in-memory directory before publishing
        // so the on-disk shards carry the exact value the open path will
        // compare against.
        let mut dir = dir;
        dir.set_fingerprint(fingerprint);
        let runs_dir = match self.runs_root.as_deref() {
            Some(root) => match root.io_path() {
                Ok(p) => p,
                Err(_) => self.dir.join(RUNS_DIR),
            },
            None => self.dir.join(RUNS_DIR),
        };
        // Best-effort fault hook so tests can intercept the temp-write + rename
        // boundary.
        mongreldb_fault::inject("directory.temp_write")
            .map_err(|e| MongrelError::Other(format!("directory.temp_write fault: {e}")))?;
        let publish =
            dir.write_checkpoint_sharded(&runs_dir, crate::run_lookup::DEFAULT_SHARD_BYTES);
        mongreldb_fault::inject("directory.sync")
            .map_err(|e| MongrelError::Other(format!("directory.sync fault: {e}")))?;
        mongreldb_fault::inject("directory.rename")
            .map_err(|e| MongrelError::Other(format!("directory.rename fault: {e}")))?;
        if let Err(error) = publish {
            // The manifest is still durable; mark the directory incomplete
            // and let the next open rebuild lazily.
            self.run_lookup = RunLookupState {
                directory: None,
                fingerprint,
                complete: false,
            };
            self.lookup_metrics
                .directory_incomplete
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.lookup_metrics
                .directory_lookup_fallback
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Err(error.into());
        }
        self.run_lookup = RunLookupState {
            directory: Some(std::sync::Arc::new(dir)),
            fingerprint,
            complete: true,
        };
        Ok(())
    }

    pub(crate) fn plan_recovered_metadata(&mut self) -> Result<RecoveryMetadataPlan> {
        // `live_count` tracks logical tombstones, not wall-clock TTL expiry.
        // A complete hot index already has one entry per live row. Scanning
        // `visible_rows` here re-decoded every payload on open, including
        // tables that were just checkpointed. Fall back to that scan when
        // recovery left rows in the overlay, the index is incomplete, or the
        // hot entry count disagrees with the manifest. Agreement means the
        // checkpoint wrote both from the same state, so open does not rescan.
        let hot_count = u64::try_from(self.hot.len())
            .map_err(|_| MongrelError::Full("table live-row count exceeds u64".into()))?;
        let live_count = if self.indexes_complete
            && self.memtable.is_empty()
            && self.mutable_run.is_empty()
            && hot_count == self.live_count
        {
            hot_count
        } else {
            let rows = self.visible_rows_at_time(Snapshot::unbounded(), i64::MIN)?;
            u64::try_from(rows.len())
                .map_err(|_| MongrelError::Full("table live-row count exceeds u64".into()))?
        };
        let auto_inc = match self.auto_inc {
            Some(mut state) => {
                let maximum = self.scan_max_int64(state.column_id)?;
                let after_maximum = maximum.checked_add(1).ok_or_else(|| {
                    MongrelError::Full("AUTO_INCREMENT namespace exhausted".into())
                })?;
                state.next = state.next.max(after_maximum).max(1);
                state.seeded = true;
                Some(state)
            }
            None => None,
        };
        Ok(RecoveryMetadataPlan {
            live_count,
            auto_inc,
            changed: live_count != self.live_count
                || auto_inc.is_some_and(|planned| {
                    self.auto_inc.is_none_or(|current| {
                        current.next != planned.next || current.seeded != planned.seeded
                    })
                }),
        })
    }

    pub(crate) fn apply_recovered_metadata(
        &mut self,
        plan: RecoveryMetadataPlan,
        epoch: Epoch,
    ) -> Result<()> {
        if !plan.changed {
            return Ok(());
        }
        self.live_count = plan.live_count;
        self.auto_inc = plan.auto_inc;
        self.persist_manifest(epoch)
    }

    /// Checkpoint the in-memory secondary indexes to `_idx/global.idx` and stamp
    /// the manifest's `global_idx_epoch` (Phase 9.1). Call after the runs are
    /// stable and the memtable is drained (flush/bulk-load/compact) so the
    /// checkpoint exactly matches the run data; subsequent [`Table::open`] loads it
    /// directly instead of scanning every run.
    pub(crate) fn checkpoint_indexes(&mut self, epoch: Epoch) {
        // Never persist an incomplete index set (e.g. after bulk_load_columns,
        // which bypasses per-row indexing) or one containing uncommitted
        // mutations (`V8_FLAG_BITMAP_CURRENT_ONLY` promises committed-winner
        // membership on reopen) — reopen rebuilds from the durable runs.
        if !self.indexes_complete || self.has_pending_mutations() {
            return;
        }
        if self.reused_nonclustered_row_ids {
            // A non-clustered table with reused RowIds can hold stale postings
            // in append-only secondary indexes (FM, Sparse, MinHash). Rebuild
            // cleanly to single-winner-per-RowId before checkpointing when no
            // external pin requires historical postings; otherwise skip the
            // checkpoint so reopen rebuilds cleanly.
            if !self.active_pin_epochs_for_rebuild().is_empty() {
                return;
            }
            if self.rebuild_indexes_from_runs().is_err() {
                return;
            }
        }
        // The reopen replay gate is the manifest's `flushed_epoch`: every
        // commit past it is re-applied (and re-indexed) from the WAL on open.
        // The live index maps also cover committed-but-unflushed rows
        // (memtable / mutable-run content), so a checkpoint stamped past
        // `flushed_epoch` would make replay double-index those rows (Sparse
        // dot-product scores double-count; ANN graphs gain duplicate nodes).
        // Only persist an image whose content is fully behind the gate.
        if epoch.0 > self.flushed_epoch {
            return;
        }
        // FND-006: a fired fault behaves like a failed checkpoint — the write
        // is best-effort and the next open simply rebuilds from the runs.
        if crate::catalog::inject_hook("index.publish.before").is_err() {
            return;
        }
        if self.idx_root.is_none() {
            if let Some(root) = self._root_guard.as_ref() {
                let Ok(idx_root) = root.create_directory_all_pinned(global_idx::IDX_DIR) else {
                    return;
                };
                self.idx_root = Some(Arc::new(idx_root));
            }
        }
        let snap = global_idx::IndexSnapshot {
            hot: &self.hot,
            bitmap: &self.bitmap,
            ann: &self.ann,
            fm: &self.fm,
            sparse: &self.sparse,
            minhash: &self.minhash,
            learned_range: &self.learned_range,
        };
        // Best-effort: a failed checkpoint just means the next open rebuilds.
        let idx_dek = self.idx_dek();
        let written = match self.idx_root.as_deref() {
            Some(root) => global_idx::write_atomic_root_with_bm25(
                root,
                self.table_id,
                self.schema.schema_id,
                epoch.0,
                snap,
                &self.bm25,
                idx_dek.as_deref(),
            ),
            None => global_idx::write_atomic_with_schema_and_bm25(
                &self.dir,
                self.table_id,
                self.schema.schema_id,
                epoch.0,
                snap,
                &self.bm25,
                idx_dek.as_deref(),
            ),
        };
        if written.is_ok() {
            self.global_idx_epoch = epoch.0;
            self.checkpoint_format_needs_upgrade = false;
            self.refresh_active_run_fingerprint();
            let _ = self.persist_manifest(epoch);
            // FND-006: the index generation is published.
            let _ = crate::catalog::inject_hook("index.publish.after");
        }
    }

    /// Drop any on-disk index checkpoint so the next open rebuilds from runs
    /// (used when the live indexes are known stale, e.g. compaction to empty).
    pub(crate) fn invalidate_index_checkpoint(&mut self) {
        self.global_idx_epoch = 0;
        self.checkpoint_format_needs_upgrade = false;
        self.refresh_active_run_fingerprint();
        if let Some(root) = self.idx_root.as_deref() {
            let _ = root.remove_file(global_idx::IDX_FILENAME);
        } else {
            global_idx::remove(&self.dir);
        }
        let _ = self.persist_manifest(self.epoch.visible());
    }

    /// Prepare for replacing every run without publishing a second manifest.
    /// The caller persists the replacement topology after this returns.  An
    /// older checkpoint may remain on disk if deletion fails, but a manifest
    /// with `global_idx_epoch = 0` will never endorse it on reopen.
    pub(crate) fn prepare_indexes_for_run_replacement(&mut self) {
        self.indexes_complete = false;
        self.global_idx_epoch = 0;
        self.checkpoint_format_needs_upgrade = false;
        self.refresh_active_run_fingerprint();
        if let Some(root) = self.idx_root.as_deref() {
            let _ = root.remove_file(global_idx::IDX_FILENAME);
        } else {
            global_idx::remove(&self.dir);
        }
    }

    pub(crate) fn finish_indexes_for_run_replacement(&mut self) {
        self.indexes_complete = true;
    }

    /// A maintenance operation changed live run topology and could not prove
    /// the matching manifest publication.  Fail closed until recovery rebuilds
    /// one coherent view from durable state.  Mounted tables also poison their
    /// owning database so GC, DDL, and transactions cannot continue around the
    /// uncertain topology.
    pub(crate) fn poison_after_maintenance_publish_failure(&mut self) {
        self.durable_commit_failed = true;
        if let WalSink::Shared(shared) = &self.wal {
            shared
                .poisoned
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Invalidate a stale handle after DOCTOR has durably dropped its catalog
    /// entry. Other tables remain usable, but this handle must never append new
    /// writes for the quarantined table id.
    pub(crate) fn mark_unavailable_after_quarantine(&mut self) {
        self.durable_commit_failed = true;
    }

    /// Read the row at `row_id` visible to `snapshot`, merging the newest
    /// version across the memtable, mutable-run tier, and all sorted runs.
    ///
    /// In-memory tiers use full-[`Snapshot`] HLC visibility (P0.5-T3). Sorted
    /// runs restore optional [`crate::sorted_run::SYS_COMMIT_TS`] when present
    /// and fall back to epoch-only for legacy runs; candidates are filtered
    /// with [`Snapshot::observes_row`] so HLC-stamped versions never win under
    /// an epoch-only pin.
    ///
    /// When the run-lookup directory is complete, the read path consults it
    /// to open only the runs whose locators may contain a visible version for
    /// this `row_id`. The existing range-scan path stays the safety net when
    /// the directory is missing or stale.
    ///
    /// REM-004: the directory consultation returns one of three explicit
    /// decisions ([`crate::run_lookup::DirectoryLookupDecision`]):
    ///
    /// - [`CompleteMiss`](crate::run_lookup::DirectoryLookupDecision::CompleteMiss) —
    ///   authoritative "no immutable run hosts this row"; open zero readers.
    /// - [`Candidates`](crate::run_lookup::DirectoryLookupDecision::Candidates) —
    ///   walk locators with the conservative filter plus a safe early-stop
    ///   proof ([`crate::run_lookup::RunLocator::can_contain_version_newer_than`]).
    /// - [`UnavailableOrStale`](crate::run_lookup::DirectoryLookupDecision::UnavailableOrStale) —
    ///   fall back to the existing per-run range filter.
    pub fn get(&self, row_id: RowId, snapshot: Snapshot) -> Option<Row> {
        let mut best: Option<Row> = None;
        // `consider` is a free function (not a closure) so the caller can
        // also inspect `best` between iterations without colliding borrows.
        fn consider(best: &mut Option<Row>, row: Row, snapshot: Snapshot) {
            if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                return;
            }
            if best.as_ref().is_none_or(|current| {
                Snapshot::version_is_newer(
                    row.committed_epoch,
                    row.commit_ts,
                    current.committed_epoch,
                    current.commit_ts,
                )
            }) {
                *best = Some(row);
            }
        }
        if let Some((_, row)) = self.memtable.get_version_at(row_id, snapshot) {
            consider(&mut best, row, snapshot);
        }
        if let Some((_, row)) = self.mutable_run.get_version_at(row_id, snapshot) {
            consider(&mut best, row, snapshot);
        }
        // Decide which runs to open. The directory is consulted only when it
        // is marked complete AND the active run set is non-empty; otherwise
        // we fall back to the per-run range filter below.
        let decision = if self.run_lookup.complete {
            // Defensive: verify the in-memory directory's fingerprint against
            // the active fingerprint refreshed whenever the topology changes.
            if self.run_lookup.fingerprint == self.active_run_fingerprint {
                match self.run_lookup.directory.as_ref() {
                    Some(dir) => dir.decide(row_id),
                    None => crate::run_lookup::DirectoryLookupDecision::UnavailableOrStale,
                }
            } else {
                self.lookup_metrics
                    .directory_lookup_fallback
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::run_lookup::DirectoryLookupDecision::UnavailableOrStale
            }
        } else {
            self.lookup_metrics
                .directory_lookup_fallback
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::run_lookup::DirectoryLookupDecision::UnavailableOrStale
        };
        match decision {
            crate::run_lookup::DirectoryLookupDecision::CompleteMiss => {
                // REM-004: a complete directory miss is authoritative — the
                // memtable + mutable-run tiers have already been searched,
                // so no immutable run can host a visible version. Skip the
                // range scan and return whatever the in-memory tiers said.
                self.lookup_metrics
                    .directory_lookup_hit
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.lookup_metrics
                    .directory_complete_miss_total
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            crate::run_lookup::DirectoryLookupDecision::Candidates(list) => {
                // Snapshot-aware candidate ordering (REM-B §6.13): an
                // HLC-authoritative snapshot considers fully stamped
                // locators by newest possible visible HLC first; an
                // epoch-only snapshot stays epoch-first. Ordering is a
                // performance hint only — early-stop correctness never
                // depends on it.
                let mut locators = std::borrow::Cow::Borrowed(list.locators.as_slice());
                if locators.len() > 1 {
                    locators.to_mut().sort_by(|a, b| {
                        if snapshot.uses_hlc_authority() {
                            b.max_hlc
                                .cmp(&a.max_hlc)
                                .then_with(|| b.max_epoch.cmp(&a.max_epoch))
                        } else {
                            b.max_epoch
                                .cmp(&a.max_epoch)
                                .then_with(|| b.max_hlc.cmp(&a.max_hlc))
                        }
                    });
                }
                // Apply the conservative snapshot filter and the safe
                // early-stop proof — locators that provably cannot contain a
                // visible version, or whose maximum visible version is
                // provably ≤ the current winner, are skipped. The remainder
                // is opened in newest-first order.
                let mut opened: std::collections::HashSet<u128> = std::collections::HashSet::new();
                let mut early_stopped: u64 = 0;
                for locator in locators.iter() {
                    // REM-004 early-stop: once we have a winner, skip
                    // locators that provably cannot beat it.
                    let stamp = best
                        .as_ref()
                        .map(|current| crate::run_lookup::VersionStamp {
                            epoch: current.committed_epoch,
                            hlc: current.commit_ts,
                        });
                    if let Some(s) = stamp {
                        if !locator.can_contain_version_newer_than(s, snapshot) {
                            early_stopped += 1;
                            continue;
                        }
                    }
                    if locator.is_impossible_for(snapshot) {
                        continue;
                    }
                    if locators.len() > 1 && !opened.insert(locator.run_id) {
                        continue;
                    }
                    self.lookup_metrics
                        .directory_run_readers_opened
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    self.lookup_metrics
                        .get_run_opened
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Ok(Ok(Some((_, row)))) = self.with_run_reader(locator.run_id, |reader| {
                        reader.get_version_at(row_id, snapshot)
                    }) else {
                        continue;
                    };
                    consider(&mut best, row, snapshot);
                }
                if early_stopped > 0 {
                    self.lookup_metrics
                        .directory_early_stop_total
                        .fetch_add(early_stopped, std::sync::atomic::Ordering::Relaxed);
                }
                self.lookup_metrics
                    .directory_lookup_hit
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            crate::run_lookup::DirectoryLookupDecision::UnavailableOrStale => {
                // Exact directory miss OR no directory: range-scan fallback.
                for rr in &self.run_refs {
                    // Skip runs whose RowId range cannot contain this key
                    // (populated from run headers on open/spill). Missing
                    // range falls through.
                    if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                        if row_id.0 < min_rid || row_id.0 > max_rid {
                            self.lookup_metrics
                                .get_run_skipped
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            continue;
                        }
                    }
                    self.lookup_metrics
                        .get_run_opened
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Ok(Ok(Some((_, row)))) = self.with_run_reader(rr.run_id, |reader| {
                        reader.get_version_at(row_id, snapshot)
                    }) else {
                        continue;
                    };
                    consider(&mut best, row, snapshot);
                }
            }
        }
        let now_nanos = unix_nanos_now();
        match best {
            Some(r) if r.deleted || self.row_expired_at(&r, now_nanos) => None,
            Some(r) => Some(r),
            None => None,
        }
    }

    /// All rows visible at `snapshot` (newest version per `RowId`, tombstones
    /// dropped), merged across the memtable, the mutable-run tier, and all
    /// runs. Ascending `RowId`.
    pub fn visible_rows(&self, snapshot: Snapshot) -> Result<Vec<Row>> {
        self.visible_rows_at_time(snapshot, unix_nanos_now())
    }

    /// Materialize visible rows with cooperative checkpoints while merging
    /// page-bounded, already ordered tier cursors.
    #[doc(hidden)]
    pub fn visible_rows_controlled(
        &self,
        snapshot: Snapshot,
        control: &crate::ExecutionControl,
    ) -> Result<Vec<Row>> {
        let mut out = Vec::new();
        self.for_each_visible_row_controlled(snapshot, control, |row| {
            out.push(row);
            Ok(())
        })?;
        Ok(out)
    }

    /// Visit visible rows in row-id order with a k-way merge over ordered tier
    /// cursors. No full-table merge map or row-id sort is constructed.
    #[doc(hidden)]
    pub fn for_each_visible_row_controlled<F>(
        &self,
        snapshot: Snapshot,
        control: &crate::ExecutionControl,
        mut visit: F,
    ) -> Result<()>
    where
        F: FnMut(Row) -> Result<()>,
    {
        // TODO §3: trace metrics for the controlled-scan path. The fields are
        // populated on the streaming path; today (memory_from_map +
        // into_visible_version_cursor) the buffer is still bounded, so the
        // counts are the right shape even if some are zero on this impl.
        // `versions_examined` is incremented inside the visitor closure so
        // cancellation is observed within the bounded buffer.
        let setup_start = std::time::Instant::now();
        let mut versions_examined: u64 = 0;
        let mut rows_emitted: u64 = 0;
        let mut checkpoints: u64 = 0;
        let mut first_row_recorded = false;
        let mut sources: Vec<ControlledVisibleSource<'_>> =
            Vec::with_capacity(self.run_refs.len() + 2);
        control.checkpoint()?;
        checkpoints += 1;
        // Hot-tier sources use borrowing cursors: only the current version
        // group is retained, so setup does not scale with the live row count.
        if !self.memtable.is_empty() {
            sources.push(ControlledVisibleSource::memtable_cursor(
                self.memtable.newest_visible_iter(&snapshot),
            ));
        }
        control.checkpoint()?;
        checkpoints += 1;
        if !self.mutable_run.is_empty() {
            sources.push(ControlledVisibleSource::mutable_run_cursor(
                self.mutable_run.newest_visible_iter(&snapshot),
            ));
        }
        for run in &self.run_refs {
            control.checkpoint()?;
            checkpoints += 1;
            let reader = self.open_reader(run.run_id)?;
            sources.push(ControlledVisibleSource::run(
                reader.into_visible_version_cursor_at(snapshot)?,
            ));
        }
        // Time-to-first-row includes source construction; setup_us captures
        // the construction cost separately.
        let first_row_start = setup_start;
        let _setup_us = setup_start.elapsed().as_micros() as u64;
        let now_nanos = unix_nanos_now();
        let mut first_row_us: u64 = 0;
        let result = merge_controlled_visible_sources(
            &mut sources,
            control,
            |row| self.row_expired_at(row, now_nanos),
            |row| {
                if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                    return Ok(());
                }
                versions_examined += 1;
                if !first_row_recorded {
                    first_row_us = first_row_start.elapsed().as_micros() as u64;
                    first_row_recorded = true;
                }
                rows_emitted += 1;
                visit(row)
            },
        );
        let time_to_first_row_us = if first_row_recorded { first_row_us } else { 0 };
        crate::trace::QueryTrace::record(|t| {
            t.controlled_scan_versions_examined = t
                .controlled_scan_versions_examined
                .saturating_add(versions_examined as usize);
            t.controlled_scan_rows_emitted = t
                .controlled_scan_rows_emitted
                .saturating_add(rows_emitted as usize);
            t.controlled_scan_checkpoints = t
                .controlled_scan_checkpoints
                .saturating_add(checkpoints as usize);
            t.controlled_scan_time_to_first_row_us = t
                .controlled_scan_time_to_first_row_us
                .saturating_add(time_to_first_row_us);
            t.controlled_scan_setup_time_us =
                t.controlled_scan_setup_time_us.saturating_add(_setup_us);
        });
        result
    }

    #[doc(hidden)]
    /// Projection-aware counterpart of [`Self::visible_rows_at_time`] used by
    /// RLS evaluation so cache misses decode only policy-referenced (+ TTL)
    /// columns instead of materializing unrelated wide columns.
    pub(crate) fn visible_rows_projected_at_time(
        &self,
        snapshot: Snapshot,
        now_nanos: i64,
        columns: &[u16],
    ) -> Result<Vec<Row>> {
        let mut needed: Vec<u16> = columns.to_vec();
        if let Some(policy) = self.ttl {
            if !needed.contains(&policy.column_id) {
                needed.push(policy.column_id);
            }
        }
        needed.sort_unstable();
        needed.dedup();
        let mut best: HashMap<u64, Row> = HashMap::new();
        let mut fold = |row: Row| {
            if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                return;
            }
            best.entry(row.row_id.0)
                .and_modify(|existing| {
                    if Snapshot::version_is_newer(
                        row.committed_epoch,
                        row.commit_ts,
                        existing.committed_epoch,
                        existing.commit_ts,
                    ) {
                        *existing = row.clone();
                    }
                })
                .or_insert(row);
        };
        self.for_each_newest_overlay_row_at(snapshot, |row| {
            fold(Self::project_row_owned(row, Some(&needed)));
            Ok(())
        })?;
        for rr in &self.run_refs {
            let mut reader = self.open_reader(rr.run_id)?;
            for row in reader.visible_versions_columns_at(snapshot, Some(&needed))? {
                fold(row);
            }
        }
        let mut out: Vec<Row> = best
            .into_values()
            .filter_map(|r| {
                if r.deleted || self.row_expired_at(&r, now_nanos) {
                    None
                } else {
                    Some(r)
                }
            })
            .collect();
        out.sort_by_key(|r| r.row_id);
        Ok(out)
    }

    pub fn visible_rows_at_time(&self, snapshot: Snapshot, now_nanos: i64) -> Result<Vec<Row>> {
        let mut best: HashMap<u64, Row> = HashMap::new();
        let mut fold = |row: Row| {
            if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                return;
            }
            best.entry(row.row_id.0)
                .and_modify(|existing| {
                    if Snapshot::version_is_newer(
                        row.committed_epoch,
                        row.commit_ts,
                        existing.committed_epoch,
                        existing.commit_ts,
                    ) {
                        *existing = row.clone();
                    }
                })
                .or_insert(row);
        };
        for row in self.memtable.visible_versions_at(snapshot) {
            fold(row);
        }
        for row in self.mutable_run.visible_versions_at(snapshot) {
            fold(row);
        }
        for rr in &self.run_refs {
            let mut reader = self.open_reader(rr.run_id)?;
            // P0.5-T3: optional SYS_COMMIT_TS restored when present on the run.
            for row in reader.visible_versions_at(snapshot)? {
                fold(row);
            }
        }
        let mut out: Vec<Row> = best
            .into_values()
            .filter_map(|r| {
                if r.deleted || self.row_expired_at(&r, now_nanos) {
                    None
                } else {
                    Some(r)
                }
            })
            .collect();
        out.sort_by_key(|r| r.row_id);
        Ok(out)
    }

    /// Visible data as columns (column_id → values) rather than rows — the
    /// vectorized scan path. Fast path: when the memtable is empty and there is
    /// exactly one run (the common post-flush analytical case), it computes the
    /// visible index set once and gathers each column, with **no per-row
    /// `HashMap`/`Row` materialization**. Falls back to [`Self::visible_rows`]
    /// pivoted to columns when the memtable is live or runs overlap.
    pub fn visible_columns(&self, snapshot: Snapshot) -> Result<Vec<(u16, Vec<Value>)>> {
        if self.ttl.is_none()
            && self.memtable.is_empty()
            && self.mutable_run.is_empty()
            && self.run_refs.len() == 1
        {
            let rr = self.run_refs[0].clone();
            let mut reader = self.open_reader(rr.run_id)?;
            let idxs = reader.visible_indices_at(snapshot)?;
            let mut cols = Vec::with_capacity(self.schema.columns.len());
            for cdef in &self.schema.columns {
                cols.push((cdef.id, reader.gather_column(cdef.id, &idxs)?));
            }
            return Ok(cols);
        }
        // Fallback: row merge, then pivot to columns.
        let rows = self.visible_rows(snapshot)?;
        let mut cols: Vec<(u16, Vec<Value>)> = self
            .schema
            .columns
            .iter()
            .map(|c| (c.id, Vec::with_capacity(rows.len())))
            .collect();
        for r in &rows {
            for (cid, vec) in cols.iter_mut() {
                vec.push(r.columns.get(cid).cloned().unwrap_or(Value::Null));
            }
        }
        Ok(cols)
    }

    /// Resolve a primary-key value to a row id (latest version).
    pub fn lookup_pk(&self, key: &[u8]) -> Option<RowId> {
        let row_id = self.hot.get(key)?;
        if self.ttl.is_none() || self.get(row_id, Snapshot::unbounded()).is_some() {
            Some(row_id)
        } else {
            None
        }
    }

    /// Snapshot of lookup + result-cache counters. Point-in-time copy suitable
    /// for `/metrics` exposition or test assertions. Cache counts come from the
    /// [`ResultCache`] mutex; HOT counts come from the in-table atomics.
    pub fn lookup_metrics_snapshot(&self) -> LookupMetricsSnapshot {
        let mut snap = self.lookup_metrics.snapshot();
        let cache = self.result_cache.lock();
        let (mem, disk, miss, write_us) = cache.cache_counters();
        snap.result_cache_memory_hit = mem;
        snap.result_cache_disk_hit = disk;
        snap.result_cache_miss = miss;
        snap.result_cache_persistent_write_us = write_us;
        // REM-D §8.7: publication-availability counters live on the cache.
        let (unavailable, skipped, spawn_failures, worker_shutdowns) = cache.publication_counters();
        snap.result_cache_persist_unavailable_total = unavailable;
        snap.result_cache_persist_skipped_total = skipped;
        snap.result_cache_worker_spawn_failures_total = spawn_failures;
        snap.result_cache_worker_shutdown_total = worker_shutdowns;
        // Merge the writer's persist counters so tests and observability
        // surfaces see the full picture.
        if let Some(writer_snap) = cache.persist_snapshot() {
            snap.result_cache_persist_enqueued_total =
                writer_snap.result_cache_persist_enqueued_total;
            snap.result_cache_persist_coalesced_total =
                writer_snap.result_cache_persist_coalesced_total;
            snap.result_cache_persist_dropped_store_total =
                writer_snap.result_cache_persist_dropped_store_total;
            snap.result_cache_persist_remove_total = writer_snap.result_cache_persist_remove_total;
            snap.result_cache_persist_stale_store_skipped_total =
                writer_snap.result_cache_persist_stale_store_skipped_total;
            snap.result_cache_persist_errors_total = writer_snap.result_cache_persist_errors_total;
            snap.result_cache_persist_shutdown_abandoned_total =
                writer_snap.result_cache_persist_shutdown_abandoned_total;
            snap.result_cache_persist_queue_depth = writer_snap.result_cache_persist_queue_depth;
        }
        snap
    }

    /// Run a conjunctive query over the shared row-id space: each condition
    /// yields a candidate row-id set, the sets are intersected, and the
    /// survivors are materialized at the current snapshot. This is the AI-native
    /// "compose primitives" surface (`semsearch ∩ fm_contains ∩ cat_in`).
    pub fn query(&mut self, q: &crate::query::Query) -> Result<Vec<Row>> {
        self.query_at_with_allowed(q, self.snapshot(), None)
    }

    /// Run a native conjunctive query with cooperative cancellation through
    /// index resolution, scans, filtering, and row materialization.
    pub fn query_controlled(
        &mut self,
        q: &crate::query::Query,
        control: &crate::ExecutionControl,
    ) -> Result<Vec<Row>> {
        self.query_at_with_allowed_controlled(q, self.snapshot(), None, control)
    }

    /// Execute a conjunctive query at one snapshot, applying authorization
    /// before ranked ANN, Sparse, and MinHash top-k selection.
    pub fn query_at_with_allowed(
        &mut self,
        q: &crate::query::Query,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<Row>> {
        self.query_at_with_allowed_after(q, snapshot, allowed, None)
    }

    #[doc(hidden)]
    pub fn query_at_with_allowed_controlled(
        &mut self,
        q: &crate::query::Query,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        control: &crate::ExecutionControl,
    ) -> Result<Vec<Row>> {
        self.query_at_with_allowed_projected_controlled(q, snapshot, allowed, None, control)
    }

    #[doc(hidden)]
    pub fn query_at_with_allowed_projected_controlled(
        &mut self,
        q: &crate::query::Query,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        projection: Option<&[u16]>,
        control: &crate::ExecutionControl,
    ) -> Result<Vec<Row>> {
        self.require_select()?;
        self.query_at_with_allowed_projected_controlled_authorized(
            q, snapshot, allowed, projection, control,
        )
    }

    pub(crate) fn query_at_with_allowed_projected_controlled_authorized(
        &mut self,
        q: &crate::query::Query,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        projection: Option<&[u16]>,
        control: &crate::ExecutionControl,
    ) -> Result<Vec<Row>> {
        self.ensure_indexes_complete_controlled(control, || true)?;
        self.validate_native_query(q)?;
        self.query_conditions_projected_at(
            &q.conditions,
            snapshot,
            allowed,
            q.limit,
            q.offset,
            None,
            unix_nanos_now(),
            projection,
            Some(control),
        )
    }

    #[doc(hidden)]
    pub fn query_at_with_allowed_after(
        &mut self,
        q: &crate::query::Query,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        after_row_id: Option<RowId>,
    ) -> Result<Vec<Row>> {
        self.query_at_with_allowed_after_at_time(
            q,
            snapshot,
            allowed,
            after_row_id,
            unix_nanos_now(),
        )
    }

    #[doc(hidden)]
    pub fn query_at_with_allowed_after_at_time(
        &mut self,
        q: &crate::query::Query,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        after_row_id: Option<RowId>,
        query_time_nanos: i64,
    ) -> Result<Vec<Row>> {
        self.require_select()?;
        self.ensure_indexes_complete()?;
        self.validate_native_query(q)?;
        self.query_conditions_at(
            &q.conditions,
            snapshot,
            allowed,
            q.limit,
            q.offset,
            after_row_id,
            query_time_nanos,
            None,
        )
    }

    fn validate_native_query(&self, q: &crate::query::Query) -> Result<()> {
        if q.conditions.len() > crate::query::MAX_HARD_CONDITIONS {
            return Err(MongrelError::InvalidArgument(format!(
                "query exceeds {} conditions",
                crate::query::MAX_HARD_CONDITIONS
            )));
        }
        if let Some(limit) = q.limit {
            if limit == 0 || limit > crate::query::MAX_FINAL_LIMIT {
                return Err(MongrelError::InvalidArgument(format!(
                    "query limit must be between 1 and {}",
                    crate::query::MAX_FINAL_LIMIT
                )));
            }
        }
        if q.offset > crate::query::MAX_QUERY_OFFSET {
            return Err(MongrelError::InvalidArgument(format!(
                "query offset exceeds {}",
                crate::query::MAX_QUERY_OFFSET
            )));
        }
        Ok(())
    }

    /// Unbounded internal SQL join helper. Public request surfaces must use
    /// [`Self::query_at_with_allowed`] and its result ceiling.
    #[doc(hidden)]
    pub fn query_all_at(
        &mut self,
        conditions: &[crate::query::Condition],
        snapshot: Snapshot,
    ) -> Result<Vec<Row>> {
        self.require_select()?;
        self.ensure_indexes_complete()?;
        if conditions.len() > crate::query::MAX_HARD_CONDITIONS {
            return Err(MongrelError::InvalidArgument(format!(
                "query exceeds {} conditions",
                crate::query::MAX_HARD_CONDITIONS
            )));
        }
        self.query_conditions_at(
            conditions,
            snapshot,
            None,
            None,
            0,
            None,
            unix_nanos_now(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn query_conditions_at(
        &self,
        conditions: &[crate::query::Condition],
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        limit: Option<usize>,
        offset: usize,
        after_row_id: Option<RowId>,
        query_time_nanos: i64,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Vec<Row>> {
        self.query_conditions_projected_at(
            conditions,
            snapshot,
            allowed,
            limit,
            offset,
            after_row_id,
            query_time_nanos,
            None,
            control,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn query_conditions_projected_at(
        &self,
        conditions: &[crate::query::Condition],
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        limit: Option<usize>,
        offset: usize,
        after_row_id: Option<RowId>,
        query_time_nanos: i64,
        projection: Option<&[u16]>,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Vec<Row>> {
        control
            .map(crate::ExecutionControl::checkpoint)
            .transpose()?;
        crate::trace::QueryTrace::record(|t| {
            t.run_count = self.run_refs.len();
            t.memtable_rows = self.memtable.len();
            t.mutable_run_rows = self.mutable_run.len();
        });
        // A conjunction with no predicates matches every visible row (the
        // documented "Empty ⇒ all rows" contract); `intersect_sets` of zero
        // sets would otherwise wrongly yield the empty set.
        if conditions.is_empty() {
            crate::trace::QueryTrace::record(|t| {
                t.scan_mode = crate::trace::ScanMode::Materialized;
                t.row_materialized = true;
            });
            let mut rows = match control {
                Some(control) => self.visible_rows_controlled(snapshot, control)?,
                None => self.visible_rows_at_time(snapshot, query_time_nanos)?,
            };
            if let Some(allowed) = allowed {
                let mut filtered = Vec::with_capacity(rows.len());
                for (index, row) in rows.into_iter().enumerate() {
                    if index & 255 == 0 {
                        control
                            .map(crate::ExecutionControl::checkpoint)
                            .transpose()?;
                    }
                    if allowed.contains(&row.row_id) {
                        filtered.push(row);
                    }
                }
                rows = filtered;
            }
            if let Some(after_row_id) = after_row_id {
                rows.retain(|row| row.row_id > after_row_id);
            }
            rows.drain(..offset.min(rows.len()));
            if let Some(limit) = limit {
                rows.truncate(limit);
            }
            return Ok(rows);
        }
        crate::trace::QueryTrace::record(|t| {
            t.conditions_pushed = conditions.len();
            t.scan_mode = crate::trace::ScanMode::Materialized;
            t.row_materialized = true;
        });
        // §5.5: resolve conditions CHEAP-FIRST and early-exit the moment a
        // condition yields an empty survivor set. Previously every condition
        // (including an expensive range/FM page scan) was resolved before
        // `intersect_many` noticed an empty set; now a selective bitmap/PK that
        // eliminates all rows short-circuits the rest. Correctness is unchanged
        // (intersection with an empty set is empty either way).
        use crate::query::Condition;
        for condition in conditions {
            self.validate_condition(condition)?;
        }
        let (ranked, mut ordered): (Vec<_>, Vec<_>) = conditions
            .iter()
            .partition(|c| matches!(c, Condition::Ann { .. } | Condition::SparseMatch { .. }));
        ordered.sort_by_key(|c| condition_cost_rank(c));
        let mut sets = Vec::with_capacity(ordered.len());
        let mut narrow_ctx: Option<SearchReadContext<'_>> = None;
        let can_narrow = !self.pending_private_mutations && self.pending_delete_rids.is_empty();
        for c in ordered {
            if let Some(control) = control {
                control.checkpoint()?;
            }
            if can_narrow && !sets.is_empty() && self.is_narrow_filterable_condition(c) {
                let mut cur = RowIdSet::intersect_many(std::mem::take(&mut sets));
                if let Some(allowed) = allowed {
                    cur = RowIdSet::from_unsorted(
                        cur.into_sorted_vec()
                            .into_iter()
                            .filter(|rid| allowed.contains(&RowId(*rid)))
                            .collect(),
                    );
                }
                if cur.is_empty() {
                    return Ok(Vec::new());
                }
                if self.should_narrow_filter_condition(c, cur.len(), snapshot, None)? {
                    let read_ctx = narrow_ctx.get_or_insert_with(|| {
                        SearchReadContext::new(self, snapshot, query_time_nanos)
                    });
                    self.filter_rids_by_narrow_condition(&mut cur, c, read_ctx, None, control)?;
                    if cur.is_empty() {
                        return Ok(Vec::new());
                    }
                    sets.push(cur);
                    continue;
                }
                sets.push(cur);
            }
            let set = self.resolve_condition_at(c, snapshot, allowed, query_time_nanos, None)?;
            if set.is_empty() {
                return Ok(Vec::new());
            }
            sets.push(set);
        }
        // Each ranked predicate sees the same authorized, prefiltered universe.
        let scope = if !ranked.is_empty() && !sets.is_empty() {
            Some(
                RowIdSet::intersect_many(std::mem::take(&mut sets))
                    .into_sorted_vec()
                    .into_iter()
                    .map(RowId)
                    .filter(|id| allowed.is_none_or(|ids| ids.contains(id)))
                    .collect(),
            )
        } else {
            None
        };
        let ranked_scope = scope.as_ref().or(allowed);
        for c in ranked {
            if matches!(c, Condition::Ann { .. })
                && ranked_scope.is_some_and(|ids: &HashSet<RowId>| {
                    ids.len() > crate::query::MAX_RAW_INDEX_CANDIDATES
                })
                && self.table_snapshot_is_historical(snapshot, None)?
            {
                return Err(MongrelError::InvalidArgument(
                    "historical ANN prefilter exceeds the candidate limit".into(),
                ));
            }
            sets.push(self.resolve_condition_at(
                c,
                snapshot,
                ranked_scope,
                query_time_nanos,
                None,
            )?);
        }
        let mut rids = RowIdSet::intersect_many(sets).into_sorted_vec();
        if let Some(allowed) = allowed {
            rids.retain(|row_id| allowed.contains(&RowId(*row_id)));
        }
        if let Some(after_row_id) = after_row_id {
            let first = rids.partition_point(|row_id| *row_id <= after_row_id.0);
            rids.drain(..first);
        }
        control
            .map(crate::ExecutionControl::checkpoint)
            .transpose()?;
        // Limit and offset apply to visible rows. Current bitmap membership can
        // still contain tombstones and TTL-expired rows, so truncating candidate
        // ids first can hide later live matches.
        if limit.is_none() && offset == 0 {
            return self.rows_for_rids_projected_at_time(
                &rids,
                snapshot,
                query_time_nanos,
                projection,
                control,
            );
        }
        let mut visible = Vec::new();
        let mut skipped = 0usize;
        for chunk in rids.chunks(256) {
            let rows = self.rows_for_rids_projected_at_time(
                chunk,
                snapshot,
                query_time_nanos,
                projection,
                control,
            )?;
            for row in rows {
                if skipped < offset {
                    skipped += 1;
                    continue;
                }
                visible.push(row);
                if limit.is_some_and(|limit| visible.len() == limit) {
                    return Ok(visible);
                }
            }
        }
        Ok(visible)
    }

    /// Return an index's ordered candidates without discarding scores.
    pub fn retrieve(
        &mut self,
        retriever: &crate::query::Retriever,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.retrieve_with_allowed(retriever, None)
    }

    pub fn retrieve_at(
        &mut self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.retrieve_at_with_allowed(retriever, snapshot, allowed)
    }

    /// Scored retrieval restricted to caller-authorized row IDs. Core MVCC,
    /// tombstone, and TTL eligibility is always applied before ranking.
    pub fn retrieve_with_allowed(
        &mut self,
        retriever: &crate::query::Retriever,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.retrieve_at_with_allowed(retriever, self.snapshot(), allowed)
    }

    pub fn retrieve_at_with_allowed(
        &mut self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.retrieve_at_with_allowed_and_context(retriever, snapshot, allowed, None)
    }

    pub fn retrieve_at_with_allowed_and_context(
        &mut self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.require_select()?;
        self.ensure_indexes_complete()?;
        self.validate_retriever(retriever)?;
        self.retrieve_filtered(retriever, snapshot, None, allowed, None, context)
    }

    pub fn retrieve_at_with_candidate_authorization_and_context(
        &mut self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.require_select()?;
        self.ensure_indexes_complete()?;
        self.retrieve_at_with_candidate_authorization_on_generation(
            retriever,
            snapshot,
            authorization,
            context,
        )
    }

    #[doc(hidden)]
    pub fn retrieve_at_with_candidate_authorization_on_generation(
        &self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.require_select()?;
        self.retrieve_at_authorized_on_generation(retriever, snapshot, authorization, context)
    }

    /// Retrieval after `Database::authorized_search_attempt` has verified
    /// column-level `Select` grants (including `Permission::SelectColumns`)
    /// and built any RLS `CandidateAuthorization`.
    pub(crate) fn retrieve_at_authorized_on_generation(
        &self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.validate_retriever(retriever)?;
        self.retrieve_filtered(retriever, snapshot, None, None, authorization, context)
    }

    /// ANN retrieval after the caller has already verified model identity.
    /// Used by [`crate::Database::retrieve_text_for_principal`].
    pub(crate) fn retrieve_at_verified_model_identity(
        &self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        self.require_select()?;
        self.validate_retriever_with_identity_gate(retriever, false)?;
        self.retrieve_filtered(retriever, snapshot, None, None, authorization, context)
    }

    fn reject_raw_ann_if_model_bound(&self, column_id: u16) -> Result<()> {
        let Some(column) = self
            .schema
            .columns
            .iter()
            .find(|column| column.id == column_id)
        else {
            return Ok(());
        };
        if matches!(
            column.embedding_source,
            Some(crate::EmbeddingSource::GeneratedSparse { .. })
        ) {
            return Err(MongrelError::InvalidArgument(
                "raw sparse queries on managed columns require LearnedSparse instead".into(),
            ));
        }
        if column
            .embedding_source
            .as_ref()
            .is_some_and(crate::embedding::EmbeddingSource::requires_model_identity)
        {
            return Err(MongrelError::EmbeddingIdentity(
                crate::embedding::EmbeddingError::RawQueryRejected { column_id },
            ));
        }
        Ok(())
    }

    fn index_bm25_row(&mut self, row: &Row) {
        if self.bm25.is_empty() {
            return;
        }
        for definition in self
            .schema
            .indexes
            .iter()
            .filter(|i| i.kind == IndexKind::Bm25)
        {
            if let Some(index) = self.bm25.get_mut(&definition.column_id) {
                index_bm25_version(index, definition, &self.schema, row);
            }
        }
    }

    fn build_bm25_index(
        &self,
        definition: &IndexDef,
        mut checkpoint: impl FnMut() -> Result<()>,
    ) -> Result<Bm25Index> {
        let mut index =
            Bm25Index::with_options(definition.options.bm25.clone().unwrap_or_default());
        let mut add = |rows: Vec<Row>| -> Result<()> {
            for (i, row) in rows.into_iter().enumerate() {
                if i % 256 == 0 {
                    checkpoint()?;
                }
                index_bm25_version(&mut index, definition, &self.schema, &row);
            }
            Ok(())
        };
        // Read every retained version, including tombstones, in physical write order.
        for run in &self.run_refs {
            let mut reader = self.open_reader(run.run_id)?;
            let positions: Vec<_> = (0..reader.row_count()).collect();
            let columns = [definition.column_id];
            let projection = definition.predicate.is_none().then_some(columns.as_slice());
            if reader.has_mmap() {
                add(reader.materialize_batch_columns(&positions, projection)?)?;
            } else {
                add(positions
                    .into_iter()
                    .map(|i| reader.materialize(i))
                    .collect::<Result<_>>()?)?;
            }
        }
        add(self.mutable_run.snapshot_sorted())?;
        add(self.memtable.snapshot_sorted())?;
        Ok(index)
    }

    fn build_all_bm25_indexes(
        &self,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<HashMap<u16, Bm25Index>> {
        let mut built = HashMap::new();
        for definition in self
            .schema
            .indexes
            .iter()
            .filter(|i| i.kind == IndexKind::Bm25)
        {
            let index = self.build_bm25_index(definition, || {
                if let Some(control) = control {
                    control.checkpoint()?;
                }
                Ok(())
            })?;
            built.insert(definition.column_id, index);
        }
        Ok(built)
    }

    pub(crate) fn rebuild_bm25(&mut self, control: Option<&crate::ExecutionControl>) -> Result<()> {
        let built = self.build_all_bm25_indexes(control)?;
        for (cid, index) in built {
            self.bm25.insert(cid, index);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn retrieve_bm25(
        &self,
        column_id: u16,
        query: &str,
        k: usize,
        snapshot: Snapshot,
        hard_filter: Option<&RowIdSet>,
        allowed: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<Vec<(RowId, crate::query::RetrieverScore)>> {
        let Some(index) = self.bm25.get(&column_id) else {
            return Ok(Vec::new());
        };
        let visible = if self.ttl.is_some() {
            Some(
                self.snapshot_visible_row_ids(snapshot, context)?
                    .into_iter()
                    .collect(),
            )
        } else {
            None
        };
        let at = if self.has_pending_mutations()
            || self.table_snapshot_is_historical(snapshot, context)?
        {
            snapshot
        } else {
            Snapshot::unbounded()
        };
        let ranked = index.rank(
            query,
            at,
            visible.as_ref(),
            |id| {
                hard_filter.is_none_or(|filter| filter.contains(id.0))
                    && allowed.is_none_or(|ids| ids.contains(&id))
            },
            context,
        )?;
        let mut hits = Vec::new();
        'candidates: for chunk in ranked.chunks(k.clamp(32, 256)) {
            let ids: Vec<_> = chunk.iter().map(|&(id, _)| id).collect();
            let eligible = self.eligible_and_authorized_candidate_ids_with_ctx(
                &ids,
                column_id,
                snapshot,
                candidate_authorization,
                context,
                read_ctx,
            )?;
            for &(id, score) in chunk {
                if eligible.contains(&id) {
                    hits.push((id, crate::query::RetrieverScore::Bm25(score)));
                    if hits.len() == k {
                        break 'candidates;
                    }
                }
            }
        }
        if let Some(buffer) = &mut read_ctx.completion {
            *buffer = ranked;
        }
        Ok(hits)
    }

    fn validate_retriever(&self, retriever: &crate::query::Retriever) -> Result<()> {
        self.validate_retriever_with_identity_gate(retriever, true)
    }

    fn validate_retriever_with_identity_gate(
        &self,
        retriever: &crate::query::Retriever,
        enforce_model_identity: bool,
    ) -> Result<()> {
        use crate::query::{Retriever, MAX_RETRIEVER_K, MAX_SET_MEMBERS, MAX_SPARSE_TERMS};
        let (column_id, k) = match retriever {
            Retriever::LearnedSparse {
                column_id,
                query,
                k,
            } => {
                self.sparse_source(*column_id)?;
                if query.trim().is_empty()
                    || query.len() > crate::embedding::DEFAULT_MAX_EMBEDDING_TEXT_BYTES
                {
                    return Err(MongrelError::InvalidArgument(
                        "invalid learned sparse query length".into(),
                    ));
                }
                (*column_id, *k)
            }
            Retriever::Ann {
                column_id,
                query,
                k,
            } => {
                if enforce_model_identity {
                    self.reject_raw_ann_if_model_bound(*column_id)?;
                }
                let index = self.ann.get(column_id).ok_or_else(|| {
                    MongrelError::InvalidArgument(format!("column {column_id} has no ANN index"))
                })?;
                if query.len() != index.dim() {
                    return Err(MongrelError::InvalidArgument(format!(
                        "ANN query dimension must be {}, got {}",
                        index.dim(),
                        query.len()
                    )));
                }
                if query.iter().any(|value| !value.is_finite()) {
                    return Err(MongrelError::InvalidArgument(
                        "ANN query values must be finite".into(),
                    ));
                }
                (*column_id, *k)
            }
            Retriever::Sparse {
                column_id,
                query,
                k,
            } => {
                self.reject_raw_ann_if_model_bound(*column_id)?;
                if !self.sparse.contains_key(column_id) {
                    return Err(MongrelError::InvalidArgument(format!(
                        "column {column_id} has no Sparse index"
                    )));
                }
                if query.is_empty() || query.iter().any(|(_, weight)| !weight.is_finite()) {
                    return Err(MongrelError::InvalidArgument(
                        "Sparse query must be non-empty with finite weights".into(),
                    ));
                }
                if query.len() > MAX_SPARSE_TERMS {
                    return Err(MongrelError::InvalidArgument(format!(
                        "Sparse query exceeds {MAX_SPARSE_TERMS} terms"
                    )));
                }
                (*column_id, *k)
            }
            Retriever::MinHash {
                column_id,
                members,
                k,
            } => {
                if !self.minhash.contains_key(column_id) {
                    return Err(MongrelError::InvalidArgument(format!(
                        "column {column_id} has no MinHash index"
                    )));
                }
                if members.is_empty() {
                    return Err(MongrelError::InvalidArgument(
                        "MinHash members must not be empty".into(),
                    ));
                }
                if members.len() > MAX_SET_MEMBERS {
                    return Err(MongrelError::InvalidArgument(format!(
                        "MinHash query exceeds {MAX_SET_MEMBERS} members"
                    )));
                }
                let mut total_bytes = 0usize;
                for member in members {
                    let bytes = member.encoded_len();
                    if bytes > crate::query::MAX_SET_MEMBER_BYTES {
                        return Err(MongrelError::InvalidArgument(format!(
                            "MinHash member exceeds {} bytes",
                            crate::query::MAX_SET_MEMBER_BYTES
                        )));
                    }
                    total_bytes = total_bytes.checked_add(bytes).ok_or_else(|| {
                        MongrelError::InvalidArgument("MinHash input size overflow".into())
                    })?;
                }
                if total_bytes > crate::query::MAX_SET_INPUT_BYTES {
                    return Err(MongrelError::InvalidArgument(format!(
                        "MinHash input exceeds {} bytes",
                        crate::query::MAX_SET_INPUT_BYTES
                    )));
                }
                (*column_id, *k)
            }
            Retriever::Bm25 {
                column_id,
                query,
                k,
            } => {
                if !self.bm25.contains_key(column_id) {
                    return Err(MongrelError::InvalidArgument(format!(
                        "column {column_id} has no BM25 index"
                    )));
                }
                if query.trim().is_empty() {
                    return Err(MongrelError::InvalidArgument(
                        "BM25 query must not be empty".into(),
                    ));
                }
                (*column_id, *k)
            }
        };
        if k == 0 {
            return Err(MongrelError::InvalidArgument(
                "retriever k must be > 0".into(),
            ));
        }
        if k > MAX_RETRIEVER_K {
            return Err(MongrelError::InvalidArgument(format!(
                "retriever k exceeds {MAX_RETRIEVER_K}"
            )));
        }
        debug_assert!(self
            .schema
            .columns
            .iter()
            .any(|column| column.id == column_id));
        Ok(())
    }

    fn validate_condition(&self, condition: &crate::query::Condition) -> Result<()> {
        use crate::query::Condition;
        match condition {
            Condition::Ann {
                column_id,
                query,
                k,
            } => self.validate_retriever(&crate::query::Retriever::Ann {
                column_id: *column_id,
                query: query.clone(),
                k: *k,
            }),
            Condition::SparseMatch {
                column_id,
                query,
                k,
            } => self.validate_retriever(&crate::query::Retriever::Sparse {
                column_id: *column_id,
                query: query.clone(),
                k: *k,
            }),
            Condition::MinHashSimilar {
                column_id,
                query,
                k,
            } => {
                if !self.minhash.contains_key(column_id) {
                    return Err(MongrelError::InvalidArgument(format!(
                        "column {column_id} has no MinHash index"
                    )));
                }
                if query.is_empty() || *k == 0 {
                    return Err(MongrelError::InvalidArgument(
                        "MinHash query must be non-empty and k must be > 0".into(),
                    ));
                }
                if query.len() > crate::query::MAX_SET_MEMBERS || *k > crate::query::MAX_RETRIEVER_K
                {
                    return Err(MongrelError::InvalidArgument(format!(
                        "MinHash query must have <= {} members and k <= {}",
                        crate::query::MAX_SET_MEMBERS,
                        crate::query::MAX_RETRIEVER_K
                    )));
                }
                Ok(())
            }
            Condition::BitmapIn { values, .. } if values.len() > crate::query::MAX_SET_MEMBERS => {
                Err(MongrelError::InvalidArgument(format!(
                    "bitmap IN exceeds {} values",
                    crate::query::MAX_SET_MEMBERS
                )))
            }
            Condition::FmContainsAll { patterns, .. }
                if patterns.len() > crate::query::MAX_HARD_CONDITIONS =>
            {
                Err(MongrelError::InvalidArgument(format!(
                    "FM query exceeds {} patterns",
                    crate::query::MAX_HARD_CONDITIONS
                )))
            }
            _ => Ok(()),
        }
    }

    fn retrieve_filtered(
        &self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        hard_filter: Option<&RowIdSet>,
        allowed: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        if let crate::query::Retriever::Sparse { column_id, .. } = retriever {
            self.reject_raw_ann_if_model_bound(*column_id)?;
        }
        let query_now = context.map_or_else(unix_nanos_now, |context| context.query_time_nanos());
        let mut read_ctx = SearchReadContext::new(self, snapshot, query_now);
        self.retrieve_filtered_with_ctx(
            retriever,
            snapshot,
            hard_filter,
            allowed,
            candidate_authorization,
            context,
            &mut read_ctx,
        )
    }

    fn ann_distance_to_retriever_score(
        dist: crate::index::AnnDistance,
    ) -> crate::query::RetrieverScore {
        match dist {
            crate::index::AnnDistance::Hamming(d) => {
                crate::query::RetrieverScore::AnnHammingDistance(d)
            }
            crate::index::AnnDistance::Cosine(d) => {
                crate::query::RetrieverScore::AnnCosineDistance(d)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_ann_candidate_batch(
        &self,
        unchecked: &[RowId],
        snapshot: Snapshot,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
        eligibility: &mut std::collections::HashMap<RowId, bool>,
        visibility_rejected_total: &mut usize,
        authorization_rejected_total: &mut usize,
    ) -> Result<()> {
        if unchecked.is_empty() {
            return Ok(());
        }
        let visible = self.eligible_candidate_ids_with_ctx(unchecked, 0, context, read_ctx)?;
        let new_visibility_rejected = unchecked.len().saturating_sub(visible.len());
        let mut visible_vec: Vec<RowId> = Vec::with_capacity(visible.len());
        for &row_id in unchecked {
            if visible.contains(&row_id) {
                visible_vec.push(row_id);
            } else {
                eligibility.insert(row_id, false);
                read_ctx.evict_overlay(row_id);
            }
        }
        let (authorized, new_auth_rejected) = if let Some(authorization) = candidate_authorization {
            if authorization.security.rls_enabled(authorization.table)
                && !authorization.principal.is_admin
                && !visible_vec.is_empty()
            {
                let _ = mongreldb_fault::inject("ann.validate_batch.before_rls");
                let allowed = self.policy_allowed_candidate_ids_with_ctx(
                    &visible_vec,
                    snapshot,
                    authorization,
                    context,
                    read_ctx,
                )?;
                let rejected = visible_vec.len().saturating_sub(allowed.len());
                (allowed, rejected)
            } else {
                (visible, 0)
            }
        } else {
            (visible, 0)
        };
        for &row_id in &visible_vec {
            let ok = authorized.contains(&row_id);
            eligibility.insert(row_id, ok);
            if !ok {
                read_ctx.evict_overlay(row_id);
            }
        }
        *visibility_rejected_total =
            visibility_rejected_total.saturating_add(new_visibility_rejected);
        *authorization_rejected_total =
            authorization_rejected_total.saturating_add(new_auth_rejected);
        Ok(())
    }

    /// Shared distance-ordered candidate admission used by BOTH ordinary ANN
    /// widening (`!needs_visible`) and bounded-memory streaming exact fallback.
    ///
    /// Evaluates unseen candidates in bounded batches (`<= 256` overlay rows),
    /// records every validated `Some(true)` hit in `known_true_distances`, and
    /// when `remaining_eval == 0` continues admitting already-validated
    /// `Some(true)` candidates in distance order without performing new
    /// visibility or RLS evaluations.
    #[allow(clippy::too_many_arguments)]
    fn process_ordered_ann_candidates(
        &self,
        candidates: impl IntoIterator<Item = (RowId, crate::index::AnnDistance)>,
        effective_k: usize,
        cap: usize,
        snapshot: Snapshot,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
        eligibility: &mut std::collections::HashMap<RowId, bool>,
        known_true_distances: &mut std::collections::HashMap<RowId, crate::index::AnnDistance>,
        emitted: &mut std::collections::HashSet<RowId>,
        results: &mut Vec<(RowId, crate::query::RetrieverScore)>,
        visibility_rejected_total: &mut usize,
        authorization_rejected_total: &mut usize,
    ) -> Result<(bool, bool)> {
        const MAX_ELIGIBILITY_BATCH: usize = 256;

        let mut window: Vec<(RowId, crate::index::AnnDistance)> = Vec::new();
        let mut unchecked: Vec<RowId> = Vec::new();
        let mut consecutive_empty_batches: usize = 0;
        let mut hit_eval_cap = false;
        let mut skipped_unchecked = false;

        for (row_id, dist) in candidates {
            if results.len() >= effective_k {
                break;
            }
            match eligibility.get(&row_id).copied() {
                Some(false) => continue,
                Some(true) => {
                    known_true_distances.entry(row_id).or_insert(dist);
                    if unchecked.is_empty() {
                        if emitted.insert(row_id) {
                            results.push((row_id, Self::ann_distance_to_retriever_score(dist)));
                        }
                    } else {
                        window.push((row_id, dist));
                    }
                }
                None => {
                    if hit_eval_cap {
                        skipped_unchecked = true;
                        continue;
                    }
                    let remaining_eval =
                        cap.saturating_sub(eligibility.len().saturating_add(unchecked.len()));
                    if remaining_eval == 0 {
                        if !window.is_empty() {
                            self.validate_ann_candidate_batch(
                                &unchecked,
                                snapshot,
                                candidate_authorization,
                                context,
                                read_ctx,
                                eligibility,
                                visibility_rejected_total,
                                authorization_rejected_total,
                            )?;
                            for (wid, wdist) in window.drain(..) {
                                if eligibility.get(&wid).copied().unwrap_or(false) {
                                    known_true_distances.entry(wid).or_insert(wdist);
                                    if results.len() < effective_k && emitted.insert(wid) {
                                        results.push((
                                            wid,
                                            Self::ann_distance_to_retriever_score(wdist),
                                        ));
                                    }
                                }
                            }
                            unchecked.clear();
                        }
                        if results.len() < effective_k {
                            hit_eval_cap = true;
                            skipped_unchecked = true;
                        }
                        // Do not break: keep scanning so previously validated
                        // `Some(true)` candidates later in the ordered slice
                        // are still admitted without any new evaluation.
                        continue;
                    }
                    unchecked.push(row_id);
                    window.push((row_id, dist));
                    let batch_target = if consecutive_empty_batches > 0 {
                        MAX_ELIGIBILITY_BATCH
                    } else {
                        (effective_k - results.len()).clamp(16, MAX_ELIGIBILITY_BATCH)
                    };
                    if unchecked.len() >= batch_target {
                        self.validate_ann_candidate_batch(
                            &unchecked,
                            snapshot,
                            candidate_authorization,
                            context,
                            read_ctx,
                            eligibility,
                            visibility_rejected_total,
                            authorization_rejected_total,
                        )?;
                        let before_batch = results.len();
                        for (wid, wdist) in window.drain(..) {
                            if eligibility.get(&wid).copied().unwrap_or(false) {
                                known_true_distances.entry(wid).or_insert(wdist);
                                if results.len() < effective_k && emitted.insert(wid) {
                                    results
                                        .push((wid, Self::ann_distance_to_retriever_score(wdist)));
                                }
                            }
                        }
                        unchecked.clear();
                        if results.len() == before_batch {
                            consecutive_empty_batches = consecutive_empty_batches.saturating_add(1);
                        } else {
                            consecutive_empty_batches = 0;
                        }
                    }
                }
            }
        }

        if results.len() < effective_k && !window.is_empty() {
            self.validate_ann_candidate_batch(
                &unchecked,
                snapshot,
                candidate_authorization,
                context,
                read_ctx,
                eligibility,
                visibility_rejected_total,
                authorization_rejected_total,
            )?;
            for (wid, wdist) in window.drain(..) {
                if eligibility.get(&wid).copied().unwrap_or(false) {
                    known_true_distances.entry(wid).or_insert(wdist);
                    if results.len() < effective_k && emitted.insert(wid) {
                        results.push((wid, Self::ann_distance_to_retriever_score(wdist)));
                    }
                }
            }
        }

        Ok((hit_eval_cap, skipped_unchecked))
    }

    /// Bounded-memory exact streaming fallback when HNSW widening hits an
    /// absorbing-component plateau or reaches full-graph brute-force breadth.
    ///
    /// Scans ONLY unseen unevaluated vectors in bounded top-`pass_k` max-heap
    /// passes strictly capped at `remaining_eval_budget`, 2-way merges with
    /// previously validated `known_true_distances` in exact global distance
    /// order, evaluates visibility and RLS in small batches while evicting
    /// rejected overlay rows, and strictly obeys `cap`, `context` cancellation,
    /// and work budgets.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn streaming_exact_ann_fallback(
        &self,
        index: &AnnIndex,
        query: &[f32],
        effective_k: usize,
        cap: usize,
        snapshot: Snapshot,
        hard_filter: Option<&RowIdSet>,
        allowed: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
        eligibility: &mut std::collections::HashMap<RowId, bool>,
        known_true_distances: &mut std::collections::HashMap<RowId, crate::index::AnnDistance>,
        unique_seen: &mut std::collections::HashSet<RowId>,
        raw_candidates_total: &mut usize,
        visibility_rejected_total: &mut usize,
        authorization_rejected_total: &mut usize,
    ) -> Result<Option<(Vec<(RowId, crate::query::RetrieverScore)>, bool)>> {
        const MIN_PASS_HEAP: usize = 64;
        const MAX_PASS_HEAP: usize = 4096;

        let cmp_ann = |a: &(RowId, crate::index::AnnDistance),
                       b: &(RowId, crate::index::AnnDistance)| {
            a.1.cmp_rank(&b.1).then_with(|| a.0.cmp(&b.0))
        };

        let mut known_true_sorted: Vec<(RowId, crate::index::AnnDistance)> = known_true_distances
            .iter()
            .filter(|(rid, _)| {
                hard_filter.is_none_or(|filter| filter.contains(rid.0))
                    && allowed.is_none_or(|allowed| allowed.contains(rid))
            })
            .map(|(&rid, &dist)| (rid, dist))
            .collect();
        known_true_sorted.sort_unstable_by(cmp_ann);
        let mut known_idx: usize = 0;

        let mut streaming_seen: std::collections::HashSet<RowId> = std::collections::HashSet::new();
        let mut results: Vec<(RowId, crate::query::RetrieverScore)> =
            Vec::with_capacity(effective_k);
        let mut pass_growth: usize = 1;
        let mut cap_hit = false;
        let mut streaming_raw_total: usize = 0;

        while results.len() < effective_k {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let _ = mongreldb_fault::inject("ann.streaming_fallback.pass");
            let remaining_eval_budget = cap.saturating_sub(eligibility.len());
            if remaining_eval_budget == 0 {
                while results.len() < effective_k && known_idx < known_true_sorted.len() {
                    let (rid, dist) = known_true_sorted[known_idx];
                    known_idx += 1;
                    if streaming_seen.insert(rid) {
                        results.push((rid, Self::ann_distance_to_retriever_score(dist)));
                    }
                }
                if results.len() < effective_k && index.len() > eligibility.len() {
                    cap_hit = true;
                }
                break;
            }
            let remaining_needed = effective_k - results.len();
            let desired_new = remaining_needed
                .saturating_mul(2)
                .saturating_mul(pass_growth)
                .clamp(MIN_PASS_HEAP, MAX_PASS_HEAP);
            // P1-01: strictly bound newly admitted raw scan candidates by the
            // remaining evaluation budget so raw candidate generation never
            // overshoots `cap`.
            let pass_k = desired_new.min(remaining_eval_budget);

            let Some(crate::index::ann::backend::ExactScanResult {
                hits: pass_candidates,
                has_more,
            }) = index.exact_scan_filtered_with_context(query, pass_k, context, |row_id| {
                hard_filter.is_none_or(|filter| filter.contains(row_id.0))
                    && allowed.is_none_or(|allowed| allowed.contains(&row_id))
                    && !streaming_seen.contains(&row_id)
                    && !eligibility.contains_key(&row_id)
            })?
            else {
                return Ok(None);
            };
            streaming_raw_total = streaming_raw_total.saturating_add(pass_candidates.len());
            *raw_candidates_total = raw_candidates_total.saturating_add(pass_candidates.len());
            for &(rid, _) in &pass_candidates {
                unique_seen.insert(rid);
            }

            // 2-way merge `known_true_sorted[known_idx..]` with `pass_candidates`
            // in exact ascending `(dist, row_id)` order. Hold back any
            // `known_true` entry worse than `pass_candidates.last()` while
            // `has_more` is true, since a subsequent exact scan pass may find
            // closer unseen rows.
            let cutoff = pass_candidates.last().copied();
            let mut merged_pass: Vec<(RowId, crate::index::AnnDistance)> =
                Vec::with_capacity(pass_candidates.len().saturating_add(16));
            let mut new_idx = 0usize;
            while known_idx < known_true_sorted.len() && new_idx < pass_candidates.len() {
                if cmp_ann(&known_true_sorted[known_idx], &pass_candidates[new_idx])
                    != std::cmp::Ordering::Greater
                {
                    merged_pass.push(known_true_sorted[known_idx]);
                    known_idx += 1;
                } else {
                    merged_pass.push(pass_candidates[new_idx]);
                    new_idx += 1;
                }
            }
            if new_idx < pass_candidates.len() {
                merged_pass.extend_from_slice(&pass_candidates[new_idx..]);
            }
            while known_idx < known_true_sorted.len() {
                if !has_more
                    || cutoff.is_some_and(|c| {
                        cmp_ann(&known_true_sorted[known_idx], &c) != std::cmp::Ordering::Greater
                    })
                {
                    merged_pass.push(known_true_sorted[known_idx]);
                    known_idx += 1;
                } else {
                    break;
                }
            }

            if merged_pass.is_empty() {
                break;
            }
            let results_before_pass = results.len();
            let (hit_eval_cap_in_pass, skipped_unchecked) = self.process_ordered_ann_candidates(
                merged_pass,
                effective_k,
                cap,
                snapshot,
                candidate_authorization,
                context,
                read_ctx,
                eligibility,
                known_true_distances,
                &mut streaming_seen,
                &mut results,
                visibility_rejected_total,
                authorization_rejected_total,
            )?;

            if results.len() >= effective_k {
                break;
            }
            if !has_more {
                while results.len() < effective_k && known_idx < known_true_sorted.len() {
                    let (rid, dist) = known_true_sorted[known_idx];
                    known_idx += 1;
                    if streaming_seen.insert(rid) {
                        results.push((rid, Self::ann_distance_to_retriever_score(dist)));
                    }
                }
                break;
            }
            if hit_eval_cap_in_pass || cap.saturating_sub(eligibility.len()) == 0 {
                while results.len() < effective_k && known_idx < known_true_sorted.len() {
                    let (rid, dist) = known_true_sorted[known_idx];
                    known_idx += 1;
                    if streaming_seen.insert(rid) {
                        results.push((rid, Self::ann_distance_to_retriever_score(dist)));
                    }
                }
                if results.len() < effective_k
                    && (has_more || skipped_unchecked || index.len() > cap)
                {
                    cap_hit = true;
                }
                break;
            }
            if results.len() == results_before_pass {
                pass_growth = pass_growth.saturating_mul(4).min(MAX_PASS_HEAP);
            } else {
                pass_growth = 1;
            }
        }

        crate::trace::QueryTrace::record(|trace| {
            trace.ann_exact_fallback_invocations =
                trace.ann_exact_fallback_invocations.saturating_add(1);
            trace.ann_streaming_raw_candidates = trace
                .ann_streaming_raw_candidates
                .saturating_add(streaming_raw_total);
        });
        Ok(Some((results, cap_hit)))
    }

    /// Merge all previously validated `Some(true)` ANN hits in exact ascending
    /// `(distance, row_id)` order, applying hard-filter and allowed-set bounds.
    /// Used on every terminal ordinary-widening exit (P2-01) so an earlier
    /// closer validated hit is never discarded if a wider approximate HNSW
    /// prefix shifts and omits it.
    fn merge_known_true_ann_hits(
        known_true_distances: &std::collections::HashMap<RowId, crate::index::AnnDistance>,
        effective_k: usize,
        hard_filter: Option<&RowIdSet>,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Vec<(RowId, crate::query::RetrieverScore)> {
        let mut merged: Vec<(RowId, crate::index::AnnDistance)> = known_true_distances
            .iter()
            .filter(|(rid, _)| {
                hard_filter.is_none_or(|filter| filter.contains(rid.0))
                    && allowed.is_none_or(|allowed| allowed.contains(rid))
            })
            .map(|(&rid, &dist)| (rid, dist))
            .collect();
        merged.sort_unstable_by(|a, b| a.1.cmp_rank(&b.1).then_with(|| a.0.cmp(&b.0)));
        merged.truncate(effective_k);
        merged
            .into_iter()
            .map(|(rid, dist)| (rid, Self::ann_distance_to_retriever_score(dist)))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn widen_filtered_ann(
        &self,
        index: &AnnIndex,
        query: &[f32],
        effective_k: usize,
        cap: usize,
        filter_bound: Option<usize>,
        snapshot: Snapshot,
        hard_filter: Option<&RowIdSet>,
        allowed: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<Vec<(RowId, crate::query::RetrieverScore)>> {
        let initial_breadth = match filter_bound {
            Some(bound) if bound > 0 && bound < index.len() => {
                let est = effective_k.saturating_mul(index.len()).div_ceil(bound);
                est.max(effective_k).min(cap)
            }
            _ => effective_k.max(1).min(cap),
        };
        let mut breadth = initial_breadth;
        let mut eligibility: std::collections::HashMap<RowId, bool> =
            std::collections::HashMap::new();
        let mut known_true_distances: std::collections::HashMap<RowId, crate::index::AnnDistance> =
            std::collections::HashMap::new();
        let mut unique_seen: std::collections::HashSet<RowId> = std::collections::HashSet::new();
        let mut hard_filter_rejected_seen: std::collections::HashSet<RowId> =
            std::collections::HashSet::new();
        let mut allowed_rejected_seen: std::collections::HashSet<RowId> =
            std::collections::HashSet::new();
        let mut raw_candidates_total: usize = 0;
        let mut visibility_rejected_total: usize = 0;
        let mut authorization_rejected_total: usize = 0;
        let mut candidate_cap_hit_final = false;
        let mut prev_raw_len: Option<usize> = None;

        let mut filtered = loop {
            let mut seen = std::collections::HashSet::new();
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let raw = index.search_with_context(query, breadth, context)?;
            let raw_len = raw.len();
            raw_candidates_total = raw_candidates_total.saturating_add(raw_len);
            for &(row_id, _) in &raw {
                unique_seen.insert(row_id);
                if allowed.is_some_and(|allowed| !allowed.contains(&row_id)) {
                    allowed_rejected_seen.insert(row_id);
                }
                if hard_filter.is_some_and(|filter| !filter.contains(row_id.0)) {
                    hard_filter_rejected_seen.insert(row_id);
                }
            }

            // Distance-ordered current retrieval: share the exact same
            // batched eligibility & cap-preserving admission helper as
            // streaming exact fallback, and merge `known_true_distances` on
            // EVERY terminal ordinary-widening exit (P2-01).
            let mut filtered: Vec<(RowId, crate::query::RetrieverScore)> =
                Vec::with_capacity(effective_k.min(raw_len));
            let mut emitted: std::collections::HashSet<RowId> = std::collections::HashSet::new();
            let prefiltered = raw.into_iter().filter(|&(row_id, _)| {
                seen.insert(row_id)
                    && hard_filter.is_none_or(|filter| filter.contains(row_id.0))
                    && allowed.is_none_or(|allowed| allowed.contains(&row_id))
            });
            let (hit_eval_cap, skipped_unchecked) = self.process_ordered_ann_candidates(
                prefiltered,
                effective_k,
                cap,
                snapshot,
                candidate_authorization,
                context,
                read_ctx,
                &mut eligibility,
                &mut known_true_distances,
                &mut emitted,
                &mut filtered,
                &mut visibility_rejected_total,
                &mut authorization_rejected_total,
            )?;

            if filtered.len() >= effective_k {
                if known_true_distances.len() > emitted.len() {
                    filtered = Self::merge_known_true_ann_hits(
                        &known_true_distances,
                        effective_k,
                        hard_filter,
                        allowed,
                    );
                }
                break filtered;
            }
            if hit_eval_cap || eligibility.len() >= cap {
                if known_true_distances.len() > emitted.len() {
                    filtered = Self::merge_known_true_ann_hits(
                        &known_true_distances,
                        effective_k,
                        hard_filter,
                        allowed,
                    );
                }
                if filtered.len() < effective_k && (skipped_unchecked || index.len() > cap) {
                    candidate_cap_hit_final = true;
                }
                break filtered;
            }

            // Plateau detection: HNSW trapped in a small absorbing
            // component (raw_len < breadth while index has more vectors) or
            // repeated non-growing widening iterations, or the next
            // doubling would trigger a full-graph brute-force scan anyway.
            // Switch to bounded-memory streaming exact selection instead of
            // unconditionally breaking (which would underfill) or
            // materializing all rows.
            let next_breadth = breadth.saturating_mul(2).min(cap);
            let hnsw_plateau = matches!(index.algorithm(), crate::schema::AnnAlgorithm::Hnsw)
                && raw_len < breadth
                && raw_len < index.len();
            let stagnant_plateau =
                prev_raw_len.is_some_and(|prev| raw_len <= prev) && raw_len < index.len();
            let next_is_full_graph = breadth < cap && next_breadth >= index.len();
            if hnsw_plateau || stagnant_plateau || next_is_full_graph {
                if let Some((fallback_hits, fallback_cap_hit)) = self.streaming_exact_ann_fallback(
                    index,
                    query,
                    effective_k,
                    cap,
                    snapshot,
                    hard_filter,
                    allowed,
                    candidate_authorization,
                    context,
                    read_ctx,
                    &mut eligibility,
                    &mut known_true_distances,
                    &mut unique_seen,
                    &mut raw_candidates_total,
                    &mut visibility_rejected_total,
                    &mut authorization_rejected_total,
                )? {
                    candidate_cap_hit_final |= fallback_cap_hit;
                    break fallback_hits;
                }
            }
            if breadth >= cap {
                if known_true_distances.len() > emitted.len() {
                    filtered = Self::merge_known_true_ann_hits(
                        &known_true_distances,
                        effective_k,
                        hard_filter,
                        allowed,
                    );
                }
                if filtered.len() < effective_k && index.len() > cap {
                    candidate_cap_hit_final = true;
                }
                break filtered;
            }
            prev_raw_len = Some(raw_len);
            breadth = next_breadth;
        };
        filtered.truncate(effective_k);
        let final_hits = filtered.len();
        let unique_count = unique_seen.len();
        let duplicate_count = raw_candidates_total.saturating_sub(unique_count);
        let hard_filter_rejected = hard_filter_rejected_seen.len();
        let allowed_rejected = allowed_rejected_seen.len();
        crate::trace::QueryTrace::record(|trace| {
            trace.candidate_cap = cap;
            trace.candidate_cap_hit |= candidate_cap_hit_final;
            trace.ann_candidate_cap_hit |= candidate_cap_hit_final;
            trace.raw_candidates = trace.raw_candidates.saturating_add(raw_candidates_total);
            trace.unique_candidates = trace.unique_candidates.saturating_add(unique_count);
            trace.duplicate_candidates = trace.duplicate_candidates.saturating_add(duplicate_count);
            trace.hard_filter_rejected = trace
                .hard_filter_rejected
                .saturating_add(hard_filter_rejected);
            trace.visibility_rejected = trace
                .visibility_rejected
                .saturating_add(visibility_rejected_total);
            trace.authorization_rejected = trace
                .authorization_rejected
                .saturating_add(authorization_rejected_total.saturating_add(allowed_rejected));
            trace.final_hits = trace.final_hits.saturating_add(final_hits);
        });
        Ok(filtered)
    }

    #[allow(clippy::too_many_arguments)]
    fn retrieve_filtered_with_ctx(
        &self,
        retriever: &crate::query::Retriever,
        snapshot: Snapshot,
        hard_filter: Option<&RowIdSet>,
        allowed: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<Vec<crate::query::RetrieverHit>> {
        use crate::query::{Retriever, RetrieverHit, RetrieverScore};
        let started = std::time::Instant::now();
        let scored: Vec<(RowId, RetrieverScore)> = match retriever {
            Retriever::LearnedSparse { .. } => {
                return Err(MongrelError::InvalidArgument(
                    "LearnedSparse requires Database search".into(),
                ))
            }
            Retriever::Ann {
                column_id,
                query,
                k,
            } => 'ann: {
                let Some(index) = self.ann.get(column_id) else {
                    break 'ann Vec::new();
                };
                let is_historical = self.table_snapshot_is_historical(snapshot, context)?;
                let needs_visible = self.schema.clustered
                    || self.reused_nonclustered_row_ids
                    || self.has_pending_mutations()
                    || is_historical;
                if is_historical {
                    crate::trace::QueryTrace::record(|trace| {
                        trace.ann_historical_fallback_used = true;
                    });
                }
                let filter_bound = match (hard_filter, allowed) {
                    (Some(filter), Some(allowed)) => Some(filter.len().min(allowed.len())),
                    (Some(filter), None) => Some(filter.len()),
                    (None, Some(allowed)) => Some(allowed.len()),
                    (None, None) => None,
                };
                let use_exact_subset = if needs_visible {
                    // P1-02: whenever visible-version rescoring is required
                    // (historical snapshot, clustered PK table, reused
                    // non-clustered RowId, or pending mutations), backend ANN
                    // distances do NOT bound snapshot-visible distances. Route
                    // BOTH filtered and unfiltered queries through the exact
                    // bounded-chunk visible-vector scoring path (streaming
                    // unfiltered runs page-by-page without full-table
                    // materialization!) so overwritten vectors with reversed
                    // ranks can never be dropped.
                    true
                } else if let Some(approx_bound) = filter_bound {
                    let cap_base = index.len();
                    let cap = ann_candidate_cap(cap_base, context);
                    crate::trace::QueryTrace::record(|trace| trace.candidate_cap = cap);
                    if cap == 0 {
                        if *k > 0 && approx_bound > 0 && cap_base > 0 {
                            crate::trace::QueryTrace::record(|trace| {
                                trace.candidate_cap_hit = true;
                                trace.ann_candidate_cap_hit = true;
                            });
                        }
                        break 'ann Vec::new();
                    }
                    if (*k).min(approx_bound) == 0 {
                        break 'ann Vec::new();
                    }
                    if let Some(context) = context {
                        context.consume(approx_bound.max(1))?;
                    }
                    let exact_bound = match (hard_filter, allowed) {
                        (Some(filter), Some(allowed)) => {
                            if allowed.len() <= filter.len() {
                                allowed
                                    .iter()
                                    .filter(|row_id| filter.contains(row_id.0))
                                    .count()
                            } else {
                                filter.count_in(allowed)
                            }
                        }
                        (Some(filter), None) => filter.len(),
                        (None, Some(allowed)) => allowed.len(),
                        (None, None) => 0,
                    };
                    if (*k).min(exact_bound) == 0 {
                        break 'ann Vec::new();
                    }
                    ann_filtered_exact_path(exact_bound, index.len(), *k, cap)
                } else {
                    false
                };

                if use_exact_subset {
                    const HIST_ANN_BATCH: usize = 256;
                    let unfiltered_stream = hard_filter.is_none() && allowed.is_none();
                    let (cap, score_k, filtered_candidates) = if unfiltered_stream {
                        // Stream unfiltered `needs_visible` ANN directly from
                        // runs + overlay in bounded 256-row batches: compute
                        // `cap` and pre-charge work BEFORE scanning any run
                        // page, never materializing an O(N) table-wide set.
                        let est = self.historical_scan_work_estimate();
                        let cap_base = index.len().max(est);
                        let cap = ann_candidate_cap(cap_base, context);
                        crate::trace::QueryTrace::record(|trace| trace.candidate_cap = cap);
                        if cap == 0 {
                            if *k > 0 && cap_base > 0 {
                                crate::trace::QueryTrace::record(|trace| {
                                    trace.candidate_cap_hit = true;
                                    trace.ann_candidate_cap_hit = true;
                                });
                            }
                            break 'ann Vec::new();
                        }
                        if *k == 0 {
                            break 'ann Vec::new();
                        }
                        if let Some(context) = context {
                            context.checkpoint()?;
                            context.consume(est.min(cap.saturating_add(1)))?;
                        }
                        (cap, (*k).min(cap), None)
                    } else {
                        if needs_visible {
                            if let Some(approx_bound) = filter_bound {
                                if let Some(context) = context {
                                    context.consume(approx_bound.max(1))?;
                                }
                            }
                        }
                        let candidates: Vec<RowId> = match (hard_filter, allowed) {
                            (Some(filter), Some(allowed)) => {
                                if filter.len() <= allowed.len() {
                                    filter
                                        .to_sorted_vec()
                                        .into_iter()
                                        .map(RowId)
                                        .filter(|row_id| allowed.contains(row_id))
                                        .collect()
                                } else {
                                    let mut ids: Vec<RowId> = allowed
                                        .iter()
                                        .copied()
                                        .filter(|row_id| filter.contains(row_id.0))
                                        .collect();
                                    ids.sort_unstable();
                                    ids
                                }
                            }
                            (Some(filter), None) => {
                                filter.to_sorted_vec().into_iter().map(RowId).collect()
                            }
                            (None, Some(allowed)) => {
                                let mut ids: Vec<RowId> = allowed.iter().copied().collect();
                                ids.sort_unstable();
                                ids
                            }
                            (None, None) => unreachable!(),
                        };
                        let cap_base = if needs_visible {
                            index.len().max(candidates.len())
                        } else {
                            index.len()
                        };
                        let cap = ann_candidate_cap(cap_base, context);
                        crate::trace::QueryTrace::record(|trace| trace.candidate_cap = cap);
                        let effective_k = (*k).min(candidates.len());
                        if cap == 0 {
                            if effective_k > 0 && cap_base > 0 {
                                crate::trace::QueryTrace::record(|trace| {
                                    trace.candidate_cap_hit = true;
                                    trace.ann_candidate_cap_hit = true;
                                });
                            }
                            break 'ann Vec::new();
                        }
                        if effective_k == 0 {
                            break 'ann Vec::new();
                        }
                        (cap, effective_k.min(cap), Some(candidates))
                    };
                    let use_visible_gather = needs_visible
                        || matches!(
                            index.quantization(),
                            crate::schema::AnnQuantization::Product { .. }
                        );
                    if !use_visible_gather {
                        index.warm_lookups(context)?;
                    }
                    let mut top_scored: Vec<(RowId, crate::index::AnnDistance)> =
                        Vec::with_capacity(score_k.saturating_add(HIST_ANN_BATCH));
                    let mut retained_winners: std::collections::HashSet<RowId> =
                        std::collections::HashSet::new();
                    let mut scored_seen: usize = 0;
                    let mut cap_limited = false;
                    let mut candidates_seen_total: usize = 0;
                    let mut visibility_rejected_total: usize = 0;
                    let mut authorization_rejected_total: usize = 0;

                    let mut process_chunk = |chunk: &[RowId],
                                             read_ctx: &mut SearchReadContext<'_>|
                     -> Result<bool> {
                        if let Some(context) = context {
                            context.checkpoint()?;
                        }
                        candidates_seen_total = candidates_seen_total.saturating_add(chunk.len());
                        let visible = self.eligible_candidate_ids_with_ctx(
                            chunk, *column_id, context, read_ctx,
                        )?;
                        visibility_rejected_total = visibility_rejected_total
                            .saturating_add(chunk.len().saturating_sub(visible.len()));
                        let mut visible_vec: Vec<RowId> = Vec::with_capacity(visible.len());
                        for &row_id in chunk {
                            if visible.contains(&row_id) {
                                visible_vec.push(row_id);
                            } else {
                                read_ctx.evict_candidate(row_id);
                            }
                        }
                        let (eligible, auth_rejected) =
                            if let Some(authorization) = candidate_authorization {
                                if authorization.security.rls_enabled(authorization.table)
                                    && !authorization.principal.is_admin
                                    && !visible_vec.is_empty()
                                {
                                    let allowed = self.policy_allowed_candidate_ids_with_ctx(
                                        &visible_vec,
                                        snapshot,
                                        authorization,
                                        context,
                                        read_ctx,
                                    )?;
                                    let rejected = visible_vec.len().saturating_sub(allowed.len());
                                    (allowed, rejected)
                                } else {
                                    (visible, 0)
                                }
                            } else {
                                (visible, 0)
                            };
                        authorization_rejected_total =
                            authorization_rejected_total.saturating_add(auth_rejected);
                        let mut chunk_eligible: Vec<RowId> = Vec::with_capacity(eligible.len());
                        for &row_id in &visible_vec {
                            if eligible.contains(&row_id) {
                                chunk_eligible.push(row_id);
                            } else {
                                read_ctx.evict_candidate(row_id);
                            }
                        }
                        if chunk_eligible.is_empty() {
                            return Ok(false);
                        }
                        let chunk_scored = if use_visible_gather {
                            let mut pos = 0usize;
                            let mut sub_scored = Vec::new();
                            while pos < chunk_eligible.len() && !cap_limited {
                                let remaining_cap = cap.saturating_sub(scored_seen);
                                // P1-05: bound every storage gather to the
                                // exact pre-charged reservation (`remaining_cap
                                // + 1` rows at most: enough to fill `cap` and
                                // prove `cap_limited` if another vector exists).
                                let sub_len = (chunk_eligible.len() - pos)
                                    .min(remaining_cap.saturating_add(1).max(1));
                                let sub = &chunk_eligible[pos..pos + sub_len];
                                pos += sub_len;
                                Self::charge_ann_vector_work(index, sub.len(), context)?;
                                let gathered_raw = read_ctx.gather_column_for_rids_with_context(
                                    sub, *column_id, context,
                                )?;
                                crate::trace::QueryTrace::record(|trace| {
                                    trace.ann_visible_vectors_gathered = trace
                                        .ann_visible_vectors_gathered
                                        .saturating_add(gathered_raw.len());
                                });
                                let mut eligible_vecs: Vec<(RowId, Value)> =
                                    Vec::with_capacity(gathered_raw.len());
                                for (row_id, value) in gathered_raw {
                                    if !needs_visible && !index.contains_row(row_id) {
                                        continue;
                                    }
                                    if let Some(meta) = value.generated_embedding_metadata() {
                                        if !crate::embedding_jobs::embedding_status_is_ann_eligible(
                                            meta.status,
                                        ) {
                                            continue;
                                        }
                                        if index
                                            .semantic_identity()
                                            .is_some_and(|bound| bound != &meta.semantic_identity)
                                        {
                                            continue;
                                        }
                                    }
                                    if value.as_embedding().is_none() {
                                        continue;
                                    }
                                    if !self.ann_partial_predicate_allows(
                                        *column_id, row_id, read_ctx, context,
                                    )? {
                                        continue;
                                    }
                                    eligible_vecs.push((row_id, value));
                                }
                                if scored_seen.saturating_add(eligible_vecs.len()) > cap {
                                    cap_limited = true;
                                    eligible_vecs.truncate(remaining_cap);
                                }
                                scored_seen = scored_seen.saturating_add(eligible_vecs.len());
                                let non_null_len = eligible_vecs.len();
                                if non_null_len > 0 {
                                    sub_scored.extend(self.score_visible_ann_gathered(
                                        index,
                                        query,
                                        eligible_vecs,
                                        non_null_len,
                                        context,
                                    )?);
                                }
                            }
                            sub_scored
                        } else {
                            let mut indexed_chunk: Vec<RowId> =
                                Vec::with_capacity(chunk_eligible.len());
                            for &row_id in &chunk_eligible {
                                if index.contains_row(row_id) {
                                    indexed_chunk.push(row_id);
                                } else {
                                    read_ctx.evict_candidate(row_id);
                                }
                            }
                            let remaining_cap = cap.saturating_sub(scored_seen);
                            if scored_seen.saturating_add(indexed_chunk.len()) > cap {
                                cap_limited = true;
                                for &dropped in &indexed_chunk[remaining_cap..] {
                                    read_ctx.evict_candidate(dropped);
                                }
                                indexed_chunk.truncate(remaining_cap);
                            }
                            scored_seen = scored_seen.saturating_add(indexed_chunk.len());
                            index.score_subset_with_context(
                                query,
                                &indexed_chunk,
                                indexed_chunk.len(),
                                context,
                            )?
                        };

                        top_scored.extend(chunk_scored);
                        top_scored.sort_unstable_by(|left, right| {
                            left.1.cmp_rank(&right.1).then_with(|| left.0.cmp(&right.0))
                        });
                        top_scored.truncate(score_k);
                        let new_winners: std::collections::HashSet<RowId> =
                            top_scored.iter().map(|&(rid, _)| rid).collect();
                        for &prev_rid in &retained_winners {
                            if !new_winners.contains(&prev_rid) {
                                read_ctx.evict_candidate(prev_rid);
                            }
                        }
                        for &row_id in &chunk_eligible {
                            if !new_winners.contains(&row_id) {
                                read_ctx.evict_candidate(row_id);
                            }
                        }
                        retained_winners = new_winners;
                        Ok(cap_limited)
                    };

                    if let Some(candidates) = filtered_candidates {
                        for chunk in candidates.chunks(HIST_ANN_BATCH) {
                            if process_chunk(chunk, read_ctx)? {
                                break;
                            }
                        }
                    } else {
                        let default_control = crate::ExecutionControl::new(None);
                        let control = context.map_or(&default_control, |ctx| ctx.control());
                        let mut stream = StreamingVisibleRowIds::new(self, snapshot, control)?;
                        let mut batch = Vec::with_capacity(HIST_ANN_BATCH);
                        while stream.next_batch(&mut batch, HIST_ANN_BATCH, control, context)? {
                            if process_chunk(&batch, read_ctx)? {
                                break;
                            }
                        }
                    }

                    let cap_hit = cap_limited || top_scored.len() > cap;
                    crate::trace::QueryTrace::record(|trace| {
                        let hard_filter_rejected = match (hard_filter, allowed) {
                            (Some(filter), Some(allowed)) => filter
                                .to_sorted_vec()
                                .into_iter()
                                .filter(|row_id| !allowed.contains(&RowId(*row_id)))
                                .count(),
                            _ => 0,
                        };
                        let authorization_rejected =
                            authorization_rejected_total.saturating_add(hard_filter_rejected);
                        trace.raw_candidates =
                            trace.raw_candidates.saturating_add(candidates_seen_total);
                        trace.unique_candidates = trace
                            .unique_candidates
                            .saturating_add(candidates_seen_total);
                        trace.authorization_rejected = trace
                            .authorization_rejected
                            .saturating_add(authorization_rejected);
                        trace.visibility_rejected = trace
                            .visibility_rejected
                            .saturating_add(visibility_rejected_total);
                        trace.final_hits = trace.final_hits.saturating_add(top_scored.len());
                        trace.candidate_cap = cap;
                        trace.candidate_cap_hit |= cap_hit;
                        trace.ann_candidate_cap_hit |= cap_hit;
                    });
                    top_scored
                        .into_iter()
                        .map(|(row_id, score)| {
                            let score = match score {
                                crate::index::AnnDistance::Hamming(d) => {
                                    RetrieverScore::AnnHammingDistance(d)
                                }
                                crate::index::AnnDistance::Cosine(d) => {
                                    RetrieverScore::AnnCosineDistance(d)
                                }
                            };
                            (row_id, score)
                        })
                        .collect()
                } else {
                    let cap = ann_candidate_cap(index.len(), context);
                    crate::trace::QueryTrace::record(|trace| trace.candidate_cap = cap);
                    let exact_bound = match (hard_filter, allowed) {
                        (Some(filter), Some(allowed)) => Some(if allowed.len() <= filter.len() {
                            allowed
                                .iter()
                                .filter(|row_id| filter.contains(row_id.0))
                                .count()
                        } else {
                            filter.count_in(allowed)
                        }),
                        (Some(filter), None) => Some(filter.len()),
                        (None, Some(allowed)) => Some(allowed.len()),
                        (None, None) => None,
                    };
                    let effective_k = match exact_bound {
                        Some(bound) => (*k).min(bound),
                        None => *k,
                    };
                    if cap == 0 {
                        if effective_k > 0 && !index.is_empty() {
                            crate::trace::QueryTrace::record(|trace| {
                                trace.candidate_cap_hit = true;
                                trace.ann_candidate_cap_hit = true;
                            });
                        }
                        break 'ann Vec::new();
                    }
                    if effective_k == 0 {
                        break 'ann Vec::new();
                    }
                    self.widen_filtered_ann(
                        index,
                        query,
                        effective_k,
                        cap,
                        exact_bound,
                        snapshot,
                        hard_filter,
                        allowed,
                        candidate_authorization,
                        context,
                        read_ctx,
                    )?
                }
            }
            Retriever::Sparse {
                column_id,
                query,
                k,
            } => {
                let is_historical = self.table_snapshot_is_historical(snapshot, context)?;
                let needs_visible = self.schema.clustered
                    || self.reused_nonclustered_row_ids
                    || self.has_pending_mutations()
                    || is_historical;
                if is_historical {
                    crate::trace::QueryTrace::record(|trace| {
                        trace.sparse_historical_fallback_used = true;
                    });
                }
                self.sparse
                    .get(column_id)
                    .map(|index| -> Result<Vec<_>> {
                        if needs_visible {
                            let all_rids = index.candidate_row_ids_with_context(query, context)?;
                            let total_candidates = all_rids.len();
                            let mut unique_seen: std::collections::HashSet<RowId> =
                                std::collections::HashSet::with_capacity(total_candidates);
                            let mut hard_filter_rejected_seen: std::collections::HashSet<RowId> =
                                std::collections::HashSet::new();
                            let mut allowed_rejected_seen: std::collections::HashSet<RowId> =
                                std::collections::HashSet::new();
                            for &row_id in &all_rids {
                                unique_seen.insert(row_id);
                                if allowed.is_some_and(|allowed| !allowed.contains(&row_id)) {
                                    allowed_rejected_seen.insert(row_id);
                                }
                                if hard_filter.is_some_and(|filter| !filter.contains(row_id.0)) {
                                    hard_filter_rejected_seen.insert(row_id);
                                }
                            }
                            let mut authorization_rejected_total = allowed_rejected_seen.len();
                            let unchecked: Vec<RowId> = all_rids
                                .into_iter()
                                .filter(|row_id| {
                                    hard_filter.is_none_or(|filter| filter.contains(row_id.0))
                                        && allowed.is_none_or(|allowed| allowed.contains(row_id))
                                })
                                .collect();
                            let visible = self.eligible_candidate_ids_with_ctx(
                                &unchecked, *column_id, context, read_ctx,
                            )?;
                            let visibility_rejected_total =
                                unchecked.len().saturating_sub(visible.len());
                            let visible_vec: Vec<RowId> = unchecked
                                .iter()
                                .copied()
                                .filter(|row_id| visible.contains(row_id))
                                .collect();
                            let eligible = if let Some(authorization) = candidate_authorization {
                                if authorization.security.rls_enabled(authorization.table)
                                    && !authorization.principal.is_admin
                                    && !visible_vec.is_empty()
                                {
                                    let allowed = self.policy_allowed_candidate_ids_with_ctx(
                                        &visible_vec,
                                        snapshot,
                                        authorization,
                                        context,
                                        read_ctx,
                                    )?;
                                    authorization_rejected_total = authorization_rejected_total
                                        .saturating_add(
                                            visible_vec.len().saturating_sub(allowed.len()),
                                        );
                                    allowed
                                } else {
                                    visible
                                }
                            } else {
                                visible
                            };
                            let eligible_vec: Vec<RowId> = visible_vec
                                .into_iter()
                                .filter(|row_id| eligible.contains(row_id))
                                .collect();
                            let mut query_weights: HashMap<u32, f64> = HashMap::new();
                            for &(token, weight) in query {
                                *query_weights.entry(token).or_insert(0.0) += f64::from(weight);
                            }
                            let gathered = read_ctx.gather_column_for_rids_with_context(
                                &eligible_vec,
                                *column_id,
                                context,
                            )?;
                            let predicate_column =
                                self.index_predicate_column(IndexKind::Sparse, *column_id);
                            let predicate_values: HashMap<RowId, Value> =
                                if let Some(pred_column) = predicate_column {
                                    read_ctx
                                        .gather_column_for_rids_with_context(
                                            &eligible_vec,
                                            pred_column,
                                            context,
                                        )?
                                        .into_iter()
                                        .collect()
                                } else {
                                    HashMap::new()
                                };
                            let mut rescored: Vec<(RowId, f64)> =
                                Vec::with_capacity(gathered.len());
                            for (index_pos, (row_id, cell)) in gathered.into_iter().enumerate() {
                                if index_pos & 255 == 0 {
                                    if let Some(ctx) = context {
                                        ctx.checkpoint()?;
                                    }
                                }
                                if let Some(pred_column) = predicate_column {
                                    let pred =
                                        predicate_values.get(&row_id).unwrap_or(&Value::Null);
                                    if !self.index_predicate_value_allows(
                                        IndexKind::Sparse,
                                        *column_id,
                                        pred_column,
                                        pred,
                                    ) {
                                        continue;
                                    }
                                }
                                let Value::Bytes(bytes) = cell else {
                                    if read_ctx.completion.is_some() {
                                        return Err(MongrelError::InvalidArgument(
                                            "missing historical sparse vector".into(),
                                        ));
                                    }
                                    continue;
                                };
                                if let Some(ctx) = context {
                                    ctx.consume(crate::query::work_units(
                                        bytes.len(),
                                        crate::query::PARSE_WORK_QUANTUM,
                                    ))?;
                                }
                                let Ok(terms) = bincode::deserialize::<Vec<(u32, f32)>>(&bytes)
                                else {
                                    if read_ctx.completion.is_some() {
                                        return Err(MongrelError::InvalidArgument(
                                            "malformed historical sparse vector".into(),
                                        ));
                                    }
                                    continue;
                                };
                                if let Some(ctx) = context {
                                    ctx.consume(crate::query::work_units(
                                        terms.len(),
                                        crate::query::VECTOR_WORK_QUANTUM,
                                    ))?;
                                }
                                let mut score = 0.0f64;
                                let mut matched_term = false;
                                for (token, weight) in terms {
                                    if let Some(&qw) = query_weights.get(&token) {
                                        score += qw * f64::from(weight);
                                        matched_term = true;
                                    }
                                }
                                if matched_term {
                                    rescored.push((row_id, score));
                                }
                            }
                            if let Some(ctx) = context {
                                ctx.consume(rescored.len())?;
                            }
                            rescored.sort_unstable_by(crate::index::sparse::cmp_sparse_candidate);
                            if let Some(buffer) = &mut read_ctx.completion {
                                *buffer = rescored;
                                rescored = buffer.iter().take(*k).copied().collect();
                            } else {
                                rescored.truncate(*k);
                            }
                            let unique_count = unique_seen.len();
                            let duplicate_count = total_candidates.saturating_sub(unique_count);
                            crate::trace::QueryTrace::record(|trace| {
                                trace.raw_candidates =
                                    trace.raw_candidates.saturating_add(total_candidates);
                                trace.unique_candidates =
                                    trace.unique_candidates.saturating_add(unique_count);
                                trace.duplicate_candidates =
                                    trace.duplicate_candidates.saturating_add(duplicate_count);
                                trace.hard_filter_rejected = trace
                                    .hard_filter_rejected
                                    .saturating_add(hard_filter_rejected_seen.len());
                                trace.visibility_rejected = trace
                                    .visibility_rejected
                                    .saturating_add(visibility_rejected_total);
                                trace.authorization_rejected = trace
                                    .authorization_rejected
                                    .saturating_add(authorization_rejected_total);
                            });
                            return Ok(rescored
                                .into_iter()
                                .map(|(row_id, score)| {
                                    (row_id, RetrieverScore::SparseDotProduct(score))
                                })
                                .collect());
                        }
                        let mut candidates = index.score_candidates(query, context)?;
                        let total_candidates = candidates.len();
                        let mut breadth = (*k).max(1);
                        let mut checked_prefix = 0usize;
                        let mut eligible_hits: Vec<(RowId, RetrieverScore)> =
                            Vec::with_capacity((*k).min(total_candidates));
                        // Cumulative trace counters across widening iterations
                        // (same §7.5 / P2-03 accounting as ANN).
                        let mut unique_seen: std::collections::HashSet<RowId> =
                            std::collections::HashSet::new();
                        let mut hard_filter_rejected_seen: std::collections::HashSet<RowId> =
                            std::collections::HashSet::new();
                        let mut allowed_rejected_seen: std::collections::HashSet<RowId> =
                            std::collections::HashSet::new();
                        let mut raw_candidates_total: usize = 0;
                        let mut visibility_rejected_total: usize = 0;
                        let mut authorization_rejected_total: usize = 0;
                        loop {
                            if let Some(context) = context {
                                context.checkpoint()?;
                            }
                            let raw = candidates.select_prefix(breadth, context)?;
                            raw_candidates_total = raw_candidates_total.saturating_add(raw.len());
                            for &(row_id, _) in raw {
                                unique_seen.insert(row_id);
                                if allowed.is_some_and(|allowed| !allowed.contains(&row_id)) {
                                    allowed_rejected_seen.insert(row_id);
                                }
                                if hard_filter.is_some_and(|filter| !filter.contains(row_id.0)) {
                                    hard_filter_rejected_seen.insert(row_id);
                                }
                            }
                            let newly_exposed = &raw[checked_prefix..];
                            checked_prefix = raw.len();
                            let unchecked: Vec<RowId> = newly_exposed
                                .iter()
                                .map(|(row_id, _)| *row_id)
                                .filter(|row_id| {
                                    hard_filter.is_none_or(|filter| filter.contains(row_id.0))
                                        && allowed.is_none_or(|allowed| allowed.contains(row_id))
                                })
                                .collect();
                            let visible = self.eligible_candidate_ids_with_ctx(
                                &unchecked, *column_id, context, read_ctx,
                            )?;
                            visibility_rejected_total = visibility_rejected_total
                                .saturating_add(unchecked.len().saturating_sub(visible.len()));
                            let visible_vec: Vec<RowId> = unchecked
                                .iter()
                                .copied()
                                .filter(|row_id| visible.contains(row_id))
                                .collect();
                            let eligible = if let Some(authorization) = candidate_authorization {
                                if authorization.security.rls_enabled(authorization.table)
                                    && !authorization.principal.is_admin
                                    && !visible_vec.is_empty()
                                {
                                    let allowed = self.policy_allowed_candidate_ids_with_ctx(
                                        &visible_vec,
                                        snapshot,
                                        authorization,
                                        context,
                                        read_ctx,
                                    )?;
                                    authorization_rejected_total = authorization_rejected_total
                                        .saturating_add(
                                            visible_vec.len().saturating_sub(allowed.len()),
                                        );
                                    allowed
                                } else {
                                    visible
                                }
                            } else {
                                visible
                            };
                            for &(row_id, score) in newly_exposed {
                                if eligible.contains(&row_id) {
                                    eligible_hits
                                        .push((row_id, RetrieverScore::SparseDotProduct(score)));
                                    if eligible_hits.len() >= *k {
                                        break;
                                    }
                                }
                            }
                            if eligible_hits.len() >= *k || checked_prefix >= total_candidates {
                                break;
                            }
                            let next = breadth.saturating_mul(2);
                            if next == breadth {
                                break;
                            }
                            breadth = next;
                        }
                        let unique_count = unique_seen.len();
                        let duplicate_count = raw_candidates_total.saturating_sub(unique_count);
                        crate::trace::QueryTrace::record(|trace| {
                            trace.raw_candidates =
                                trace.raw_candidates.saturating_add(raw_candidates_total);
                            trace.unique_candidates =
                                trace.unique_candidates.saturating_add(unique_count);
                            trace.duplicate_candidates =
                                trace.duplicate_candidates.saturating_add(duplicate_count);
                            trace.hard_filter_rejected = trace
                                .hard_filter_rejected
                                .saturating_add(hard_filter_rejected_seen.len());
                            trace.visibility_rejected = trace
                                .visibility_rejected
                                .saturating_add(visibility_rejected_total);
                            trace.authorization_rejected =
                                trace.authorization_rejected.saturating_add(
                                    authorization_rejected_total
                                        .saturating_add(allowed_rejected_seen.len()),
                                );
                        });
                        if let Some(buffer) = &mut read_ctx.completion {
                            *buffer = candidates.into_scores();
                        }
                        Ok(eligible_hits)
                    })
                    .transpose()?
                    .unwrap_or_default()
            }
            Retriever::MinHash {
                column_id,
                members,
                k,
            } => {
                let needs_visible = self.schema.clustered
                    || self.reused_nonclustered_row_ids
                    || self.has_pending_mutations()
                    || self.table_snapshot_is_historical(snapshot, context)?;
                self.minhash
                    .get(column_id)
                    .map(|index| -> Result<Vec<_>> {
                        let mut hashes = Vec::with_capacity(members.len());
                        for member in members {
                            if let Some(context) = context {
                                context.consume(crate::query::work_units(
                                    member.encoded_len(),
                                    crate::query::PARSE_WORK_QUANTUM,
                                ))?;
                            }
                            hashes.push(member.hash_v1());
                        }
                        if needs_visible {
                            let Some(qsig) =
                                index.query_signature_with_context(&hashes, context)?
                            else {
                                return Ok(Vec::new());
                            };
                            let raw_candidates =
                                index.candidate_row_ids_for_sig_with_context(&qsig, context)?;
                            let raw_candidates_total = raw_candidates.len();
                            let mut unique_seen: std::collections::HashSet<RowId> =
                                std::collections::HashSet::with_capacity(raw_candidates_total);
                            let mut hard_filter_rejected_seen: std::collections::HashSet<RowId> =
                                std::collections::HashSet::new();
                            let mut allowed_rejected_seen: std::collections::HashSet<RowId> =
                                std::collections::HashSet::new();
                            for &row_id in &raw_candidates {
                                unique_seen.insert(row_id);
                                if allowed.is_some_and(|allowed| !allowed.contains(&row_id)) {
                                    allowed_rejected_seen.insert(row_id);
                                }
                                if hard_filter.is_some_and(|filter| !filter.contains(row_id.0)) {
                                    hard_filter_rejected_seen.insert(row_id);
                                }
                            }
                            let mut authorization_rejected_total = allowed_rejected_seen.len();
                            let unchecked: Vec<RowId> = raw_candidates
                                .into_iter()
                                .filter(|row_id| {
                                    hard_filter.is_none_or(|filter| filter.contains(row_id.0))
                                        && allowed.is_none_or(|allowed| allowed.contains(row_id))
                                })
                                .collect();
                            let visible = self.eligible_candidate_ids_with_ctx(
                                &unchecked, *column_id, context, read_ctx,
                            )?;
                            let visibility_rejected_total =
                                unchecked.len().saturating_sub(visible.len());
                            let visible_vec: Vec<RowId> = unchecked
                                .into_iter()
                                .filter(|row_id| visible.contains(row_id))
                                .collect();
                            let eligible = if let Some(authorization) = candidate_authorization {
                                if authorization.security.rls_enabled(authorization.table)
                                    && !authorization.principal.is_admin
                                    && !visible_vec.is_empty()
                                {
                                    let allowed = self.policy_allowed_candidate_ids_with_ctx(
                                        &visible_vec,
                                        snapshot,
                                        authorization,
                                        context,
                                        read_ctx,
                                    )?;
                                    authorization_rejected_total = authorization_rejected_total
                                        .saturating_add(
                                            visible_vec.len().saturating_sub(allowed.len()),
                                        );
                                    allowed
                                } else {
                                    visible
                                }
                            } else {
                                visible
                            };
                            let eligible_vec: Vec<RowId> = visible_vec
                                .into_iter()
                                .filter(|row_id| eligible.contains(row_id))
                                .collect();
                            let gathered = read_ctx.gather_column_for_rids_with_context(
                                &eligible_vec,
                                *column_id,
                                context,
                            )?;
                            let predicate_column =
                                self.index_predicate_column(IndexKind::MinHash, *column_id);
                            let predicate_values: HashMap<RowId, Value> =
                                if let Some(pred_column) = predicate_column {
                                    read_ctx
                                        .gather_column_for_rids_with_context(
                                            &eligible_vec,
                                            pred_column,
                                            context,
                                        )?
                                        .into_iter()
                                        .collect()
                                } else {
                                    HashMap::new()
                                };
                            let mut rescored: Vec<(RowId, f32)> =
                                Vec::with_capacity(gathered.len());
                            for (index_pos, (row_id, cell)) in gathered.into_iter().enumerate() {
                                if index_pos & 255 == 0 {
                                    if let Some(ctx) = context {
                                        ctx.checkpoint()?;
                                    }
                                }
                                if let Some(pred_column) = predicate_column {
                                    let pred =
                                        predicate_values.get(&row_id).unwrap_or(&Value::Null);
                                    if !self.index_predicate_value_allows(
                                        IndexKind::MinHash,
                                        *column_id,
                                        pred_column,
                                        pred,
                                    ) {
                                        continue;
                                    }
                                }
                                if let Value::Bytes(bytes) = cell {
                                    if let Some(score) = index
                                        .score_visible_bytes_with_sig_and_context(
                                            &qsig, &bytes, context,
                                        )?
                                    {
                                        rescored.push((row_id, score));
                                    }
                                }
                            }
                            rescored.sort_by(|left, right| {
                                right
                                    .1
                                    .total_cmp(&left.1)
                                    .then_with(|| left.0.cmp(&right.0))
                            });
                            rescored.truncate(*k);
                            let unique_count = unique_seen.len();
                            let duplicate_count = raw_candidates_total.saturating_sub(unique_count);
                            crate::trace::QueryTrace::record(|trace| {
                                trace.raw_candidates =
                                    trace.raw_candidates.saturating_add(raw_candidates_total);
                                trace.unique_candidates =
                                    trace.unique_candidates.saturating_add(unique_count);
                                trace.duplicate_candidates =
                                    trace.duplicate_candidates.saturating_add(duplicate_count);
                                trace.hard_filter_rejected = trace
                                    .hard_filter_rejected
                                    .saturating_add(hard_filter_rejected_seen.len());
                                trace.visibility_rejected = trace
                                    .visibility_rejected
                                    .saturating_add(visibility_rejected_total);
                                trace.authorization_rejected = trace
                                    .authorization_rejected
                                    .saturating_add(authorization_rejected_total);
                            });
                            return Ok(rescored
                                .into_iter()
                                .map(|(row_id, score)| {
                                    (row_id, RetrieverScore::MinHashEstimatedJaccard(score))
                                })
                                .collect());
                        }
                        let mut breadth = (*k).max(1);
                        let mut eligibility = std::collections::HashMap::new();
                        let mut unique_seen: std::collections::HashSet<RowId> =
                            std::collections::HashSet::new();
                        let mut hard_filter_rejected_seen: std::collections::HashSet<RowId> =
                            std::collections::HashSet::new();
                        let mut allowed_rejected_seen: std::collections::HashSet<RowId> =
                            std::collections::HashSet::new();
                        let mut raw_candidates_total: usize = 0;
                        let mut visibility_rejected_total: usize = 0;
                        let mut authorization_rejected_total: usize = 0;
                        let filtered = loop {
                            if let Some(context) = context {
                                context.checkpoint()?;
                            }
                            let raw = index.search_with_context(&hashes, breadth, context)?;
                            raw_candidates_total = raw_candidates_total.saturating_add(raw.len());
                            for &(row_id, _) in &raw {
                                unique_seen.insert(row_id);
                                if allowed.is_some_and(|allowed| !allowed.contains(&row_id)) {
                                    allowed_rejected_seen.insert(row_id);
                                }
                                if hard_filter.is_some_and(|filter| !filter.contains(row_id.0)) {
                                    hard_filter_rejected_seen.insert(row_id);
                                }
                            }
                            let unchecked: Vec<_> = raw
                                .iter()
                                .map(|(row_id, _)| *row_id)
                                .filter(|row_id| !eligibility.contains_key(row_id))
                                .filter(|row_id| {
                                    hard_filter.is_none_or(|filter| filter.contains(row_id.0))
                                        && allowed.is_none_or(|allowed| allowed.contains(row_id))
                                })
                                .collect();
                            let visible = self.eligible_candidate_ids_with_ctx(
                                &unchecked, *column_id, context, read_ctx,
                            )?;
                            visibility_rejected_total = visibility_rejected_total
                                .saturating_add(unchecked.len().saturating_sub(visible.len()));
                            let visible_vec: Vec<RowId> = unchecked
                                .iter()
                                .copied()
                                .filter(|row_id| visible.contains(row_id))
                                .collect();
                            let eligible = if let Some(authorization) = candidate_authorization {
                                if authorization.security.rls_enabled(authorization.table)
                                    && !authorization.principal.is_admin
                                    && !visible_vec.is_empty()
                                {
                                    let allowed = self.policy_allowed_candidate_ids_with_ctx(
                                        &visible_vec,
                                        snapshot,
                                        authorization,
                                        context,
                                        read_ctx,
                                    )?;
                                    authorization_rejected_total = authorization_rejected_total
                                        .saturating_add(
                                            visible_vec.len().saturating_sub(allowed.len()),
                                        );
                                    allowed
                                } else {
                                    visible
                                }
                            } else {
                                visible
                            };
                            for row_id in unchecked {
                                eligibility.insert(row_id, eligible.contains(&row_id));
                            }
                            let filtered: Vec<_> = raw
                                .iter()
                                .filter(|(row_id, _)| {
                                    eligibility.get(row_id).copied().unwrap_or(false)
                                })
                                .take(*k)
                                .map(|(row_id, score)| {
                                    (*row_id, RetrieverScore::MinHashEstimatedJaccard(*score))
                                })
                                .collect();
                            if filtered.len() >= *k || raw.len() < breadth {
                                break filtered;
                            }
                            let next = breadth.saturating_mul(2);
                            if next == breadth {
                                break filtered;
                            }
                            breadth = next;
                        };
                        let unique_count = unique_seen.len();
                        let duplicate_count = raw_candidates_total.saturating_sub(unique_count);
                        crate::trace::QueryTrace::record(|trace| {
                            trace.raw_candidates =
                                trace.raw_candidates.saturating_add(raw_candidates_total);
                            trace.unique_candidates =
                                trace.unique_candidates.saturating_add(unique_count);
                            trace.duplicate_candidates =
                                trace.duplicate_candidates.saturating_add(duplicate_count);
                            trace.hard_filter_rejected = trace
                                .hard_filter_rejected
                                .saturating_add(hard_filter_rejected_seen.len());
                            trace.visibility_rejected = trace
                                .visibility_rejected
                                .saturating_add(visibility_rejected_total);
                            trace.authorization_rejected =
                                trace.authorization_rejected.saturating_add(
                                    authorization_rejected_total
                                        .saturating_add(allowed_rejected_seen.len()),
                                );
                        });
                        Ok(filtered)
                    })
                    .transpose()?
                    .unwrap_or_default()
            }
            Retriever::Bm25 {
                column_id,
                query,
                k,
            } => self.retrieve_bm25(
                *column_id,
                query,
                *k,
                snapshot,
                hard_filter,
                allowed,
                candidate_authorization,
                context,
                read_ctx,
            )?,
        };
        let requested_k = match retriever {
            Retriever::Ann { k, .. }
            | Retriever::Sparse { k, .. }
            | Retriever::MinHash { k, .. }
            | Retriever::LearnedSparse { k, .. }
            | Retriever::Bm25 { k, .. } => *k,
        };
        crate::trace::QueryTrace::record(|trace| {
            trace.final_hits = scored.len();
            if scored.len() < requested_k {
                trace.underfill_reason = Some(if trace.candidate_cap_hit {
                    "candidate_cap"
                } else {
                    "eligible_candidates_exhausted"
                });
            }
        });
        let elapsed = started.elapsed().as_nanos() as u64;
        crate::trace::QueryTrace::record(|trace| {
            match retriever {
                Retriever::Ann { .. } => {
                    trace.ann_candidate_nanos = trace.ann_candidate_nanos.saturating_add(elapsed);
                    if let Retriever::Ann { column_id, .. } = retriever {
                        if let Some(index) = self.ann.get(column_id) {
                            trace.ann_algorithm = Some(index.algorithm());
                            trace.ann_quantization = Some(index.quantization());
                            trace.ann_backend = Some(index.backend_name());
                        }
                    }
                }
                Retriever::LearnedSparse { .. } | Retriever::Sparse { .. } => {
                    trace.sparse_candidate_nanos =
                        trace.sparse_candidate_nanos.saturating_add(elapsed)
                }
                Retriever::MinHash { .. } => {
                    trace.minhash_candidate_nanos =
                        trace.minhash_candidate_nanos.saturating_add(elapsed)
                }
                Retriever::Bm25 { .. } => {
                    trace.sparse_candidate_nanos =
                        trace.sparse_candidate_nanos.saturating_add(elapsed)
                }
            }
            trace.candidate_count = trace.candidate_count.saturating_add(scored.len());
        });
        Ok(scored
            .into_iter()
            .enumerate()
            .map(|(rank, (row_id, score))| RetrieverHit {
                row_id,
                rank: rank + 1,
                score,
            })
            .collect())
    }

    fn eligible_candidate_ids(
        &self,
        candidates: &[RowId],
        column_id: u16,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<std::collections::HashSet<RowId>> {
        let now = context.map_or_else(unix_nanos_now, |context| context.query_time_nanos());
        let mut read_ctx = SearchReadContext::new(self, snapshot, now);
        self.eligible_candidate_ids_with_ctx(candidates, column_id, context, &mut read_ctx)
    }

    fn eligible_candidate_ids_with_ctx(
        &self,
        candidates: &[RowId],
        _column_id: u16,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<std::collections::HashSet<RowId>> {
        let started = std::time::Instant::now();
        let mut eligible = std::collections::HashSet::with_capacity(candidates.len());
        for &row_id in candidates {
            if let Some(context) = context {
                context.consume(1)?;
            }
            if read_ctx.resolve_live(row_id)? {
                eligible.insert(row_id);
            }
        }
        crate::trace::QueryTrace::record(|trace| {
            trace.visibility_nanos = trace
                .visibility_nanos
                .saturating_add(started.elapsed().as_nanos() as u64);
        });
        Ok(eligible)
    }

    fn eligible_and_authorized_candidate_ids_with_ctx(
        &self,
        candidates: &[RowId],
        column_id: u16,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<std::collections::HashSet<RowId>> {
        let eligible =
            self.eligible_candidate_ids_with_ctx(candidates, column_id, context, read_ctx)?;
        let Some(authorization) = authorization else {
            return Ok(eligible);
        };
        let candidates: Vec<_> = eligible.into_iter().collect();
        self.policy_allowed_candidate_ids_with_ctx(
            &candidates,
            snapshot,
            authorization,
            context,
            read_ctx,
        )
    }

    fn policy_allowed_candidate_ids(
        &self,
        candidates: &[RowId],
        snapshot: Snapshot,
        authorization: &crate::security::CandidateAuthorization<'_>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<std::collections::HashSet<RowId>> {
        let query_now = context.map_or_else(unix_nanos_now, |context| context.query_time_nanos());
        let mut read_ctx = SearchReadContext::new(self, snapshot, query_now);
        self.policy_allowed_candidate_ids_with_ctx(
            candidates,
            snapshot,
            authorization,
            context,
            &mut read_ctx,
        )
    }

    fn policy_allowed_candidate_ids_with_ctx(
        &self,
        candidates: &[RowId],
        snapshot: Snapshot,
        authorization: &crate::security::CandidateAuthorization<'_>,
        context: Option<&crate::query::AiExecutionContext>,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<std::collections::HashSet<RowId>> {
        let started = std::time::Instant::now();
        if candidates.is_empty()
            || authorization.principal.is_admin
            || !authorization.security.rls_enabled(authorization.table)
        {
            return Ok(candidates.iter().copied().collect());
        }
        if let Some(context) = context {
            context.checkpoint()?;
        }
        let mut live_candidates: Vec<RowId> = Vec::with_capacity(candidates.len());
        let mut rows: std::collections::HashMap<RowId, Row> =
            std::collections::HashMap::with_capacity(candidates.len());
        for (idx, &row_id) in candidates.iter().enumerate() {
            if idx & 255 == 0 {
                if let Some(context) = context {
                    context.checkpoint()?;
                }
            }
            if read_ctx.resolve_live(row_id)? {
                live_candidates.push(row_id);
                rows.insert(
                    row_id,
                    Row {
                        row_id,
                        committed_epoch: snapshot.epoch,
                        columns: std::collections::HashMap::new(),
                        deleted: false,
                        commit_ts: None,
                    },
                );
            }
        }
        let columns = authorization
            .security
            .select_policy_columns(authorization.table, authorization.principal);
        let mut decoded = 0usize;
        for column_id in &columns {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            for (row_id, value) in read_ctx.gather_column_for_rids_with_context(
                &live_candidates,
                *column_id,
                context,
            )? {
                if let Some(row) = rows.get_mut(&row_id) {
                    row.columns.insert(*column_id, value);
                    decoded = decoded.saturating_add(1);
                }
            }
        }
        if let Some(context) = context {
            context.consume(candidates.len().saturating_add(decoded))?;
        }
        let allowed = rows
            .into_values()
            .filter_map(|row| {
                authorization
                    .security
                    .row_allowed(
                        authorization.table,
                        crate::security::PolicyCommand::Select,
                        &row,
                        authorization.principal,
                        false,
                    )
                    .then_some(row.row_id)
            })
            .collect();
        crate::trace::QueryTrace::record(|trace| {
            trace.rls_rows_evaluated = trace.rls_rows_evaluated.saturating_add(candidates.len());
            trace.rls_policy_columns_decoded =
                trace.rls_policy_columns_decoded.saturating_add(decoded);
            trace.authorization_nanos = trace
                .authorization_nanos
                .saturating_add(started.elapsed().as_nanos() as u64);
        });
        Ok(allowed)
    }

    /// Filter-aware union and reciprocal-rank fusion over scored retrievers.
    pub fn search(
        &mut self,
        request: &crate::query::SearchRequest,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.search_with_allowed(request, None)
    }

    pub fn search_at(
        &mut self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorized: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.search_at_with_allowed(request, snapshot, authorized)
    }

    pub fn search_with_allowed(
        &mut self,
        request: &crate::query::SearchRequest,
        authorized: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.search_at_with_allowed(request, self.snapshot(), authorized)
    }

    pub fn search_at_with_allowed(
        &mut self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorized: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.search_at_with_allowed_and_context(request, snapshot, authorized, None)
    }

    pub fn search_at_with_allowed_and_context(
        &mut self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorized: Option<&std::collections::HashSet<RowId>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.ensure_indexes_complete()?;
        self.search_at_with_filters_and_context(request, snapshot, authorized, None, context, None)
    }

    pub fn search_at_with_candidate_authorization_and_context(
        &mut self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.ensure_indexes_complete()?;
        self.search_at_with_filters_and_context(
            request,
            snapshot,
            None,
            authorization,
            context,
            None,
        )
    }

    #[doc(hidden)]
    pub fn search_at_with_candidate_authorization_on_generation(
        &self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.search_at_with_filters_and_context(
            request,
            snapshot,
            None,
            authorization,
            context,
            None,
        )
    }

    #[doc(hidden)]
    pub fn search_at_with_candidate_authorization_on_generation_after(
        &self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        after: Option<crate::query::SearchAfter>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.search_at_with_filters_and_context(
            request,
            snapshot,
            None,
            authorization,
            context,
            after,
        )
    }

    fn search_at_with_filters_and_context(
        &self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorized: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        after: Option<crate::query::SearchAfter>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        self.require_select()?;
        self.search_at_with_filters_and_context_inner(
            request,
            snapshot,
            authorized,
            candidate_authorization,
            context,
            after,
            None,
            crate::query::MAX_FINAL_LIMIT,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn search_at_with_filters_and_context_inner(
        &self,
        request: &crate::query::SearchRequest,
        snapshot: Snapshot,
        authorized: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        after: Option<crate::query::SearchAfter>,
        providers: Option<&crate::embedding::RetrievalProviders<'_>>,
        max_limit: usize,
    ) -> Result<Vec<crate::query::SearchHit>> {
        use crate::query::{
            ComponentScore, Condition, Fusion, SearchHit, MAX_HARD_CONDITIONS,
            MAX_PROJECTION_COLUMNS, MAX_RETRIEVERS, MAX_RETRIEVER_WEIGHT,
        };
        let total_started = std::time::Instant::now();
        let rank_offset = after.map_or(0, |after| after.returned_count);
        if request.limit == 0 {
            return Err(MongrelError::InvalidArgument(
                "search limit must be > 0".into(),
            ));
        }
        if request.limit > max_limit {
            return Err(MongrelError::InvalidArgument(format!(
                "search limit exceeds {max_limit}"
            )));
        }
        if after.is_some_and(|cursor| !cursor.final_score.is_finite()) {
            return Err(MongrelError::InvalidArgument(
                "search-after score must be finite".into(),
            ));
        }
        if request.retrievers.is_empty() {
            return Err(MongrelError::InvalidArgument(
                "search requires at least one retriever".into(),
            ));
        }
        if request.retrievers.len() > MAX_RETRIEVERS {
            return Err(MongrelError::InvalidArgument(format!(
                "search exceeds {MAX_RETRIEVERS} retrievers"
            )));
        }
        if request.must.len() > MAX_HARD_CONDITIONS {
            return Err(MongrelError::InvalidArgument(format!(
                "search exceeds {MAX_HARD_CONDITIONS} hard conditions"
            )));
        }
        for condition in &request.must {
            self.validate_condition(condition)?;
        }
        if request.must.iter().any(|condition| {
            matches!(
                condition,
                Condition::Ann { .. }
                    | Condition::SparseMatch { .. }
                    | Condition::MinHashSimilar { .. }
            )
        }) {
            return Err(MongrelError::InvalidArgument(
                "ranked ANN, Sparse, and MinHash conditions must be retrievers, not must filters"
                    .into(),
            ));
        }
        for named in &request.retrievers {
            if let crate::query::Retriever::Ann { column_id, .. } = named.retriever {
                self.reject_raw_ann_if_model_bound(column_id)?;
            }
        }
        let mut names = std::collections::HashSet::new();
        for named in &request.retrievers {
            if named.name.is_empty()
                || named.name.len() > crate::query::MAX_RETRIEVER_NAME_BYTES
                || !names.insert(named.name.as_str())
            {
                return Err(MongrelError::InvalidArgument(format!(
                    "retriever names must be non-empty, unique, and at most {} UTF-8 bytes",
                    crate::query::MAX_RETRIEVER_NAME_BYTES
                )));
            }
            if !named.weight.is_finite()
                || named.weight < 0.0
                || named.weight > MAX_RETRIEVER_WEIGHT
            {
                return Err(MongrelError::InvalidArgument(format!(
                    "retriever weight must be finite, non-negative, and <= {MAX_RETRIEVER_WEIGHT}"
                )));
            }
            self.validate_retriever(&named.retriever)?;
        }
        let projection = request
            .projection
            .clone()
            .unwrap_or_else(|| self.schema.columns.iter().map(|column| column.id).collect());
        if projection.len() > MAX_PROJECTION_COLUMNS {
            return Err(MongrelError::InvalidArgument(format!(
                "projection exceeds {MAX_PROJECTION_COLUMNS} columns"
            )));
        }
        for column_id in &projection {
            if !self
                .schema
                .columns
                .iter()
                .any(|column| column.id == *column_id)
            {
                return Err(MongrelError::ColumnNotFound(column_id.to_string()));
            }
        }
        if let Some(crate::query::Rerank::ExactVector {
            embedding_column,
            query,
            candidate_limit,
            weight,
            ..
        }) = &request.rerank
        {
            if *candidate_limit < request.limit || *candidate_limit > crate::query::MAX_RETRIEVER_K
            {
                return Err(MongrelError::InvalidArgument(format!(
                    "rerank candidate_limit must be between search limit and {}",
                    crate::query::MAX_RETRIEVER_K
                )));
            }
            if !weight.is_finite() || *weight < 0.0 || *weight > MAX_RETRIEVER_WEIGHT {
                return Err(MongrelError::InvalidArgument(format!(
                    "rerank weight must be finite, non-negative, and <= {MAX_RETRIEVER_WEIGHT}"
                )));
            }
            let column = self
                .schema
                .columns
                .iter()
                .find(|column| column.id == *embedding_column)
                .ok_or_else(|| MongrelError::ColumnNotFound(embedding_column.to_string()))?;
            let crate::schema::TypeId::Embedding { dim } = column.ty else {
                return Err(MongrelError::InvalidArgument(format!(
                    "rerank column {embedding_column} is not an embedding"
                )));
            };
            if query.len() != dim as usize || query.iter().any(|value| !value.is_finite()) {
                return Err(MongrelError::InvalidArgument(format!(
                    "rerank query must contain {dim} finite values"
                )));
            }
        }

        let z_score = matches!(request.fusion, Fusion::WeightedZScore);
        if request.requires_local_search() {
            self.validate_local_search(request, providers, after)?;
        }

        let hard_filter_started = std::time::Instant::now();
        let hard_filter = if request.must.is_empty() {
            None
        } else {
            let query_time = context
                .map(|context| context.query_time_nanos())
                .unwrap_or_else(unix_nanos_now);
            let mut ordered_must: Vec<&crate::query::Condition> = request.must.iter().collect();
            if context.is_none() {
                ordered_must.sort_by_key(|c| condition_cost_rank(c));
            }
            let mut sets = Vec::with_capacity(ordered_must.len());
            let mut narrow_ctx: Option<SearchReadContext<'_>> = None;
            let mut short_circuited_empty = false;
            let can_narrow = !self.pending_private_mutations && self.pending_delete_rids.is_empty();
            for condition in ordered_must {
                if let Some(context) = context {
                    context.checkpoint()?;
                }
                if can_narrow && !sets.is_empty() && self.is_narrow_filterable_condition(condition)
                {
                    let mut cur = RowIdSet::intersect_many(std::mem::take(&mut sets));
                    if cur.is_empty() {
                        short_circuited_empty = true;
                        break;
                    }
                    if self.should_narrow_filter_condition(
                        condition,
                        cur.len(),
                        snapshot,
                        context,
                    )? {
                        let read_ctx = narrow_ctx.get_or_insert_with(|| {
                            SearchReadContext::new(self, snapshot, query_time)
                        });
                        self.filter_rids_by_narrow_condition(
                            &mut cur, condition, read_ctx, context, None,
                        )?;
                        if let Some(context) = context {
                            context.consume(cur.len().max(1))?;
                        }
                        if cur.is_empty() {
                            short_circuited_empty = true;
                            break;
                        }
                        sets.push(cur);
                        continue;
                    }
                    sets.push(cur);
                }
                let set =
                    self.resolve_condition_at(condition, snapshot, None, query_time, context)?;
                if let Some(context) = context {
                    context.consume(set.len().max(1))?;
                }
                if set.is_empty() {
                    short_circuited_empty = true;
                    break;
                }
                sets.push(set);
            }
            if short_circuited_empty {
                Some(RowIdSet::empty())
            } else {
                Some(RowIdSet::intersect_many(sets))
            }
        };
        crate::trace::QueryTrace::record(|trace| {
            trace.hard_filter_nanos = trace
                .hard_filter_nanos
                .saturating_add(hard_filter_started.elapsed().as_nanos() as u64);
        });
        if hard_filter.as_ref().is_some_and(RowIdSet::is_empty) {
            return Ok(Vec::new());
        }

        let constant = match request.fusion {
            Fusion::ReciprocalRank { constant } => constant,
            Fusion::WeightedZScore => 0,
        };
        let query_now = context.map_or_else(unix_nanos_now, |context| context.query_time_nanos());
        let mut read_ctx = SearchReadContext::new(self, snapshot, query_now);

        if !request.requires_local_search()
            && request.retrievers.len() == 1
            && request.rerank.is_none()
            && !force_generic_search_path()
        {
            return self.search_single_retriever(
                &request.retrievers[0],
                constant,
                request.limit,
                &projection,
                snapshot,
                hard_filter.as_ref(),
                authorized,
                candidate_authorization,
                context,
                after,
                rank_offset,
                total_started,
                &mut read_ctx,
            );
        }

        let mut retrievers: Vec<_> = request.retrievers.iter().collect();
        retrievers.sort_by(|a, b| a.name.cmp(&b.name));
        let mut fusion_nanos = 0u64;
        let mut fused: std::collections::HashMap<RowId, (f64, Vec<ComponentScore>)> =
            std::collections::HashMap::new();
        let mut buffers = Vec::new();
        let mut reservations = Vec::new();
        for named in &retrievers {
            if named.weight == 0.0 {
                continue;
            }
            if let Some(context) = context {
                context.checkpoint()?;
            }
            let resolved;
            let leg = if let crate::query::Retriever::LearnedSparse {
                column_id,
                query,
                k,
            } = &named.retriever
            {
                let source = self.sparse_source(*column_id)?;
                if let Some(ctx) = context {
                    ctx.consume(crate::query::work_units(
                        query.len(),
                        crate::query::PARSE_WORK_QUANTUM,
                    ))?;
                }
                let mut vectors = providers.expect("validated provider access").sparse(
                    source,
                    crate::SparseRole::Query,
                    &[query],
                )?;
                resolved = crate::query::Retriever::Sparse {
                    column_id: *column_id,
                    query: vectors.remove(0),
                    k: *k,
                };
                &resolved
            } else {
                &named.retriever
            };
            read_ctx.completion = z_score.then(Vec::new);
            let hits = self.retrieve_filtered_with_ctx(
                leg,
                snapshot,
                hard_filter.as_ref(),
                authorized,
                candidate_authorization,
                context,
                &mut read_ctx,
            )?;
            if let Some(buffer) = read_ctx.completion.take() {
                if let Some(providers) = providers {
                    reservations.push(
                        providers
                            .reserve(buffer.capacity() * std::mem::size_of::<(RowId, f64)>())?,
                    );
                }
                buffers.push(buffer);
            }
            let retriever_name: std::sync::Arc<str> = named.name.as_str().into();
            let fusion_started = std::time::Instant::now();
            for hit in hits {
                if let Some(context) = context {
                    context.consume(1)?;
                }
                let max_fused_candidates = context.map_or(
                    crate::query::MAX_FUSED_CANDIDATES,
                    crate::query::AiExecutionContext::max_fused_candidates,
                );
                if !fused.contains_key(&hit.row_id) && fused.len() >= max_fused_candidates {
                    return Err(MongrelError::WorkBudgetExceeded);
                }
                let entry = fused.entry(hit.row_id).or_default();
                if z_score {
                    continue;
                }
                let contribution = named.weight / (constant as f64 + hit.rank as f64);
                if !contribution.is_finite() {
                    return Err(MongrelError::InvalidArgument(
                        "retriever contribution must be finite".into(),
                    ));
                }
                entry.0 += contribution;
                if !entry.0.is_finite() {
                    return Err(MongrelError::InvalidArgument(
                        "fused score must be finite".into(),
                    ));
                }
                entry.1.push(ComponentScore {
                    retriever_name: retriever_name.clone(),
                    rank: hit.rank,
                    raw_score: hit.score,
                    contribution,
                });
            }
            fusion_nanos = fusion_nanos.saturating_add(fusion_started.elapsed().as_nanos() as u64);
        }
        if z_score && !fused.is_empty() {
            let start = std::time::Instant::now();
            if let Some(providers) = providers {
                reservations.push(providers.reserve(
                    fused.len() * (128 + retrievers.len() * std::mem::size_of::<ComponentScore>()),
                )?);
            }
            self.complete_z_scores(&retrievers, buffers, &mut fused, context, &mut read_ctx)?;
            fusion_nanos += start.elapsed().as_nanos() as u64;
        }
        let union_size = fused.len();
        let mut ranked: Vec<_> = fused
            .into_iter()
            .map(|(row_id, (fused_score, components))| {
                (row_id, fused_score, components, None, fused_score)
            })
            .collect();
        let cross = matches!(
            request.rerank,
            Some(crate::query::Rerank::CrossEncoder { .. })
        );
        let order = |a: &hybrid::Ranked, b: &hybrid::Ranked| {
            b.4.total_cmp(&a.4)
                .then_with(|| {
                    if cross {
                        b.1.total_cmp(&a.1)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| a.0.cmp(&b.0))
        };
        if !ranked.is_empty()
            && matches!(
                request.rerank,
                Some(
                    crate::query::Rerank::AdjacentPairs { .. }
                        | crate::query::Rerank::CrossEncoder { .. }
                )
            )
        {
            self.rerank_text(request, &mut ranked, context, &mut read_ctx, providers)?;
        }
        if let Some(crate::query::Rerank::ExactVector {
            embedding_column,
            query,
            metric,
            candidate_limit,
            weight,
        }) = &request.rerank
        {
            let fused_order = |a: &hybrid::Ranked, b: &hybrid::Ranked| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            };
            let selection_started = std::time::Instant::now();
            if let Some(context) = context {
                context.consume(ranked.len())?;
            }
            if ranked.len() > *candidate_limit {
                let (_, _, _) = ranked.select_nth_unstable_by(*candidate_limit, fused_order);
                ranked.truncate(*candidate_limit);
            }
            ranked.sort_by(fused_order);
            fusion_nanos =
                fusion_nanos.saturating_add(selection_started.elapsed().as_nanos() as u64);
            let row_ids: Vec<RowId> = ranked.iter().map(|(row_id, ..)| *row_id).collect();
            if let Some(context) = context {
                context.consume(row_ids.len())?;
            }
            let vector_work =
                crate::query::work_units(query.len(), crate::query::VECTOR_WORK_QUANTUM);
            let query_norm = if matches!(metric, crate::query::VectorMetric::Cosine) {
                if let Some(context) = context {
                    context.consume(vector_work)?;
                }
                query
                    .iter()
                    .map(|value| f64::from(*value).powi(2))
                    .sum::<f64>()
                    .sqrt()
            } else {
                0.0
            };
            let dense_ann = self.eligible_dense_hnsw_for_exact_rerank(
                *embedding_column,
                query.len(),
                snapshot,
                context,
            )?;
            let mut scores = std::collections::HashMap::with_capacity(row_ids.len());
            let mut gather_nanos: u64 = 0;
            let mut score_nanos: u64 = 0;
            let mut ann_reused: usize = 0;
            let mut storage_gathered: usize = 0;

            let fallback_row_ids = if let Some(ann_index) = dense_ann {
                let score_started = std::time::Instant::now();
                let mut fallback = Vec::new();
                for (idx, &row_id) in row_ids.iter().enumerate() {
                    if idx & 255 == 0 {
                        if let Some(ctx) = context {
                            ctx.checkpoint()?;
                        }
                    }
                    if !read_ctx.resolved.contains_key(&row_id) {
                        let _ = read_ctx.resolve_live(row_id)?;
                    }
                    if matches!(
                        read_ctx.resolved.get(&row_id),
                        None | Some(ResolvedCandidate::Absent)
                    ) {
                        continue;
                    }
                    if let Some(vector) = ann_index
                        .exact_dense_vector(row_id)
                        .filter(|v| v.len() == query.len())
                    {
                        let score = Self::score_exact_rerank_vector(
                            query,
                            query_norm,
                            vector,
                            *metric,
                            vector_work,
                            context,
                        )?;
                        scores.insert(row_id, score);
                        ann_reused = ann_reused.saturating_add(1);
                    } else {
                        fallback.push(row_id);
                    }
                }
                score_nanos = score_nanos.saturating_add(score_started.elapsed().as_nanos() as u64);
                fallback
            } else {
                row_ids
            };

            if !fallback_row_ids.is_empty() {
                storage_gathered = fallback_row_ids.len();
                let gather_started = std::time::Instant::now();
                let vectors = read_ctx.gather_column_for_rids_with_context(
                    &fallback_row_ids,
                    *embedding_column,
                    context,
                )?;
                gather_nanos =
                    gather_nanos.saturating_add(gather_started.elapsed().as_nanos() as u64);
                let score_started = std::time::Instant::now();
                for (row_id, value) in vectors {
                    if let Some(meta) = value.generated_embedding_metadata() {
                        if !crate::embedding_jobs::embedding_status_is_ann_eligible(meta.status) {
                            continue;
                        }
                    }
                    let Some(vector) = value.as_embedding() else {
                        continue;
                    };
                    let score = Self::score_exact_rerank_vector(
                        query,
                        query_norm,
                        vector,
                        *metric,
                        vector_work,
                        context,
                    )?;
                    scores.insert(row_id, score);
                }
                score_nanos = score_nanos.saturating_add(score_started.elapsed().as_nanos() as u64);
            }
            let max_euclidean_distance = scores.values().copied().reduce(f32::max);
            let mut reranked = Vec::with_capacity(ranked.len());
            for (row_id, fused_score, components, _, _) in ranked.drain(..) {
                let Some(score) = scores.get(&row_id).copied() else {
                    reranked.push((row_id, fused_score, components, None, fused_score));
                    continue;
                };
                let ordering_score = match metric {
                    crate::query::VectorMetric::Euclidean => f64::from(
                        max_euclidean_distance
                            .expect("Euclidean score requires a maximum distance")
                            - score,
                    ),
                    crate::query::VectorMetric::Cosine | crate::query::VectorMetric::DotProduct => {
                        f64::from(score)
                    }
                };
                let final_score =
                    fused_score + *weight * ordering_score / (f64::from(constant) + 1.0);
                if !final_score.is_finite() {
                    return Err(MongrelError::InvalidArgument(
                        "final rerank score must be finite".into(),
                    ));
                }
                reranked.push((row_id, fused_score, components, Some(score), final_score));
            }
            ranked = reranked;
            ranked.sort_by(order);
            crate::trace::QueryTrace::record(|trace| {
                trace.exact_vector_gather_nanos =
                    trace.exact_vector_gather_nanos.saturating_add(gather_nanos);
                trace.exact_vector_score_nanos =
                    trace.exact_vector_score_nanos.saturating_add(score_nanos);
                trace.exact_vector_ann_reused =
                    trace.exact_vector_ann_reused.saturating_add(ann_reused);
                trace.exact_vector_storage_gathered = trace
                    .exact_vector_storage_gathered
                    .saturating_add(storage_gathered);
            });
        }
        if let Some(after) = after {
            ranked.retain(|(row_id, _, _, _, final_score)| {
                final_score.total_cmp(&after.final_score).is_lt()
                    || (final_score.total_cmp(&after.final_score).is_eq() && *row_id > after.row_id)
            });
        }
        let projection_started = std::time::Instant::now();
        let sentinel = projection
            .first()
            .copied()
            .or_else(|| self.schema.columns.first().map(|column| column.id));
        let mut out = Vec::with_capacity(request.limit.min(ranked.len()));
        let mut projection_rows = 0usize;
        let mut projection_cells = 0usize;
        while out.len() < request.limit && !ranked.is_empty() {
            if let Some(context) = context {
                context.checkpoint()?;
                context.consume(ranked.len())?;
            }
            let needed = request.limit - out.len();
            // Candidates in `ranked` are already resolved live and authorized
            // at `snapshot`, so hydrate only `needed` rows first and loop for
            // extras only if a row unexpectedly fails hydration.
            let window_size = ranked.len().min(needed);
            let selection_started = std::time::Instant::now();
            let mut remainder = if ranked.len() > window_size {
                let (_, _, _) = ranked.select_nth_unstable_by(window_size, order);
                ranked.split_off(window_size)
            } else {
                Vec::new()
            };
            ranked.sort_by(order);
            fusion_nanos =
                fusion_nanos.saturating_add(selection_started.elapsed().as_nanos() as u64);
            let row_ids: Vec<RowId> = ranked.iter().map(|(row_id, ..)| *row_id).collect();
            let gathered_columns = projection.len().max(usize::from(sentinel.is_some()));
            if let Some(context) = context {
                context.consume(row_ids.len().saturating_mul(gathered_columns))?;
            }
            projection_rows = projection_rows.saturating_add(row_ids.len());
            projection_cells =
                projection_cells.saturating_add(row_ids.len().saturating_mul(gathered_columns));
            let hydrated = read_ctx.hydrate_window(&row_ids, &projection, context)?;
            for (
                (row_id, fused_score, mut components, exact_rerank_score, final_score),
                maybe_cells,
            ) in ranked.drain(..).zip(hydrated)
            {
                let Some(cells) = maybe_cells else {
                    continue;
                };
                components.sort_by(|a, b| a.retriever_name.cmp(&b.retriever_name));
                let final_rank = rank_offset.saturating_add(out.len()).saturating_add(1);
                out.push(SearchHit {
                    row_id,
                    cells,
                    components,
                    fused_score,
                    exact_rerank_score,
                    final_score,
                    final_rank,
                });
                if out.len() == request.limit {
                    break;
                }
            }
            ranked.append(&mut remainder);
        }
        crate::trace::QueryTrace::record(|trace| {
            if request.requires_local_search() {
                trace.final_hits = out.len();
                trace.underfill_reason =
                    (out.len() < request.limit).then_some(if trace.candidate_cap_hit {
                        "candidate_cap"
                    } else {
                        "eligible_candidates_exhausted"
                    });
            }
            trace.union_size = union_size;
            trace.fusion_nanos = trace.fusion_nanos.saturating_add(fusion_nanos);
            trace.projection_nanos = trace
                .projection_nanos
                .saturating_add(projection_started.elapsed().as_nanos() as u64);
            trace.total_nanos = trace
                .total_nanos
                .saturating_add(total_started.elapsed().as_nanos() as u64);
            trace.projection_rows = trace.projection_rows.saturating_add(projection_rows);
            trace.projection_cells = trace.projection_cells.saturating_add(projection_cells);
            if let Some(context) = context {
                trace.work_consumed = trace.work_consumed.saturating_add(context.consumed_work());
            }
        });
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_single_retriever(
        &self,
        named: &crate::query::NamedRetriever,
        constant: u32,
        limit: usize,
        projection: &[u16],
        snapshot: Snapshot,
        hard_filter: Option<&RowIdSet>,
        authorized: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
        after: Option<crate::query::SearchAfter>,
        rank_offset: usize,
        total_started: std::time::Instant,
        read_ctx: &mut SearchReadContext<'_>,
    ) -> Result<Vec<crate::query::SearchHit>> {
        use crate::query::{ComponentScore, SearchHit};

        let mut fusion_nanos = 0u64;
        if named.weight == 0.0 {
            crate::trace::QueryTrace::record(|trace| {
                trace.single_retriever_fast_path = true;
                trace.union_size = 0;
                trace.total_nanos = trace
                    .total_nanos
                    .saturating_add(total_started.elapsed().as_nanos() as u64);
                if let Some(context) = context {
                    trace.work_consumed =
                        trace.work_consumed.saturating_add(context.consumed_work());
                }
            });
            return Ok(Vec::new());
        }
        if let Some(context) = context {
            context.checkpoint()?;
        }
        let hits = self.retrieve_filtered_with_ctx(
            &named.retriever,
            snapshot,
            hard_filter,
            authorized,
            candidate_authorization,
            context,
            read_ctx,
        )?;
        let fusion_started = std::time::Instant::now();
        let retriever_name: std::sync::Arc<str> = named.name.as_str().into();
        let max_fused_candidates = context.map_or(
            crate::query::MAX_FUSED_CANDIDATES,
            crate::query::AiExecutionContext::max_fused_candidates,
        );
        let mut ranked: Vec<(RowId, f64, ComponentScore)> = Vec::with_capacity(hits.len());
        for hit in hits {
            if let Some(context) = context {
                context.consume(1)?;
            }
            let contribution = named.weight / (constant as f64 + hit.rank as f64);
            if !contribution.is_finite() {
                return Err(MongrelError::InvalidArgument(
                    "retriever contribution must be finite".into(),
                ));
            }
            if ranked.len() >= max_fused_candidates {
                return Err(MongrelError::WorkBudgetExceeded);
            }
            ranked.push((
                hit.row_id,
                contribution,
                ComponentScore {
                    retriever_name: retriever_name.clone(),
                    rank: hit.rank,
                    raw_score: hit.score,
                    contribution,
                },
            ));
        }
        let union_size = ranked.len();
        // Hits arrive in ascending rank (non-increasing contribution), so only
        // equal-score floating-point ties can be out of ascending `RowId` order.
        if ranked.windows(2).any(|w| {
            let cmp = w[1].1.total_cmp(&w[0].1);
            cmp.is_gt() || (cmp.is_eq() && w[1].0 < w[0].0)
        }) {
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        if let Some(after) = after {
            ranked.retain(|(row_id, final_score, _)| {
                final_score.total_cmp(&after.final_score).is_lt()
                    || (final_score.total_cmp(&after.final_score).is_eq() && *row_id > after.row_id)
            });
        }
        fusion_nanos = fusion_nanos.saturating_add(fusion_started.elapsed().as_nanos() as u64);

        let projection_started = std::time::Instant::now();
        let sentinel = projection
            .first()
            .copied()
            .or_else(|| self.schema.columns.first().map(|column| column.id));
        let mut out = Vec::with_capacity(limit.min(ranked.len()));
        let mut projection_rows = 0usize;
        let mut projection_cells = 0usize;
        let mut cursor = 0usize;
        while out.len() < limit && cursor < ranked.len() {
            let remaining = ranked.len() - cursor;
            if let Some(context) = context {
                context.checkpoint()?;
                context.consume(remaining)?;
            }
            let needed = limit - out.len();
            let window_size = remaining.min(needed);
            let end = cursor + window_size;
            let row_ids: Vec<RowId> = ranked[cursor..end]
                .iter()
                .map(|(row_id, ..)| *row_id)
                .collect();
            let gathered_columns = projection.len().max(usize::from(sentinel.is_some()));
            if let Some(context) = context {
                context.consume(row_ids.len().saturating_mul(gathered_columns))?;
            }
            projection_rows = projection_rows.saturating_add(row_ids.len());
            projection_cells =
                projection_cells.saturating_add(row_ids.len().saturating_mul(gathered_columns));
            let hydrated = read_ctx.hydrate_window(&row_ids, projection, context)?;
            for (slot_idx, maybe_cells) in hydrated.into_iter().enumerate() {
                let Some(cells) = maybe_cells else {
                    continue;
                };
                let (row_id, score, ref component) = ranked[cursor + slot_idx];
                let final_rank = rank_offset.saturating_add(out.len()).saturating_add(1);
                out.push(SearchHit {
                    row_id,
                    cells,
                    components: vec![component.clone()],
                    fused_score: score,
                    exact_rerank_score: None,
                    final_score: score,
                    final_rank,
                });
                if out.len() == limit {
                    break;
                }
            }
            cursor = end;
        }
        crate::trace::QueryTrace::record(|trace| {
            trace.single_retriever_fast_path = true;
            trace.union_size = union_size;
            trace.fusion_nanos = trace.fusion_nanos.saturating_add(fusion_nanos);
            trace.projection_nanos = trace
                .projection_nanos
                .saturating_add(projection_started.elapsed().as_nanos() as u64);
            trace.total_nanos = trace
                .total_nanos
                .saturating_add(total_started.elapsed().as_nanos() as u64);
            trace.projection_rows = trace.projection_rows.saturating_add(projection_rows);
            trace.projection_cells = trace.projection_cells.saturating_add(projection_cells);
            if let Some(context) = context {
                trace.work_consumed = trace.work_consumed.saturating_add(context.consumed_work());
            }
        });
        Ok(out)
    }

    /// MinHash candidate generation followed by exact Jaccard verification.
    /// An empty query set returns no hits.
    pub fn set_similarity(
        &mut self,
        request: &crate::query::SetSimilarityRequest,
    ) -> Result<Vec<crate::query::SetSimilarityHit>> {
        self.set_similarity_with_allowed(request, None)
    }

    pub fn set_similarity_at(
        &mut self,
        request: &crate::query::SetSimilarityRequest,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::SetSimilarityHit>> {
        self.set_similarity_explained_at(request, snapshot, allowed)
            .map(|(hits, _)| hits)
    }

    /// Binary ANN candidate generation followed by exact float-vector reranking.
    pub fn ann_rerank(
        &mut self,
        request: &crate::query::AnnRerankRequest,
    ) -> Result<Vec<crate::query::AnnRerankHit>> {
        self.ann_rerank_with_allowed(request, None)
    }

    pub fn ann_rerank_with_allowed(
        &mut self,
        request: &crate::query::AnnRerankRequest,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::AnnRerankHit>> {
        self.ann_rerank_at(request, self.snapshot(), allowed)
    }

    pub fn ann_rerank_at(
        &mut self,
        request: &crate::query::AnnRerankRequest,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::AnnRerankHit>> {
        self.ann_rerank_at_with_context(request, snapshot, allowed, None)
    }

    pub fn ann_rerank_at_with_context(
        &mut self,
        request: &crate::query::AnnRerankRequest,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::AnnRerankHit>> {
        self.ensure_indexes_complete()?;
        self.ann_rerank_at_with_filters_and_context(request, snapshot, allowed, None, context)
    }

    pub fn ann_rerank_at_with_candidate_authorization_and_context(
        &mut self,
        request: &crate::query::AnnRerankRequest,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::AnnRerankHit>> {
        self.ensure_indexes_complete()?;
        self.ann_rerank_at_with_filters_and_context(request, snapshot, None, authorization, context)
    }

    #[doc(hidden)]
    pub fn ann_rerank_at_with_candidate_authorization_on_generation(
        &self,
        request: &crate::query::AnnRerankRequest,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::AnnRerankHit>> {
        self.ann_rerank_at_with_filters_and_context(request, snapshot, None, authorization, context)
    }

    fn ann_rerank_at_with_filters_and_context(
        &self,
        request: &crate::query::AnnRerankRequest,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::AnnRerankHit>> {
        use crate::query::{
            AnnCandidateDistance, AnnRerankHit, Retriever, RetrieverScore, VectorMetric,
            MAX_FINAL_LIMIT, MAX_RETRIEVER_K,
        };
        if request.candidate_k == 0 || request.limit == 0 {
            return Err(MongrelError::InvalidArgument(
                "candidate_k and limit must be > 0".into(),
            ));
        }
        if request.candidate_k > MAX_RETRIEVER_K || request.limit > MAX_FINAL_LIMIT {
            return Err(MongrelError::InvalidArgument(format!(
                "candidate_k must be <= {MAX_RETRIEVER_K} and limit <= {MAX_FINAL_LIMIT}"
            )));
        }
        let retriever = Retriever::Ann {
            column_id: request.column_id,
            query: request.query.clone(),
            k: request.candidate_k,
        };
        self.require_select()?;
        self.validate_retriever(&retriever)?;
        let hits = self.retrieve_filtered(
            &retriever,
            snapshot,
            None,
            allowed,
            candidate_authorization,
            context,
        )?;
        let distances: std::collections::HashMap<_, _> = hits
            .iter()
            .filter_map(|hit| match hit.score {
                RetrieverScore::AnnHammingDistance(distance) => {
                    Some((hit.row_id, AnnCandidateDistance::Hamming(distance)))
                }
                RetrieverScore::AnnCosineDistance(distance) => {
                    Some((hit.row_id, AnnCandidateDistance::Cosine(distance)))
                }
                _ => None,
            })
            .collect();
        let row_ids: Vec<_> = hits.iter().map(|hit| hit.row_id.0).collect();
        if let Some(context) = context {
            context.consume(row_ids.len())?;
        }
        let gather_started = std::time::Instant::now();
        let query_now = context.map_or_else(unix_nanos_now, |context| context.query_time_nanos());
        let values = self.values_for_rids_batch_at_with_context(
            &row_ids,
            request.column_id,
            snapshot,
            query_now,
            context,
        )?;
        let gather_nanos = gather_started.elapsed().as_nanos() as u64;
        let score_started = std::time::Instant::now();
        let vector_work =
            crate::query::work_units(request.query.len(), crate::query::VECTOR_WORK_QUANTUM);
        let query_norm = if matches!(request.metric, VectorMetric::Cosine) {
            if let Some(context) = context {
                context.consume(vector_work)?;
            }
            request
                .query
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                .sqrt()
        } else {
            0.0
        };
        let mut reranked = Vec::with_capacity(values.len().min(request.limit));
        for (row_id, value) in values {
            if let Some(meta) = value.generated_embedding_metadata() {
                if !crate::embedding_jobs::embedding_status_is_ann_eligible(meta.status) {
                    continue;
                }
            }
            let Some(vector) = value.as_embedding() else {
                continue;
            };
            let exact_score = match request.metric {
                VectorMetric::DotProduct => {
                    if let Some(context) = context {
                        context.consume(vector_work)?;
                    }
                    request
                        .query
                        .iter()
                        .zip(vector)
                        .map(|(left, right)| f64::from(*left) * f64::from(*right))
                        .sum::<f64>()
                }
                VectorMetric::Cosine => {
                    if let Some(context) = context {
                        context.consume(vector_work.saturating_mul(2))?;
                    }
                    let dot = request
                        .query
                        .iter()
                        .zip(vector)
                        .map(|(left, right)| f64::from(*left) * f64::from(*right))
                        .sum::<f64>();
                    let norm = vector
                        .iter()
                        .map(|value| f64::from(*value).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    if query_norm == 0.0 || norm == 0.0 {
                        0.0
                    } else {
                        dot / (query_norm * norm)
                    }
                }
                VectorMetric::Euclidean => {
                    if let Some(context) = context {
                        context.consume(vector_work)?;
                    }
                    request
                        .query
                        .iter()
                        .zip(vector)
                        .map(|(left, right)| (f64::from(*left) - f64::from(*right)).powi(2))
                        .sum::<f64>()
                        .sqrt()
                }
            };
            let exact_score = exact_score as f32;
            if !exact_score.is_finite() {
                return Err(MongrelError::InvalidArgument(
                    "exact ANN score must be finite".into(),
                ));
            }
            let Some(candidate_distance) = distances.get(&row_id).copied() else {
                continue;
            };
            reranked.push(AnnRerankHit {
                row_id,
                candidate_distance,
                exact_score,
            });
        }
        reranked.sort_by(|left, right| {
            let score = match request.metric {
                VectorMetric::Euclidean => left.exact_score.total_cmp(&right.exact_score),
                VectorMetric::Cosine | VectorMetric::DotProduct => {
                    right.exact_score.total_cmp(&left.exact_score)
                }
            };
            score.then_with(|| left.row_id.cmp(&right.row_id))
        });
        reranked.truncate(request.limit);
        crate::trace::QueryTrace::record(|trace| {
            trace.exact_vector_gather_nanos =
                trace.exact_vector_gather_nanos.saturating_add(gather_nanos);
            trace.exact_vector_score_nanos = trace
                .exact_vector_score_nanos
                .saturating_add(score_started.elapsed().as_nanos() as u64);
        });
        Ok(reranked)
    }

    pub fn set_similarity_with_allowed(
        &mut self,
        request: &crate::query::SetSimilarityRequest,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<Vec<crate::query::SetSimilarityHit>> {
        self.set_similarity_explained_at(request, self.snapshot(), allowed)
            .map(|(hits, _)| hits)
    }

    pub fn set_similarity_explained(
        &mut self,
        request: &crate::query::SetSimilarityRequest,
    ) -> Result<(
        Vec<crate::query::SetSimilarityHit>,
        crate::query::SetSimilarityTrace,
    )> {
        self.set_similarity_explained_at(request, self.snapshot(), None)
    }

    fn set_similarity_explained_at(
        &mut self,
        request: &crate::query::SetSimilarityRequest,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<(
        Vec<crate::query::SetSimilarityHit>,
        crate::query::SetSimilarityTrace,
    )> {
        self.ensure_indexes_complete()?;
        self.set_similarity_explained_at_with_context(request, snapshot, allowed, None, None)
    }

    pub fn set_similarity_at_with_context(
        &mut self,
        request: &crate::query::SetSimilarityRequest,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::SetSimilarityHit>> {
        self.ensure_indexes_complete()?;
        self.set_similarity_explained_at_with_context(request, snapshot, allowed, None, context)
            .map(|(hits, _)| hits)
    }

    pub fn set_similarity_at_with_candidate_authorization_and_context(
        &mut self,
        request: &crate::query::SetSimilarityRequest,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::SetSimilarityHit>> {
        self.ensure_indexes_complete()?;
        self.set_similarity_explained_at_with_context(
            request,
            snapshot,
            None,
            authorization,
            context,
        )
        .map(|(hits, _)| hits)
    }

    #[doc(hidden)]
    pub fn set_similarity_at_with_candidate_authorization_on_generation(
        &self,
        request: &crate::query::SetSimilarityRequest,
        snapshot: Snapshot,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<crate::query::SetSimilarityHit>> {
        self.set_similarity_explained_at_with_context(
            request,
            snapshot,
            None,
            authorization,
            context,
        )
        .map(|(hits, _)| hits)
    }

    fn set_similarity_explained_at_with_context(
        &self,
        request: &crate::query::SetSimilarityRequest,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        candidate_authorization: Option<&crate::security::CandidateAuthorization<'_>>,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<(
        Vec<crate::query::SetSimilarityHit>,
        crate::query::SetSimilarityTrace,
    )> {
        use crate::query::{
            Retriever, RetrieverScore, SetSimilarityHit, MAX_FINAL_LIMIT, MAX_RETRIEVER_K,
            MAX_SET_MEMBERS,
        };
        let mut trace = crate::query::SetSimilarityTrace::default();
        if request.members.is_empty() {
            return Ok((Vec::new(), trace));
        }
        if request.candidate_k == 0 || request.limit == 0 {
            return Err(MongrelError::InvalidArgument(
                "candidate_k and limit must be > 0".into(),
            ));
        }
        if request.candidate_k > MAX_RETRIEVER_K
            || request.limit > MAX_FINAL_LIMIT
            || request.members.len() > MAX_SET_MEMBERS
        {
            return Err(MongrelError::InvalidArgument(format!(
                "candidate_k must be <= {MAX_RETRIEVER_K}, limit <= {MAX_FINAL_LIMIT}, and members <= {MAX_SET_MEMBERS}"
            )));
        }
        if !request.min_jaccard.is_finite() || !(0.0..=1.0).contains(&request.min_jaccard) {
            return Err(MongrelError::InvalidArgument(
                "min_jaccard must be finite and between 0 and 1".into(),
            ));
        }
        let started = std::time::Instant::now();
        let retriever = Retriever::MinHash {
            column_id: request.column_id,
            members: request.members.clone(),
            k: request.candidate_k,
        };
        self.require_select()?;
        self.validate_retriever(&retriever)?;
        let hits = self.retrieve_filtered(
            &retriever,
            snapshot,
            None,
            allowed,
            candidate_authorization,
            context,
        )?;
        trace.candidate_generation_us = started.elapsed().as_micros() as u64;
        trace.candidate_count = hits.len();
        let row_ids: Vec<_> = hits.iter().map(|hit| hit.row_id.0).collect();
        if let Some(context) = context {
            context.consume(row_ids.len())?;
        }
        let started = std::time::Instant::now();
        let query_now = context.map_or_else(unix_nanos_now, |context| context.query_time_nanos());
        let values = self.values_for_rids_batch_at_with_context(
            &row_ids,
            request.column_id,
            snapshot,
            query_now,
            context,
        )?;
        trace.gather_us = started.elapsed().as_micros() as u64;
        if let Some(context) = context {
            context.consume(request.members.len())?;
        }
        let query: std::collections::HashSet<_> = request.members.iter().cloned().collect();
        let estimates: std::collections::HashMap<_, _> = hits
            .into_iter()
            .filter_map(|hit| match hit.score {
                RetrieverScore::MinHashEstimatedJaccard(score) => Some((hit.row_id, score)),
                _ => None,
            })
            .collect();
        let started = std::time::Instant::now();
        let mut parsed = Vec::with_capacity(values.len());
        for (row_id, value) in values {
            let Value::Bytes(bytes) = value else {
                continue;
            };
            if let Some(context) = context {
                context.consume(crate::query::work_units(
                    bytes.len(),
                    crate::query::PARSE_WORK_QUANTUM,
                ))?;
            }
            let Ok(serde_json::Value::Array(members)) = serde_json::from_slice(&bytes) else {
                continue;
            };
            if let Some(context) = context {
                context.consume(members.len())?;
            }
            let stored = members
                .into_iter()
                .filter_map(|member| match member {
                    serde_json::Value::String(value) => {
                        Some(crate::query::SetMember::String(value))
                    }
                    serde_json::Value::Number(value) => {
                        Some(crate::query::SetMember::Number(value))
                    }
                    serde_json::Value::Bool(value) => Some(crate::query::SetMember::Boolean(value)),
                    _ => None,
                })
                .collect::<std::collections::HashSet<_>>();
            parsed.push((row_id, stored));
        }
        trace.parse_us = started.elapsed().as_micros() as u64;
        trace.verified_count = parsed.len();
        let started = std::time::Instant::now();
        let mut exact = Vec::new();
        for (row_id, stored) in parsed {
            if let Some(context) = context {
                context.consume(query.len().saturating_add(stored.len()))?;
            }
            let union = query.union(&stored).count();
            let score = if union == 0 {
                1.0
            } else {
                query.intersection(&stored).count() as f32 / union as f32
            };
            if score >= request.min_jaccard {
                exact.push(SetSimilarityHit {
                    row_id,
                    estimated_jaccard: estimates.get(&row_id).copied().unwrap_or_default(),
                    exact_jaccard: score,
                });
            }
        }
        exact.sort_by(|a, b| {
            b.exact_jaccard
                .total_cmp(&a.exact_jaccard)
                .then_with(|| a.row_id.cmp(&b.row_id))
        });
        exact.truncate(request.limit);
        trace.score_us = started.elapsed().as_micros() as u64;
        crate::trace::QueryTrace::record(|query_trace| {
            query_trace.exact_set_gather_nanos = query_trace
                .exact_set_gather_nanos
                .saturating_add(trace.gather_us.saturating_mul(1_000));
            query_trace.exact_set_parse_nanos = query_trace
                .exact_set_parse_nanos
                .saturating_add(trace.parse_us.saturating_mul(1_000));
            query_trace.exact_set_score_nanos = query_trace
                .exact_set_score_nanos
                .saturating_add(trace.score_us.saturating_mul(1_000));
        });
        Ok((exact, trace))
    }

    /// Fetch one column for visible row ids without decoding unrelated columns.
    fn values_for_rids_batch_at(
        &self,
        row_ids: &[u64],
        column_id: u16,
        snapshot: Snapshot,
        now: i64,
    ) -> Result<Vec<(RowId, Value)>> {
        if self.ttl.is_none()
            && self.memtable.is_empty()
            && self.mutable_run.is_empty()
            && self.run_refs.len() == 1
        {
            let mut reader = self.open_reader(self.run_refs[0].run_id)?;
            // Small projections should not decode and scan the run's entire
            // row-id column. Resolve each requested row through the page-pruned
            // point path until a full visibility pass becomes cheaper. Keep
            // this crossover aligned with `rows_for_rids_at_time`.
            if row_ids.len().saturating_mul(24) < reader.row_count() {
                let mut values = Vec::with_capacity(row_ids.len());
                for &raw_row_id in row_ids {
                    let row_id = RowId(raw_row_id);
                    if let Some((_, false, Some(value))) =
                        reader.get_version_column_at(row_id, snapshot, column_id)?
                    {
                        values.push((row_id, value));
                    }
                }
                return Ok(values);
            }
            let (positions, visible_row_ids) = reader.visible_positions_with_rids_at(snapshot)?;
            let requested: Vec<(RowId, usize)> = row_ids
                .iter()
                .filter_map(|raw| {
                    visible_row_ids
                        .binary_search(&(*raw as i64))
                        .ok()
                        .map(|index| (RowId(*raw), positions[index]))
                })
                .collect();
            let values = reader.gather_column(
                column_id,
                &requested
                    .iter()
                    .map(|(_, position)| *position)
                    .collect::<Vec<_>>(),
            )?;
            return Ok(requested
                .into_iter()
                .zip(values)
                .map(|((row_id, _), value)| (row_id, value))
                .collect());
        }
        self.values_for_rids_at(row_ids, column_id, snapshot, now)
    }

    fn values_for_rids_batch_at_with_context(
        &self,
        row_ids: &[u64],
        column_id: u16,
        snapshot: Snapshot,
        now: i64,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<(RowId, Value)>> {
        let Some(context) = context else {
            return self.values_for_rids_batch_at(row_ids, column_id, snapshot, now);
        };
        let mut values = Vec::with_capacity(row_ids.len());
        for chunk in row_ids.chunks(256) {
            context.checkpoint()?;
            values.extend(self.values_for_rids_batch_at(chunk, column_id, snapshot, now)?);
        }
        Ok(values)
    }

    /// Fetch one column for visible row ids without decoding unrelated columns.
    fn values_for_rids_at(
        &self,
        row_ids: &[u64],
        column_id: u16,
        snapshot: Snapshot,
        now: i64,
    ) -> Result<Vec<(RowId, Value)>> {
        let mut readers: Vec<_> = self
            .run_refs
            .iter()
            .map(|run| self.open_reader(run.run_id))
            .collect::<Result<_>>()?;
        let mut out = Vec::with_capacity(row_ids.len());
        for &raw_row_id in row_ids {
            let row_id = RowId(raw_row_id);
            let mem = self.memtable.get_version_at(row_id, snapshot);
            let mutable = self.mutable_run.get_version_at(row_id, snapshot);
            let overlay = match (mem, mutable) {
                (Some((_, a)), Some((_, b))) => Some(
                    if Snapshot::version_is_newer(
                        a.committed_epoch,
                        a.commit_ts,
                        b.committed_epoch,
                        b.commit_ts,
                    ) {
                        a
                    } else {
                        b
                    },
                ),
                (Some((_, value)), None) | (None, Some((_, value))) => Some(value),
                (None, None) => None,
            };
            let mut best: Option<(crate::sorted_run::VersionedColumnValue, usize)> = None;
            for (index, reader) in readers.iter_mut().enumerate() {
                if let Some(versioned) =
                    reader.get_version_column_full_at(row_id, snapshot, column_id)?
                {
                    if best
                        .as_ref()
                        .map(|(current, _)| versioned.stamp.is_newer_than(current.stamp))
                        .unwrap_or(true)
                    {
                        best = Some((versioned, index));
                    }
                }
            }
            if let Some(row) = overlay {
                let overlay_current = best.as_ref().is_none_or(|(version, _)| {
                    !Snapshot::version_is_newer(
                        version.stamp.epoch,
                        version.stamp.commit_ts,
                        row.committed_epoch,
                        row.commit_ts,
                    )
                });
                if overlay_current {
                    if !row.deleted && !self.row_expired_at(&row, now) {
                        if let Some(value) = row.columns.get(&column_id) {
                            out.push((row_id, value.clone()));
                        }
                    }
                    continue;
                }
            }

            // REM-001: keep `commit_ts` on the cross-run candidate so the winner is
            // selected under full HLC authority instead of the legacy epoch-only
            // tuple. The metadata-preserving `get_version_column_full_at`
            // returns a `VersionedColumnValue` (stamp, deleted, value).
            let Some((candidate, reader_index)) = best else {
                continue;
            };
            if candidate.deleted {
                continue;
            }
            let Some(value) = candidate.value.clone() else {
                continue;
            };
            if let Some(ttl) = self.ttl {
                if ttl.column_id != column_id {
                    if let Some(ttl_value) = readers[reader_index].get_version_column_full_at(
                        row_id,
                        snapshot,
                        ttl.column_id,
                    )? {
                        if let Some(Value::Int64(timestamp)) = ttl_value.value {
                            if timestamp.saturating_add(ttl.duration_nanos as i64) <= now {
                                continue;
                            }
                        }
                    }
                } else if let Value::Int64(timestamp) = &value {
                    if timestamp.saturating_add(ttl.duration_nanos as i64) <= now {
                        continue;
                    }
                }
            }
            out.push((row_id, value));
        }
        Ok(out)
    }

    /// Materialize the MVCC-visible, non-deleted rows for `rids` at `snapshot`,
    /// preserving the input order. Rows whose newest visible version is a
    /// tombstone, or that no longer exist, are omitted. Shared by index-served
    /// [`query`] and the Phase 8.1 FK-join path.
    pub fn rows_for_rids(&self, rids: &[u64], snapshot: Snapshot) -> Result<Vec<Row>> {
        self.rows_for_rids_at_time(rids, snapshot, unix_nanos_now(), None)
    }

    pub fn rows_for_rids_with_context(
        &self,
        rids: &[u64],
        snapshot: Snapshot,
        context: &crate::query::AiExecutionContext,
    ) -> Result<Vec<Row>> {
        context.consume(rids.len().saturating_mul(self.schema.columns.len()))?;
        self.rows_for_rids_at_time(rids, snapshot, context.query_time_nanos(), None)
    }

    fn rows_for_rids_at_time(
        &self,
        rids: &[u64],
        snapshot: Snapshot,
        ttl_now: i64,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Vec<Row>> {
        self.rows_for_rids_projected_at_time(rids, snapshot, ttl_now, None, control)
    }

    fn rows_for_rids_projected_at_time(
        &self,
        rids: &[u64],
        snapshot: Snapshot,
        ttl_now: i64,
        projection: Option<&[u16]>,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Vec<Row>> {
        // A primary-key miss resolves to zero row ids. Opening every run to
        // hydrate nothing made each later insert pay for every flushed run.
        if rids.is_empty() {
            return Ok(Vec::new());
        }
        use std::collections::HashMap;
        // Include TTL column internally during run hydration if TTL is active
        // and the caller's projection omitted it, then drop it after expiry check.
        let fetch_cols_owned: Option<Vec<u16>>;
        let mut strip_ttl_col: Option<u16> = None;
        let run_cols: Option<&[u16]> = match projection {
            Some(proj) => {
                if let Some(ttl) = self.ttl {
                    if !proj.contains(&ttl.column_id) {
                        let mut cols = proj.to_vec();
                        cols.push(ttl.column_id);
                        fetch_cols_owned = Some(cols);
                        strip_ttl_col = Some(ttl.column_id);
                        fetch_cols_owned.as_deref()
                    } else {
                        Some(proj)
                    }
                } else {
                    Some(proj)
                }
            }
            None => None,
        };
        let mut rows = Vec::with_capacity(rids.len());
        // Overlay (memtable + mutable-run) newest visible version per rid —
        // these shadow any stale version stored in a run. Prefer HLC order via
        // version_is_newer when stamps are present (P0.5-T3).
        //
        // `rids` is already index-resolved (the caller's condition set), so it
        // is normally tiny relative to the memtable/mutable-run tiers — a
        // single-row PK/unique check feeding insert/update/delete resolves to
        // 0 or 1 rid. Materializing every version in both tiers (the old
        // behavior) cost O(tier size) regardless, which meant an unrelated
        // full-table-sized scan (plus the drop cost of the resulting map) on
        // every point lookup once the table grew large. Below the crossover,
        // a direct per-rid probe (`get_version_at`) wins; once `rids` approaches
        // tier size, one linear materializing pass beats `rids.len()` separate
        // probes, so fall back to it.
        let tier_size = self.memtable.len() + self.mutable_run.len();
        let mut overlay: HashMap<u64, Row> = HashMap::with_capacity(rids.len());
        if rids.len().saturating_mul(24) < tier_size {
            for &rid in rids {
                if overlay.len() & 255 == 0 {
                    control
                        .map(crate::ExecutionControl::checkpoint)
                        .transpose()?;
                }
                let mem = self.memtable.get_version_at(RowId(rid), snapshot);
                let mrun = self.mutable_run.get_version_at(RowId(rid), snapshot);
                let newest = match (mem, mrun) {
                    (Some((_, mr)), Some((_, rr))) => Some(
                        if Snapshot::version_is_newer(
                            mr.committed_epoch,
                            mr.commit_ts,
                            rr.committed_epoch,
                            rr.commit_ts,
                        ) {
                            mr
                        } else {
                            rr
                        },
                    ),
                    (Some((_, mr)), None) => Some(mr),
                    (None, Some((_, rr))) => Some(rr),
                    (None, None) => None,
                };
                if let Some(row) = newest {
                    overlay.insert(rid, Self::project_row_owned(&row, run_cols));
                }
            }
        } else if tier_size > 0 {
            let wanted_rids: HashSet<u64> = rids.iter().copied().collect();
            let mut visited = 0usize;
            self.for_each_newest_overlay_row_at(snapshot, |row| {
                if visited & 255 == 0 {
                    control
                        .map(crate::ExecutionControl::checkpoint)
                        .transpose()?;
                }
                visited += 1;
                if wanted_rids.contains(&row.row_id.0) {
                    overlay.insert(row.row_id.0, Self::project_row_owned(row, run_cols));
                }
                Ok(())
            })?;
        }
        if self.run_refs.is_empty() {
            for (index, rid) in rids.iter().enumerate() {
                if index & 255 == 0 {
                    control
                        .map(crate::ExecutionControl::checkpoint)
                        .transpose()?;
                }
                if let Some(row) = Self::newest_visible_image(overlay.get(rid).cloned(), None) {
                    rows.push(row);
                }
            }
            rows.retain(|row| !self.row_expired_at(row, ttl_now));
            if let Some(ttl_col) = strip_ttl_col {
                for row in &mut rows {
                    row.columns.remove(&ttl_col);
                }
            }
            return Ok(rows);
        }
        if self.run_refs.len() == 1 {
            let mut reader = self.open_reader(self.run_refs[0].run_id)?;
            // Same crossover as the overlay above: `visible_positions_with_rids`
            // decodes/scans the run's *entire* row-id column regardless of
            // `rids.len()`, so a point lookup (0 or 1 rid, the common
            // insert/update/delete case) paid an O(run size) tax for a single
            // row. Below the crossover, `get_version`'s page-pruned lookup
            // (`SYS_ROW_ID` pages carry exact row-id bounds) resolves each rid
            // by decoding only its page, no whole-column decode.
            if rids.len().saturating_mul(24) < reader.row_count() {
                for (index, &rid) in rids.iter().enumerate() {
                    if index & 255 == 0 {
                        control
                            .map(crate::ExecutionControl::checkpoint)
                            .transpose()?;
                    }
                    let overlay_row = overlay.get(&rid).cloned();
                    let run_row = reader
                        .get_version_columns_at(RowId(rid), snapshot, run_cols)?
                        .map(|(_, row)| row);
                    if let Some(row) = Self::newest_visible_image(overlay_row, run_row) {
                        rows.push(row);
                    }
                }
                rows.retain(|row| !self.row_expired_at(row, ttl_now));
                if let Some(ttl_col) = strip_ttl_col {
                    for row in &mut rows {
                        row.columns.remove(&ttl_col);
                    }
                }
                return Ok(rows);
            }
            // Phase 16.3b: decode the system columns ONCE (via the clean-run-
            // shortcut visibility pass) and binary-search each requested rid,
            // instead of `get_version`-per-rid which re-decoded + cloned the
            // full system columns on every call (the ~350 ms native-query tax).
            // Phase 16.3b finish: batch the survivor positions into ONE
            // `materialize_batch` call so user columns are decoded once each via
            // the typed, page-cached path (not a per-rid `Vec<Value>` decode +
            // `.cloned()`).
            let (positions, vis_rids) = reader.visible_positions_with_rids_at(snapshot)?;
            // First pass: classify each input rid (overlay / run position /
            // not-found), recording the run positions to fetch in input order.
            enum Src {
                Overlay,
                OverlayAndRun,
                Run,
            }
            let mut plan: Vec<(u64, Src)> = Vec::with_capacity(rids.len());
            let mut fetch: Vec<usize> = Vec::with_capacity(rids.len());
            for (index, rid) in rids.iter().enumerate() {
                if index & 255 == 0 {
                    control
                        .map(crate::ExecutionControl::checkpoint)
                        .transpose()?;
                }
                let run_pos = vis_rids
                    .binary_search(&(*rid as i64))
                    .ok()
                    .map(|i| positions[i]);
                if overlay.contains_key(rid) {
                    if let Some(pos) = run_pos {
                        plan.push((*rid, Src::OverlayAndRun));
                        fetch.push(pos);
                    } else {
                        plan.push((*rid, Src::Overlay));
                    }
                    continue;
                }
                if let Some(pos) = run_pos {
                    plan.push((*rid, Src::Run));
                    fetch.push(pos);
                }
            }
            let fetched = reader.materialize_batch_columns(&fetch, run_cols)?;
            let mut fetched_iter = fetched.into_iter();
            for (index, (rid, src)) in plan.iter().enumerate() {
                if index & 255 == 0 {
                    control
                        .map(crate::ExecutionControl::checkpoint)
                        .transpose()?;
                }
                match src {
                    Src::Overlay => {
                        if let Some(row) =
                            Self::newest_visible_image(overlay.get(rid).cloned(), None)
                        {
                            rows.push(row);
                        }
                    }
                    Src::OverlayAndRun => {
                        if let Some(row) = Self::newest_visible_image(
                            overlay.get(rid).cloned(),
                            fetched_iter.next(),
                        ) {
                            rows.push(row);
                        }
                    }
                    Src::Run => {
                        if let Some(row) = Self::newest_visible_image(None, fetched_iter.next()) {
                            rows.push(row);
                        }
                    }
                }
            }
            rows.retain(|row| !self.row_expired_at(row, ttl_now));
            if let Some(ttl_col) = strip_ttl_col {
                for row in &mut rows {
                    row.columns.remove(&ttl_col);
                }
            }
            return Ok(rows);
        }
        // Multi-run: lazily open only runs whose RowId range overlaps a
        // requested rid (readers are Arc-cached in `self.run_readers`).
        let mut readers: Vec<Option<RunReader>> = Vec::with_capacity(self.run_refs.len());
        readers.resize_with(self.run_refs.len(), || None);
        for (index, rid) in rids.iter().enumerate() {
            if index & 255 == 0 {
                control
                    .map(crate::ExecutionControl::checkpoint)
                    .transpose()?;
            }
            // REM-001: keep the full VersionStamp so the cross-run fold uses HLC
            // authority when both candidates are stamped (the legacy
            // `(epoch, _)` tuple discarded `commit_ts` and let a higher-epoch
            // run silently outrank an HLC-newer run).
            let mut best: Option<(VersionStamp, Row)> = None;
            for (run_idx, rr) in self.run_refs.iter().enumerate() {
                if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                    if *rid < min_rid || *rid > max_rid {
                        continue;
                    }
                }
                if readers[run_idx].is_none() {
                    readers[run_idx] = Some(self.open_reader(rr.run_id)?);
                }
                let reader = readers[run_idx].as_mut().expect("reader opened");
                if let Some((stamp, row)) =
                    reader.get_version_stamp_columns_at(RowId(*rid), snapshot, run_cols)?
                {
                    if best
                        .as_ref()
                        .map(|(current, _)| stamp.is_newer_than(*current))
                        .unwrap_or(true)
                    {
                        best = Some((stamp, row));
                    }
                }
            }
            if let Some(row) =
                Self::newest_visible_image(overlay.get(rid).cloned(), best.map(|(_, row)| row))
            {
                rows.push(row);
            }
        }
        rows.retain(|row| !self.row_expired_at(row, ttl_now));
        if let Some(ttl_col) = strip_ttl_col {
            for row in &mut rows {
                row.columns.remove(&ttl_col);
            }
        }
        Ok(rows)
    }

    /// Resolve the referencing (FK) side of a primary-key ↔ foreign-key join as
    /// a row-id set (Phase 8.1): union the roaring-bitmap entries of
    /// `fk_column_id` for every value in `pk_values` — the surviving
    /// primary-key values — then intersect with `fk_conditions`, i.e. any
    /// FK-side predicates (`ann_search ∩ fm_contains`, bitmap equality, range,
    /// …). Returns the survivor row-ids ascending. Requires a bitmap index on
    /// `fk_column_id`; returns an empty set when there is none.
    /// Whether live indexes are complete (Phase 14.7 + 17.2: the broadcast
    /// join path checks this before using the HOT index).
    pub fn indexes_complete(&self) -> bool {
        self.indexes_complete
    }

    /// Where bulk loads put the index-build cost (see [`IndexBuildPolicy`]).
    pub fn index_build_policy(&self) -> IndexBuildPolicy {
        self.index_build_policy
    }

    /// Set the bulk-load index-build policy. Takes effect on the next
    /// `bulk_load` / `bulk_load_columns` / `bulk_load_fast`; never changes
    /// already-built indexes.
    pub fn set_index_build_policy(&mut self, policy: IndexBuildPolicy) {
        self.index_build_policy = policy;
    }

    /// Phase 17.2: broadcast join — return the distinct values in this table's
    /// bitmap index for `column_id` that also exist as a key in `pk_db`'s HOT
    /// index. Avoids loading the entire PK table when the FK column has low
    /// cardinality. Returns `None` if no bitmap index exists for the column.
    pub fn broadcast_join_values(&self, column_id: u16, pk_db: &Table) -> Option<Vec<Vec<u8>>> {
        // A deferred bulk load leaves the bitmap unbuilt — its (empty) key set
        // would silently produce an empty join. Decline; the caller falls back
        // to the PK-side query path, which completes indexes lazily.
        if !self.indexes_complete {
            return None;
        }
        let b = self.bitmap.get(&column_id)?;
        let result: Vec<Vec<u8>> = b
            .keys()
            .into_iter()
            .filter(|k| pk_db.hot.get(k.as_slice()).is_some())
            .collect();
        Some(result)
    }

    pub fn fk_join_row_ids(
        &self,
        fk_column_id: u16,
        pk_values: &[Vec<u8>],
        fk_conditions: &[crate::query::Condition],
        snapshot: Snapshot,
    ) -> Result<Vec<u64>> {
        if !self.bitmap.contains_key(&fk_column_id) {
            return Ok(Vec::new());
        }
        let mut join_set = self.resolve_bitmap_keys(fk_column_id, pk_values, snapshot, None)?;
        if !fk_conditions.is_empty() {
            let mut sets: Vec<RowIdSet> = Vec::with_capacity(fk_conditions.len() + 1);
            sets.push(join_set);
            for c in fk_conditions {
                sets.push(self.resolve_condition(c, snapshot)?);
            }
            join_set = RowIdSet::intersect_many(sets);
        }
        let rids = join_set.into_sorted_vec();
        Ok(self
            .rows_for_rids(&rids, snapshot)?
            .into_iter()
            .map(|row| row.row_id.0)
            .collect())
    }

    /// Like [`fk_join_row_ids`] but returns only the **cardinality** of the FK
    /// survivor set — without materializing or sorting it. For a bare
    /// `COUNT(*)` join with no FK-side filter this is O(1) on the bitmap union
    /// (Phase 17.4): the prior path built a `HashSet<u64>` + `Vec<u64>` +
    /// `sort_unstable` over up to N rows only to read `.len()`.
    pub fn fk_join_count(
        &self,
        fk_column_id: u16,
        pk_values: &[Vec<u8>],
        fk_conditions: &[crate::query::Condition],
        snapshot: Snapshot,
    ) -> Result<u64> {
        if !self.bitmap.contains_key(&fk_column_id) {
            return Ok(0);
        }
        let join_set = self.resolve_bitmap_keys(fk_column_id, pk_values, snapshot, None)?;
        if fk_conditions.is_empty() {
            if self.had_deletes
                || self.ttl.is_some()
                || self.has_pending_mutations()
                || !self.memtable.is_empty()
                || !self.mutable_run.is_empty()
            {
                let rids = join_set.into_sorted_vec();
                return Ok(self.rows_for_rids(&rids, snapshot)?.len() as u64);
            }
            return Ok(join_set.len() as u64);
        }
        let mut sets: Vec<RowIdSet> = Vec::with_capacity(fk_conditions.len() + 1);
        sets.push(join_set);
        for c in fk_conditions {
            sets.push(self.resolve_condition(c, snapshot)?);
        }
        let rids = RowIdSet::intersect_many(sets).into_sorted_vec();
        Ok(self.rows_for_rids(&rids, snapshot)?.len() as u64)
    }

    /// Inspect the row at `rid` directly — without going through
    /// [`Self::get`] (which collapses tombstones and TTL-expired rows into
    /// `None`). Used by [`Self::resolve_pk_with_hot_fallback`] so the
    /// fallback reason can distinguish Tombstone from TtlExpired.
    /// Newest live or TTL-expired image of `row` that is strictly older than
    /// `row` itself. Tombstones are skipped so a delete followed by reinsertion
    /// of the same row id can still drop the pre-delete bitmap key.
    fn newest_visible_image(overlay: Option<Row>, run: Option<Row>) -> Option<Row> {
        let chosen = match (overlay, run) {
            (Some(overlay), Some(run)) => {
                if Snapshot::version_is_newer(
                    run.committed_epoch,
                    run.commit_ts,
                    overlay.committed_epoch,
                    overlay.commit_ts,
                ) {
                    run
                } else {
                    overlay
                }
            }
            (Some(overlay), None) => overlay,
            (None, Some(run)) => run,
            (None, None) => return None,
        };
        if chosen.deleted {
            None
        } else {
            Some(chosen)
        }
    }

    fn previous_live_image(&self, row: &Row, skip_run: Option<u128>) -> Result<Option<Row>> {
        let mut best: Option<Row> = None;
        let mut consider = |candidate: Row| {
            if candidate.deleted
                || !Snapshot::version_is_newer(
                    row.committed_epoch,
                    row.commit_ts,
                    candidate.committed_epoch,
                    candidate.commit_ts,
                )
            {
                return;
            }
            if best.as_ref().is_none_or(|current| {
                // Physical write order (runs -> mutable_run -> memtable):
                // exact stamp ties go to the later write.
                crate::epoch::version_supersedes(
                    candidate.committed_epoch,
                    candidate.commit_ts,
                    current.committed_epoch,
                    current.commit_ts,
                )
            }) {
                best = Some(candidate);
            }
        };
        for rr in &self.run_refs {
            if skip_run == Some(rr.run_id) {
                continue;
            }
            if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                if row.row_id.0 < min_rid || row.row_id.0 > max_rid {
                    continue;
                }
            }
            let mut reader = self.open_reader(rr.run_id)?;
            reader.visit_versions(row.row_id, |candidate| {
                consider(candidate);
                Ok(())
            })?;
        }
        self.mutable_run.visit_versions(row.row_id, |candidate| {
            consider(candidate);
        });
        self.memtable.visit_versions(row.row_id, |candidate| {
            consider(candidate);
        });
        Ok(best)
    }

    fn newest_live_image(&self, rid: RowId) -> Result<Option<Row>> {
        let mut best: Option<Row> = None;
        let mut consider = |candidate: Row| {
            if candidate.deleted {
                return;
            }
            if best.as_ref().is_none_or(|current| {
                crate::epoch::version_supersedes(
                    candidate.committed_epoch,
                    candidate.commit_ts,
                    current.committed_epoch,
                    current.commit_ts,
                )
            }) {
                best = Some(candidate);
            }
        };
        for rr in &self.run_refs {
            if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                if rid.0 < min_rid || rid.0 > max_rid {
                    continue;
                }
            }
            let mut reader = self.open_reader(rr.run_id)?;
            reader.visit_versions(rid, |candidate| {
                consider(candidate);
                Ok(())
            })?;
        }
        self.mutable_run.visit_versions(rid, |candidate| {
            consider(candidate);
        });
        self.memtable.visit_versions(rid, |candidate| {
            consider(candidate);
        });
        Ok(best)
    }

    fn newest_live_image_in_runs(&self, rid: RowId) -> Result<Option<Row>> {
        let mut best: Option<Row> = None;
        let mut consider = |candidate: Row| {
            if candidate.deleted {
                return;
            }
            if best.as_ref().is_none_or(|current| {
                crate::epoch::version_supersedes(
                    candidate.committed_epoch,
                    candidate.commit_ts,
                    current.committed_epoch,
                    current.commit_ts,
                )
            }) {
                best = Some(candidate);
            }
        };
        for rr in &self.run_refs {
            if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                if rid.0 < min_rid || rid.0 > max_rid {
                    continue;
                }
            }
            let mut reader = self.open_reader(rr.run_id)?;
            reader.visit_versions(rid, |candidate| {
                consider(candidate);
                Ok(())
            })?;
        }
        Ok(best)
    }

    fn inspect_row_columns_at(
        &self,
        rid: RowId,
        snapshot: Snapshot,
        columns: &[u16],
    ) -> Result<Option<crate::memtable::Row>> {
        let mut best: Option<crate::memtable::Row> = None;
        let mut consider = |row: crate::memtable::Row| {
            if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                return;
            }
            if best.as_ref().is_none_or(|current| {
                crate::epoch::version_supersedes(
                    row.committed_epoch,
                    row.commit_ts,
                    current.committed_epoch,
                    current.commit_ts,
                )
            }) {
                best = Some(row);
            }
        };
        for rr in &self.run_refs {
            if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                if rid.0 < min_rid || rid.0 > max_rid {
                    continue;
                }
            }
            let mut reader = self.open_reader(rr.run_id)?;
            if let Some((_stamp, row)) =
                reader.get_version_stamp_columns_at(rid, snapshot, Some(columns))?
            {
                consider(row);
            }
        }
        if let Some((_, row)) = self.mutable_run.get_version_at(rid, snapshot) {
            consider(Self::project_row_owned(&row, Some(columns)));
        }
        if let Some((_, row)) = self.memtable.get_version_at(rid, snapshot) {
            consider(Self::project_row_owned(&row, Some(columns)));
        }
        Ok(best)
    }

    fn inspect_row_at(&self, rid: RowId, snapshot: Snapshot) -> Option<crate::memtable::Row> {
        self.inspect_row_at_skipping_run(rid, snapshot, None)
    }

    fn inspect_row_at_result(
        &self,
        rid: RowId,
        snapshot: Snapshot,
    ) -> Result<Option<crate::memtable::Row>> {
        let mut best: Option<crate::memtable::Row> = None;
        let mut consider = |row: crate::memtable::Row| {
            if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                return;
            }
            if best.as_ref().is_none_or(|current| {
                crate::epoch::version_supersedes(
                    row.committed_epoch,
                    row.commit_ts,
                    current.committed_epoch,
                    current.commit_ts,
                )
            }) {
                best = Some(row);
            }
        };
        for rr in &self.run_refs {
            if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                if rid.0 < min_rid || rid.0 > max_rid {
                    continue;
                }
            }
            let mut reader = self.open_reader(rr.run_id)?;
            if let Some((_stamp, row)) = reader.get_version_stamp_at(rid, snapshot)? {
                consider(row);
            }
        }
        if let Some((_, row)) = self.mutable_run.get_version_at(rid, snapshot) {
            consider(row);
        }
        if let Some((_, row)) = self.memtable.get_version_at(rid, snapshot) {
            consider(row);
        }
        Ok(best)
    }

    fn inspect_row_at_skipping_run(
        &self,
        rid: RowId,
        snapshot: Snapshot,
        skip_run: Option<u128>,
    ) -> Option<crate::memtable::Row> {
        let mut best: Option<crate::memtable::Row> = None;
        let mut consider = |row: crate::memtable::Row| {
            if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                return;
            }
            if best.as_ref().is_none_or(|current| {
                crate::epoch::version_supersedes(
                    row.committed_epoch,
                    row.commit_ts,
                    current.committed_epoch,
                    current.commit_ts,
                )
            }) {
                best = Some(row);
            }
        };
        for rr in &self.run_refs {
            if skip_run == Some(rr.run_id) {
                continue;
            }
            if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                if rid.0 < min_rid || rid.0 > max_rid {
                    continue;
                }
            }
            let Ok(mut reader) = self.open_reader(rr.run_id) else {
                continue;
            };
            // REM-001: route through the full-Snapshot run API so HLC-stamped
            // row versions are admitted by `observes_row` and recency selection
            // uses `commit_ts` instead of discarding it at the epoch boundary.
            let Ok(Some((_stamp, row))) = reader.get_version_stamp_at(rid, snapshot) else {
                continue;
            };
            consider(row);
        }
        if let Some((_, row)) = self.mutable_run.get_version_at(rid, snapshot) {
            consider(row);
        }
        if let Some((_, row)) = self.memtable.get_version_at(rid, snapshot) {
            consider(row);
        }
        best
    }

    fn resolve_pk_with_hot_fallback(
        &self,
        pk_column_id: u16,
        lookup: &[u8],
        snapshot: Snapshot,
    ) -> Result<RowIdSet> {
        // Private WAL: the in-flight batch lands in the memtable at
        // `pending_epoch = visible + 1` (puts and matching tombstones). A
        // caller snapshot pinned at the *current* visible epoch predates
        // every pending write, so a PK lookup would resolve a just-replaced
        // PK to the stale pre-image (or resurrect a just-deleted row).
        // Advance to `pending_epoch` and let the batch participate — the
        // same read-your-writes rule as `eligible_candidate_ids` and
        // `range_scan_i64`. A strictly *historical* pinned snapshot is
        // honored as-is: the pending batch is uncommitted and must stay
        // invisible to it. Shared WAL tables keep the original snapshot
        // because their pending rows live in `pending_rows` and haven't
        // been materialised into the memtable yet.
        let snapshot = if self.is_shared()
            || (self.pending_put_cols.is_empty() && self.pending_delete_rids.is_empty())
            || snapshot.epoch.0 != self.epoch.visible().0
        {
            snapshot
        } else {
            Snapshot::at(self.pending_epoch())
        };
        // Indexes incomplete: record `IndexIncomplete` and run the scanner
        // directly. The HOT map may be stale or absent, but the scanner's
        // result is still correct because it reads durable runs.
        if !self.indexes_complete {
            let (result, _inner) = self.pk_equality_fallback(pk_column_id, lookup, snapshot)?;
            self.record_hot_fallback_reason(crate::trace::HotFallbackReason::IndexIncomplete);
            return Ok(result);
        }
        let is_table_historical = self.table_snapshot_is_historical(snapshot, None)?;
        // Step 1 — HOT hit attempt. Look up the mapped `RowId`; if absent,
        // delegate straight to the scanner (which classifies the reason).
        let mapped = self.hot.get(lookup);
        let Some(r) = mapped else {
            // A complete HOT index at a non-historical table snapshot lists
            // every live key. A miss is a real absence. Historical snapshots
            // (including HLC-historical pins) and incomplete indexes still scan.
            if self.indexes_complete && !is_table_historical {
                // Unflushed rows live in the overlay and are not always
                // installed in HOT yet (delete+put keeps the new version
                // only in the memtable). Those are a few rows. Durable runs
                // stay authoritative in HOT, so a miss does not reread them.
                if let Some(row_id) = self.pk_in_overlay(pk_column_id, lookup, snapshot) {
                    self.record_hot_fallback_reason(
                        crate::trace::HotFallbackReason::MissingMapping,
                    );
                    return Ok(RowIdSet::one(row_id));
                }
                self.record_hot_fallback_reason(crate::trace::HotFallbackReason::MissingMapping);
                return Ok(RowIdSet::empty());
            }
            let (result, reason) = self.pk_equality_fallback(pk_column_id, lookup, snapshot)?;
            self.record_hot_fallback_reason(reason);
            return Ok(result);
        };
        // Step 2 — historical snapshot: the HOT map is keyed on the latest
        // RowId, not the historical one. Check table-local epoch + HLC authority
        // so unrelated commits on other tables do not force a fallback scan here.
        if is_table_historical {
            self.record_hot_fallback_reason(crate::trace::HotFallbackReason::HistoricalSnapshot);
            let (result, _inner) = self.pk_equality_fallback(pk_column_id, lookup, snapshot)?;
            return Ok(result);
        }
        // Step 3 — materialize ONLY the PK (+ optional TTL) columns of the
        // mapped candidate and classify it without decoding unrelated wide
        // columns (e.g., dense embeddings or document content).
        let mut inspect_cols = [pk_column_id, 0u16];
        let inspect_slice: &[u16] = match self.ttl {
            Some(policy) if policy.column_id != pk_column_id => {
                inspect_cols[1] = policy.column_id;
                &inspect_cols[..2]
            }
            _ => &inspect_cols[..1],
        };
        let materialized = self.inspect_row_columns_at(r, snapshot, inspect_slice)?;
        let now_nanos = unix_nanos_now();
        let inspection = crate::trace::inspect_hot_candidate(
            materialized.as_ref(),
            snapshot,
            self.ttl,
            now_nanos,
            pk_column_id,
            lookup,
            |row| {
                let pk_value = row.columns.get(&pk_column_id);
                pk_value
                    .map(|v| self.index_lookup_key(pk_column_id, v))
                    .unwrap_or_default()
            },
        );
        match inspection {
            crate::trace::HotCandidateInspection::Hit(row) => {
                self.lookup_metrics
                    .hot_lookup_hit
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::trace::QueryTrace::record(|t| {
                    t.hot_lookup_attempted = true;
                    t.hot_lookup_hit = true;
                });
                Ok(RowIdSet::one(row.row_id.0))
            }
            failure => {
                let reason = match &failure {
                    crate::trace::HotCandidateInspection::Hit(_) => unreachable!(),
                    crate::trace::HotCandidateInspection::MissingRow => {
                        // `inspect_row_at` could not find any version at this
                        // RowId. The HOT map pointed at a `RowId` that does
                        // not exist; the closest label is Tombstone (the row
                        // used to be there and is now gone).
                        crate::trace::HotFallbackReason::Tombstone
                    }
                    crate::trace::HotCandidateInspection::Invisible => {
                        crate::trace::HotFallbackReason::InvisibleAtSnapshot
                    }
                    crate::trace::HotCandidateInspection::Tombstone => {
                        crate::trace::HotFallbackReason::Tombstone
                    }
                    crate::trace::HotCandidateInspection::TtlExpired => {
                        crate::trace::HotFallbackReason::TtlExpired
                    }
                    crate::trace::HotCandidateInspection::PrimaryKeyMismatch { .. } => {
                        crate::trace::HotFallbackReason::PrimaryKeyMismatch
                    }
                };
                // The HOT map may have a stale RowId; the inner scanner is
                // the only source of the verified RowIdSet. Suppress the
                // inner `record_hot_fallback_reason` call by passing
                // `snapshot` unchanged — the historical/PK-mismatch branches
                // already short-circuit before re-recording.
                let (result, _inner) = self.pk_equality_fallback(pk_column_id, lookup, snapshot)?;
                self.record_hot_fallback_reason(reason);
                Ok(result)
            }
        }
    }

    /// Resolve a single condition to its row-id set. Index-served conditions use
    /// the in-memory indexes; `Range`/`RangeF64` prefer the learned (PGM) index
    /// or the reader's page-index-skipping path on the single-run fast path, and
    /// only fall back to a `visible_rows` scan off the fast path (multi-run).
    fn resolve_condition(
        &self,
        c: &crate::query::Condition,
        snapshot: Snapshot,
    ) -> Result<RowIdSet> {
        self.resolve_condition_with_allowed(c, snapshot, None)
    }

    fn resolve_condition_at(
        &self,
        c: &crate::query::Condition,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        query_time_nanos: i64,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        self.resolve_condition_with_allowed_at(c, snapshot, allowed, query_time_nanos, context)
    }

    fn resolve_condition_with_allowed(
        &self,
        c: &crate::query::Condition,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
    ) -> Result<RowIdSet> {
        self.resolve_condition_with_allowed_at(c, snapshot, allowed, unix_nanos_now(), None)
    }

    fn resolve_condition_with_allowed_at(
        &self,
        c: &crate::query::Condition,
        snapshot: Snapshot,
        allowed: Option<&std::collections::HashSet<RowId>>,
        query_time_nanos: i64,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        use crate::query::Condition;
        self.validate_condition(c)?;
        let previous = RANGE_QUERY_TIME.with(|slot| slot.replace(Some(query_time_nanos)));
        let resolved = (|| {
            Ok(match c {
                Condition::Pk(key) => {
                    let lookup = self
                        .schema
                        .primary_key()
                        .map(|pk| self.index_lookup_key_bytes(pk.id, key))
                        .unwrap_or_else(|| key.clone());
                    if let Some(pk_col) = self.schema.primary_key() {
                        return self.resolve_pk_with_hot_fallback(pk_col.id, &lookup, snapshot);
                    }
                    // No primary key column — HOT is meaningless. Match the
                    // legacy behavior: every PK condition collapses to an empty
                    // set.
                    RowIdSet::empty()
                }
                Condition::BitmapEq { column_id, value } => self.resolve_bitmap_keys(
                    *column_id,
                    std::slice::from_ref(value),
                    snapshot,
                    context,
                )?,
                Condition::BitmapIn { column_id, values } => {
                    self.resolve_bitmap_keys(*column_id, values, snapshot, context)?
                }
                Condition::BytesPrefix { column_id, prefix } => {
                    // §5.6: enumerate bitmap keys sharing the prefix for an exact
                    // prefix match (anchored `LIKE 'prefix%'`), tighter than the
                    // FM substring superset. The caller only emits this when the
                    // column has a bitmap index.
                    self.resolve_bytes_prefix(*column_id, prefix, snapshot, context)?
                }
                Condition::FmContains { column_id, pattern } => self.resolve_fm_patterns(
                    *column_id,
                    std::slice::from_ref(&pattern.as_slice()),
                    snapshot,
                    context,
                )?,
                Condition::FmContainsAll {
                    column_id,
                    patterns,
                } => {
                    let slices: Vec<&[u8]> = patterns.iter().map(Vec::as_slice).collect();
                    self.resolve_fm_patterns(*column_id, &slices, snapshot, context)?
                }
                Condition::Ann {
                    column_id,
                    query,
                    k,
                } => RowIdSet::from_unsorted(
                    self.retrieve_filtered(
                        &crate::query::Retriever::Ann {
                            column_id: *column_id,
                            query: query.clone(),
                            k: *k,
                        },
                        snapshot,
                        None,
                        allowed,
                        None,
                        None,
                    )?
                    .into_iter()
                    .map(|hit| hit.row_id.0)
                    .collect(),
                ),
                Condition::SparseMatch {
                    column_id,
                    query,
                    k,
                } => RowIdSet::from_unsorted(
                    self.retrieve_filtered(
                        &crate::query::Retriever::Sparse {
                            column_id: *column_id,
                            query: query.clone(),
                            k: *k,
                        },
                        snapshot,
                        None,
                        allowed,
                        None,
                        None,
                    )?
                    .into_iter()
                    .map(|hit| hit.row_id.0)
                    .collect(),
                ),
                Condition::MinHashSimilar {
                    column_id,
                    query,
                    k,
                } => self.resolve_minhash_similar(*column_id, query, *k, snapshot, allowed)?,
                Condition::Range { column_id, lo, hi } => {
                    // Build the candidate set from the durable tier — the learned
                    // index (built from sorted runs) or a single page-pruned run —
                    // then merge the memtable/mutable-run overlay. An overlay row
                    // supersedes its run version (it may have been updated out of
                    // range or deleted), so overlay rids are dropped from the run
                    // set and re-evaluated from the overlay directly. Without this
                    // merge, rows still in the memtable are invisible to a ranged
                    // read whenever a LearnedRange index is present.
                    //
                    // Point equality (`lo == hi`) additionally unions the Bitmap
                    // secondary when one exists on this column. The TypeScript Kit
                    // always pushes int64 `eq()` as RangeInt (not BitmapEq / Pk),
                    // so product listing-by-FK would never hit the Bitmap that
                    // `maintain_bitmap_secondary_on_replace` keeps correct after
                    // updates. Dual-sourcing Range + Bitmap closes that gap: a
                    // desynced run/LearnedRange plan can no longer hide a live row
                    // that still has a correct Bitmap membership (and vice versa
                    // the overlay merge still covers pure-memtable puts).
                    //
                    // Visibility is columnar: never deserialize a full row with
                    // `self.get` just to drop tombstones, TTL, or historical misses.
                    let mut set = if let Some(li) = self.learned_range.get(column_id) {
                        if self.run_refs.len() == 1 && self.single_run_clean_head(snapshot)? {
                            // Single-run clean head: learned_range was built from
                            // this run and excludes tombstones, so it is MVCC-correct.
                            self.charge_run_scan(context)?;
                            RowIdSet::from_unsorted(li.range_row_ids(*lo, *hi))
                        } else if self.run_refs.len() == 1 {
                            let candidates = li.range(*lo, *hi);
                            let row_count = self.run_refs[0].row_count as usize;
                            if candidates.len() > row_count / 8 {
                                let mut multi =
                                    self.range_scan_i64(*column_id, *lo, *hi, snapshot, context)?;
                                if lo == hi {
                                    self.union_bitmap_point_i64(
                                        &mut multi, *column_id, *lo, snapshot, context,
                                    )?;
                                }
                                return Ok(multi);
                            }
                            // Selective historical / tombstoned / TTL / HLC reads
                            // cannot trust the PGM: a later tombstone may have
                            // removed a row that `snapshot` still observes. Use the
                            // snapshot-visible columnar range instead.
                            self.charge_run_scan(context)?;
                            let mut reader = self.open_reader(self.run_refs[0].run_id)?;
                            let matched = reader
                                .range_row_ids_visible_i64_at(*column_id, *lo, *hi, snapshot)?;
                            let mut selective = RowIdSet::from_unsorted(matched);
                            self.retain_eligible_row_ids(
                                &mut selective,
                                *column_id,
                                snapshot,
                                context,
                            )?;
                            selective
                        } else {
                            let mut multi =
                                self.range_scan_i64(*column_id, *lo, *hi, snapshot, context)?;
                            if lo == hi {
                                self.union_bitmap_point_i64(
                                    &mut multi, *column_id, *lo, snapshot, context,
                                )?;
                            }
                            return Ok(multi);
                        }
                    } else {
                        let mut multi =
                            self.range_scan_i64(*column_id, *lo, *hi, snapshot, context)?;
                        if lo == hi {
                            self.union_bitmap_point_i64(
                                &mut multi, *column_id, *lo, snapshot, context,
                            )?;
                        }
                        return Ok(multi);
                    };
                    set.remove_many(self.overlay_rid_set(snapshot)?);
                    set.remove_many(self.pending_tombstoned_rids(snapshot)?);
                    self.range_scan_overlay_i64(&mut set, *column_id, *lo, *hi, snapshot)?;
                    if lo == hi {
                        self.union_bitmap_point_i64(&mut set, *column_id, *lo, snapshot, context)?;
                    }
                    set
                }
                Condition::RangeF64 {
                    column_id,
                    lo,
                    lo_inclusive,
                    hi,
                    hi_inclusive,
                } => {
                    // See the `Range` arm: merge the overlay over the durable
                    // candidate set so memtable/mutable-run rows are visible.
                    let mut set = if self.single_run_clean_head(snapshot)? {
                        self.charge_run_scan(context)?;
                        if let Some(li) = self.learned_range.get(column_id) {
                            RowIdSet::from_unsorted(
                                li.range_f64(*lo, *lo_inclusive, *hi, *hi_inclusive)
                                    .into_iter()
                                    .collect(),
                            )
                        } else {
                            let mut r = self.open_reader(self.run_refs[0].run_id)?;
                            r.range_row_id_set_f64(
                                *column_id,
                                *lo,
                                *lo_inclusive,
                                *hi,
                                *hi_inclusive,
                            )?
                        }
                    } else {
                        return self.range_scan_f64(
                            *column_id,
                            *lo,
                            *lo_inclusive,
                            *hi,
                            *hi_inclusive,
                            snapshot,
                            context,
                        );
                    };
                    set.remove_many(self.overlay_rid_set(snapshot)?);
                    set.remove_many(self.pending_tombstoned_rids(snapshot)?);
                    self.range_scan_overlay_f64(
                        &mut set,
                        *column_id,
                        *lo,
                        *lo_inclusive,
                        *hi,
                        *hi_inclusive,
                        snapshot,
                    )?;
                    set
                }
                Condition::IsNull { column_id } => {
                    let mut set = if self.single_run_clean_head(snapshot)? {
                        self.charge_run_scan(context)?;
                        let mut r = self.open_reader(self.run_refs[0].run_id)?;
                        r.null_row_id_set(*column_id, true)?
                    } else {
                        return self.null_scan(*column_id, true, snapshot, context);
                    };
                    set.remove_many(self.overlay_rid_set(snapshot)?);
                    set.remove_many(self.pending_tombstoned_rids(snapshot)?);
                    self.null_scan_overlay(&mut set, *column_id, true, snapshot)?;
                    set
                }
                Condition::IsNotNull { column_id } => {
                    let mut set = if self.single_run_clean_head(snapshot)? {
                        self.charge_run_scan(context)?;
                        let mut r = self.open_reader(self.run_refs[0].run_id)?;
                        r.null_row_id_set(*column_id, false)?
                    } else {
                        return self.null_scan(*column_id, false, snapshot, context);
                    };
                    set.remove_many(self.overlay_rid_set(snapshot)?);
                    set.remove_many(self.pending_tombstoned_rids(snapshot)?);
                    self.null_scan_overlay(&mut set, *column_id, false, snapshot)?;
                    set
                }
            })
        })();
        RANGE_QUERY_TIME.with(|slot| slot.set(previous));
        resolved
    }

    /// True when the table has exactly one clean sorted run, no TTL policy, and
    /// `snapshot` observes every durable row in that run. Historical, HLC-pinned,
    /// tombstoned, or TTL-enabled tables must use the columnar scan instead.
    fn single_run_clean_head(&self, snapshot: Snapshot) -> Result<bool> {
        if self.run_refs.len() != 1 || self.ttl.is_some() {
            return Ok(false);
        }
        let rr = &self.run_refs[0];
        if rr.epoch_created > snapshot.epoch.0 {
            return Ok(false);
        }
        if snapshot.uses_hlc_authority()
            && snapshot.commit_ts != mongreldb_types::hlc::HlcTimestamp::MAX
        {
            let cached = self.run_max_commit_ts.lock().get(&rr.run_id).copied();
            let max_ts = match cached {
                Some(ts) => ts,
                None => {
                    let ts = self.open_reader(rr.run_id)?.max_commit_ts()?;
                    self.run_max_commit_ts.lock().insert(rr.run_id, ts);
                    ts
                }
            };
            if max_ts.is_some_and(|ts| ts > snapshot.commit_ts) {
                return Ok(false);
            }
        }
        self.with_run_reader(rr.run_id, |reader| reader.is_clean())
    }

    /// Vectorized range scan for Int64 columns (Phase 13.2 / 16.3). Resolves the
    /// survivor set via the reader's **page-pruned** path — pages whose `[min,max]`
    /// excludes `[lo,hi]` are never decoded — restricted to MVCC-visible rows.
    /// This is layout-independent: correct under any memtable / multi-run state,
    /// so it is always safe to call (no "single clean run" gate). Overlay rows
    /// (memtable / mutable-run) are excluded from the run portion and checked
    /// directly via [`Self::range_scan_overlay_i64`].
    fn is_narrow_filterable_condition(&self, c: &crate::query::Condition) -> bool {
        use crate::query::Condition;
        match c {
            Condition::Range { .. }
            | Condition::RangeF64 { .. }
            | Condition::IsNull { .. }
            | Condition::IsNotNull { .. } => true,
            Condition::BitmapEq { column_id, .. } => {
                !self.column_keys.contains_key(column_id)
                    && self.bitmap.contains_key(column_id)
                    && self
                        .schema
                        .indexes
                        .iter()
                        .filter(|idx| idx.column_id == *column_id && idx.kind == IndexKind::Bitmap)
                        .all(|idx| idx.predicate.is_none())
            }
            _ => false,
        }
    }

    /// Whether `c` is cheaper to evaluate point-by-point against the already-narrowed
    /// survivor set `cur_len` than to resolve through its standalone index/scan path.
    fn should_narrow_filter_condition(
        &self,
        c: &crate::query::Condition,
        cur_len: usize,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<bool> {
        use crate::query::Condition;
        const NARROW_INDEXED_THRESHOLD: usize = 64;
        if cur_len > CANDIDATE_RESTRICTED_FILTER_THRESHOLD {
            return Ok(false);
        }
        if !self.is_narrow_filterable_condition(c) {
            return Ok(false);
        }
        if cur_len <= NARROW_INDEXED_THRESHOLD {
            return Ok(true);
        }
        match c {
            Condition::BitmapEq { column_id, .. } => Ok(!(self.bitmap.contains_key(column_id)
                && !self.bitmap_needs_snapshot_scan(snapshot, context)?)),
            Condition::Range { column_id, .. } | Condition::RangeF64 { column_id, .. } => {
                if self.learned_range.contains_key(column_id)
                    && self.single_run_clean_head(snapshot)?
                {
                    return Ok(false);
                }
                if !self.run_refs.is_empty() {
                    let total_run_rows: usize =
                        self.run_refs.iter().map(|r| r.row_count as usize).sum();
                    if total_run_rows > 0 && cur_len.saturating_mul(4) >= total_run_rows {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            _ => {
                if !self.run_refs.is_empty() {
                    let total_run_rows: usize =
                        self.run_refs.iter().map(|r| r.row_count as usize).sum();
                    if total_run_rows > 0 && cur_len.saturating_mul(4) >= total_run_rows {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }

    fn filter_rids_by_narrow_condition(
        &self,
        cur: &mut RowIdSet,
        c: &crate::query::Condition,
        read_ctx: &mut SearchReadContext<'_>,
        context: Option<&crate::query::AiExecutionContext>,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<()> {
        use crate::query::Condition;
        self.validate_condition(c)?;
        if cur.is_empty() {
            return Ok(());
        }
        if let Some(control) = control {
            control.checkpoint()?;
        }
        if let Some(context) = context {
            context.consume(cur.len().max(1))?;
        }
        let candidates: Vec<RowId> = cur.to_sorted_vec().into_iter().map(RowId).collect();
        let kept: Vec<u64> = match c {
            Condition::BitmapEq { column_id, value } => read_ctx
                .gather_column_for_rids_with_context(&candidates, *column_id, context)?
                .into_iter()
                .filter_map(|(row_id, val)| {
                    (self.index_lookup_key(*column_id, &val) == value.as_slice())
                        .then_some(row_id.0)
                })
                .collect(),
            Condition::Range { column_id, lo, hi } => {
                if lo > hi {
                    Vec::new()
                } else {
                    read_ctx
                        .gather_column_for_rids_with_context(&candidates, *column_id, context)?
                        .into_iter()
                        .filter_map(|(row_id, value)| match value {
                            Value::Int64(v) if v >= *lo && v <= *hi => Some(row_id.0),
                            _ => None,
                        })
                        .collect()
                }
            }
            Condition::RangeF64 {
                column_id,
                lo,
                lo_inclusive,
                hi,
                hi_inclusive,
            } => read_ctx
                .gather_column_for_rids_with_context(&candidates, *column_id, context)?
                .into_iter()
                .filter_map(|(row_id, value)| match value {
                    Value::Float64(v)
                        if (if *lo_inclusive { v >= *lo } else { v > *lo })
                            && (if *hi_inclusive { v <= *hi } else { v < *hi }) =>
                    {
                        Some(row_id.0)
                    }
                    _ => None,
                })
                .collect(),
            Condition::IsNull { column_id } => read_ctx
                .gather_column_for_rids_with_context(&candidates, *column_id, context)?
                .into_iter()
                .filter_map(|(row_id, value)| matches!(value, Value::Null).then_some(row_id.0))
                .collect(),
            Condition::IsNotNull { column_id } => read_ctx
                .gather_column_for_rids_with_context(&candidates, *column_id, context)?
                .into_iter()
                .filter_map(|(row_id, value)| (!matches!(value, Value::Null)).then_some(row_id.0))
                .collect(),
            _ => unreachable!("is_narrow_filterable_condition gate"),
        };
        if let Some(control) = control {
            control.checkpoint()?;
        }
        *cur = RowIdSet::from_unsorted(kept);
        Ok(())
    }

    fn project_row_owned(row: &Row, cols: Option<&[u16]>) -> Row {
        let Some(cols) = cols else {
            return row.clone();
        };
        let mut columns = HashMap::with_capacity(cols.len());
        for &cid in cols {
            if let Some(val) = row.columns.get(&cid) {
                columns.insert(cid, val.clone());
            }
        }
        Row {
            row_id: row.row_id,
            committed_epoch: row.committed_epoch,
            columns,
            deleted: row.deleted,
            commit_ts: row.commit_ts,
        }
    }

    /// Stream the newest visible overlay version (`mutable_run` merged with
    /// `memtable` in physical write order, using HLC/epoch `version_supersedes`)
    /// by borrowed reference without cloning full row payloads.
    fn for_each_newest_overlay_row_at(
        &self,
        snapshot: Snapshot,
        mut visit: impl FnMut(&Row) -> Result<()>,
    ) -> Result<()> {
        if self.mutable_run.is_empty() && self.memtable.is_empty() {
            return Ok(());
        }
        if self.mutable_run.is_empty() {
            for (_, _, row) in self.memtable.newest_visible_iter(&snapshot) {
                visit(row.as_ref())?;
            }
            return Ok(());
        }
        if self.memtable.is_empty() {
            for (_, _, row) in self.mutable_run.newest_visible_iter(&snapshot) {
                visit(row)?;
            }
            return Ok(());
        }
        let mut mrun_iter = self.mutable_run.newest_visible_iter(&snapshot).peekable();
        let mut mem_iter = self.memtable.newest_visible_iter(&snapshot).peekable();
        loop {
            match (mrun_iter.peek(), mem_iter.peek()) {
                (Some((rrid, _, _)), Some((mrid, _, _))) => {
                    if rrid < mrid {
                        let (_, _, rrow) = mrun_iter.next().unwrap();
                        visit(rrow)?;
                    } else if mrid < rrid {
                        let (_, _, mrow) = mem_iter.next().unwrap();
                        visit(mrow.as_ref())?;
                    } else {
                        let (_, _, rrow) = mrun_iter.next().unwrap();
                        let (_, _, mrow) = mem_iter.next().unwrap();
                        if crate::epoch::version_supersedes(
                            mrow.committed_epoch,
                            mrow.commit_ts,
                            rrow.committed_epoch,
                            rrow.commit_ts,
                        ) {
                            visit(mrow.as_ref())?;
                        } else {
                            visit(rrow)?;
                        }
                    }
                }
                (Some(_), None) => {
                    let (_, _, rrow) = mrun_iter.next().unwrap();
                    visit(rrow)?;
                }
                (None, Some(_)) => {
                    let (_, _, mrow) = mem_iter.next().unwrap();
                    visit(mrow.as_ref())?;
                }
                (None, None) => break,
            }
        }
        Ok(())
    }

    fn rids_with_newer_run_version_stamps(
        &self,
        stamps: &[(RowId, Epoch, Option<mongreldb_types::hlc::HlcTimestamp>)],
        snapshot: Snapshot,
    ) -> Result<HashSet<u64>> {
        let mut newer = HashSet::new();
        if stamps.is_empty() || self.run_refs.is_empty() {
            return Ok(newer);
        }
        let mut readers: Vec<Option<RunReader>> = Vec::with_capacity(self.run_refs.len());
        readers.resize_with(self.run_refs.len(), || None);
        for &(row_id, committed_epoch, commit_ts) in stamps {
            for (run_idx, rr) in self.run_refs.iter().enumerate() {
                if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                    if row_id.0 < min_rid || row_id.0 > max_rid {
                        continue;
                    }
                }
                if readers[run_idx].is_none() {
                    readers[run_idx] = Some(self.open_reader(rr.run_id)?);
                }
                let reader = readers[run_idx].as_mut().expect("reader opened");
                if let Some((run_epoch, run_commit_ts, _, _)) =
                    reader.find_version_page_at(row_id, snapshot)?
                {
                    if Snapshot::version_is_newer(
                        Epoch(run_epoch),
                        run_commit_ts,
                        committed_epoch,
                        commit_ts,
                    ) {
                        newer.insert(row_id.0);
                        break;
                    }
                }
            }
        }
        Ok(newer)
    }

    fn range_scan_i64(
        &self,
        column_id: u16,
        lo: i64,
        hi: i64,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if let Some(context) = context {
            let scanned = self
                .run_refs
                .iter()
                .map(|run| run.row_count as usize)
                .sum::<usize>();
            context.consume(scanned.max(1))?;
        }
        if self.run_refs.is_empty() {
            let mut matched = Vec::new();
            let now = self.range_query_time_nanos();
            self.for_each_newest_overlay_row_at(snapshot, |row| {
                if !row.deleted {
                    if let Some(Value::Int64(v)) = row.columns.get(&column_id) {
                        if *v >= lo && *v <= hi && !self.row_expired_at(row, now) {
                            matched.push(row.row_id.0);
                        }
                    }
                }
                Ok(())
            })?;
            let s = RowIdSet::from_unsorted(matched);
            if let Some(context) = context {
                context.consume(s.len().max(1))?;
            }
            return Ok(s);
        }
        let now = self.range_query_time_nanos();
        let mut all_overlay_stamps = Vec::new();
        let mut matched_overlay_rids = Vec::new();
        self.for_each_newest_overlay_row_at(snapshot, |row| {
            all_overlay_stamps.push((row.row_id, row.committed_epoch, row.commit_ts));
            if !row.deleted {
                if let Some(Value::Int64(v)) = row.columns.get(&column_id) {
                    if *v >= lo && *v <= hi && !self.row_expired_at(row, now) {
                        matched_overlay_rids.push(row.row_id.0);
                    }
                }
            }
            Ok(())
        })?;
        let newer = self.rids_with_newer_run_version_stamps(&all_overlay_stamps, snapshot)?;
        let overlay_rids: HashSet<u64> = all_overlay_stamps
            .iter()
            .filter(|(rid, _, _)| !newer.contains(&rid.0))
            .map(|(rid, _, _)| rid.0)
            .collect();
        let mut row_ids = Vec::new();
        for rr in &self.run_refs {
            let matched = self.with_run_reader(rr.run_id, |reader| {
                reader.range_row_ids_visible_i64_at(column_id, lo, hi, snapshot)
            })??;
            for rid in matched {
                if !overlay_rids.contains(&rid) {
                    row_ids.push(rid);
                }
            }
        }
        let mut s = RowIdSet::from_unsorted(row_ids);
        if let Some(context) = context {
            context.consume(s.len().max(1))?;
        }
        s.remove_many(self.pending_tombstoned_rids(snapshot)?);
        // When only a single run exists and TTL is disabled, `range_row_ids_visible_i64_at`
        // already resolved the exact snapshot-visible winning version per RowId inside
        // that run and `overlay_rids` excluded overlay-superseded rows. Cross-run version
        // reconciliation or TTL filtering is only needed for multi-run or TTL tables.
        if self.run_refs.len() > 1 || self.ttl.is_some() {
            self.retain_visible_i64_range(&mut s, column_id, lo, hi, snapshot, context)?;
        }
        for rid in matched_overlay_rids {
            if !newer.contains(&rid) {
                s.insert(rid);
            }
        }
        Ok(s)
    }

    /// Float64 analogue of [`Self::range_scan_i64`] with per-bound inclusivity
    /// (Phase 13.2 / 16.3).
    #[allow(clippy::too_many_arguments)]
    fn range_scan_f64(
        &self,
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if let Some(context) = context {
            let scanned = self
                .run_refs
                .iter()
                .map(|run| run.row_count as usize)
                .sum::<usize>();
            context.consume(scanned.max(1))?;
        }
        let now = self.range_query_time_nanos();
        if self.run_refs.is_empty() {
            let mut matched = Vec::new();
            self.for_each_newest_overlay_row_at(snapshot, |row| {
                if !row.deleted {
                    if let Some(Value::Float64(v)) = row.columns.get(&column_id) {
                        let ok_lo = if lo_inclusive { *v >= lo } else { *v > lo };
                        let ok_hi = if hi_inclusive { *v <= hi } else { *v < hi };
                        if ok_lo && ok_hi && !self.row_expired_at(row, now) {
                            matched.push(row.row_id.0);
                        }
                    }
                }
                Ok(())
            })?;
            return Ok(RowIdSet::from_unsorted(matched));
        }
        let mut all_overlay_stamps = Vec::new();
        let mut matched_overlay_rids = Vec::new();
        self.for_each_newest_overlay_row_at(snapshot, |row| {
            all_overlay_stamps.push((row.row_id, row.committed_epoch, row.commit_ts));
            if !row.deleted {
                if let Some(Value::Float64(v)) = row.columns.get(&column_id) {
                    let ok_lo = if lo_inclusive { *v >= lo } else { *v > lo };
                    let ok_hi = if hi_inclusive { *v <= hi } else { *v < hi };
                    if ok_lo && ok_hi && !self.row_expired_at(row, now) {
                        matched_overlay_rids.push(row.row_id.0);
                    }
                }
            }
            Ok(())
        })?;
        let newer = self.rids_with_newer_run_version_stamps(&all_overlay_stamps, snapshot)?;
        let overlay_rids: HashSet<u64> = all_overlay_stamps
            .iter()
            .filter(|(rid, _, _)| !newer.contains(&rid.0))
            .map(|(rid, _, _)| rid.0)
            .collect();
        let mut row_ids = Vec::new();
        for rr in &self.run_refs {
            let matched = self.with_run_reader(rr.run_id, |reader| {
                reader.range_row_ids_visible_f64_at(
                    column_id,
                    lo,
                    lo_inclusive,
                    hi,
                    hi_inclusive,
                    snapshot,
                )
            })??;
            for rid in matched {
                if !overlay_rids.contains(&rid) {
                    row_ids.push(rid);
                }
            }
        }
        let mut s = RowIdSet::from_unsorted(row_ids);
        s.remove_many(self.pending_tombstoned_rids(snapshot)?);
        if self.run_refs.len() > 1 || self.ttl.is_some() {
            self.retain_visible_f64_range(
                &mut s,
                column_id,
                lo,
                lo_inclusive,
                hi,
                hi_inclusive,
                snapshot,
                context,
            )?;
        }
        for rid in matched_overlay_rids {
            if !newer.contains(&rid) {
                s.insert(rid);
            }
        }
        Ok(s)
    }

    /// Collapse memtable + mutable-run overlay tiers to the newest visible
    /// version per row id (physical write order: mutable_run -> memtable, with
    /// HLC authority and exact-stamp tie-breaking via `version_supersedes`).
    fn newest_overlay_rows(&self, snapshot: Snapshot) -> HashMap<u64, Row> {
        let mut newest: HashMap<u64, Row> = HashMap::new();
        let _ = self.for_each_newest_overlay_row_at(snapshot, |row| {
            newest.insert(row.row_id.0, row.clone());
            Ok(())
        });
        newest
    }

    /// Collect the set of row-ids visible in the memtable / mutable-run overlay
    /// that are not superseded by a strictly newer version in a sorted run.
    fn overlay_rid_set(&self, snapshot: Snapshot) -> Result<HashSet<u64>> {
        let mut stamps = Vec::new();
        self.for_each_newest_overlay_row_at(snapshot, |row| {
            stamps.push((row.row_id, row.committed_epoch, row.commit_ts));
            Ok(())
        })?;
        let newer = self.rids_with_newer_run_version_stamps(&stamps, snapshot)?;
        Ok(stamps
            .into_iter()
            .filter(|(rid, _, _)| !newer.contains(&rid.0))
            .map(|(rid, _, _)| rid.0)
            .collect())
    }

    fn range_scan_overlay_i64(
        &self,
        s: &mut RowIdSet,
        column_id: u16,
        lo: i64,
        hi: i64,
        snapshot: Snapshot,
    ) -> Result<()> {
        let now = self.range_query_time_nanos();
        let mut matched_stamps = Vec::new();
        self.for_each_newest_overlay_row_at(snapshot, |row| {
            if !row.deleted {
                if let Some(Value::Int64(v)) = row.columns.get(&column_id) {
                    if *v >= lo && *v <= hi && !self.row_expired_at(row, now) {
                        matched_stamps.push((row.row_id, row.committed_epoch, row.commit_ts));
                    }
                }
            }
            Ok(())
        })?;
        let newer = self.rids_with_newer_run_version_stamps(&matched_stamps, snapshot)?;
        for (rid, _, _) in matched_stamps {
            if !newer.contains(&rid.0) {
                s.insert(rid.0);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn range_scan_overlay_f64(
        &self,
        s: &mut RowIdSet,
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
        snapshot: Snapshot,
    ) -> Result<()> {
        let now = self.range_query_time_nanos();
        let mut matched_stamps = Vec::new();
        self.for_each_newest_overlay_row_at(snapshot, |row| {
            if !row.deleted {
                if let Some(Value::Float64(v)) = row.columns.get(&column_id) {
                    let ok_lo = if lo_inclusive { *v >= lo } else { *v > lo };
                    let ok_hi = if hi_inclusive { *v <= hi } else { *v < hi };
                    if ok_lo && ok_hi && !self.row_expired_at(row, now) {
                        matched_stamps.push((row.row_id, row.committed_epoch, row.commit_ts));
                    }
                }
            }
            Ok(())
        })?;
        let newer = self.rids_with_newer_run_version_stamps(&matched_stamps, snapshot)?;
        for (rid, _, _) in matched_stamps {
            if !newer.contains(&rid.0) {
                s.insert(rid.0);
            }
        }
        Ok(())
    }

    /// Multi-run fallback for `IS NULL` / `IS NOT NULL`. Calls each run's
    /// MVCC-aware null scan and merges with the overlay.
    fn null_scan(
        &self,
        column_id: u16,
        want_nulls: bool,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<RowIdSet> {
        if let Some(context) = context {
            let scanned = self
                .run_refs
                .iter()
                .map(|run| run.row_count as usize)
                .sum::<usize>();
            context.consume(scanned.max(1))?;
        }
        let mut row_ids = Vec::new();
        let overlay_rids = self.overlay_rid_set(snapshot)?;
        for rr in &self.run_refs {
            let mut reader = self.open_reader(rr.run_id)?;
            let matched = reader.null_row_ids_visible_at(column_id, want_nulls, snapshot)?;
            for rid in matched {
                if !overlay_rids.contains(&rid) {
                    row_ids.push(rid);
                }
            }
        }
        let mut s = RowIdSet::from_unsorted(row_ids);
        s.remove_many(self.pending_tombstoned_rids(snapshot)?);
        self.retain_visible_nulls(&mut s, column_id, want_nulls, snapshot, context)?;
        self.null_scan_overlay(&mut s, column_id, want_nulls, snapshot)?;
        Ok(s)
    }

    fn retain_visible_nulls(
        &self,
        set: &mut RowIdSet,
        column_id: u16,
        want_nulls: bool,
        snapshot: Snapshot,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<()> {
        if set.is_empty() {
            return Ok(());
        }
        let candidates: Vec<RowId> = set.to_sorted_vec().into_iter().map(RowId).collect();
        let mut read_ctx = SearchReadContext::new(self, snapshot, self.range_query_time_nanos());
        let gathered =
            read_ctx.gather_column_for_rids_with_context(&candidates, column_id, context)?;
        let kept: Vec<u64> = gathered
            .into_iter()
            .filter_map(|(row_id, value)| {
                let is_null = matches!(value, Value::Null);
                (is_null == want_nulls).then_some(row_id.0)
            })
            .collect();
        *set = RowIdSet::from_unsorted(kept);
        Ok(())
    }

    /// Merge overlay rows for `IS NULL` / `IS NOT NULL`. An overlay row
    /// supersedes its run version, so overlay rids are removed from the run
    /// set and re-evaluated from the overlay values directly.
    fn null_scan_overlay(
        &self,
        s: &mut RowIdSet,
        column_id: u16,
        want_nulls: bool,
        snapshot: Snapshot,
    ) -> Result<()> {
        let overlay_rows: Vec<Row> = self.newest_overlay_rows(snapshot).into_values().collect();
        let newer = self.rids_with_newer_run_version(&overlay_rows, snapshot)?;
        for row in overlay_rows {
            if row.deleted || newer.contains(&row.row_id.0) {
                continue;
            }
            let is_null = !row.columns.contains_key(&column_id)
                || matches!(row.columns.get(&column_id), Some(Value::Null) | None);
            if is_null == want_nulls && !self.row_expired_at(&row, self.range_query_time_nanos()) {
                s.insert(row.row_id.0);
            }
        }
        Ok(())
    }

    pub fn snapshot(&self) -> Snapshot {
        let epoch = self.epoch.visible();
        // P0.5: mounted tables pin the shared HLC so HLC-stamped row versions
        // remain visible under at_hlc. Standalone private-WAL tables fall back
        // to epoch-only (private commits do not stamp HLC today).
        match &self.wal {
            WalSink::Shared(shared) => match shared.hlc.now() {
                Ok(commit_ts) => Snapshot::at_hlc(epoch, commit_ts),
                // Clock skew must not hide committed HLC rows from product reads.
                Err(_) => Snapshot::at_hlc(epoch, mongreldb_types::hlc::HlcTimestamp::MAX),
            },
            WalSink::Private(_) | WalSink::ReadOnly => Snapshot::at(epoch),
        }
    }

    /// Generation of this table's row contents for table-local caches.
    pub fn data_generation(&self) -> u64 {
        self.data_generation
    }

    fn note_table_epoch(&mut self, epoch: Epoch) {
        if !self.pending_private_mutations && epoch > self.last_committed_epoch {
            self.last_committed_epoch = epoch;
        }
    }

    pub(crate) fn bump_data_generation(&mut self) {
        self.data_generation = self.data_generation.wrapping_add(1);
    }

    /// Stable catalog table id for this mounted table.
    pub fn table_id(&self) -> u64 {
        self.table_id
    }

    /// Seal every active delta (memtable, mutable-run tier, HOT, reverse-PK
    /// map, and every secondary index) so the current state can be captured
    /// as an immutable generation. Sealing moves the active delta behind the
    /// shared frozen `Arc` without copying row data; the writer keeps
    /// appending to a fresh, empty active delta (S1C-001).
    fn seal_generations(&mut self) {
        self.memtable.seal();
        self.mutable_run.seal();
        self.hot.seal();
        for index in self.bitmap.values_mut() {
            index.seal();
        }
        for index in self.ann.values_mut() {
            index.seal();
            index.compact_if_needed(true);
        }
        for index in self.fm.values_mut() {
            index.seal();
        }
        for index in self.sparse.values_mut() {
            index.seal();
        }
        for index in self.minhash.values_mut() {
            index.seal();
        }
        for index in self.bm25.values_mut() {
            index.seal();
        }
        self.pk_by_row.seal();
    }

    /// Capture the current (freshly sealed) state as an immutable
    /// [`ReadGeneration`]. Cheap by construction: frozen layers are
    /// `Arc`-shared, schema/run-refs are small metadata copies, and every
    /// active delta is empty post-seal.
    fn capture_read_generation(&self) -> ReadGeneration {
        let visible_through = self.current_epoch();
        ReadGeneration {
            schema: Arc::new(self.schema.clone()),
            base_runs: Arc::new(self.run_refs.clone()),
            deltas: TableDeltas {
                memtable: self.memtable.clone(),
                mutable_run: self.mutable_run.clone(),
                hot: self.hot.clone(),
                pk_by_row: self.pk_by_row.clone(),
            },
            indexes: Arc::new(IndexGeneration::capture(
                &self.bitmap,
                &self.learned_range,
                &self.fm,
                &self.ann,
                &self.sparse,
                &self.minhash,
                visible_through,
                // P0.5-T5: authoritative HLC readiness watermark.
                match &self.wal {
                    WalSink::Shared(shared) => shared
                        .hlc
                        .now()
                        .unwrap_or(mongreldb_types::hlc::HlcTimestamp::MAX),
                    _ => mongreldb_types::hlc::HlcTimestamp::MAX,
                },
            )),
            visible_through,
        }
    }

    /// Seal the active deltas and atomically publish a replacement
    /// [`ReadGeneration`] (S1C-001/S1C-002). The publish is a single
    /// `ArcSwap` store: readers that pinned the previous `Arc` keep their
    /// stable view, new readers see this one. Returns the published view.
    pub fn publish_read_generation(&mut self) -> Result<Arc<ReadGeneration>> {
        self.ensure_indexes_complete()?;
        self.seal_generations();
        let view = Arc::new(self.capture_read_generation());
        self.published.store(Arc::clone(&view));
        Ok(view)
    }

    /// The most recently published immutable read view. Pinning the returned
    /// `Arc` keeps its structurally-shared frozen layers alive. The view is
    /// seeded empty at open/create and refreshed by
    /// [`Table::publish_read_generation`], [`Table::flush`], and read-
    /// generation creation.
    pub fn published_read_generation(&self) -> Arc<ReadGeneration> {
        self.published.load_full()
    }

    /// The table's unified version-retention pin registry (S1C-004).
    pub fn pin_registry(&self) -> &Arc<crate::retention::PinRegistry> {
        &self.pins
    }

    /// S1C-004: the epoch floor for version reclamation — a version may be
    /// reclaimed only when older than every pin source. Equals
    /// [`Table::min_active_snapshot`], or the current visible epoch when
    /// nothing is pinned (nothing older than the floor can still be needed).
    pub fn version_gc_floor(&self) -> Epoch {
        self.min_active_snapshot()
            .unwrap_or_else(|| self.current_epoch())
    }

    /// S1C-004 diagnostics: every active version-retention pin source.
    /// Registered pins (read generations, and later backup/PITR, replication,
    /// online index builds) come from the [`crate::retention::PinRegistry`];
    /// the oldest transaction snapshot (local pins plus the shared
    /// [`crate::retention::SnapshotRegistry`]) and the configured history
    /// window are projected into the report so all six sources are visible.
    pub fn version_pins_report(&self) -> crate::retention::PinsReport {
        let mut report = self.pins.report();
        let transaction_floor = [
            self.pinned.keys().next().copied(),
            self.snapshots.min_pinned(),
        ]
        .into_iter()
        .flatten()
        .min();
        if let Some(epoch) = transaction_floor {
            report.record_projection(crate::retention::PinSource::TransactionSnapshot, epoch);
        }
        if let Some(floor) = self.snapshots.history_floor(self.current_epoch()) {
            report.record_projection(crate::retention::PinSource::HistoryRetention, floor);
        }
        report
    }

    pub(crate) fn clone_read_generation(&mut self) -> Result<Self> {
        self.publish_read_generation()?;
        let mut generation = self.clone();
        generation.read_only = true;
        generation.wal = WalSink::ReadOnly;
        generation.pending_delete_rids.clear();
        generation.pending_put_cols.clear();
        generation.pending_ops.clear();
        generation.pending_truncate = None;
        generation.agg_cache = Arc::new(HashMap::new());
        // The pinned generation keeps the view published at its birth, not
        // the writer's live cell: later publishes must not mutate it.
        generation.published = Arc::new(ArcSwap::new(self.published.load_full()));
        // S1C-004: the generation pins its birth epoch until it drops, so
        // version GC can never reclaim versions it still reads.
        generation.read_generation_pin = Some(Arc::new(self.pins.pin(
            crate::retention::PinSource::ReadGeneration,
            self.current_epoch(),
        )));
        Ok(generation)
    }

    pub(crate) fn estimated_clone_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>() as u64)
            .saturating_add(self.memtable.approx_bytes())
            .saturating_add(self.mutable_run.approx_bytes())
            .saturating_add(self.live_count.saturating_mul(64))
    }

    /// Pin the current read snapshot; compaction will preserve the versions it
    /// needs until [`Table::unpin_snapshot`] is called.
    ///
    /// Mounted (shared-WAL) tables pin HLC via [`Snapshot::at_hlc`] so HLC is
    /// the cluster-wide authority. Standalone private-WAL tables remain
    /// epoch-only until they stamp HLC on commit.
    pub fn pin_snapshot(&mut self) -> Snapshot {
        let snap = self.snapshot();
        *self.pinned.entry(snap.epoch).or_insert(0) += 1;
        snap
    }

    /// Every epoch that pin-aware index rebuild must restore secondary
    /// discovery / retrieval for — the full set of reader/retention pins that
    /// [`Self::min_active_snapshot`] folds into compaction GC, not just the
    /// oldest and not just the standalone `pin_snapshot` map.
    ///
    /// Sources (union, ascending, deduped):
    /// - local `self.pinned` ([`Self::pin_snapshot`])
    /// - [`crate::retention::SnapshotRegistry`] live pins (`Database::snapshot`)
    /// - [`crate::retention::PinRegistry`] live pins (backup/PITR, replication,
    ///   read-generation, online-index-build, …)
    /// - history-retention floor when configured
    fn active_pin_epochs_for_rebuild(&self) -> Vec<Epoch> {
        let mut set = BTreeSet::new();
        for epoch in self.pinned.keys().copied() {
            set.insert(epoch);
        }
        for epoch in self.snapshots.live_pinned_epochs() {
            set.insert(epoch);
        }
        for epoch in self.pins.live_pin_epochs() {
            set.insert(epoch);
        }
        if let Some(floor) = self.snapshots.history_floor(self.current_epoch()) {
            set.insert(floor);
        }
        set.into_iter().collect()
    }

    /// P0.5-T6: report the HLC GC floor as named pin sources.
    ///
    /// Epoch pins that cannot yet be projected to a durable HLC report
    /// [`HlcTimestamp::ZERO`](mongreldb_types::hlc::HlcTimestamp::ZERO). Physical
    /// reclamation still consults the epoch floor ([`Self::version_gc_floor`]).
    ///
    /// `project_epoch` maps a local pin epoch to an HLC (typically
    /// [`crate::Database::commit_ts_for_epoch`]); return `None` / `ZERO` when
    /// the epoch has no durable stamp.
    pub fn hlc_gc_floor(
        &self,
        mut project_epoch: impl FnMut(Epoch) -> Option<mongreldb_types::hlc::HlcTimestamp>,
    ) -> crate::epoch::GcFloor {
        let mut project = |epoch: Option<Epoch>| -> mongreldb_types::hlc::HlcTimestamp {
            epoch
                .and_then(&mut project_epoch)
                .filter(|ts| *ts != mongreldb_types::hlc::HlcTimestamp::ZERO)
                .unwrap_or(mongreldb_types::hlc::HlcTimestamp::ZERO)
        };
        let transaction = [
            self.pinned.keys().next().copied(),
            self.snapshots.min_pinned(),
        ]
        .into_iter()
        .flatten()
        .min();
        let history = self.snapshots.history_floor(self.current_epoch());
        crate::epoch::GcFloor {
            transaction_snapshot: project(transaction),
            history_retention: project(history),
            backup_pitr: project(
                self.pins
                    .oldest_for(crate::retention::PinSource::BackupPitr),
            ),
            replication: project(
                self.pins
                    .oldest_for(crate::retention::PinSource::Replication),
            ),
            read_generation: project(
                self.pins
                    .oldest_for(crate::retention::PinSource::ReadGeneration),
            ),
            online_index_build: project(
                self.pins
                    .oldest_for(crate::retention::PinSource::OnlineIndexBuild),
            ),
        }
    }

    /// Release a pinned snapshot.
    pub fn unpin_snapshot(&mut self, snap: Snapshot) {
        if let Some(count) = self.pinned.get_mut(&snap.epoch) {
            *count -= 1;
            if *count == 0 {
                self.pinned.remove(&snap.epoch);
            }
        }
    }

    /// Oldest pinned snapshot epoch, or `None` if no snapshot is active.
    /// Lowest snapshot epoch that compaction must preserve a version for, or
    /// `None` when no reader is pinned anywhere. Considers BOTH the single-table
    /// local pin set (`self.pinned`, used by the standalone `pin_snapshot` API)
    /// AND the shared `Database` snapshot registry (`db.snapshot()` readers) —
    /// otherwise a multi-table reader's version could be dropped by a compaction
    /// triggered on its table (the registry-gated reaper would then keep the
    /// old run *files*, but readers only scan the merged run, so the version
    /// would still be lost). Also folds in the unified [`crate::retention::PinRegistry`]
    /// (S1C-004): backup/PITR, replication, cursor/read-generation, and
    /// online-index-build pins all gate version reclamation here.
    pub(crate) fn min_active_snapshot(&self) -> Option<Epoch> {
        let local = self.pinned.keys().next().copied();
        let global = self.snapshots.min_pinned();
        let history = self.snapshots.history_floor(self.current_epoch());
        let pinned = self.pins.oldest_pinned();
        [local, global, history, pinned].into_iter().flatten().min()
    }

    /// Configure timestamp-column retention on a standalone table. Mounted
    /// databases should use [`crate::Database::set_table_ttl`] so the DDL is
    /// WAL-replicated.
    pub fn set_ttl(&mut self, column_name: &str, duration_nanos: u64) -> Result<()> {
        self.ensure_writable()?;
        let policy = self.prepare_ttl_policy(column_name, duration_nanos)?;
        self.apply_ttl_policy_at(Some(policy), self.current_epoch())
    }

    pub fn clear_ttl(&mut self) -> Result<()> {
        self.ensure_writable()?;
        self.apply_ttl_policy_at(None, self.current_epoch())
    }

    pub fn ttl(&self) -> Option<TtlPolicy> {
        self.ttl
    }

    pub(crate) fn prepare_ttl_policy(
        &self,
        column_name: &str,
        duration_nanos: u64,
    ) -> Result<TtlPolicy> {
        if duration_nanos == 0 || duration_nanos > i64::MAX as u64 {
            return Err(MongrelError::InvalidArgument(
                "TTL duration must be between 1 and i64::MAX nanoseconds".into(),
            ));
        }
        let column = self
            .schema
            .columns
            .iter()
            .find(|column| column.name == column_name)
            .ok_or_else(|| MongrelError::Schema(format!("unknown TTL column {column_name}")))?;
        if column.ty != TypeId::TimestampNanos {
            return Err(MongrelError::Schema(format!(
                "TTL column {column_name} must be TimestampNanos, is {:?}",
                column.ty
            )));
        }
        Ok(TtlPolicy {
            column_id: column.id,
            duration_nanos,
        })
    }

    pub(crate) fn apply_ttl_policy_at(
        &mut self,
        policy: Option<TtlPolicy>,
        epoch: Epoch,
    ) -> Result<()> {
        if let Some(policy) = policy {
            let column = self
                .schema
                .columns
                .iter()
                .find(|column| column.id == policy.column_id)
                .ok_or_else(|| {
                    MongrelError::Schema(format!("unknown TTL column id {}", policy.column_id))
                })?;
            if column.ty != TypeId::TimestampNanos
                || policy.duration_nanos == 0
                || policy.duration_nanos > i64::MAX as u64
            {
                return Err(MongrelError::Schema("invalid TTL policy".into()));
            }
        }
        self.ttl = policy;
        self.agg_cache = Arc::new(HashMap::new());
        self.clear_result_cache();
        let _ = std::fs::remove_dir_all(self.dir.join("_shadow"));
        self.persist_manifest(epoch)
    }

    pub(crate) fn row_expired_at(&self, row: &Row, now_nanos: i64) -> bool {
        let Some(policy) = self.ttl else {
            return false;
        };
        let Some(Value::Int64(timestamp)) = row.columns.get(&policy.column_id) else {
            return false;
        };
        timestamp.saturating_add(policy.duration_nanos as i64) <= now_nanos
    }

    pub fn current_epoch(&self) -> Epoch {
        self.epoch.visible()
    }

    pub fn memtable_len(&self) -> usize {
        self.memtable.len()
    }

    /// Live row count. O(1) without TTL; TTL tables scan because wall-clock
    /// expiry can change without a commit epoch.
    pub fn count(&self) -> u64 {
        if self.ttl.is_none()
            && self.pending_put_cols.is_empty()
            && self.pending_delete_rids.is_empty()
            && self.pending_ops.is_empty()
            && self.pending_truncate.is_none()
        {
            self.live_count
        } else {
            self.visible_rows(self.snapshot())
                .map(|rows| rows.len() as u64)
                .unwrap_or(self.live_count)
        }
    }

    /// Count rows matching an index-backed conjunctive predicate without
    /// materializing projected columns. Returns `None` when a condition cannot
    /// be served by the native predicate resolver.
    pub fn count_conditions(
        &mut self,
        conditions: &[crate::query::Condition],
        snapshot: Snapshot,
    ) -> Result<Option<u64>> {
        use crate::query::Condition;
        if self.ttl.is_some() {
            if conditions.is_empty() {
                return Ok(Some(self.visible_rows(snapshot)?.len() as u64));
            }
            let mut sets = Vec::with_capacity(conditions.len());
            for condition in conditions {
                sets.push(self.resolve_condition(condition, snapshot)?);
            }
            let survivors = RowIdSet::intersect_many(sets);
            let rows = self.visible_rows(snapshot)?;
            return Ok(Some(
                rows.into_iter()
                    .filter(|row| survivors.contains(row.row_id.0))
                    .count() as u64,
            ));
        }
        if conditions.is_empty() {
            return Ok(Some(self.count()));
        }
        let served = |c: &Condition| {
            matches!(
                c,
                Condition::Pk(_)
                    | Condition::BitmapEq { .. }
                    | Condition::BitmapIn { .. }
                    | Condition::BytesPrefix { .. }
                    | Condition::FmContains { .. }
                    | Condition::FmContainsAll { .. }
                    | Condition::Ann { .. }
                    | Condition::Range { .. }
                    | Condition::RangeF64 { .. }
                    | Condition::SparseMatch { .. }
                    | Condition::MinHashSimilar { .. }
                    | Condition::IsNull { .. }
                    | Condition::IsNotNull { .. }
            )
        };
        if !conditions.iter().all(served) {
            return Ok(None);
        }
        self.ensure_indexes_complete()?;
        if !self.pending_put_cols.is_empty()
            || !self.pending_delete_rids.is_empty()
            || !self.pending_ops.is_empty()
            || self.pending_truncate.is_some()
        {
            let mut sets = Vec::with_capacity(conditions.len());
            for condition in conditions {
                sets.push(self.resolve_condition(condition, snapshot)?);
            }
            let rids = RowIdSet::intersect_many(sets).into_sorted_vec();
            return Ok(Some(self.rows_for_rids(&rids, snapshot)?.len() as u64));
        }
        let mut sets = Vec::with_capacity(conditions.len());
        for condition in conditions {
            sets.push(self.resolve_condition(condition, snapshot)?);
        }
        let rids = RowIdSet::intersect_many(sets);
        // §5.1: secondary indexes are append-only across pure deletes, so
        // tombstoned rids linger under equality keys until a pin-aware rebuild
        // / compaction. Materialize paths already filter via MVCC. The count
        // path must not trust raw index cardinality whenever deletes have ever
        // happened (including after flush/spill emptied the overlay and after
        // reopen of a checkpoint that still carries stale memberships).
        // `had_deletes` is reconstructed on open from run_count vs live_count.
        if self.had_deletes || !self.memtable.is_empty() || !self.mutable_run.is_empty() {
            let sorted = rids.into_sorted_vec();
            let count = self.rows_for_rids(&sorted, snapshot)?.len() as u64;
            crate::trace::QueryTrace::record(|t| {
                t.scan_mode = crate::trace::ScanMode::CountSurvivors;
                t.survivor_count = Some(count as usize);
                t.conditions_pushed = conditions.len();
            });
            return Ok(Some(count));
        }
        let count = rids.len() as u64;
        crate::trace::QueryTrace::record(|t| {
            t.scan_mode = crate::trace::ScanMode::CountSurvivors;
            t.survivor_count = Some(count as usize);
            t.conditions_pushed = conditions.len();
        });
        Ok(Some(count))
    }

    /// Row-ids whose newest visible overlay version is a tombstone. Used to
    /// prune stale entries left behind by the append-only in-memory indexes
    /// (see point dual-source / overlay merge). Tombstones may also live in
    /// sorted runs after flush; callers that need full correctness use
    /// materialize (`rows_for_rids`) instead of this overlay-only set. (§5.1)
    fn overlay_tombstoned_rids(&self, snapshot: Snapshot) -> Result<Vec<u64>> {
        let rows: Vec<Row> = self.newest_overlay_rows(snapshot).into_values().collect();
        let newer = self.rids_with_newer_run_version(&rows, snapshot)?;
        Ok(rows
            .into_iter()
            .filter(|row| row.deleted && !newer.contains(&row.row_id.0))
            .map(|row| row.row_id.0)
            .collect())
    }

    /// Bulk-load typed columns straight to a new run — the fast ingest path.
    /// Bypasses the WAL, the memtable, and the `Value` enum entirely; writes one
    /// compressed run (delta for sorted Int64, dictionary for low-card Bytes)
    /// with **LZ4** (Phase 15.3 — fast decode for scan-heavy analytical runs),
    /// rotates the WAL, and persists the manifest in a single fsync group.
    /// Index building follows [`Table::index_build_policy`]: deferred to the
    /// first query/flush by default, or bulk-built inline from the typed
    /// columns (Phase 14.2) under [`IndexBuildPolicy::Eager`].
    pub fn bulk_load_columns(
        &mut self,
        user_columns: Vec<(u16, columnar::NativeColumn)>,
    ) -> Result<Epoch> {
        self.bulk_load_columns_with(user_columns, 3, false, true)
    }

    /// Maximal-throughput bulk ingest (Phase 14.4): skip zstd entirely and write
    /// raw `ALGO_PLAIN` pages. ~3–4× the encode throughput of
    /// [`Self::bulk_load_columns`] at ~3–4× the on-disk size — the right choice
    /// when ingest latency dominates and a background compaction will re-compress
    /// later. Indexing, WAL rotation, and the manifest are identical to
    /// [`Self::bulk_load_columns`].
    pub fn bulk_load_fast(
        &mut self,
        user_columns: Vec<(u16, columnar::NativeColumn)>,
    ) -> Result<Epoch> {
        self.bulk_load_columns_with(user_columns, -1, true, false)
    }

    fn bulk_load_columns_with(
        &mut self,
        mut user_columns: Vec<(u16, columnar::NativeColumn)>,
        zstd_level: i32,
        force_plain: bool,
        lz4: bool,
    ) -> Result<Epoch> {
        self.ensure_writable()?;
        if self.is_shared() {
            return Err(MongrelError::InvalidArgument(
                "direct bulk loading on mounted tables requires Database::bulk_load".into(),
            ));
        }
        if self.schema.clustered {
            return Err(MongrelError::InvalidArgument(
                "direct Table::bulk_load_columns is not supported on WITHOUT ROWID clustered tables; use Database::bulk_load or transactions"
                    .into(),
            ));
        }
        if self.has_pending_writes() {
            return Err(MongrelError::Conflict(
                "cannot bulk_load_columns while uncommitted writes are pending; commit or abort first"
                    .into(),
            ));
        }
        if self.schema.has_managed_sparse() {
            return Err(MongrelError::InvalidArgument(
                "managed sparse requires Database::bulk_load".into(),
            ));
        }
        let n = user_columns.first().map(|(_, c)| c.len()).unwrap_or(0);
        if n == 0 {
            return Ok(self.current_epoch());
        }
        if !self.memtable.is_empty() || !self.mutable_run.is_empty() {
            self.force_flush()?;
        }
        let epoch = self.commit_new_epoch()?;
        let live_before = self.live_count;
        let eager_index_build = self.index_build_policy == IndexBuildPolicy::Eager
            && !self
                .schema
                .indexes
                .iter()
                .any(|idx| idx.predicate.is_some())
            && self.indexes_complete
            && self.run_refs.is_empty()
            && self.memtable.is_empty()
            && self.mutable_run.is_empty();
        // Enforce NOT NULL constraints and primary-key upsert semantics before
        // any row id is allocated or bytes hit the run file.
        self.fill_auto_inc_native_columns(&mut user_columns, n)?;
        self.validate_columns_not_null(&user_columns, n)?;
        let winner_idx = self
            .bulk_pk_winner_indices(&user_columns, n)
            .filter(|idx| idx.len() != n);
        let (write_columns, write_n): (Vec<(u16, columnar::NativeColumn)>, usize) =
            match winner_idx.as_deref() {
                Some(idx) => {
                    let compacted = user_columns
                        .iter()
                        .map(|(id, c)| (*id, c.gather(idx)))
                        .collect();
                    (compacted, idx.len())
                }
                None => (user_columns, n),
            };
        self.advance_auto_inc_from_native_columns(&write_columns, write_n, live_before)?;
        let first = self.allocator.alloc_range(write_n as u64)?.0;
        for rid in first..first + write_n as u64 {
            self.reservoir.offer(rid);
        }
        let run_id = self.alloc_run_id()?;
        let path = self.run_path(run_id);
        let mut writer =
            RunWriter::new(&self.schema, run_id as u128, epoch, 0).with_native_endian();
        if force_plain {
            writer = writer.with_plain();
        } else if lz4 {
            // Phase 15.3: bulk-loaded analytical runs are scan-heavy, so encode
            // them with LZ4 (3–5× faster decode, ~10% worse ratio than zstd).
            writer = writer.with_lz4();
        } else {
            writer = writer.with_zstd_level(zstd_level);
        }
        if let Some(kek) = &self.kek {
            writer = writer.with_encryption(kek.as_ref(), self.indexable_column_specs());
        }
        let header = match self.create_run_file(run_id)? {
            Some(file) => writer.write_native_file(file, &write_columns, write_n, first)?,
            None => writer.write_native(&path, &write_columns, write_n, first)?,
        };
        self.run_refs.push(RunRef {
            run_id: run_id as u128,
            level: 0,
            epoch_created: epoch.0,
            row_count: header.row_count,
        });
        self.record_run_max_commit_ts(run_id as u128, None);
        self.refresh_active_run_fingerprint();
        self.run_row_id_ranges
            .insert(run_id as u128, (header.min_row_id, header.max_row_id));
        self.live_count = self.live_count.saturating_add(write_n as u64);
        if eager_index_build {
            let row_ids: Vec<u64> = (first..first + write_n as u64).collect();
            self.index_columns_bulk(&write_columns, &row_ids, epoch);
            self.indexes_complete = true;
            self.build_learned_ranges()?;
        } else {
            // Phase 14.7: defer index building off the ingest critical path for
            // non-empty tables where cross-run PK/update semantics must be
            // reconstructed from durable state.
            self.indexes_complete = false;
        }
        self.mark_flushed(epoch)?;
        self.persist_manifest(epoch)?;
        if eager_index_build {
            self.checkpoint_indexes(epoch);
        }
        self.clear_result_cache();
        self.note_table_epoch(epoch);
        self.data_generation = self.data_generation.wrapping_add(1);
        Ok(epoch)
    }

    /// Bulk-build the live in-memory indexes (HOT/bitmap/FM/sparse) straight
    /// from typed columns — the deferred batch-indexing path (Phase 14.2).
    ///
    /// Replaces the per-row `index_into` loop: no `Row`, no per-row
    /// `HashMap<u16, Value>`, no `Value` enum. Index keys are computed directly
    /// from the typed buffers via [`columnar::encode_key_native`], tokenized for
    /// `ENCRYPTED_INDEXABLE` columns the same way `index_into` on a tokenized
    /// row would. FM is appended dirty and rebuilt once on the next query; the
    /// others are populated in a single typed pass. Entries are merged into the
    /// existing indexes so this is correct under multi-run loads and partial
    /// reindexes.
    ///
    /// `row_ids[i]` is the `RowId` of element `i` of every column. ANN
    /// (`IndexKind::Ann`) is intentionally skipped: the native codec carries no
    /// embeddings, so an `Embedding` column can never reach this path (a native
    /// bulk load of an embedding schema fails at encode). LearnedRange is built
    /// separately from the runs by [`Self::build_learned_ranges`].
    fn index_columns_bulk(
        &mut self,
        columns: &[(u16, columnar::NativeColumn)],
        row_ids: &[u64],
        epoch: Epoch,
    ) {
        let n = row_ids.len();
        if n == 0 {
            return;
        }
        let by_id: std::collections::HashMap<u16, &columnar::NativeColumn> =
            columns.iter().map(|(id, c)| (*id, c)).collect();
        let ty_of: std::collections::HashMap<u16, TypeId> = self
            .schema
            .columns
            .iter()
            .map(|c| (c.id, c.ty.clone()))
            .collect();
        let pk_id = self.schema.primary_key().map(|c| c.id);

        for (i, &rid) in row_ids.iter().enumerate() {
            let row_id = RowId(rid);
            if let Some(pid) = pk_id {
                if let Some(col) = by_id.get(&pid) {
                    let ty = ty_of.get(&pid).cloned().unwrap_or(TypeId::Int64);
                    if let Some(key) = bulk_index_key(&self.column_keys, pid, ty, col, i) {
                        self.insert_hot_pk(key, row_id);
                    }
                }
            }
            for idef in &self.schema.indexes {
                let Some(col) = by_id.get(&idef.column_id) else {
                    continue;
                };
                let ty = ty_of.get(&idef.column_id).cloned().unwrap_or(TypeId::Int64);
                match idef.kind {
                    IndexKind::Bitmap => {
                        if let Some(b) = self.bitmap.get_mut(&idef.column_id) {
                            if let Some(key) =
                                bulk_index_key(&self.column_keys, idef.column_id, ty, col, i)
                            {
                                b.insert(key, row_id);
                            }
                        }
                    }
                    IndexKind::FmIndex => {
                        if let Some(f) = self.fm.get_mut(&idef.column_id) {
                            if let Some(bytes) = columnar::native_bytes_at(col, i) {
                                f.insert(bytes.to_vec(), row_id);
                            }
                        }
                    }
                    IndexKind::Sparse => {
                        if let Some(s) = self.sparse.get_mut(&idef.column_id) {
                            if let Some(bytes) = columnar::native_bytes_at(col, i) {
                                if let Ok(terms) = bincode::deserialize::<Vec<(u32, f32)>>(bytes) {
                                    s.insert(&terms, row_id);
                                }
                            }
                        }
                    }
                    IndexKind::MinHash => {
                        if let Some(mh) = self.minhash.get_mut(&idef.column_id) {
                            if let Some(bytes) = columnar::native_bytes_at(col, i) {
                                let tokens = crate::index::token_hashes_from_bytes(bytes);
                                mh.insert(&tokens, row_id);
                            }
                        }
                    }
                    IndexKind::Bm25 => {
                        if let Some(index) = self.bm25.get_mut(&idef.column_id) {
                            if let Some(bytes) = columnar::native_bytes_at(col, i) {
                                index.insert_version(
                                    row_id,
                                    VersionStamp {
                                        epoch,
                                        commit_ts: None,
                                    },
                                    Some(bytes),
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// no `Value`). Fast path: empty memtable + single run decodes columns
    /// directly and gathers visible indices; falls back to the `Value` path
    /// pivoted to native columns otherwise. `projection` (a set of column ids)
    /// limits decoding to the requested columns — `None` ⇒ all user columns.
    pub fn visible_columns_native(
        &self,
        snapshot: Snapshot,
        projection: Option<&[u16]>,
    ) -> Result<Vec<(u16, columnar::NativeColumn)>> {
        self.visible_columns_native_inner(snapshot, projection, None)
    }

    pub fn visible_columns_native_with_control(
        &self,
        snapshot: Snapshot,
        projection: Option<&[u16]>,
        control: &crate::ExecutionControl,
    ) -> Result<Vec<(u16, columnar::NativeColumn)>> {
        self.visible_columns_native_inner(snapshot, projection, Some(control))
    }

    fn visible_columns_native_inner(
        &self,
        snapshot: Snapshot,
        projection: Option<&[u16]>,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Vec<(u16, columnar::NativeColumn)>> {
        execution_checkpoint(control, 0)?;
        let wanted: Vec<u16> = match projection {
            Some(p) => p.to_vec(),
            None => self.schema.columns.iter().map(|c| c.id).collect(),
        };
        if self.ttl.is_none()
            && self.memtable.is_empty()
            && self.mutable_run.is_empty()
            && self.run_refs.len() == 1
        {
            let rr = self.run_refs[0].clone();
            let mut reader = self.open_reader(rr.run_id)?;
            let idxs = reader.visible_indices_native_at(snapshot)?;
            execution_checkpoint(control, 0)?;
            let all_visible = idxs.len() == reader.row_count();
            // Phase 15.1: decode every requested column in parallel when the
            // reader is mmap-backed. Each column already parallel-decodes its
            // own pages, so a wide table saturates the pool via nested rayon
            // without oversubscribing (work-stealing handles it). Falls back to
            // the sequential `&mut` path when mmap is unavailable.
            if reader.has_mmap() && control.is_none() {
                use rayon::prelude::*;
                // Pre-resolve the requested ids that exist in the schema (don't
                // capture `self` inside the rayon closure).
                let valid: Vec<u16> = wanted
                    .iter()
                    .filter(|cid| self.schema.columns.iter().any(|c| c.id == **cid))
                    .copied()
                    .collect();
                // Decode concurrently; `collect` preserves `valid` order.
                let decoded: Vec<(u16, columnar::NativeColumn)> = valid
                    .par_iter()
                    .filter_map(|cid| {
                        reader
                            .column_native_shared(*cid)
                            .ok()
                            .map(|col| (*cid, col))
                    })
                    .collect();
                let cols = decoded
                    .into_iter()
                    .map(|(id, col)| (id, if all_visible { col } else { col.gather(&idxs) }))
                    .collect();
                return Ok(cols);
            }
            let mut cols = Vec::with_capacity(wanted.len());
            for (index, cid) in wanted.iter().enumerate() {
                execution_checkpoint(control, index)?;
                let cdef = match self.schema.columns.iter().find(|c| c.id == *cid) {
                    Some(c) => c,
                    None => continue,
                };
                let col = reader.column_native(cdef.id)?;
                cols.push((cdef.id, if all_visible { col } else { col.gather(&idxs) }));
            }
            return Ok(cols);
        }
        let vcols = self.visible_columns(snapshot)?;
        execution_checkpoint(control, 0)?;
        let want_set: std::collections::HashSet<u16> = wanted.iter().copied().collect();
        let out: Vec<(u16, columnar::NativeColumn)> = vcols
            .into_iter()
            .filter(|(id, _)| want_set.contains(id))
            .map(|(id, vals)| {
                let ty = self
                    .schema
                    .columns
                    .iter()
                    .find(|c| c.id == id)
                    .map(|c| c.ty.clone())
                    .unwrap_or(TypeId::Bytes);
                (id, columnar::values_to_native(ty, &vals))
            })
            .collect();
        Ok(out)
    }

    pub fn run_count(&self) -> usize {
        self.run_refs.len()
    }

    /// Whether the memtable is empty (no unflushed puts).
    pub fn memtable_is_empty(&self) -> bool {
        self.memtable.is_empty()
    }

    /// Cumulative raw-page-cache hit/miss counts (Priority 14: hit visibility).
    /// Useful for confirming a repeat scan is served from cache or measuring a
    /// query's locality after [`reset_page_cache_stats`](Self::reset_page_cache_stats).
    pub fn page_cache_stats(&self) -> crate::cache::CacheStats {
        self.page_cache.stats()
    }

    /// Zero the raw-page-cache hit/miss counters.
    pub fn reset_page_cache_stats(&self) {
        self.page_cache.reset_stats();
    }

    /// The run IDs in level order (Phase 15.5: used by the Arrow IPC shadow to
    /// key shadow files and detect stale shadows).
    pub fn run_ids(&self) -> Vec<u128> {
        self.run_refs.iter().map(|r| r.run_id).collect()
    }

    /// Whether the single run (if exactly one) is clean — i.e. has
    /// `RUN_FLAG_CLEAN` set (Phase 15.5: the shadow is zero-copy only for clean
    /// runs).
    pub fn single_run_is_clean(&self) -> bool {
        if self.ttl.is_some() || self.run_refs.len() != 1 {
            return false;
        }
        self.open_reader(self.run_refs[0].run_id)
            .map(|r| r.is_clean())
            .unwrap_or(false)
    }

    /// Best-effort resolve of the survivor RowId set for fine-grained cache
    /// invalidation (hardening (c)). On the single-run fast path, opens a reader
    /// and calls `resolve_survivor_rids`. On the multi-run/memtable path,
    /// returns an empty bitmap — conservative (condition_cols still catches
    /// column mutations, and deletes are caught by the epoch-free design falling
    /// through to the multi-run path which re-resolves).
    fn resolve_footprint(
        &self,
        conditions: &[crate::query::Condition],
        snapshot: Snapshot,
    ) -> roaring::RoaringBitmap {
        if !self.memtable.is_empty() || !self.mutable_run.is_empty() {
            return roaring::RoaringBitmap::new();
        }
        if self.run_refs.is_empty() {
            return roaring::RoaringBitmap::new();
        }
        // Try the single-run fast path. Tables whose surviving RowIds exceed
        // u32::MAX (e.g. clustered WITHOUT ROWID tables) return an empty
        // footprint so any subsequent delete conservatively invalidates the
        // cached entry instead of missing a high-bit id.
        if self.run_refs.len() == 1 {
            if let Ok(mut reader) = self.open_reader(self.run_refs[0].run_id) {
                if let Ok(rids) = self.resolve_survivor_rids(conditions, &mut reader, snapshot) {
                    let bitmap = rids.to_roaring_lossy();
                    if bitmap.len() as usize == rids.len() {
                        return bitmap;
                    }
                }
            }
        }
        roaring::RoaringBitmap::new()
    }

    /// Phase 19.1 + hardening (c): a cached form of
    /// [`Table::query_columns_native`]. The cache key embeds the snapshot epoch
    /// so two queries at different pinned snapshots never share an entry;
    /// invalidation is fine-grained — a `commit()` drops only entries whose
    /// footprint intersects a deleted RowId or whose condition-columns intersect
    /// a mutated column. On a miss the underlying `query_columns_native` runs and
    /// the result is cached as typed `NativeColumn`s. Returns `None` exactly when
    /// the non-cached path would (conditions not pushdown-served). Strictly
    /// additive — callers wanting fresh results keep using
    /// `query_columns_native`.
    pub fn query_columns_native_cached(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
    ) -> Result<Option<Vec<(u16, columnar::NativeColumn)>>> {
        self.query_columns_native_cached_inner(conditions, projection, snapshot, None)
    }

    pub fn query_columns_native_cached_with_control(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
        control: &crate::ExecutionControl,
    ) -> Result<Option<Vec<(u16, columnar::NativeColumn)>>> {
        self.query_columns_native_cached_inner(conditions, projection, snapshot, Some(control))
    }

    fn query_columns_native_cached_inner(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Option<Vec<(u16, columnar::NativeColumn)>>> {
        execution_checkpoint(control, 0)?;
        // Wall-clock expiry changes without an MVCC epoch, so an epoch-keyed
        // result can become stale while sitting in the cache.
        if self.ttl.is_some() {
            return self.query_columns_native_inner(conditions, projection, snapshot, control);
        }
        if conditions.is_empty() {
            return self.query_columns_native_inner(conditions, projection, snapshot, control);
        }
        // The snapshot epoch is part of the key so two queries with identical
        // conditions/projection but pinned at different snapshots never share a
        // cached result (MVCC isolation for the explicit-snapshot API).
        let key = crate::query::canonical_query_key(conditions, projection, snapshot.epoch.0);
        let identity = PersistentCacheIdentity {
            table_id: self.table_id(),
            schema_id: self.schema.schema_id,
            logical_generation: self.current_epoch().0,
        };
        if let Some(hit) = self.result_cache.lock().get_columns(key, identity) {
            crate::trace::QueryTrace::record(|t| {
                t.result_cache_hit = true;
                t.scan_mode = crate::trace::ScanMode::NativePushdown;
            });
            return Ok(Some((*hit).clone()));
        }
        let res = self.query_columns_native_inner(conditions, projection, snapshot, control)?;
        execution_checkpoint(control, 0)?;
        if let Some(cols) = &res {
            let footprint = self.resolve_footprint(conditions, snapshot);
            let condition_cols = crate::query::condition_columns(conditions);
            execution_checkpoint(control, 0)?;
            let entry = CachedEntry {
                data: CachedData::Columns(Arc::new(cols.clone())),
                footprint,
                condition_cols,
            };
            // Compute everything we need, then take the lock once. The
            // `ResultCache` lock is a non-reentrant `parking_lot::Mutex` so
            // `persist_entry` + `insert` must run in the same critical
            // section. `persist_entry` enqueues onto the background writer
            // or skips publication with a metric — never query-thread I/O.
            let mut cache = self.result_cache.lock();
            let entry_generation = cache.allocate_persist_generation(key);
            let context = PersistContext {
                identity,
                key,
                entry_generation,
            };
            cache.persist_entry(context, &entry);
            cache.insert(key, entry);
        }
        Ok(res)
    }

    /// Phase 19.1 + hardening (c): a cached form of [`Table::query`]. The cache key
    /// is epoch-independent; invalidation is fine-grained (see
    /// [`Table::query_columns_native_cached`]). On a hit returns the cached rows (no
    /// re-resolve, no re-decode).
    pub fn query_cached(&mut self, q: &crate::query::Query) -> Result<Vec<Row>> {
        if self.ttl.is_some() {
            return self.query(q);
        }
        if q.conditions.is_empty() {
            return self.query(q);
        }
        let key = crate::query::canonical_query_key(&q.conditions, None, 0)
            ^ (q.limit.unwrap_or(usize::MAX) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (q.offset as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        let identity = PersistentCacheIdentity {
            table_id: self.table_id(),
            schema_id: self.schema.schema_id,
            logical_generation: self.current_epoch().0,
        };
        if let Some(hit) = self.result_cache.lock().get_rows(key, identity) {
            crate::trace::QueryTrace::record(|t| {
                t.result_cache_hit = true;
                t.scan_mode = crate::trace::ScanMode::Materialized;
            });
            return Ok((*hit).clone());
        }
        let rows = self.query(q)?;
        let footprint = rows.iter().map(|r| r.row_id.0 as u32).collect();
        let condition_cols = crate::query::condition_columns(&q.conditions);
        let entry = CachedEntry {
            data: CachedData::Rows(Arc::new(rows.clone())),
            footprint,
            condition_cols,
        };
        // Take the lock once: persist_entry + insert must run atomically
        // because `ResultCache` uses a non-reentrant `parking_lot::Mutex`.
        // `persist_entry` enqueues onto the background writer or skips
        // publication with a metric — never query-thread I/O (REM-D §8.5).
        let mut cache = self.result_cache.lock();
        let entry_generation = cache.allocate_persist_generation(key);
        let context = PersistContext {
            identity,
            key,
            entry_generation,
        };
        cache.persist_entry(context, &entry);
        cache.insert(key, entry);
        Ok(rows)
    }

    // -----------------------------------------------------------------------
    // Traced query wrappers (OPTIMIZATIONS.md Priority 0 / 16).
    //
    // Each `_traced` method runs its underlying query inside a
    // [`crate::trace::QueryTrace::capture`] scope and returns the result
    // alongside the captured path trace. The trace records which physical path
    // served the query (cursor / pushdown / materialized / count-shortcut),
    // whether indexes were rebuilt, whether the result cache hit, overlay size,
    // survivor count, and the fast row-id map usage. Recording is zero-cost
    // when no `_traced` method is on the call stack (the plain methods are
    // unchanged).
    // -----------------------------------------------------------------------

    /// [`Self::query_columns_native`] with a captured [`crate::trace::QueryTrace`].
    #[allow(clippy::type_complexity)]
    pub fn query_columns_native_traced(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
    ) -> Result<(
        Option<Vec<(u16, columnar::NativeColumn)>>,
        crate::trace::QueryTrace,
    )> {
        let (result, trace) = crate::trace::QueryTrace::capture(|| {
            self.query_columns_native(conditions, projection, snapshot)
        });
        Ok((result?, trace))
    }

    /// [`Self::query_columns_native_cached`] with a captured
    /// [`crate::trace::QueryTrace`] (records result-cache hits too).
    #[allow(clippy::type_complexity)]
    pub fn query_columns_native_cached_traced(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
    ) -> Result<(
        Option<Vec<(u16, columnar::NativeColumn)>>,
        crate::trace::QueryTrace,
    )> {
        let (result, trace) = crate::trace::QueryTrace::capture(|| {
            self.query_columns_native_cached(conditions, projection, snapshot)
        });
        Ok((result?, trace))
    }

    /// [`Self::native_page_cursor`] with a captured [`crate::trace::QueryTrace`].
    pub fn native_page_cursor_traced(
        &self,
        snapshot: Snapshot,
        projection: Vec<(u16, TypeId)>,
        conditions: &[crate::query::Condition],
    ) -> Result<(Option<NativePageCursor>, crate::trace::QueryTrace)> {
        let (result, trace) = crate::trace::QueryTrace::capture(|| {
            self.native_page_cursor(snapshot, projection, conditions)
        });
        Ok((result?, trace))
    }

    /// [`Self::native_multi_run_cursor`] with a captured [`crate::trace::QueryTrace`].
    pub fn native_multi_run_cursor_traced(
        &self,
        snapshot: Snapshot,
        projection: Vec<(u16, TypeId)>,
        conditions: &[crate::query::Condition],
    ) -> Result<(
        Option<crate::cursor::MultiRunCursor>,
        crate::trace::QueryTrace,
    )> {
        let (result, trace) = crate::trace::QueryTrace::capture(|| {
            self.native_multi_run_cursor(snapshot, projection, conditions)
        });
        Ok((result?, trace))
    }

    /// [`Self::count_conditions`] with a captured [`crate::trace::QueryTrace`].
    pub fn count_conditions_traced(
        &mut self,
        conditions: &[crate::query::Condition],
        snapshot: Snapshot,
    ) -> Result<(Option<u64>, crate::trace::QueryTrace)> {
        let (result, trace) =
            crate::trace::QueryTrace::capture(|| self.count_conditions(conditions, snapshot));
        Ok((result?, trace))
    }

    /// [`Self::query`] with a captured [`crate::trace::QueryTrace`].
    pub fn query_traced(
        &mut self,
        q: &crate::query::Query,
    ) -> Result<(Vec<Row>, crate::trace::QueryTrace)> {
        let (result, trace) = crate::trace::QueryTrace::capture(|| self.query(q));
        Ok((result?, trace))
    }

    /// Predicate pushdown: resolve `conditions` via indexes to find the matching
    /// row-id set, then decode only those rows' columns — not the whole table.
    /// Returns `None` if the conditions can't be served by indexes (caller falls
    /// back to a full scan). This is the fast path for `WHERE col = 'value'`.
    pub fn query_columns_native(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
    ) -> Result<Option<Vec<(u16, columnar::NativeColumn)>>> {
        self.query_columns_native_inner(conditions, projection, snapshot, None)
    }

    pub fn query_columns_native_with_control(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
        control: &crate::ExecutionControl,
    ) -> Result<Option<Vec<(u16, columnar::NativeColumn)>>> {
        self.query_columns_native_inner(conditions, projection, snapshot, Some(control))
    }

    fn query_columns_native_inner(
        &mut self,
        conditions: &[crate::query::Condition],
        projection: Option<&[u16]>,
        snapshot: Snapshot,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Option<Vec<(u16, columnar::NativeColumn)>>> {
        use crate::query::Condition;
        execution_checkpoint(control, 0)?;
        // TTL reads use the materialized visibility path so the wall-clock
        // cutoff is captured once and applied to every storage tier.
        if self.ttl.is_some() {
            return Ok(None);
        }
        if conditions.is_empty() {
            return Ok(None);
        }
        self.ensure_indexes_complete()?;

        // Only these conditions are pushdown-served. Range/RangeF64 need a
        // column read on the single-run fast path; off it they fall back to a
        // visible-rows scan via `resolve_condition` (still correct for any
        // layout, just not page-pruned).
        let served = |c: &Condition| {
            matches!(
                c,
                Condition::Pk(_)
                    | Condition::BitmapEq { .. }
                    | Condition::BitmapIn { .. }
                    | Condition::BytesPrefix { .. }
                    | Condition::FmContains { .. }
                    | Condition::FmContainsAll { .. }
                    | Condition::Ann { .. }
                    | Condition::Range { .. }
                    | Condition::RangeF64 { .. }
                    | Condition::SparseMatch { .. }
                    | Condition::MinHashSimilar { .. }
                    | Condition::IsNull { .. }
                    | Condition::IsNotNull { .. }
            )
        };
        if !conditions.iter().all(served) {
            return Ok(None);
        }
        let fast_path = self.memtable.is_empty()
            && self.mutable_run.is_empty()
            && self.run_refs.len() == 1
            && self.single_run_clean_head(snapshot)?;
        crate::trace::QueryTrace::record(|t| {
            t.run_count = self.run_refs.len();
            t.memtable_rows = self.memtable.len();
            t.mutable_run_rows = self.mutable_run.len();
            t.conditions_pushed = conditions.len();
            t.learned_range_used = conditions.iter().any(|c| match c {
                Condition::Range { column_id, .. } | Condition::RangeF64 { column_id, .. } => {
                    self.learned_range.contains_key(column_id)
                }
                _ => false,
            });
        });
        // Build column list (projected or all user columns) + projection pairs.
        let col_ids: Vec<u16> = projection
            .map(|p| p.to_vec())
            .unwrap_or_else(|| self.schema.columns.iter().map(|c| c.id).collect());
        let proj_pairs: Vec<(u16, TypeId)> = col_ids
            .iter()
            .map(|&cid| {
                let ty = self
                    .schema
                    .columns
                    .iter()
                    .find(|c| c.id == cid)
                    .map(|c| c.ty.clone())
                    .unwrap_or(TypeId::Bytes);
                (cid, ty)
            })
            .collect();

        // -----------------------------------------------------------------------
        // Fast path: single run, empty memtable/mutable-run → resolve survivors,
        // binary-search positions, gather only the projected columns from one
        // reader. This is the fastest pushdown path (no cursor overhead).
        // -----------------------------------------------------------------------
        if fast_path {
            // A Range/RangeF64 needs a column read *unless* its column has a
            // learned (PGM) range index, in which case it's served in-memory.
            let needs_column = conditions.iter().any(|c| match c {
                Condition::Range { column_id, .. } => !self.learned_range.contains_key(column_id),
                Condition::RangeF64 { column_id, .. } => {
                    !self.learned_range.contains_key(column_id)
                }
                _ => false,
            });
            let mut reader_opt: Option<RunReader> = if needs_column {
                Some(self.open_reader(self.run_refs[0].run_id)?)
            } else {
                None
            };
            let mut sets: Vec<RowIdSet> = Vec::new();
            for (index, c) in conditions.iter().enumerate() {
                execution_checkpoint(control, index)?;
                let s = match c {
                    Condition::Range { column_id, lo, hi }
                        if !self.learned_range.contains_key(column_id) =>
                    {
                        if reader_opt.is_none() {
                            reader_opt = Some(self.open_reader(self.run_refs[0].run_id)?);
                        }
                        reader_opt
                            .as_mut()
                            .expect("reader opened for range")
                            .range_row_id_set_i64(*column_id, *lo, *hi)?
                    }
                    Condition::RangeF64 {
                        column_id,
                        lo,
                        lo_inclusive,
                        hi,
                        hi_inclusive,
                    } if !self.learned_range.contains_key(column_id) => {
                        if reader_opt.is_none() {
                            reader_opt = Some(self.open_reader(self.run_refs[0].run_id)?);
                        }
                        reader_opt
                            .as_mut()
                            .expect("reader opened for range")
                            .range_row_id_set_f64(
                                *column_id,
                                *lo,
                                *lo_inclusive,
                                *hi,
                                *hi_inclusive,
                            )?
                    }
                    _ => self.resolve_condition(c, snapshot)?,
                };
                sets.push(s);
            }
            let candidates = RowIdSet::intersect_many(sets);
            crate::trace::QueryTrace::record(|t| {
                t.survivor_count = Some(candidates.len());
            });
            if candidates.is_empty() {
                let cols: Vec<(u16, columnar::NativeColumn)> = col_ids
                    .iter()
                    .map(|&id| {
                        (
                            id,
                            columnar::null_native(
                                proj_pairs
                                    .iter()
                                    .find(|(c, _)| c == &id)
                                    .map(|(_, t)| t.clone())
                                    .unwrap_or(TypeId::Bytes),
                                0,
                            ),
                        )
                    })
                    .collect();
                return Ok(Some(cols));
            }
            let mut reader = match reader_opt.take() {
                Some(r) => r,
                None => self.open_reader(self.run_refs[0].run_id)?,
            };
            let candidate_ids = candidates.into_sorted_vec();
            let (positions, fast_rid) = if let Some(positions) =
                reader.positions_for_row_ids_fast(&candidate_ids)
            {
                (positions, true)
            } else {
                let col = reader.column_native(crate::sorted_run::SYS_ROW_ID)?;
                match col {
                    columnar::NativeColumn::Int64 { data, .. } => {
                        let mut p = Vec::with_capacity(candidate_ids.len());
                        for (index, rid) in candidate_ids.iter().enumerate() {
                            execution_checkpoint(control, index)?;
                            if let Ok(position) = data.binary_search(&(*rid as i64)) {
                                p.push(position);
                            }
                        }
                        p.sort_unstable();
                        (p, false)
                    }
                    _ => return Err(MongrelError::InvalidArgument("sys row_id not int64".into())),
                }
            };
            crate::trace::QueryTrace::record(|t| {
                t.scan_mode = crate::trace::ScanMode::NativePushdown;
                t.fast_row_id_map = fast_rid;
            });
            let mut cols = Vec::with_capacity(col_ids.len());
            for (index, cid) in col_ids.iter().enumerate() {
                execution_checkpoint(control, index)?;
                let col = reader.column_native(*cid)?;
                cols.push((*cid, col.gather(&positions)));
            }
            return Ok(Some(cols));
        }

        // -----------------------------------------------------------------------
        // Non-fast path (multi-run / non-empty overlay). Route through the
        // columnar cursor (OPTIMIZATIONS.md Priority 1 + 4): the cursor builder
        // resolves MVCC, predicates, and overlay internally in batch, then
        // streams projected columns page-by-page. This avoids the per-rid
        // `rows_for_rids` `get_version`-across-all-runs cost that made multi-run
        // pushdown ~1000× slower than the single-run fast path.
        //
        // The cursor handles both single-run-with-overlay (`native_page_cursor`)
        // and multi-run (`native_multi_run_cursor`) layouts. The empty-table
        // (no runs, memtable-only) edge case falls through to `rows_for_rids`.
        // -----------------------------------------------------------------------
        if !self.run_refs.is_empty() {
            use crate::cursor::{
                drain_cursor_to_columns, drain_cursor_to_columns_with_control, Cursor,
            };
            let remaining: usize;
            let mut cursor: Box<dyn crate::cursor::Cursor> = if self.run_refs.len() == 1 {
                let c = self
                    .native_page_cursor(snapshot, proj_pairs.clone(), conditions)?
                    .expect("single-run cursor should build when run_refs.len() == 1");
                remaining = c.remaining_rows();
                Box::new(c)
            } else {
                let c = self
                    .native_multi_run_cursor(snapshot, proj_pairs.clone(), conditions)?
                    .expect("multi-run cursor should build when run_refs.len() >= 1");
                remaining = c.remaining_rows();
                Box::new(c)
            };
            crate::trace::QueryTrace::record(|t| {
                if t.survivor_count.is_none() {
                    t.survivor_count = Some(remaining);
                }
            });
            let cols = match control {
                Some(control) => {
                    drain_cursor_to_columns_with_control(cursor.as_mut(), &proj_pairs, control)?
                }
                None => drain_cursor_to_columns(cursor.as_mut(), &proj_pairs)?,
            };
            return Ok(Some(cols));
        }

        // Empty-table fallback (no sorted runs, memtable/mutable-run only): the
        // cursor builders return `None` for `run_refs.is_empty()`, so resolve
        // from overlay indexes and materialize via `rows_for_rids`. This is the
        // rare edge case (fresh table with only `put`s, no `flush`/`bulk_load`).
        crate::trace::QueryTrace::record(|t| {
            t.scan_mode = crate::trace::ScanMode::Materialized;
            t.row_materialized = true;
        });
        let mut sets: Vec<RowIdSet> = Vec::with_capacity(conditions.len());
        for (index, c) in conditions.iter().enumerate() {
            execution_checkpoint(control, index)?;
            sets.push(self.resolve_condition(c, snapshot)?);
        }
        let rids = RowIdSet::intersect_many(sets).into_sorted_vec();
        let rows = self.rows_for_rids(&rids, snapshot)?;
        let mut cols: Vec<(u16, columnar::NativeColumn)> = Vec::with_capacity(col_ids.len());
        for (index, (cid, ty)) in proj_pairs.iter().enumerate() {
            execution_checkpoint(control, index)?;
            let vals: Vec<Value> = rows
                .iter()
                .map(|r| r.columns.get(cid).cloned().unwrap_or(Value::Null))
                .collect();
            cols.push((*cid, columnar::values_to_native(ty.clone(), &vals)));
        }
        Ok(Some(cols))
    }

    /// Build a lazy, page-aware [`NativePageCursor`] for the single-run fast
    /// path. MVCC visibility and predicate survivor resolution are settled up
    /// front (so they see the live indexes under the DB lock); the cursor then
    /// owns the reader and decodes only the projected columns of pages that
    /// contain survivors, lazily. This is the fused-predicate + page-skip +
    /// late-materialization scan.
    ///
    /// Phase 13.1: the memtable / mutable-run overlay is now handled. Rows with
    /// a newer version in the overlay are excluded from the run's page plans
    /// (their run version is stale); the overlay rows are pre-materialized and
    /// appended as a final batch via [`NativePageCursor::new_with_overlay`].
    ///
    /// Returns `None` only for multiple sorted runs; the caller falls back to
    /// the materialize-then-stream scan for that layout.
    pub fn native_page_cursor(
        &self,
        snapshot: Snapshot,
        projection: Vec<(u16, TypeId)>,
        conditions: &[crate::query::Condition],
    ) -> Result<Option<NativePageCursor>> {
        use crate::cursor::build_page_plans;
        if self.ttl.is_some() {
            return Ok(None);
        }
        // See `scan_cursor`: incomplete (deferred) indexes cannot resolve
        // conditions — signal "can't serve" instead of empty survivor sets.
        if !conditions.is_empty() && !self.indexes_complete {
            return Ok(None);
        }
        if self.run_refs.len() != 1 {
            return Ok(None);
        }
        let mut reader = self.open_reader(self.run_refs[0].run_id)?;
        let (positions, rids) = reader.visible_positions_with_rids_at(snapshot)?;

        // Collect overlay rows from memtable + mutable_run (visible, newest
        // version per row). These shadow any stale version in the run.
        let overlay_rids = self.overlay_rid_set(snapshot)?;

        // Resolve survivor rids via indexes (covers overlay rows for index-
        // served conditions: PK, bitmap, FM, ANN, sparse — all maintained on
        // every put).
        let survivors = if conditions.is_empty() {
            None
        } else {
            Some(self.resolve_survivor_rids(conditions, &mut reader, snapshot)?)
        };

        // Exclude overlay rids from the run portion: their version in the run
        // is stale (updated/deleted in the overlay) or they don't exist in the
        // run (new inserts). When there are conditions, we remove overlay rids
        // from the survivor set. When there are no conditions, we synthesize a
        // survivor set = (all visible run rids) − (overlay rids) so the stale
        // run rows are pruned.
        let run_survivors: Option<RowIdSet> = if overlay_rids.is_empty() {
            survivors.clone()
        } else if let Some(s) = &survivors {
            let mut run_set = s.clone();
            run_set.remove_many(overlay_rids.iter().copied());
            Some(run_set)
        } else {
            Some(RowIdSet::from_unsorted(
                rids.iter()
                    .map(|&r| r as u64)
                    .filter(|r| !overlay_rids.contains(r))
                    .collect(),
            ))
        };

        let overlay_rows = if overlay_rids.is_empty() {
            Vec::new()
        } else {
            let bound = Self::overlay_materialization_bound(conditions, &survivors);
            self.overlay_visible_rows(snapshot, bound)?
        };

        // Build page plans for the run portion.
        let plans = if positions.is_empty() {
            Vec::new()
        } else {
            let page_rows = reader.page_row_counts(crate::sorted_run::SYS_ROW_ID)?;
            build_page_plans(&positions, &rids, &page_rows, run_survivors.as_ref())
        };

        // Filter and materialize the overlay.
        let overlay = if overlay_rows.is_empty() {
            None
        } else {
            let filtered =
                self.filter_overlay_rows(overlay_rows, conditions, survivors.as_ref(), snapshot)?;
            if filtered.is_empty() {
                None
            } else {
                Some(self.materialize_overlay(&filtered, &projection))
            }
        };

        let overlay_row_count = overlay
            .as_ref()
            .map(|c| c.first().map(|c| c.len()).unwrap_or(0))
            .unwrap_or(0);
        crate::trace::QueryTrace::record(|t| {
            t.scan_mode = crate::trace::ScanMode::NativePageCursor;
            t.run_count = self.run_refs.len();
            t.memtable_rows = self.memtable.len();
            t.mutable_run_rows = self.mutable_run.len();
            t.overlay_rows = overlay_row_count;
            t.conditions_pushed = conditions.len();
            t.pages_decoded = plans
                .iter()
                .map(|p| p.positions.len())
                .sum::<usize>()
                .min(1);
        });

        Ok(Some(NativePageCursor::new_with_overlay(
            reader, projection, plans, overlay,
        )))
    }
    /// Generalizes [`Self::native_page_cursor`] (single-run) to arbitrary run
    /// counts via a k-way merge by `RowId`. Cross-run MVCC resolution (newest
    /// visible version per `RowId`) and predicate survivor resolution are settled
    /// up front from the cheap system columns + global indexes; the cursor then
    /// lazily decodes the projected data columns of just the pages that own
    /// survivors, each page at most once. The memtable / mutable-run overlay is
    /// materialized and yielded as a final batch (mirroring the single-run path).
    ///
    /// Returns `None` only when there are no runs at all (caller falls back).
    #[allow(clippy::type_complexity)]
    pub fn native_multi_run_cursor(
        &self,
        snapshot: Snapshot,
        projection: Vec<(u16, TypeId)>,
        conditions: &[crate::query::Condition],
    ) -> Result<Option<crate::cursor::MultiRunCursor>> {
        use crate::cursor::{MultiRunCursor, RunStream};
        use crate::sorted_run::SYS_ROW_ID;
        use std::collections::{BinaryHeap, HashMap};
        if self.ttl.is_some() {
            return Ok(None);
        }
        // See `scan_cursor`: incomplete (deferred) indexes cannot resolve
        // conditions — signal "can't serve" instead of empty survivor sets.
        if !conditions.is_empty() && !self.indexes_complete {
            return Ok(None);
        }
        if self.run_refs.is_empty() {
            return Ok(None);
        }

        // Open each run once; read its system columns + page layout.
        let mut run_meta: Vec<(
            RunReader,
            Vec<i64>,
            Vec<i64>,
            Vec<u8>,
            Option<Vec<Option<HlcTimestamp>>>,
            Vec<usize>,
        )> = Vec::with_capacity(self.run_refs.len());
        for rr in &self.run_refs {
            let mut reader = self.open_reader(rr.run_id)?;
            let (rids, eps, del) = reader.system_columns_native()?;
            let page_rows = reader.page_row_counts(SYS_ROW_ID)?;
            let commit_ts: Option<Vec<Option<HlcTimestamp>>> =
                if reader.has_column(crate::sorted_run::SYS_COMMIT_TS) {
                    let col = reader.column_native(crate::sorted_run::SYS_COMMIT_TS)?;
                    Some(
                        (0..rids.len())
                            .map(|i| {
                                crate::sorted_run::decode_commit_ts_value(col.value_at(i).as_ref())
                            })
                            .collect(),
                    )
                } else {
                    None
                };
            run_meta.push((reader, rids, eps, del, commit_ts, page_rows));
        }

        // Global cross-run newest-version resolution: rid -> (epoch, run_idx,
        // position, deleted). Mirrors `visible_rows`, tracking which run owns
        // the newest MVCC-visible version. HLC stamps participate via
        // `Snapshot::observes_row` and `version_is_newer` so an HLC-pinned
        // snapshot surfaces the HLC-newer winner regardless of local epoch.
        let mut best: HashMap<u64, (Epoch, Option<HlcTimestamp>, usize, usize, bool)> =
            HashMap::new();
        for (run_idx, (_, rids, eps, del, commit_ts, _)) in run_meta.iter().enumerate() {
            for i in 0..rids.len() {
                let rid = rids[i] as u64;
                let e = Epoch(eps[i] as u64);
                let ts = commit_ts.as_ref().and_then(|v| v.get(i).copied().flatten());
                if !snapshot.observes_row(e, ts) {
                    continue;
                }
                let is_del = del[i] != 0;
                best.entry(rid)
                    .and_modify(|cur| {
                        if Snapshot::version_is_newer(e, ts, cur.0, cur.1) {
                            *cur = (e, ts, run_idx, i, is_del);
                        }
                    })
                    .or_insert((e, ts, run_idx, i, is_del));
            }
        }

        // Overlay rids shadow a run version only when the overlay image is newest.
        let overlay_rids = self.overlay_rid_set(snapshot)?;

        // Predicate survivors (global, layout-independent).
        let survivors: Option<RowIdSet> = if conditions.is_empty() {
            None
        } else {
            let mut sets: Vec<RowIdSet> = Vec::with_capacity(conditions.len());
            for c in conditions {
                sets.push(self.resolve_condition(c, snapshot)?);
            }
            Some(RowIdSet::intersect_many(sets))
        };

        // Per-run owned survivors: (rid, position), ascending by rid. A row is
        // owned by the run holding its newest visible version, is not deleted,
        // is not shadowed by the overlay, and satisfies the predicate.
        let mut per_run: Vec<Vec<(u64, usize)>> = vec![Vec::new(); run_meta.len()];
        for (rid, (_, _, run_idx, pos, deleted)) in &best {
            if *deleted {
                continue;
            }
            if overlay_rids.contains(rid) {
                continue;
            }
            if let Some(s) = &survivors {
                if !s.contains(*rid) {
                    continue;
                }
            }
            per_run[*run_idx].push((*rid, *pos));
        }
        for v in per_run.iter_mut() {
            v.sort_unstable_by_key(|&(rid, _)| rid);
        }

        // Build the merge streams: map each owned position to (page_seq, within).
        let mut streams = Vec::with_capacity(run_meta.len());
        let mut heap: BinaryHeap<std::cmp::Reverse<(u64, usize)>> = BinaryHeap::new();
        let mut total = 0usize;
        for (run_idx, (reader, _, _, _, _, page_rows)) in run_meta.into_iter().enumerate() {
            let mut starts = Vec::with_capacity(page_rows.len());
            let mut acc = 0usize;
            for &r in &page_rows {
                starts.push(acc);
                acc += r;
            }
            let mut survivors_vec: Vec<(u64, usize, usize)> =
                Vec::with_capacity(per_run[run_idx].len());
            for &(rid, pos) in &per_run[run_idx] {
                let page_seq = match starts.partition_point(|&s| s <= pos) {
                    0 => continue,
                    p => p - 1,
                };
                let within = pos - starts[page_seq];
                survivors_vec.push((rid, page_seq, within));
            }
            total += survivors_vec.len();
            if let Some(&(rid, _, _)) = survivors_vec.first() {
                heap.push(std::cmp::Reverse((rid, run_idx)));
            }
            streams.push(RunStream::new(reader, survivors_vec, page_rows));
        }

        // Materialize the overlay (filtered + projected), yielded as the final batch.
        let overlay_rows = if overlay_rids.is_empty() {
            Vec::new()
        } else {
            let bound = Self::overlay_materialization_bound(conditions, &survivors);
            self.overlay_visible_rows(snapshot, bound)?
        };
        let overlay = if overlay_rows.is_empty() {
            None
        } else {
            let filtered =
                self.filter_overlay_rows(overlay_rows, conditions, survivors.as_ref(), snapshot)?;
            if filtered.is_empty() {
                None
            } else {
                Some(self.materialize_overlay(&filtered, &projection))
            }
        };

        let overlay_row_count = overlay
            .as_ref()
            .map(|c| c.first().map(|c| c.len()).unwrap_or(0))
            .unwrap_or(0);
        crate::trace::QueryTrace::record(|t| {
            t.scan_mode = crate::trace::ScanMode::MultiRunCursor;
            t.run_count = self.run_refs.len();
            t.memtable_rows = self.memtable.len();
            t.mutable_run_rows = self.mutable_run.len();
            t.overlay_rows = overlay_row_count;
            t.conditions_pushed = conditions.len();
            t.survivor_count = Some(total);
        });

        Ok(Some(MultiRunCursor::new(
            streams, projection, heap, total, overlay,
        )))
    }

    /// Collect visible, non-deleted overlay rows from the memtable and mutable-
    /// run tier at `snapshot`. These are the rows whose data lives only in the
    /// in-memory buffers (not yet in a sorted run), or that shadow a stale
    /// version in the run.
    /// The survivor set that bounds overlay materialization (Priority 2), or
    /// `None` when overlay rows must be fully materialized — i.e. there is a
    /// `Range`/`RangeF64` residual, for which the index-served survivor set does
    /// not cover matching overlay rows (those are evaluated downstream). This
    /// mirrors the `all_index_served` branch of
    /// [`filter_overlay_rows`](Self::filter_overlay_rows), so bounding here is
    /// result-preserving.
    fn overlay_materialization_bound<'a>(
        conditions: &[crate::query::Condition],
        survivors: &'a Option<RowIdSet>,
    ) -> Option<&'a RowIdSet> {
        use crate::query::Condition;
        let has_range = conditions
            .iter()
            .any(|c| matches!(c, Condition::Range { .. } | Condition::RangeF64 { .. }));
        if has_range {
            None
        } else {
            survivors.as_ref()
        }
    }

    /// Materialize the visible overlay rows (memtable + mutable-run, newest
    /// version per row, non-deleted).
    ///
    /// Priority 2 (selective overlay probing): when `bound` is `Some`, only rows
    /// whose id is in it are materialized. The caller passes the index-resolved
    /// survivor set as `bound` exactly when every condition is index-served — in
    /// which case [`filter_overlay_rows`](Self::filter_overlay_rows) would discard
    /// any non-survivor overlay row anyway, so this prunes the materialization
    /// without changing the result. With a Range/RangeF64 residual the survivor
    /// set is incomplete for overlay rows, so the caller passes `None` (full
    /// materialization) and the range is re-evaluated downstream.
    fn rids_with_newer_run_version(
        &self,
        rows: &[Row],
        snapshot: Snapshot,
    ) -> Result<HashSet<u64>> {
        let mut newer = HashSet::new();
        if rows.is_empty() || self.run_refs.is_empty() {
            return Ok(newer);
        }
        let mut readers: Vec<Option<RunReader>> = Vec::with_capacity(self.run_refs.len());
        readers.resize_with(self.run_refs.len(), || None);
        for row in rows {
            for (run_idx, rr) in self.run_refs.iter().enumerate() {
                if let Some(&(min_rid, max_rid)) = self.run_row_id_ranges.get(&rr.run_id) {
                    if row.row_id.0 < min_rid || row.row_id.0 > max_rid {
                        continue;
                    }
                }
                if readers[run_idx].is_none() {
                    readers[run_idx] = Some(self.open_reader(rr.run_id)?);
                }
                let reader = readers[run_idx].as_mut().expect("reader opened");
                if let Some((stamp, _)) = reader.get_version_stamp_at(row.row_id, snapshot)? {
                    if Snapshot::version_is_newer(
                        stamp.epoch,
                        stamp.commit_ts,
                        row.committed_epoch,
                        row.commit_ts,
                    ) {
                        newer.insert(row.row_id.0);
                        break;
                    }
                }
            }
        }
        Ok(newer)
    }

    fn overlay_visible_rows(
        &self,
        snapshot: Snapshot,
        bound: Option<&RowIdSet>,
    ) -> Result<Vec<Row>> {
        let mut candidates: Vec<Row> = self
            .newest_overlay_rows(snapshot)
            .into_values()
            .filter(|row| bound.is_none_or(|b| b.contains(row.row_id.0)))
            .collect();
        let newer = self.rids_with_newer_run_version(&candidates, snapshot)?;
        candidates.retain(|r| !r.deleted && !newer.contains(&r.row_id.0));
        candidates.sort_by_key(|r| r.row_id);
        Ok(candidates)
    }

    /// Filter overlay rows against the conjunctive predicate. Range / RangeF64
    /// are evaluated directly (the reader-served survivor set misses overlay
    /// rows). All other conditions are index-served (indexes maintained on
    /// every `put`) so the intersected `survivors` set includes overlay rows
    /// that match — but ONLY when every condition is index-served. When there
    /// is a mix, we compute per-condition index sets for non-range conditions
    /// and evaluate range conditions directly, so the intersection is correct.
    fn filter_overlay_rows(
        &self,
        rows: Vec<Row>,
        conditions: &[crate::query::Condition],
        survivors: Option<&RowIdSet>,
        snapshot: Snapshot,
    ) -> Result<Vec<Row>> {
        if conditions.is_empty() {
            return Ok(rows);
        }
        use crate::query::Condition;
        // Determine whether every condition is index-served (survivors set is
        // then complete for overlay rows). If so, a simple membership check
        // suffices and is cheapest.
        let all_index_served = !conditions
            .iter()
            .any(|c| matches!(c, Condition::Range { .. } | Condition::RangeF64 { .. }));
        if all_index_served {
            return Ok(rows
                .into_iter()
                .filter(|r| survivors.is_none_or(|s| s.contains(r.row_id.0)))
                .collect());
        }
        // Mixed: compute per-condition index sets for non-range conditions, and
        // evaluate range conditions directly on column values.
        let mut per_cond_sets: Vec<RowIdSet> = Vec::with_capacity(conditions.len());
        for c in conditions {
            let s = match c {
                Condition::Range { .. } | Condition::RangeF64 { .. } => RowIdSet::empty(),
                _ => self.resolve_condition(c, snapshot)?,
            };
            per_cond_sets.push(s);
        }
        Ok(rows
            .into_iter()
            .filter(|row| {
                conditions.iter().enumerate().all(|(i, c)| match c {
                    Condition::Range { column_id, lo, hi } => {
                        matches!(row.columns.get(column_id), Some(Value::Int64(v)) if *v >= *lo && *v <= *hi)
                    }
                    Condition::RangeF64 { column_id, lo, lo_inclusive, hi, hi_inclusive } => {
                        match row.columns.get(column_id) {
                            Some(Value::Float64(v)) => {
                                let lo_ok = if *lo_inclusive { *v >= *lo } else { *v > *lo };
                                let hi_ok = if *hi_inclusive { *v <= *hi } else { *v < *hi };
                                lo_ok && hi_ok
                            }
                            _ => false,
                        }
                    }
                    _ => per_cond_sets[i].contains(row.row_id.0),
                })
            })
            .collect())
    }

    /// Materialize overlay rows into typed `NativeColumn`s for the cursor's
    /// final batch.
    fn materialize_overlay(
        &self,
        rows: &[Row],
        projection: &[(u16, TypeId)],
    ) -> Vec<columnar::NativeColumn> {
        if projection.is_empty() {
            return vec![columnar::null_native(TypeId::Int64, rows.len())];
        }
        let mut cols = Vec::with_capacity(projection.len());
        for (cid, ty) in projection {
            let vals: Vec<Value> = rows
                .iter()
                .map(|r| r.columns.get(cid).cloned().unwrap_or(Value::Null))
                .collect();
            cols.push(columnar::values_to_native(ty.clone(), &vals));
        }
        cols
    }

    /// Resolve a conjunctive predicate to its surviving `RowId` set on the
    /// single-run fast path: each condition becomes a `RowId` set via the
    /// in-memory indexes or the reader's page-pruned range scan, then they are
    /// intersected. Mirrors the resolution inside [`Self::query_columns_native`].
    fn resolve_survivor_rids(
        &self,
        conditions: &[crate::query::Condition],
        _reader: &mut RunReader,
        snapshot: Snapshot,
    ) -> Result<RowIdSet> {
        use crate::query::Condition;
        let mut sets: Vec<RowIdSet> = Vec::new();
        for c in conditions {
            self.validate_condition(c)?;
            let s: RowIdSet = match c {
                Condition::Pk(key) => {
                    let lookup = self
                        .schema
                        .primary_key()
                        .map(|pk| self.index_lookup_key_bytes(pk.id, key))
                        .unwrap_or_else(|| key.clone());
                    self.hot
                        .get(&lookup)
                        .map(|r| RowIdSet::one(r.0))
                        .unwrap_or_else(RowIdSet::empty)
                }
                Condition::BitmapEq { column_id, value } => self.resolve_bitmap_keys(
                    *column_id,
                    std::slice::from_ref(value),
                    snapshot,
                    None,
                )?,
                Condition::BitmapIn { column_id, values } => {
                    self.resolve_bitmap_keys(*column_id, values, snapshot, None)?
                }
                Condition::BytesPrefix { column_id, prefix } => {
                    self.resolve_bytes_prefix(*column_id, prefix, snapshot, None)?
                }
                Condition::FmContains { column_id, pattern } => self.resolve_fm_patterns(
                    *column_id,
                    std::slice::from_ref(&pattern.as_slice()),
                    snapshot,
                    None,
                )?,
                Condition::FmContainsAll {
                    column_id,
                    patterns,
                } => {
                    let slices: Vec<&[u8]> = patterns.iter().map(Vec::as_slice).collect();
                    self.resolve_fm_patterns(*column_id, &slices, snapshot, None)?
                }
                Condition::Ann {
                    column_id,
                    query,
                    k,
                } => RowIdSet::from_unsorted(
                    self.retrieve_filtered(
                        &crate::query::Retriever::Ann {
                            column_id: *column_id,
                            query: query.clone(),
                            k: *k,
                        },
                        snapshot,
                        None,
                        None,
                        None,
                        None,
                    )?
                    .into_iter()
                    .map(|hit| hit.row_id.0)
                    .collect(),
                ),
                Condition::SparseMatch {
                    column_id,
                    query,
                    k,
                } => RowIdSet::from_unsorted(
                    self.retrieve_filtered(
                        &crate::query::Retriever::Sparse {
                            column_id: *column_id,
                            query: query.clone(),
                            k: *k,
                        },
                        snapshot,
                        None,
                        None,
                        None,
                        None,
                    )?
                    .into_iter()
                    .map(|hit| hit.row_id.0)
                    .collect(),
                ),
                Condition::MinHashSimilar {
                    column_id,
                    query,
                    k,
                } => self.resolve_minhash_similar(*column_id, query, *k, snapshot, None)?,
                Condition::Range { .. }
                | Condition::RangeF64 { .. }
                | Condition::IsNull { .. }
                | Condition::IsNotNull { .. } => self.resolve_condition(c, snapshot)?,
            };
            sets.push(s);
        }
        Ok(RowIdSet::intersect_many(sets))
    }

    /// Native vectorized aggregate over a (possibly filtered) column on the
    /// single-run fast path (Phase 7.2). Resolves survivors via the same
    /// page-pruned cursor as the scan, then accumulates the aggregate in one
    /// pass over the typed buffer — no `Value`, no Arrow `RecordBatch`.
    ///
    /// `column` is `None` for `COUNT(*)`. Returns `Ok(None)` when the fast path
    /// does not apply (multi-run / non-empty memtable); the caller scans.
    /// Open the streaming [`Cursor`](crate::cursor::Cursor) matching the current
    /// run layout: the single-run page cursor when there is exactly one sorted
    /// run, otherwise the multi-run k-way merge cursor. Both fuse the predicate,
    /// skip non-surviving pages, and fold the memtable / mutable-run overlay, so
    /// callers stay columnar end-to-end and never materialize `Row`s. Returns
    /// `None` when no cursor applies (e.g. an overlay-only table with no sorted
    /// run), leaving the caller to fall back.
    ///
    /// This is the single source of truth for layout-aware cursor selection,
    /// shared by the column scan ([`Self::query_columns_native`] / the SQL
    /// provider) and the aggregate path ([`Self::aggregate_native`]). New
    /// streaming consumers should build on this rather than re-deciding the
    /// cursor by run count.
    pub fn scan_cursor(
        &self,
        snapshot: Snapshot,
        projection: Vec<(u16, TypeId)>,
        conditions: &[crate::query::Condition],
    ) -> Result<Option<Box<dyn crate::cursor::Cursor>>> {
        if self.ttl.is_some() {
            return Ok(None);
        }
        // A deferred bulk load leaves the live indexes unbuilt; resolving
        // conditions against them would return silently-empty survivor sets.
        // Signal "can't serve" so the caller falls back to a `&mut` path that
        // runs `ensure_indexes_complete`. (Condition-free scans don't touch
        // the indexes and stay served.)
        if !conditions.is_empty() && !self.indexes_complete {
            return Ok(None);
        }
        if self.run_refs.len() == 1 {
            Ok(self
                .native_page_cursor(snapshot, projection, conditions)?
                .map(|c| Box::new(c) as Box<dyn crate::cursor::Cursor>))
        } else {
            Ok(self
                .native_multi_run_cursor(snapshot, projection, conditions)?
                .map(|c| Box::new(c) as Box<dyn crate::cursor::Cursor>))
        }
    }

    /// Native vectorized aggregate over a (possibly filtered) column, in one
    /// pass over the typed buffers — no `Value`, no Arrow batch. Layout-agnostic:
    /// survivors stream through [`Self::scan_cursor`] (single- or multi-run,
    /// overlay-folded), so the same path serves every sorted-run layout.
    ///
    /// `column` is `None` for `COUNT(*)`. Order of attempts:
    /// 1. Single clean run + no `WHERE` ⇒ `MIN`/`MAX`/`COUNT(col)` straight from
    ///    page `min`/`max`/`null_count` (no decode).
    /// 2. `COUNT(*)` ⇒ survivor cardinality from the cursor's page plans.
    /// 3. Otherwise accumulate the projected column over the cursor.
    ///
    /// Returns `Ok(None)` (caller scans) when no native path applies: an
    /// overlay-only table with no sorted run, or a non-numeric column.
    pub fn aggregate_native(
        &self,
        snapshot: Snapshot,
        column: Option<u16>,
        conditions: &[crate::query::Condition],
        agg: NativeAgg,
    ) -> Result<Option<NativeAggResult>> {
        self.aggregate_native_inner(snapshot, column, conditions, agg, None)
    }

    pub fn aggregate_native_with_control(
        &self,
        snapshot: Snapshot,
        column: Option<u16>,
        conditions: &[crate::query::Condition],
        agg: NativeAgg,
        control: &crate::ExecutionControl,
    ) -> Result<Option<NativeAggResult>> {
        self.aggregate_native_inner(snapshot, column, conditions, agg, Some(control))
    }

    fn aggregate_native_inner(
        &self,
        snapshot: Snapshot,
        column: Option<u16>,
        conditions: &[crate::query::Condition],
        agg: NativeAgg,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Option<NativeAggResult>> {
        execution_checkpoint(control, 0)?;
        if self.ttl.is_some() {
            return Ok(None);
        }
        // 1. Single clean run + no WHERE ⇒ MIN/MAX/COUNT(col) from page stats.
        if self.run_refs.len() == 1 && conditions.is_empty() {
            if let Some(res) = self.aggregate_from_stats(snapshot, column, agg)? {
                return Ok(Some(res));
            }
        }
        // 2. COUNT(*) ⇒ survivor count from the cursor's page plans, no decode.
        //    Overlay-only replicas (no sorted run yet) fall through to a
        //    visible-row scan so aggregate_native still serves correctly.
        if matches!(agg, NativeAgg::Count) && column.is_none() {
            if let Some(c) = self.scan_cursor(snapshot, Vec::new(), conditions)? {
                return Ok(Some(NativeAggResult::Count(c.remaining_rows() as u64)));
            }
            let rows = self.visible_rows_filtered(snapshot, conditions, control)?;
            return Ok(Some(NativeAggResult::Count(rows.len() as u64)));
        }
        // 3. Accumulate the projected column. COUNT(col) excludes nulls — the
        //    accumulator's count is the non-null count, which `pack_*` returns.
        let cid = match column {
            Some(c) => c,
            None => return Ok(None),
        };
        let ty = self.column_type(cid);
        if let Some(mut cursor) = self.scan_cursor(snapshot, vec![(cid, ty.clone())], conditions)? {
            execution_checkpoint(control, 0)?;
            return match ty {
                TypeId::Int64 | TypeId::TimestampNanos | TypeId::Date32 => {
                    let (count, sum, mn, mx) = accumulate_int(cursor.as_mut(), control)?;
                    Ok(Some(pack_int(agg, count, sum, mn, mx)))
                }
                TypeId::Float64 => {
                    let (count, sum, mn, mx) = accumulate_float(cursor.as_mut(), control)?;
                    Ok(Some(pack_float(agg, count, sum, mn, mx)))
                }
                _ => Ok(None),
            };
        }
        // Overlay-only / replica path: fold over visible rows in memory.
        let rows = self.visible_rows_filtered(snapshot, conditions, control)?;
        execution_checkpoint(control, 0)?;
        match ty {
            TypeId::Int64 | TypeId::TimestampNanos | TypeId::Date32 => {
                let mut count = 0u64;
                let mut sum = 0i128;
                let mut mn = i64::MAX;
                let mut mx = i64::MIN;
                for row in &rows {
                    if let Some(Value::Int64(v)) = row.columns.get(&cid) {
                        count += 1;
                        sum += i128::from(*v);
                        mn = mn.min(*v);
                        mx = mx.max(*v);
                    }
                }
                Ok(Some(pack_int(agg, count, sum, mn, mx)))
            }
            TypeId::Float64 => {
                let mut count = 0u64;
                let mut sum = 0.0f64;
                let mut mn = f64::INFINITY;
                let mut mx = f64::NEG_INFINITY;
                for row in &rows {
                    if let Some(Value::Float64(v)) = row.columns.get(&cid) {
                        count += 1;
                        sum += *v;
                        mn = mn.min(*v);
                        mx = mx.max(*v);
                    }
                }
                Ok(Some(pack_float(agg, count, sum, mn, mx)))
            }
            _ => Ok(None),
        }
    }

    /// Visible rows matching `conditions`, for overlay-only aggregate fallbacks.
    fn visible_rows_filtered(
        &self,
        snapshot: Snapshot,
        conditions: &[crate::query::Condition],
        control: Option<&crate::ExecutionControl>,
    ) -> Result<Vec<Row>> {
        let rows = if let Some(control) = control {
            self.visible_rows_controlled(snapshot, control)?
        } else {
            self.visible_rows(snapshot)?
        };
        if conditions.is_empty() {
            return Ok(rows);
        }
        Ok(rows
            .into_iter()
            .filter(|row| {
                conditions
                    .iter()
                    .all(|cond| condition_matches_row(cond, row, &self.schema))
            })
            .collect())
    }

    /// Phase 7.1 metadata fast path: answer an unfiltered `MIN`/`MAX`/`COUNT(col)`
    /// straight from page `min`/`max`/`null_count` — no column decode. Returns
    /// `None` (caller decodes) for `COUNT(*)`/`SUM`/`AVG`, when exact stats are
    /// unavailable (multi-version run; [`Table::exact_column_stats`] gates this),
    /// or for a column whose stats omit `min`/`max` while it still holds values
    /// (e.g. an encrypted column) — returning `NULL` there would be a wrong
    /// answer, so we fall back to decoding.
    fn aggregate_from_stats(
        &self,
        snapshot: Snapshot,
        column: Option<u16>,
        agg: NativeAgg,
    ) -> Result<Option<NativeAggResult>> {
        let cid = match (agg, column) {
            (NativeAgg::Count | NativeAgg::Min | NativeAgg::Max, Some(c)) => c,
            _ => return Ok(None), // COUNT(*), SUM, AVG: not served from page stats
        };
        let Some(stats) = self.exact_column_stats(snapshot, &[cid])? else {
            return Ok(None);
        };
        let Some(cs) = stats.get(&cid) else {
            return Ok(None);
        };
        match agg {
            // COUNT(col) excludes NULLs: live rows minus the column's null count.
            NativeAgg::Count => Ok(Some(NativeAggResult::Count(
                self.live_count.saturating_sub(cs.null_count),
            ))),
            NativeAgg::Min | NativeAgg::Max => {
                let bound = if agg == NativeAgg::Min {
                    &cs.min
                } else {
                    &cs.max
                };
                match bound {
                    Some(Value::Int64(x)) => Ok(Some(NativeAggResult::Int(*x))),
                    Some(Value::Float64(x)) => Ok(Some(NativeAggResult::Float(*x))),
                    Some(_) => Ok(None), // unexpected stat type ⇒ decode
                    // No bound: a genuine SQL NULL only when the column is wholly
                    // null. Otherwise the stats are simply unavailable (encrypted),
                    // so decode for a correct answer.
                    None if cs.null_count >= self.live_count => Ok(Some(NativeAggResult::Null)),
                    None => Ok(None),
                }
            }
            _ => Ok(None),
        }
    }

    /// Phase 7.1c: exact `COUNT(DISTINCT col)` from the bitmap index's partition
    /// cardinality — the number of distinct indexed values — with no scan. Each
    /// distinct value is one bitmap key; under the insert-only invariant (empty
    /// overlay, single run, `live_count == row_count`) every key has at least one
    /// live row, so the key count is exact. `NULL` is excluded from
    /// `COUNT(DISTINCT)`, so a null key (from an explicit `Value::Null` put) is
    /// discounted. Returns `None` (caller scans) without a bitmap index on the
    /// column or when the invariant does not hold.
    pub fn count_distinct_from_bitmap(&mut self, column_id: u16) -> Result<Option<u64>> {
        if self.ttl.is_some() {
            return Ok(None);
        }
        if !(self.memtable.is_empty() && self.mutable_run.is_empty() && self.run_refs.len() == 1) {
            return Ok(None);
        }
        // A deferred bulk load leaves the bitmap unbuilt; complete it before
        // trusting its key count (same lazy contract as `query`/`flush`).
        self.ensure_indexes_complete()?;
        let reader = self.open_reader(self.run_refs[0].run_id)?;
        if self.live_count != reader.row_count() as u64 {
            return Ok(None);
        }
        let Some(bm) = self.bitmap.get(&column_id) else {
            return Ok(None); // no bitmap index ⇒ let the caller scan
        };
        let mut distinct = bm.value_count() as u64;
        // A null key (explicit `Value::Null`) is indexed but excluded from
        // COUNT(DISTINCT). (Schema-evolution-absent columns are never indexed.)
        if !bm.get_row_id_set(&Value::Null.encode_key()).is_empty() {
            distinct = distinct.saturating_sub(1);
        }
        Ok(Some(distinct))
    }

    /// Incremental aggregate over the live table (Phase 8.3). For an append-only
    /// table, a warm cache entry (same `cache_key`) lets the result be refreshed
    /// by aggregating **only the newly inserted rows** (row-id watermark delta)
    /// and merging, instead of a full recompute. The caller supplies a stable
    /// `cache_key` (e.g. a hash of the SQL + projection); distinct queries must
    /// use distinct keys.
    ///
    /// Returns [`IncrementalAggResult`] with the merged state and whether the
    /// delta path was taken. A single `delete` (ever) disables the incremental
    /// path for the table, so correctness never relies on append-only behavior
    /// that deletes invalidate.
    pub fn aggregate_incremental(
        &mut self,
        cache_key: u64,
        conditions: &[crate::query::Condition],
        column: Option<u16>,
        agg: NativeAgg,
    ) -> Result<IncrementalAggResult> {
        self.aggregate_incremental_inner(cache_key, conditions, column, agg, None)
    }

    pub fn aggregate_incremental_with_control(
        &mut self,
        cache_key: u64,
        conditions: &[crate::query::Condition],
        column: Option<u16>,
        agg: NativeAgg,
        control: &crate::ExecutionControl,
    ) -> Result<IncrementalAggResult> {
        self.aggregate_incremental_inner(cache_key, conditions, column, agg, Some(control))
    }

    fn aggregate_incremental_inner(
        &mut self,
        cache_key: u64,
        conditions: &[crate::query::Condition],
        column: Option<u16>,
        agg: NativeAgg,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<IncrementalAggResult> {
        execution_checkpoint(control, 0)?;
        let snap = self.snapshot();
        let cur_wm = self.allocator.current().0;
        let cur_epoch = snap.epoch.0;
        // The watermark equals the committed row count only when the memtable is
        // empty (every allocated row id is durably in a run). With pending
        // (uncommitted) writes the allocator is ahead of the visible set, so the
        // delta range would silently skip just-committed rows — disable the
        // incremental path entirely in that case. The mutable-run tier holding
        // un-spilled data also disables it (those rows aren't in a run yet).
        let incremental_ok = self.ttl.is_none()
            && !self.had_deletes
            && self.memtable.is_empty()
            && self.mutable_run.is_empty();

        // Incremental path: append-only, no pending writes, warm cache, advanced
        // epoch.
        if incremental_ok {
            if let Some(cached) = self.agg_cache.get(&cache_key).cloned() {
                if cached.epoch == cur_epoch {
                    return Ok(IncrementalAggResult {
                        state: cached.state,
                        incremental: true,
                        delta_rows: 0,
                    });
                }
                if cached.epoch < cur_epoch && cached.watermark <= cur_wm {
                    let delta_len = cur_wm.saturating_sub(cached.watermark) as usize;
                    let mut delta_rids = Vec::with_capacity(delta_len);
                    for (index, row_id) in (cached.watermark..cur_wm).enumerate() {
                        execution_checkpoint(control, index)?;
                        delta_rids.push(row_id);
                    }
                    let delta_rows = self.rows_for_rids(&delta_rids, snap)?;
                    execution_checkpoint(control, 0)?;
                    let index_sets = self.resolve_index_conditions(conditions, snap)?;
                    let delta_state = agg_state_from_rows(
                        &delta_rows,
                        conditions,
                        &index_sets,
                        column,
                        agg,
                        &self.schema,
                        control,
                    )?;
                    let merged = cached.state.merge(delta_state);
                    let delta_n = delta_rids.len() as u64;
                    Arc::make_mut(&mut self.agg_cache).insert(
                        cache_key,
                        CachedAgg {
                            state: merged.clone(),
                            watermark: cur_wm,
                            epoch: cur_epoch,
                        },
                    );
                    return Ok(IncrementalAggResult {
                        state: merged,
                        incremental: true,
                        delta_rows: delta_n,
                    });
                }
            }
        }

        // Cold path. For Count/Sum/Min/Max the fast vectorized cursor produces a
        // directly-seedable state; for Avg it returns only the mean (losing the
        // sum+count needed to merge a future delta), so Avg falls back to a
        // visible-rows scan that captures both.
        let cursor_ok =
            self.memtable.is_empty() && self.mutable_run.is_empty() && self.run_refs.len() == 1;
        let state = if cursor_ok && agg != NativeAgg::Avg {
            match self.aggregate_native_inner(snap, column, conditions, agg, control)? {
                Some(result) => {
                    AggState::from_native(result, agg, column.map(|c| self.column_type(c)))
                }
                None => self.agg_state_full_scan(conditions, column, agg, snap, control)?,
            }
        } else {
            self.agg_state_full_scan(conditions, column, agg, snap, control)?
        };
        // Seed only when the watermark is meaningful (no pending writes).
        if incremental_ok {
            Arc::make_mut(&mut self.agg_cache).insert(
                cache_key,
                CachedAgg {
                    state: state.clone(),
                    watermark: cur_wm,
                    epoch: cur_epoch,
                },
            );
        }
        Ok(IncrementalAggResult {
            state,
            incremental: false,
            delta_rows: 0,
        })
    }

    /// Full visible-rows scan → [`AggState`] (cold path; captures sum+count for
    /// correct Avg seeding).
    fn agg_state_full_scan(
        &self,
        conditions: &[crate::query::Condition],
        column: Option<u16>,
        agg: NativeAgg,
        snap: Snapshot,
        control: Option<&crate::ExecutionControl>,
    ) -> Result<AggState> {
        execution_checkpoint(control, 0)?;
        let rows = self.visible_rows(snap)?;
        execution_checkpoint(control, 0)?;
        let index_sets = self.resolve_index_conditions(conditions, snap)?;
        agg_state_from_rows(
            &rows,
            conditions,
            &index_sets,
            column,
            agg,
            &self.schema,
            control,
        )
    }

    /// Resolve only the index-defined conditions (`Ann`/`SparseMatch`) to row-id
    /// sets for membership testing during row-wise aggregation.
    fn resolve_index_conditions(
        &self,
        conditions: &[crate::query::Condition],
        snapshot: Snapshot,
    ) -> Result<Vec<RowIdSet>> {
        use crate::query::Condition;
        let mut sets = Vec::new();
        for c in conditions {
            if matches!(
                c,
                Condition::Ann { .. }
                    | Condition::SparseMatch { .. }
                    | Condition::MinHashSimilar { .. }
            ) {
                sets.push(self.resolve_condition(c, snapshot)?);
            }
        }
        Ok(sets)
    }

    fn column_type(&self, cid: u16) -> TypeId {
        self.schema
            .columns
            .iter()
            .find(|c| c.id == cid)
            .map(|c| c.ty.clone())
            .unwrap_or(TypeId::Bytes)
    }

    /// Approximate `COUNT`/`SUM`/`AVG` over a filtered set, computed from the
    /// in-memory reservoir sample (Phase 8.2). Returns a point estimate plus a
    /// normal-theory confidence interval at the supplied z-score (1.96 ≈ 95 %).
    ///
    /// The WHERE predicates are evaluated **exactly** on each sampled row (so
    /// LIKE/FM and equality/range contribute no index bias); `Ann`/`SparseMatch`
    /// are index-defined and resolved once to a row-id set that sampled rows are
    /// tested against. `Ok(None)` when there is no usable sample.
    pub fn approx_aggregate(
        &mut self,
        conditions: &[crate::query::Condition],
        column: Option<u16>,
        agg: ApproxAgg,
        z: f64,
    ) -> Result<Option<ApproxResult>> {
        self.approx_aggregate_with_candidate_authorization(conditions, column, agg, z, None)
    }

    /// Security-aware approximate aggregate. RLS is evaluated only for the
    /// reservoir candidates, and column masks are applied before aggregation.
    pub fn approx_aggregate_with_candidate_authorization(
        &mut self,
        conditions: &[crate::query::Condition],
        column: Option<u16>,
        agg: ApproxAgg,
        z: f64,
        authorization: Option<&crate::security::CandidateAuthorization<'_>>,
    ) -> Result<Option<ApproxResult>> {
        use crate::query::Condition;
        self.ensure_reservoir_complete()?;
        // Approx stats estimate the current live population. Prefer the table
        // snapshot, but if HLC dual-model visibility filters the entire
        // reservoir sample (epoch-only vs HLC-stamped), fall back to an
        // unbounded product snapshot so Count/Sum estimates remain available.
        let mut snapshot = self.snapshot();
        let n_pop = self.count();
        let sample_rids: Vec<u64> = self.reservoir.row_ids().to_vec();
        if sample_rids.is_empty() {
            return Ok(None);
        }
        // Materialize the live, non-deleted sampled rows.
        let mut live_sample = self.rows_for_rids(&sample_rids, snapshot)?;
        if live_sample.is_empty() {
            snapshot = Snapshot::unbounded();
            live_sample = self.rows_for_rids(&sample_rids, snapshot)?;
        }
        let s = live_sample.len();
        if s == 0 {
            return Ok(None);
        }
        let authorized = authorization
            .map(|authorization| {
                let candidates = live_sample.iter().map(|row| row.row_id).collect::<Vec<_>>();
                self.policy_allowed_candidate_ids(&candidates, snapshot, authorization, None)
            })
            .transpose()?;

        // Pre-resolve Ann/Sparse conditions (index-defined predicates) to row-id
        // sets; the per-row predicates below are evaluated exactly.
        let mut index_sets: Vec<RowIdSet> = Vec::new();
        for c in conditions {
            if matches!(
                c,
                Condition::Ann { .. }
                    | Condition::SparseMatch { .. }
                    | Condition::MinHashSimilar { .. }
            ) {
                index_sets.push(self.resolve_condition(c, snapshot)?);
            }
        }

        // For Sum/Avg, gather the numeric column value of each passing row.
        let cid = match (agg, column) {
            (ApproxAgg::Count, _) => None,
            (_, Some(c)) => Some(c),
            _ => return Ok(None),
        };
        let mut passing_vals: Vec<f64> = Vec::with_capacity(s);
        for r in &live_sample {
            if authorized
                .as_ref()
                .is_some_and(|authorized| !authorized.contains(&r.row_id))
            {
                continue;
            }
            // Exact per-row predicate evaluation.
            if !conditions
                .iter()
                .all(|c| condition_matches_row(c, r, &self.schema))
            {
                continue;
            }
            // Ann/Sparse membership.
            if !index_sets.iter().all(|set| set.contains(r.row_id.0)) {
                continue;
            }
            if let Some(cid) = cid {
                let mut cells = r
                    .columns
                    .get(&cid)
                    .cloned()
                    .map(|value| vec![(cid, value)])
                    .unwrap_or_default();
                if let Some(authorization) = authorization {
                    authorization.security.apply_masks_to_cells(
                        authorization.table,
                        &mut cells,
                        authorization.principal,
                    );
                }
                if let Some(v) = as_f64(cells.first().map(|(_, value)| value)) {
                    passing_vals.push(v);
                } // nulls ⇒ excluded (matching SQL AVG/SUM null semantics)
            } else {
                passing_vals.push(0.0); // placeholder for COUNT
            }
        }
        let m = passing_vals.len();

        let (point, half) = match agg {
            ApproxAgg::Count => {
                // Proportion estimate scaled to the population.
                let p = m as f64 / s as f64;
                let point = n_pop as f64 * p;
                let var = if s > 1 {
                    n_pop as f64 * n_pop as f64 * p * (1.0 - p) / s as f64
                        * (1.0 - s as f64 / n_pop as f64).max(0.0)
                } else {
                    0.0
                };
                (point, z * var.sqrt())
            }
            ApproxAgg::Sum => {
                // Horvitz–Thompson: each sampled row represents n_pop/s rows.
                let y: Vec<f64> = live_sample
                    .iter()
                    .map(|r| {
                        let passes_row = authorized
                            .as_ref()
                            .is_none_or(|authorized| authorized.contains(&r.row_id))
                            && conditions
                                .iter()
                                .all(|c| condition_matches_row(c, r, &self.schema))
                            && index_sets.iter().all(|set| set.contains(r.row_id.0));
                        if passes_row {
                            cid.and_then(|cid| {
                                let mut cells = r
                                    .columns
                                    .get(&cid)
                                    .cloned()
                                    .map(|value| vec![(cid, value)])
                                    .unwrap_or_default();
                                if let Some(authorization) = authorization {
                                    authorization.security.apply_masks_to_cells(
                                        authorization.table,
                                        &mut cells,
                                        authorization.principal,
                                    );
                                }
                                as_f64(cells.first().map(|(_, value)| value))
                            })
                            .unwrap_or(0.0)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let mean_y = y.iter().sum::<f64>() / s as f64;
                let point = n_pop as f64 * mean_y;
                let var = if s > 1 {
                    let ss: f64 = y.iter().map(|v| (v - mean_y).powi(2)).sum();
                    let var_y = ss / (s - 1) as f64;
                    n_pop as f64 * n_pop as f64 * var_y / s as f64
                        * (1.0 - s as f64 / n_pop as f64).max(0.0)
                } else {
                    0.0
                };
                (point, z * var.sqrt())
            }
            ApproxAgg::Avg => {
                if m == 0 {
                    return Ok(Some(ApproxResult {
                        point: 0.0,
                        ci_low: 0.0,
                        ci_high: 0.0,
                        n_population: n_pop,
                        n_sample_live: s,
                        n_passing: 0,
                    }));
                }
                let mean = passing_vals.iter().sum::<f64>() / m as f64;
                let half = if m > 1 {
                    let ss: f64 = passing_vals.iter().map(|v| (v - mean).powi(2)).sum();
                    let sd = (ss / (m - 1) as f64).sqrt();
                    let fpc = (1.0 - s as f64 / n_pop as f64).max(0.0);
                    z * sd / (m as f64).sqrt() * fpc.sqrt()
                } else {
                    0.0
                };
                (mean, half)
            }
        };

        Ok(Some(ApproxResult {
            point,
            ci_low: point - half,
            ci_high: point + half,
            n_population: n_pop,
            n_sample_live: s,
            n_passing: m,
        }))
    }

    /// Exact per-column statistics for the analytical aggregate fast path
    /// (Phase 7.1: `MIN`/`MAX`/`COUNT(col)` from page stats). Returns `None`
    /// unless the table is effectively insert-only at `snapshot` — empty
    /// memtable, a single sorted run, and `live_count == run.row_count()` — so
    /// the run's page `min`/`max`/`null_count` are exact (no tombstoned or
    /// superseded versions skew them). Under deletes/updates the caller falls
    /// back to scanning.
    pub fn exact_column_stats(
        &self,
        _snapshot: Snapshot,
        projection: &[u16],
    ) -> Result<Option<HashMap<u16, ColumnStat>>> {
        if self.ttl.is_some()
            || !(self.memtable.is_empty()
                && self.mutable_run.is_empty()
                && self.run_refs.len() == 1)
        {
            return Ok(None);
        }
        let reader = self.open_reader(self.run_refs[0].run_id)?;
        if self.live_count != reader.row_count() as u64 {
            return Ok(None);
        }
        let mut out = HashMap::new();
        for &cid in projection {
            let cdef = match self.schema.columns.iter().find(|c| c.id == cid) {
                Some(c) => c,
                None => continue,
            };
            // Absent column (schema evolution) ⇒ all rows null.
            let Some(stats) = reader.column_page_stats(cid) else {
                out.insert(
                    cid,
                    ColumnStat {
                        min: None,
                        max: None,
                        null_count: self.live_count,
                    },
                );
                continue;
            };
            let stat = match cdef.ty {
                TypeId::Int64 | TypeId::TimestampNanos | TypeId::Date32 => {
                    agg_int(stats, crate::sorted_run::be_i64).map(|(mn, mx, n)| ColumnStat {
                        min: mn.map(Value::Int64),
                        max: mx.map(Value::Int64),
                        null_count: n,
                    })
                }
                TypeId::Float64 => {
                    agg_float(stats, crate::sorted_run::be_f64).map(|(mn, mx, n)| ColumnStat {
                        min: mn.map(Value::Float64),
                        max: mx.map(Value::Float64),
                        null_count: n,
                    })
                }
                _ => None,
            };
            if let Some(s) = stat {
                out.insert(cid, s);
            }
        }
        Ok(Some(out))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    pub fn ann_index(&self, column_id: u16) -> Option<&crate::index::AnnIndex> {
        self.ann.get(&column_id)
    }

    pub fn ann_index_mut(&mut self, column_id: u16) -> Option<&mut crate::index::AnnIndex> {
        self.ann.get_mut(&column_id)
    }

    #[doc(hidden)]
    pub fn fm_persisted_layer_count(&self, column_id: u16) -> usize {
        self.fm
            .get(&column_id)
            .map_or(0, crate::index::FmIndex::persisted_layer_count)
    }

    pub(crate) fn set_catalog_name(&mut self, name: String) {
        self.name = name;
    }

    pub(crate) fn prepare_alter_column(
        &mut self,
        column_name: &str,
        change: &AlterColumn,
    ) -> Result<(ColumnDef, Option<Schema>)> {
        if !self.pending_ops.is_empty() {
            return Err(MongrelError::InvalidArgument(
                "ALTER COLUMN requires committing staged writes first".into(),
            ));
        }
        let old = self
            .schema
            .columns
            .iter()
            .find(|c| c.name == column_name)
            .cloned()
            .ok_or_else(|| MongrelError::Schema(format!("unknown column {column_name}")))?;
        let mut next = old.clone();

        if let Some(name) = &change.name {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                return Err(MongrelError::InvalidArgument(
                    "ALTER COLUMN name must not be empty".into(),
                ));
            }
            if trimmed != old.name && self.schema.columns.iter().any(|c| c.name == trimmed) {
                return Err(MongrelError::Schema(format!(
                    "column {trimmed} already exists"
                )));
            }
            next.name = trimmed.to_string();
        }

        if let Some(ty) = &change.ty {
            next.ty = ty.clone();
        }
        if let Some(flags) = change.flags {
            validate_alter_column_flags(old.flags, flags)?;
            next.flags = flags;
        }

        if let Some(default_change) = &change.default_value {
            next.default_value = default_change.clone();
        }
        if let Some(source_change) = &change.embedding_source {
            if matches!(
                source_change,
                Some(crate::EmbeddingSource::GeneratedSparse { .. })
            ) || matches!(
                old.embedding_source,
                Some(crate::EmbeddingSource::GeneratedSparse { .. })
            ) {
                return Err(MongrelError::Schema(
                    "managed sparse bindings require a new table".into(),
                ));
            }
            next.embedding_source = source_change.clone();
        }

        validate_alter_column_type(&self.schema, &old, &next, self.has_stored_versions())?;
        if old.flags.contains(ColumnFlags::NULLABLE)
            && !next.flags.contains(ColumnFlags::NULLABLE)
            && self.column_has_nulls(old.id)?
        {
            return Err(MongrelError::InvalidArgument(format!(
                "column '{}' contains NULL values",
                old.name
            )));
        }
        if next == old {
            return Ok((next, None));
        }
        let mut schema = self.schema.clone();
        let index = schema
            .columns
            .iter()
            .position(|column| column.id == next.id)
            .ok_or_else(|| MongrelError::Schema(format!("unknown column {}", next.id)))?;
        schema.columns[index] = next.clone();
        schema.schema_id = schema
            .schema_id
            .checked_add(1)
            .ok_or_else(|| MongrelError::Schema("schema id space exhausted".into()))?;
        schema.validate_auto_increment()?;
        schema.validate_defaults()?;
        schema.validate_ai()?;
        Ok((next, Some(schema)))
    }

    pub(crate) fn apply_altered_schema_prepared(&mut self, schema: Schema) {
        self.schema = schema;
        self.auto_inc = resolve_auto_inc(&self.schema);
        self.column_keys = build_column_keys(self.kek.as_deref(), &self.schema);
        self.clear_result_cache();
        self.refresh_active_run_fingerprint();
        let _ = std::fs::remove_dir_all(self.dir.join("_shadow"));
    }

    /// Publish one hidden index artifact with its prepared schema. Callers
    /// hold the final commit barrier and have already verified that
    /// `artifact` covers the table's exact current epoch.
    pub(crate) fn publish_index_schema_change(
        &mut self,
        schema: Schema,
        artifact: SecondaryIndexArtifact,
    ) -> Result<()> {
        self.apply_altered_schema_prepared(schema);
        self.prune_index_maps_to_schema();
        match artifact {
            SecondaryIndexArtifact::Bitmap(column_id, index) => {
                self.bitmap.insert(column_id, index);
            }
            SecondaryIndexArtifact::LearnedRange(column_id, index) => {
                Arc::make_mut(&mut self.learned_range).insert(column_id, index);
            }
            SecondaryIndexArtifact::Fm(column_id, index) => {
                self.fm.insert(column_id, *index);
            }
            SecondaryIndexArtifact::Ann(column_id, index) => {
                self.ann.insert(column_id, *index);
            }
            SecondaryIndexArtifact::Sparse(column_id, index) => {
                self.sparse.insert(column_id, index);
            }
            SecondaryIndexArtifact::MinHash(column_id, index) => {
                self.minhash.insert(column_id, index);
            }
            SecondaryIndexArtifact::Bm25(column_id, index) => {
                self.bm25.insert(column_id, index);
            }
        }
        self.indexes_complete = true;
        self.seal_generations();
        let view = Arc::new(self.capture_read_generation());
        self.published.store(Arc::clone(&view));
        checkpoint_current_schema(self)?;
        // The catalog + rows are authoritative. A later flush/checkpoint
        // persists this derived generation without extending the write fence.
        self.invalidate_index_checkpoint();
        Ok(())
    }

    /// Drop one secondary index from the live maps without rewriting table
    /// rows. Installs `schema` (already missing the dropped index), prunes
    /// maps, publishes a new generation, and invalidates the derived
    /// global-index checkpoint so reopen rebuilds from the authoritative
    /// schema + rows.
    pub(crate) fn publish_index_drop(&mut self, schema: Schema) -> Result<()> {
        self.apply_altered_schema_prepared(schema);
        self.prune_index_maps_to_schema();
        self.indexes_complete = true;
        self.seal_generations();
        let view = Arc::new(self.capture_read_generation());
        self.published.store(Arc::clone(&view));
        checkpoint_current_schema(self)?;
        // Dropped-index maps no longer match any prior checkpoint image.
        self.invalidate_index_checkpoint();
        Ok(())
    }

    fn prune_index_maps_to_schema(&mut self) {
        let keep_bitmap: std::collections::HashSet<u16> = self
            .schema
            .indexes
            .iter()
            .filter(|index| index.kind == IndexKind::Bitmap)
            .map(|index| index.column_id)
            .collect();
        let keep_ann: std::collections::HashSet<u16> = self
            .schema
            .indexes
            .iter()
            .filter(|index| index.kind == IndexKind::Ann)
            .map(|index| index.column_id)
            .collect();
        let keep_fm: std::collections::HashSet<u16> = self
            .schema
            .indexes
            .iter()
            .filter(|index| index.kind == IndexKind::FmIndex)
            .map(|index| index.column_id)
            .collect();
        let keep_sparse: std::collections::HashSet<u16> = self
            .schema
            .indexes
            .iter()
            .filter(|index| index.kind == IndexKind::Sparse)
            .map(|index| index.column_id)
            .collect();
        let keep_minhash: std::collections::HashSet<u16> = self
            .schema
            .indexes
            .iter()
            .filter(|index| index.kind == IndexKind::MinHash)
            .map(|index| index.column_id)
            .collect();
        let keep_learned: std::collections::HashSet<u16> = self
            .schema
            .indexes
            .iter()
            .filter(|index| index.kind == IndexKind::LearnedRange)
            .map(|index| index.column_id)
            .collect();
        self.bitmap
            .retain(|column_id, _| keep_bitmap.contains(column_id));
        self.ann.retain(|column_id, _| keep_ann.contains(column_id));
        self.fm.retain(|column_id, _| keep_fm.contains(column_id));
        self.sparse
            .retain(|column_id, _| keep_sparse.contains(column_id));
        self.bm25.retain(|cid, _| {
            self.schema
                .indexes
                .iter()
                .any(|i| i.column_id == *cid && i.kind == IndexKind::Bm25)
        });
        self.minhash
            .retain(|column_id, _| keep_minhash.contains(column_id));
        {
            let learned = Arc::make_mut(&mut self.learned_range);
            learned.retain(|column_id, _| keep_learned.contains(column_id));
        }
    }

    pub(crate) fn checkpoint_altered_schema(&mut self) -> Result<()> {
        checkpoint_current_schema(self)
    }

    pub fn alter_column(&mut self, column_name: &str, change: AlterColumn) -> Result<ColumnDef> {
        self.ensure_writable()?;
        let previous_schema = self.schema.clone();
        let (column, schema) = self.prepare_alter_column(column_name, &change)?;
        if let Some(schema) = schema {
            self.apply_altered_schema_prepared(schema);
            self.checkpoint_standalone_schema_change(previous_schema)?;
        }
        Ok(column)
    }

    fn column_has_nulls(&mut self, column_id: u16) -> Result<bool> {
        if self.live_count == 0 {
            return Ok(false);
        }
        let snap = self.snapshot();
        let columns = self.visible_columns_native(snap, Some(&[column_id]))?;
        Ok(columns
            .first()
            .map(|(_, col)| col.null_count(col.len()) != 0)
            .unwrap_or(true))
    }

    fn has_stored_versions(&self) -> bool {
        !self.memtable.is_empty()
            || !self.mutable_run.is_empty()
            || self.run_refs.iter().any(|r| r.row_count > 0)
            || !self.retiring.is_empty()
    }

    /// Add a column to the schema (schema evolution). Existing runs simply read
    /// back as null for the new column until re-written. Persists the new schema
    /// and manifest. The caller supplies the full [`ColumnFlags`] so migrations
    /// can add `PRIMARY KEY` / `AUTO_INCREMENT` columns correctly.
    pub fn add_column(
        &mut self,
        name: &str,
        ty: TypeId,
        flags: ColumnFlags,
        default_value: Option<crate::schema::DefaultExpr>,
    ) -> Result<u16> {
        self.add_column_with_id(name, ty, flags, default_value, None)
    }

    pub fn add_column_with_id(
        &mut self,
        name: &str,
        ty: TypeId,
        flags: ColumnFlags,
        default_value: Option<crate::schema::DefaultExpr>,
        requested_id: Option<u16>,
    ) -> Result<u16> {
        self.ensure_writable()?;
        let previous_schema = self.schema.clone();
        let (column, schema) =
            self.prepare_add_column(name, ty, flags, default_value, requested_id)?;
        self.apply_altered_schema_prepared(schema);
        self.checkpoint_standalone_schema_change(previous_schema)?;
        Ok(column.id)
    }

    pub(crate) fn prepare_add_column(
        &mut self,
        name: &str,
        ty: TypeId,
        flags: ColumnFlags,
        default_value: Option<crate::schema::DefaultExpr>,
        requested_id: Option<u16>,
    ) -> Result<(ColumnDef, Schema)> {
        self.ensure_writable()?;
        if self.schema.columns.iter().any(|c| c.name == name) {
            return Err(MongrelError::Schema(format!(
                "column {name} already exists"
            )));
        }
        let id = if let Some(id) = requested_id.filter(|id| *id != 0) {
            if self.schema.columns.iter().any(|c| c.id == id) {
                return Err(MongrelError::Schema(format!(
                    "column id {id} already exists"
                )));
            }
            id
        } else {
            self.schema
                .columns
                .iter()
                .map(|c| c.id)
                .max()
                .unwrap_or(0)
                .checked_add(1)
                .ok_or_else(|| MongrelError::Schema("column id space exhausted".into()))?
        };
        let column = ColumnDef {
            id,
            name: name.to_string(),
            ty,
            flags,
            default_value,
            embedding_source: None,
        };
        let mut next_schema = self.schema.clone();
        next_schema.columns.push(column.clone());
        next_schema.schema_id = next_schema
            .schema_id
            .checked_add(1)
            .ok_or_else(|| MongrelError::Schema("schema id space exhausted".into()))?;
        next_schema.validate_auto_increment()?;
        next_schema.validate_defaults()?;
        Ok((column, next_schema))
    }

    /// Declare a `LearnedRange` (PGM) index on an existing numeric column and
    /// build it immediately from the current sorted run (Phase 13.3). After
    /// this, `Condition::Range` / `Condition::RangeF64` on that column resolve
    /// survivors sub-linearly (O(log segments + log ε)) instead of scanning the
    /// full column.
    ///
    /// Requires exactly one sorted run (call after `flush`). The index is
    /// rebuilt automatically on subsequent flushes.
    pub fn add_learned_range_index(&mut self, column_name: &str) -> Result<()> {
        self.ensure_writable()?;
        let cid = self
            .schema
            .columns
            .iter()
            .find(|c| c.name == column_name)
            .map(|c| c.id)
            .ok_or_else(|| MongrelError::Schema(format!("unknown column {column_name}")))?;
        let ty = self
            .schema
            .columns
            .iter()
            .find(|c| c.id == cid)
            .map(|c| c.ty.clone())
            .unwrap_or(TypeId::Int64);
        if !matches!(
            ty,
            TypeId::Int64 | TypeId::Float64 | TypeId::TimestampNanos | TypeId::Date32
        ) {
            return Err(MongrelError::Schema(format!(
                "LearnedRange requires a numeric column; {column_name} is {ty:?}"
            )));
        }
        if self
            .schema
            .indexes
            .iter()
            .any(|i| i.column_id == cid && i.kind == IndexKind::LearnedRange)
        {
            return Ok(()); // already declared
        }
        let previous_schema = self.schema.clone();
        let previous_learned_range = Arc::clone(&self.learned_range);
        let mut next_schema = previous_schema.clone();
        next_schema.indexes.push(IndexDef {
            name: format!("{}_learned_range", column_name),
            column_id: cid,
            kind: IndexKind::LearnedRange,
            predicate: None,
            options: Default::default(),
        });
        next_schema.schema_id = next_schema
            .schema_id
            .checked_add(1)
            .ok_or_else(|| MongrelError::Schema("schema id space exhausted".into()))?;
        self.apply_altered_schema_prepared(next_schema);
        if let Err(error) = self.build_learned_ranges() {
            self.apply_altered_schema_prepared(previous_schema);
            self.learned_range = previous_learned_range;
            return Err(error);
        }
        if let Err(error) = self.checkpoint_standalone_schema_change(previous_schema) {
            if !matches!(
                &error,
                MongrelError::DurableCommit { .. } | MongrelError::CommitOutcomeUnknown { .. }
            ) {
                self.learned_range = previous_learned_range;
            }
            return Err(error);
        }
        Ok(())
    }

    fn checkpoint_standalone_schema_change(&mut self, previous_schema: Schema) -> Result<()> {
        let mut schema_published = false;
        let schema_result = match self._root_guard.as_deref() {
            Some(root) => write_schema_durable_with_after(root, &self.schema, || {
                schema_published = true;
            }),
            None => write_schema_with_after(&self.dir, &self.schema, || {
                schema_published = true;
            }),
        };
        if schema_result.is_err() && !schema_published {
            self.apply_altered_schema_prepared(previous_schema);
            return schema_result;
        }

        let manifest_result = self.persist_manifest(self.current_epoch());
        match (schema_result, manifest_result) {
            (_, Ok(())) => Ok(()),
            (Ok(()), Err(error)) => {
                self.poison_after_maintenance_publish_failure();
                Err(MongrelError::DurableCommit {
                    epoch: self.current_epoch().0,
                    message: format!(
                        "schema is durable but matching manifest publication failed: {error}"
                    ),
                })
            }
            (Err(schema_error), Err(manifest_error)) => {
                self.poison_after_maintenance_publish_failure();
                Err(MongrelError::CommitOutcomeUnknown {
                    epoch: self.current_epoch().0,
                    message: format!(
                        "schema publication sync failed ({schema_error}); matching manifest publication also failed ({manifest_error})"
                    ),
                })
            }
        }
    }

    /// Tuning knob for the WAL auto-sync threshold. A no-op on a mounted table
    /// (the shared WAL's durability is governed by the group-commit coordinator).
    pub fn set_sync_byte_threshold(&mut self, threshold: u64) {
        self.sync_byte_threshold = threshold;
        if let WalSink::Private(w) = &mut self.wal {
            w.set_sync_byte_threshold(threshold);
        }
    }

    /// Flush all live page-cache entries to the persistent `_cache/` backing
    /// directory (best-effort). Useful before a clean shutdown so hot pages
    /// survive restart.
    pub fn page_cache_flush(&self) {
        self.page_cache.flush_to_disk();
    }

    /// Number of entries currently in the shared page cache (diagnostic).
    pub fn page_cache_len(&self) -> usize {
        self.page_cache.len()
    }

    /// Number of entries currently in the shared decoded-page cache (Phase
    /// 15.4 diagnostic).
    pub fn decoded_cache_len(&self) -> usize {
        self.decoded_cache.len()
    }

    /// Drain the live memtable (prototype/testing helper used by the flush path
    /// demos). Prefer [`Table::flush`] for the durable path.
    pub fn drain_memtable_sorted(&mut self) -> Vec<Row> {
        self.memtable.drain_sorted()
    }

    pub(crate) fn run_path(&self, run_id: u64) -> PathBuf {
        self.runs_dir().join(format!("r-{run_id}.sr"))
    }

    pub(crate) fn create_run_file(&self, run_id: u64) -> Result<Option<std::fs::File>> {
        match self.runs_root.as_deref() {
            Some(root) => Ok(Some(root.create_regular_new(format!("r-{run_id}.sr"))?)),
            None => Ok(None),
        }
    }

    pub(crate) fn create_run_entry(&self, name: &Path) -> Result<Option<std::fs::File>> {
        match self.runs_root.as_deref() {
            Some(root) => Ok(Some(root.create_regular_new(name)?)),
            None => Ok(None),
        }
    }

    pub(crate) fn release_run_reader(&self, run_id: u128) {
        self.run_readers.lock().remove(&run_id);
    }

    pub(crate) fn remove_run_entry(&self, name: &Path) -> Result<()> {
        if let Some(run_id) = Self::run_id_from_entry_name(name) {
            self.release_run_reader(run_id);
        }
        match self.runs_root.as_deref() {
            Some(root) => match root.remove_file(name) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(error.into()),
            },
            None => match std::fs::remove_file(self.runs_dir().join(name)) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(error.into()),
            },
        }
    }

    pub(crate) fn publish_run_entry(&self, source: &Path, destination: &Path) -> Result<()> {
        match self.runs_root.as_deref() {
            Some(root) => root
                .rename_file_new(source, destination)
                .map_err(Into::into),
            None => crate::durable_file::rename(
                &self.runs_dir().join(source),
                &self.runs_dir().join(destination),
            )
            .map_err(Into::into),
        }
    }

    pub(crate) fn active_run_ids(&self) -> impl Iterator<Item = u128> + '_ {
        self.run_refs.iter().map(|run| run.run_id)
    }

    pub(crate) fn table_dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn schema_ref(&self) -> &crate::schema::Schema {
        &self.schema
    }

    pub(crate) fn alloc_run_id(&mut self) -> Result<u64> {
        let id = self.next_run_id;
        self.next_run_id = self
            .next_run_id
            .checked_add(1)
            .ok_or_else(|| MongrelError::Full("run-id namespace exhausted".into()))?;
        Ok(id)
    }

    pub(crate) fn link_run(&mut self, run_ref: crate::manifest::RunRef) {
        self.run_refs.push(run_ref);
        self.refresh_active_run_fingerprint();
    }

    /// Link a spilled run found during shared-WAL recovery (spec §8.5).
    /// **Idempotent**: if the run is already in the manifest (the publish phase
    /// persisted it before the crash, or this is a clean reopen with the
    /// `TxnCommit` still in the WAL) this is a no-op returning `false`, so the
    /// caller never double-links or double-counts. Otherwise — a crash *after*
    /// the commit fsync but *before* publish persisted the manifest — the run is
    /// Enqueue a compaction-superseded run for retention-gated deletion (spec
    /// §6.4). The file stays on disk until [`Self::reap_retiring`] removes it
    /// once `min_active_snapshot` has advanced past `retire_epoch`.
    pub(crate) fn retire_run(&mut self, run_id: u128, retire_epoch: u64) {
        self.retiring.push(crate::manifest::RetiredRun {
            run_id,
            retire_epoch,
        });
    }

    /// Whether a retired run file may be physically unlinked now.
    ///
    /// Compaction does not advance the data epoch, so a run can be retired at
    /// the exact same epoch `E` that an active reader or `TableReadGeneration`
    /// pinned (`self.min_active_snapshot() == Some(floor)` with `floor <= E`).
    /// Distinguish an active pin from the absence of any pin:
    /// - Any explicit `backup_pinned` run is never reaped.
    /// - Never reap past the caller's `min_active` watermark.
    /// - When ANY pin is active (`Some(pin_floor)`), only runs retired strictly
    ///   before `pin_floor` (`retire_epoch < pin_floor.0`) may be unlinked.
    /// - When NO pin is active (`None`), runs retired at or below `min_active`
    ///   (`retire_epoch <= min_active.0`) may be unlinked.
    fn is_retiring_run_reapable(
        &self,
        run: &crate::manifest::RetiredRun,
        min_active: Epoch,
        backup_pinned: &std::collections::HashSet<u128>,
    ) -> bool {
        if backup_pinned.contains(&run.run_id) || run.retire_epoch > min_active.0 {
            return false;
        }
        match self.min_active_snapshot() {
            Some(pin_floor) => run.retire_epoch < pin_floor.0,
            None => true,
        }
    }

    /// Physically delete retired run files that no active pin or snapshot can
    /// still reference, drop them from the queue, and persist the manifest if
    /// anything changed. Returns the count reaped.
    pub(crate) fn reap_retiring(
        &mut self,
        min_active: Epoch,
        backup_pinned: &std::collections::HashSet<u128>,
    ) -> Result<usize> {
        if self.retiring.is_empty() {
            return Ok(0);
        }
        let mut reaped = 0;
        let mut kept: Vec<crate::manifest::RetiredRun> = Vec::new();
        // Delete-then-persist is crash-idempotent: if we crash after unlinking
        // some files but before persisting, the manifest still lists them in
        // `retiring`; the next `reap_retiring` re-issues `remove_file` (the
        // error is ignored) and `check()` excludes `retiring` ids from orphan
        // detection, so the lingering entries are harmless until then.
        let retiring = std::mem::take(&mut self.retiring);
        for r in retiring {
            if self.is_retiring_run_reapable(&r, min_active, backup_pinned) {
                let _ = self.remove_run_entry(Path::new(&format!("r-{}.sr", r.run_id)));
                self.run_max_commit_ts.lock().remove(&r.run_id);
                reaped += 1;
            } else {
                kept.push(r);
            }
        }
        self.retiring = kept;
        if reaped > 0 {
            self.persist_manifest(self.current_epoch())?;
        }
        Ok(reaped)
    }

    pub(crate) fn has_reapable_retiring(
        &self,
        min_active: Epoch,
        backup_pinned: &std::collections::HashSet<u128>,
    ) -> bool {
        self.retiring
            .iter()
            .any(|run| self.is_retiring_run_reapable(run, min_active, backup_pinned))
    }

    pub(crate) fn recover_spilled_run(&mut self, run_ref: crate::manifest::RunRef) -> bool {
        if self.run_refs.iter().any(|r| r.run_id == run_ref.run_id) {
            return false;
        }
        let run_epoch = Epoch(run_ref.epoch_created);
        self.live_count = self.live_count.saturating_add(run_ref.row_count);
        self.run_refs.push(run_ref);
        self.note_table_epoch(run_epoch);
        self.refresh_active_run_fingerprint();
        self.indexes_complete = false;
        true
    }

    pub(crate) fn kek_ref(&self) -> Option<&Arc<Kek>> {
        self.kek.as_ref()
    }

    /// Validate that an immutable cached `.sr` run still matches its verified
    /// on-disk identity. If a previously verified run file changed on disk,
    /// evicts cached entries and fails closed with `Corruption` so stale
    /// decoded pages can never blend with replaced file contents.
    fn verify_cached_run_identity(&self, run_id: u128) -> Result<bool> {
        let Some(verified_id) = self.verified_runs.lock().get(&run_id).copied() else {
            return Ok(false);
        };
        let current_stat = match self.runs_root.as_deref() {
            Some(root) => root.regular_stat_identity(format!("r-{run_id}.sr")).ok(),
            None => {
                std::fs::symlink_metadata(self.dir.join(RUNS_DIR).join(format!("r-{run_id}.sr")))
                    .ok()
                    .filter(|m| m.is_file())
                    .map(|m| crate::sorted_run::FileStatIdentity::from_metadata(&m))
            }
        };
        if current_stat.is_some_and(|st| verified_id.matches_stat(&st)) {
            return Ok(true);
        }
        self.run_readers.lock().remove(&run_id);
        self.verified_runs.lock().remove(&run_id);
        Err(MongrelError::ChecksumMismatch {
            expected: verified_id.len,
            actual: current_stat.map_or(0, |s| s.len),
            context: format!("immutable sorted run r-{run_id}.sr identity changed on disk"),
        })
    }

    /// Borrow the immutable reader for `run_id`, opening it once per table
    /// after verifying its on-disk file identity matches the verified run.
    fn with_run_reader<T>(
        &self,
        run_id: u128,
        body: impl FnOnce(&mut RunReader) -> T,
    ) -> Result<T> {
        if self.verify_cached_run_identity(run_id)? {
            let mut cache = self.run_readers.lock();
            if let Some(reader) = cache.get_mut(&run_id) {
                return Ok(body(reader));
            }
        }
        let reader = self.open_reader(run_id)?;
        let mut cache = self.run_readers.lock();
        // Keep the bounded warm set large enough for the 256-run scaling
        // contract; clearing it on every 65th run forces random point reads
        // to reopen readers continuously.
        if cache.len() >= 256 && !cache.contains_key(&run_id) {
            cache.clear();
        }
        Ok(body(cache.entry(run_id).or_insert(reader)))
    }

    fn run_id_from_entry_name(name: &Path) -> Option<u128> {
        let file_name = name.file_name()?.to_str()?;
        file_name
            .strip_prefix("r-")?
            .strip_suffix(".sr")?
            .parse()
            .ok()
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.durable_commit_failed
    }

    pub(crate) fn open_reader(&self, run_id: u128) -> Result<RunReader> {
        let cached_opt = self
            .run_readers
            .lock()
            .get(&run_id)
            .map(|r| r.clone_light(self.schema.clone()));
        if let Some(cached) = cached_opt {
            if self.verify_cached_run_identity(run_id)? {
                return Ok(cached);
            }
            self.run_readers.lock().remove(&run_id);
        }
        let mut reader = match self.runs_root.as_deref() {
            Some(root) => RunReader::open_file_with_cache(
                root.open_regular(format!("r-{run_id}.sr"))?,
                self.schema.clone(),
                self.kek.clone(),
                Some(self.page_cache.clone()),
                Some(self.decoded_cache.clone()),
                self.table_id,
                Some(&self.verified_runs),
                Some(run_id),
                None,
            )?,
            None => RunReader::open_with_cache(
                self.dir.join(RUNS_DIR).join(format!("r-{run_id}.sr")),
                self.schema.clone(),
                self.kek.clone(),
                Some(self.page_cache.clone()),
                Some(self.decoded_cache.clone()),
                self.table_id,
                Some(&self.verified_runs),
                Some(run_id),
            )?,
        };
        reader.embedding_pages = Some(self.embedding_pages.clone());
        // Overlay the real commit epoch for uniform-epoch (large-txn spill) runs:
        // their stored `_epoch` is a placeholder; the manifest RunRef carries the
        // assigned epoch. A no-op for ordinary runs.
        if let Some(rr) = self.run_refs.iter().find(|r| r.run_id == run_id) {
            reader.set_uniform_epoch(Epoch(rr.epoch_created));
        }
        if self.verified_runs.lock().contains_key(&run_id) {
            let mut cache = self.run_readers.lock();
            if cache.len() >= 256 && !cache.contains_key(&run_id) {
                cache.clear();
            }
            cache.insert(run_id, reader.clone_light(self.schema.clone()));
        }
        Ok(reader)
    }

    pub(crate) fn record_run_max_commit_ts(
        &self,
        run_id: u128,
        max_ts: Option<mongreldb_types::hlc::HlcTimestamp>,
    ) {
        self.run_max_commit_ts.lock().insert(run_id, max_ts);
    }

    pub(crate) fn run_refs(&self) -> &[RunRef] {
        &self.run_refs
    }

    pub(crate) fn retiring_run_ids(&self) -> impl Iterator<Item = u128> + '_ {
        self.retiring.iter().map(|run| run.run_id)
    }

    pub(crate) fn runs_dir(&self) -> PathBuf {
        self.runs_root
            .as_deref()
            .and_then(|root| root.io_path().ok())
            .unwrap_or_else(|| self.dir.join(RUNS_DIR))
    }

    pub(crate) fn wal_dir(&self) -> PathBuf {
        self.dir.join(WAL_DIR)
    }

    pub(crate) fn set_run_refs(&mut self, refs: Vec<RunRef>) {
        self.run_refs = refs;
        self.refresh_active_run_fingerprint();
        self.refresh_run_row_id_ranges();
    }

    /// `(min_row_id, max_row_id)` for the given run, when known. Used by
    /// compaction to enforce L1+ disjointness without re-opening every
    /// existing run header.
    pub(crate) fn run_row_id_range(&self, run_id: u128) -> Option<(u64, u64)> {
        self.run_row_id_ranges.get(&run_id).copied()
    }

    /// Populate `run_row_id_ranges` from each run's on-disk header so
    /// [`Self::get`] can skip runs that cannot contain a given RowId.
    pub(crate) fn refresh_run_row_id_ranges(&mut self) {
        let mut ranges = HashMap::with_capacity(self.run_refs.len());
        for rr in &self.run_refs {
            if let Ok(reader) = self.open_reader(rr.run_id) {
                let h = reader.header();
                ranges.insert(rr.run_id, (h.min_row_id, h.max_row_id));
            }
        }
        self.run_row_id_ranges = ranges;
    }

    pub(crate) fn compaction_zstd_level(&self) -> i32 {
        self.compaction_zstd_level
    }

    pub(crate) fn kek(&self) -> Option<Arc<Kek>> {
        self.kek.clone()
    }

    /// The index-checkpoint DEK (KEK-derived) for encrypted tables; `None` for
    /// plaintext tables. The checkpoint embeds index keys / PGM segment values
    /// derived from user data, so an encrypted table must encrypt it at rest.
    fn idx_dek(&self) -> Option<Zeroizing<[u8; DEK_LEN]>> {
        self.kek.as_ref().map(|k| k.derive_idx_key())
    }

    /// Manifest (and other DB-wide metadata) meta DEK, derived from the KEK so
    /// the on-disk manifest is encrypted + authenticated at rest for encrypted
    /// tables. `None` for plaintext.
    fn manifest_meta_dek(&self) -> Option<[u8; DEK_LEN]> {
        self.kek.as_ref().map(|k| *k.derive_meta_key())
    }

    /// `(column_id, scheme)` for every ENCRYPTED_INDEXABLE column — passed to
    /// the run writer so each run's descriptor records the column keys.
    pub(crate) fn indexable_column_specs(&self) -> Vec<(u16, u8)> {
        self.column_keys
            .iter()
            .map(|(&id, &(_, scheme))| (id, scheme))
            .collect()
    }

    /// Tokenize a value for an ENCRYPTED_INDEXABLE column (HMAC-eq or OPE-range,
    /// per the column's scheme). Returns `None` for plaintext columns. Indexes
    /// over such columns store tokens, and queries tokenize literals the same
    /// way — so lookups never decrypt the stored (encrypted) page payloads.
    fn tokenize_value(&self, column_id: u16, v: &Value) -> Option<Value> {
        self.tokenize_value_enc(column_id, v)
    }

    fn tokenize_value_enc(&self, column_id: u16, v: &Value) -> Option<Value> {
        use crate::encryption::{hmac_token, ope_token_f64, ope_token_i64, SCHEME_HMAC_EQ};
        let (key, scheme) = self.column_keys.get(&column_id)?;
        let token: Vec<u8> = match (*scheme, v) {
            (SCHEME_HMAC_EQ, _) => hmac_token(key, &v.encode_key()).to_vec(),
            (_, Value::Int64(x)) => ope_token_i64(key, *x).to_vec(),
            (_, Value::Float64(x)) => ope_token_f64(key, *x).to_vec(),
            _ => hmac_token(key, &v.encode_key()).to_vec(),
        };
        Some(Value::Bytes(token))
    }

    /// Encoded index key for a `Value`, tokenized for HMAC-eq columns.
    fn index_lookup_key(&self, column_id: u16, v: &Value) -> Vec<u8> {
        self.index_lookup_key_bytes(column_id, &v.encode_key())
    }

    /// Tokenize an already-encoded lookup key (equality queries pass the
    /// encoded search value; HMAC-eq columns wrap it under the column key).
    fn index_lookup_key_bytes(&self, column_id: u16, encoded: &[u8]) -> Vec<u8> {
        {
            use crate::encryption::{hmac_token, SCHEME_HMAC_EQ};
            if let Some((key, scheme)) = self.column_keys.get(&column_id) {
                if *scheme == SCHEME_HMAC_EQ {
                    return hmac_token(key, encoded).to_vec();
                }
            }
        }
        let _ = column_id;
        encoded.to_vec()
    }
}

fn native_int64_strictly_increasing(col: &columnar::NativeColumn, n: usize) -> bool {
    let columnar::NativeColumn::Int64 { data, validity } = col else {
        return false;
    };
    if data.len() < n || !columnar::all_non_null(validity, n) {
        return false;
    }
    data.iter()
        .take(n)
        .zip(data.iter().skip(1))
        .all(|(a, b)| a < b)
}

/// Exact aggregate of a column's page stats into a min/max/null_count triple
/// (Phase 7.1). Only meaningful when the owning table is insert-only, which
/// [`Table::exact_column_stats`] gates on.
#[derive(Debug, Clone)]
pub struct ColumnStat {
    pub min: Option<Value>,
    pub max: Option<Value>,
    pub null_count: u64,
}

/// A supported native aggregate (Phase 7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeAgg {
    Count,
    Sum,
    Min,
    Max,
    Avg,
}

/// The typed result of a [`NativeAgg`] over a column.
#[derive(Debug, Clone, PartialEq)]
pub enum NativeAggResult {
    Count(u64),
    Int(i64),
    Float(f64),
    /// No non-null inputs (SUM/MIN/MAX/AVG over zero rows ⇒ SQL NULL).
    Null,
}

/// A supported approximate aggregate over the reservoir sample (Phase 8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApproxAgg {
    Count,
    Sum,
    Avg,
}

/// Point estimate with a normal-theory confidence interval from the reservoir
/// sample (Phase 8.2). `ci_low`/`ci_high` bracket `point` at the requested
/// z-score; the interval has zero width when the sample equals the whole table.
#[derive(Debug, Clone)]
pub struct ApproxResult {
    /// Point estimate of the aggregate.
    pub point: f64,
    /// Lower bound (`point − z·SE`).
    pub ci_low: f64,
    /// Upper bound (`point + z·SE`).
    pub ci_high: f64,
    /// Live population size (the table's `count()`).
    pub n_population: u64,
    /// Live rows in the sample (`≤` reservoir capacity).
    pub n_sample_live: usize,
    /// Sampled rows passing the WHERE predicate.
    pub n_passing: usize,
}

/// A mergeable running aggregate state (Phase 8.3). Two states over disjoint
/// row sets `merge` into the state over their union, so a cached analytical
/// aggregate can be updated by merging in only the delta (newly inserted rows)
/// instead of a full recompute.
#[derive(Debug, Clone, PartialEq)]
pub enum AggState {
    /// `COUNT(*)` or `COUNT(col)` over `n` matching rows.
    Count(u64),
    /// Int64 `SUM`: running `i128` sum + non-null count.
    SumI {
        sum: i128,
        count: u64,
    },
    /// Float64 `SUM`: running `f64` sum + non-null count.
    SumF {
        sum: f64,
        count: u64,
    },
    /// Int64 `AVG`: running `i128` sum + non-null count (avg = sum/count).
    AvgI {
        sum: i128,
        count: u64,
    },
    /// Float64 `AVG`: running `f64` sum + non-null count.
    AvgF {
        sum: f64,
        count: u64,
    },
    /// Int64 `MIN`/`MAX`.
    MinI(i64),
    MaxI(i64),
    /// Float64 `MIN`/`MAX`.
    MinF(f64),
    MaxF(f64),
    /// No matching rows observed yet.
    Empty,
}

impl AggState {
    /// Combine two states over disjoint row sets into the state over the union.
    pub fn merge(self, other: AggState) -> AggState {
        use AggState::*;
        match (self, other) {
            (Empty, x) | (x, Empty) => x,
            (Count(a), Count(b)) => Count(a + b),
            (SumI { sum: sa, count: ca }, SumI { sum: sb, count: cb }) => SumI {
                sum: sa + sb,
                count: ca + cb,
            },
            (SumF { sum: sa, count: ca }, SumF { sum: sb, count: cb }) => SumF {
                sum: sa + sb,
                count: ca + cb,
            },
            (AvgI { sum: sa, count: ca }, AvgI { sum: sb, count: cb }) => AvgI {
                sum: sa + sb,
                count: ca + cb,
            },
            (AvgF { sum: sa, count: ca }, AvgF { sum: sb, count: cb }) => AvgF {
                sum: sa + sb,
                count: ca + cb,
            },
            (MinI(a), MinI(b)) => MinI(a.min(b)),
            (MaxI(a), MaxI(b)) => MaxI(a.max(b)),
            (MinF(a), MinF(b)) => MinF(a.min(b)),
            (MaxF(a), MaxF(b)) => MaxF(a.max(b)),
            _ => Empty, // mismatched kinds — shouldn't happen (same query)
        }
    }

    /// The scalar point value (`f64`), or `None` when there were no inputs.
    pub fn point(&self) -> Option<f64> {
        match self {
            AggState::Count(n) => Some(*n as f64),
            AggState::SumI { sum, .. } => Some(*sum as f64),
            AggState::SumF { sum, .. } => Some(*sum),
            AggState::AvgI { sum, count } if *count > 0 => Some(*sum as f64 / *count as f64),
            AggState::AvgF { sum, count } if *count > 0 => Some(*sum / *count as f64),
            AggState::MinI(n) => Some(*n as f64),
            AggState::MaxI(n) => Some(*n as f64),
            AggState::MinF(n) => Some(*n),
            AggState::MaxF(n) => Some(*n),
            AggState::AvgI { .. } | AggState::AvgF { .. } | AggState::Empty => None,
        }
    }

    /// Convert a vectorized [`NativeAggResult`] (from the cursor path) into a
    /// mergeable [`AggState`], so the incremental cache can be seeded from the
    /// fast cold path. `ty` is the column's type (`None` for COUNT(*)).
    pub fn from_native(result: NativeAggResult, agg: NativeAgg, ty: Option<TypeId>) -> Self {
        let is_float = matches!(ty, Some(TypeId::Float64));
        match (agg, result) {
            (NativeAgg::Count, NativeAggResult::Count(n)) => AggState::Count(n),
            (NativeAgg::Sum, NativeAggResult::Int(x)) => AggState::SumI {
                sum: x as i128,
                count: 1, // count unknown from NativeAggResult; use sentinel
            },
            (NativeAgg::Sum, NativeAggResult::Float(x)) => AggState::SumF { sum: x, count: 1 },
            (NativeAgg::Avg, NativeAggResult::Float(x)) => AggState::AvgF { sum: x, count: 1 },
            (NativeAgg::Min, NativeAggResult::Int(x)) => AggState::MinI(x),
            (NativeAgg::Max, NativeAggResult::Int(x)) => AggState::MaxI(x),
            (NativeAgg::Min, NativeAggResult::Float(x)) => AggState::MinF(x),
            (NativeAgg::Max, NativeAggResult::Float(x)) => AggState::MaxF(x),
            (NativeAgg::Count, _) => AggState::Empty,
            (_, NativeAggResult::Null) => AggState::Empty,
            _ => {
                let _ = is_float;
                AggState::Empty
            }
        }
    }
}

/// A cached incremental aggregate (Phase 8.3): the mergeable state, the row-id
/// watermark it covers (rows `[0, watermark)`), and the snapshot epoch.
#[derive(Debug, Clone)]
pub struct CachedAgg {
    pub state: AggState,
    pub watermark: u64,
    pub epoch: u64,
}

/// Outcome of [`Table::aggregate_incremental`].
#[derive(Debug, Clone)]
pub struct IncrementalAggResult {
    /// The aggregate state covering all rows at the current epoch.
    pub state: AggState,
    /// `true` when produced by merging only the delta (new rows); `false` when
    /// a full recompute was required (cold cache, deletes, or same epoch).
    pub incremental: bool,
    /// Rows processed in the delta pass (`0` for a full recompute).
    pub delta_rows: u64,
}

/// Compute a mergeable [`AggState`] over `rows` that pass every per-row
/// `conditions` conjunct (and whose row id is in every pre-resolved
/// `index_sets`). Shared by the cold (full) and warm (delta) incremental paths.
fn agg_state_from_rows(
    rows: &[Row],
    conditions: &[crate::query::Condition],
    index_sets: &[RowIdSet],
    column: Option<u16>,
    agg: NativeAgg,
    schema: &Schema,
    control: Option<&crate::ExecutionControl>,
) -> Result<AggState> {
    let mut count: u64 = 0;
    let mut sum_i: i128 = 0;
    let mut sum_f: f64 = 0.0;
    let mut mn_i: i64 = i64::MAX;
    let mut mx_i: i64 = i64::MIN;
    let mut mn_f: f64 = f64::INFINITY;
    let mut mx_f: f64 = f64::NEG_INFINITY;
    let mut saw_int = false;
    let mut saw_float = false;
    for (index, r) in rows.iter().enumerate() {
        execution_checkpoint(control, index)?;
        if !conditions
            .iter()
            .all(|c| condition_matches_row(c, r, schema))
        {
            continue;
        }
        if !index_sets.iter().all(|s| s.contains(r.row_id.0)) {
            continue;
        }
        match agg {
            NativeAgg::Count => match column {
                // COUNT(*) counts every passing row.
                None => count += 1,
                // COUNT(col) excludes NULLs — explicit `Value::Null` and a column
                // absent from the row (schema evolution) are both NULL.
                Some(cid) => match r.columns.get(&cid) {
                    None | Some(Value::Null) => {}
                    Some(_) => count += 1,
                },
            },
            _ => match column.and_then(|cid| r.columns.get(&cid)) {
                Some(Value::Int64(n)) => {
                    count += 1;
                    sum_i += *n as i128;
                    mn_i = mn_i.min(*n);
                    mx_i = mx_i.max(*n);
                    saw_int = true;
                }
                Some(Value::Float64(f)) => {
                    count += 1;
                    sum_f += f;
                    mn_f = mn_f.min(*f);
                    mx_f = mx_f.max(*f);
                    saw_float = true;
                }
                _ => {}
            },
        }
    }
    Ok(match agg {
        NativeAgg::Count => {
            if count == 0 {
                AggState::Empty
            } else {
                AggState::Count(count)
            }
        }
        NativeAgg::Sum => {
            if count == 0 {
                AggState::Empty
            } else if saw_int {
                AggState::SumI { sum: sum_i, count }
            } else {
                AggState::SumF { sum: sum_f, count }
            }
        }
        NativeAgg::Avg => {
            if count == 0 {
                AggState::Empty
            } else if saw_int {
                AggState::AvgI { sum: sum_i, count }
            } else {
                AggState::AvgF { sum: sum_f, count }
            }
        }
        NativeAgg::Min => {
            if !saw_int && !saw_float {
                AggState::Empty
            } else if saw_int {
                AggState::MinI(mn_i)
            } else {
                AggState::MinF(mn_f)
            }
        }
        NativeAgg::Max => {
            if !saw_int && !saw_float {
                AggState::Empty
            } else if saw_int {
                AggState::MaxI(mx_i)
            } else {
                AggState::MaxF(mx_f)
            }
        }
    })
}

/// Evaluate an index-served [`Condition`] exactly against a materialized row.
/// `Ann`/`SparseMatch` (index-defined) always pass here; callers test those via a
/// pre-resolved row-id set.
fn condition_matches_row(c: &crate::query::Condition, row: &Row, schema: &Schema) -> bool {
    use crate::query::Condition;
    match c {
        Condition::Pk(key) => match schema.primary_key() {
            Some(pk) => row
                .columns
                .get(&pk.id)
                .map(|v| v.encode_key() == *key)
                .unwrap_or(false),
            None => false,
        },
        Condition::BitmapEq { column_id, value } => row
            .columns
            .get(column_id)
            .map(|v| v.encode_key() == *value)
            .unwrap_or(false),
        Condition::BitmapIn { column_id, values } => {
            let key = row.columns.get(column_id).map(|v| v.encode_key());
            match key {
                Some(k) => values.contains(&k),
                None => false,
            }
        }
        Condition::BytesPrefix { column_id, prefix } => row
            .columns
            .get(column_id)
            .map(|v| v.encode_key().starts_with(prefix))
            .unwrap_or(false),
        Condition::Range { column_id, lo, hi } => match row.columns.get(column_id) {
            Some(Value::Int64(n)) => *n >= *lo && *n <= *hi,
            _ => false,
        },
        Condition::RangeF64 {
            column_id,
            lo,
            lo_inclusive,
            hi,
            hi_inclusive,
        } => match row.columns.get(column_id) {
            Some(Value::Float64(n)) => {
                let lo_ok = if *lo_inclusive { *n >= *lo } else { *n > *lo };
                let hi_ok = if *hi_inclusive { *n <= *hi } else { *n < *hi };
                lo_ok && hi_ok
            }
            _ => false,
        },
        Condition::FmContains { column_id, pattern } => match row.columns.get(column_id) {
            Some(Value::Bytes(b)) => {
                !pattern.is_empty() && b.windows(pattern.len()).any(|w| w == &pattern[..])
            }
            _ => false,
        },
        Condition::FmContainsAll {
            column_id,
            patterns,
        } => match row.columns.get(column_id) {
            Some(Value::Bytes(b)) => patterns
                .iter()
                .all(|pat| !pat.is_empty() && b.windows(pat.len()).any(|w| w == &pat[..])),
            _ => false,
        },
        Condition::Ann { .. }
        | Condition::SparseMatch { .. }
        | Condition::MinHashSimilar { .. } => true,
        Condition::IsNull { column_id } => {
            matches!(row.columns.get(column_id), Some(Value::Null) | None)
        }
        Condition::IsNotNull { column_id } => {
            !matches!(row.columns.get(column_id), Some(Value::Null) | None)
        }
    }
}

/// Coerce a cell to `f64` for Sum/Avg (Int64/Float64 only).
fn as_f64(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Int64(n)) => Some(*n as f64),
        Some(Value::Float64(f)) => Some(*f),
        _ => None,
    }
}

/// One-pass vectorized accumulation of `(non-null count, sum, min, max)` over an
/// Int64 column streamed through `cursor`. The inner loop over a contiguous
/// `&[i64]` autovectorizes (SIMD) for the all-non-null prefix.
fn accumulate_int(
    cursor: &mut dyn crate::cursor::Cursor,
    control: Option<&crate::ExecutionControl>,
) -> Result<(u64, i128, i64, i64)> {
    let mut count: u64 = 0;
    let mut sum: i128 = 0;
    let mut mn: i64 = i64::MAX;
    let mut mx: i64 = i64::MIN;
    while let Some(cols) = cursor.next_batch()? {
        execution_checkpoint(control, 0)?;
        if let Some(crate::columnar::NativeColumn::Int64 { data, validity }) = cols.first() {
            if crate::columnar::all_non_null(validity, data.len()) {
                // All-non-null: vectorized sum/min/max with no per-element branch.
                count += data.len() as u64;
                for (chunk_index, chunk) in data.chunks(1024).enumerate() {
                    execution_checkpoint(control, chunk_index * 1024)?;
                    sum += chunk.iter().map(|&v| v as i128).sum::<i128>();
                    mn = mn.min(*chunk.iter().min().unwrap_or(&mn));
                    mx = mx.max(*chunk.iter().max().unwrap_or(&mx));
                }
            } else {
                for (i, &v) in data.iter().enumerate() {
                    execution_checkpoint(control, i)?;
                    if crate::columnar::validity_bit(validity, i) {
                        count += 1;
                        sum += v as i128;
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
            }
        }
    }
    Ok((count, sum, mn, mx))
}

/// f64 analogue of [`accumulate_int`].
fn accumulate_float(
    cursor: &mut dyn crate::cursor::Cursor,
    control: Option<&crate::ExecutionControl>,
) -> Result<(u64, f64, f64, f64)> {
    let mut count: u64 = 0;
    let mut sum: f64 = 0.0;
    let mut mn: f64 = f64::INFINITY;
    let mut mx: f64 = f64::NEG_INFINITY;
    while let Some(cols) = cursor.next_batch()? {
        execution_checkpoint(control, 0)?;
        if let Some(crate::columnar::NativeColumn::Float64 { data, validity }) = cols.first() {
            if crate::columnar::all_non_null(validity, data.len()) {
                count += data.len() as u64;
                for (chunk_index, chunk) in data.chunks(1024).enumerate() {
                    execution_checkpoint(control, chunk_index * 1024)?;
                    sum += chunk.iter().sum::<f64>();
                    mn = mn.min(chunk.iter().copied().fold(f64::INFINITY, f64::min));
                    mx = mx.max(chunk.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                }
            } else {
                for (i, &v) in data.iter().enumerate() {
                    execution_checkpoint(control, i)?;
                    if crate::columnar::validity_bit(validity, i) {
                        count += 1;
                        sum += v;
                        mn = mn.min(v);
                        mx = mx.max(v);
                    }
                }
            }
        }
    }
    Ok((count, sum, mn, mx))
}

#[inline]
fn execution_checkpoint(control: Option<&crate::ExecutionControl>, index: usize) -> Result<()> {
    if index.is_multiple_of(256) {
        control
            .map(crate::ExecutionControl::checkpoint)
            .transpose()?;
    }
    Ok(())
}

fn pack_int(agg: NativeAgg, count: u64, sum: i128, mn: i64, mx: i64) -> NativeAggResult {
    if count == 0 && !matches!(agg, NativeAgg::Count) {
        return NativeAggResult::Null;
    }
    match agg {
        NativeAgg::Count => NativeAggResult::Count(count),
        // i64 overflow on Sum ⇒ SQL NULL (DataFusion errors on overflow; null is
        // a safe, non-misleading fallback rather than a saturated wrong value).
        NativeAgg::Sum => match sum.try_into() {
            Ok(v) => NativeAggResult::Int(v),
            Err(_) => NativeAggResult::Null,
        },
        NativeAgg::Min => NativeAggResult::Int(mn),
        NativeAgg::Max => NativeAggResult::Int(mx),
        NativeAgg::Avg => NativeAggResult::Float((sum as f64) / (count as f64)),
    }
}

fn pack_float(agg: NativeAgg, count: u64, sum: f64, mn: f64, mx: f64) -> NativeAggResult {
    if count == 0 && !matches!(agg, NativeAgg::Count) {
        return NativeAggResult::Null;
    }
    match agg {
        NativeAgg::Count => NativeAggResult::Count(count),
        NativeAgg::Sum => NativeAggResult::Float(sum),
        NativeAgg::Min => NativeAggResult::Float(mn),
        NativeAgg::Max => NativeAggResult::Float(mx),
        NativeAgg::Avg => NativeAggResult::Float(sum / (count as f64)),
    }
}

/// Aggregate per-page `min`/`max`/`null_count` into a column-wide i64 triple.
/// Returns `None` if no page contributes a non-null min/max (all-null column).
fn agg_int(
    stats: &[crate::page::PageStat],
    decode: fn(Option<&[u8]>) -> Option<i64>,
) -> Option<(Option<i64>, Option<i64>, u64)> {
    let (mut mn, mut mx, mut nulls) = (i64::MAX, i64::MIN, 0u64);
    let mut any = false;
    for s in stats {
        if let Some(v) = decode(s.min.as_deref()) {
            mn = mn.min(v);
            any = true;
        }
        if let Some(v) = decode(s.max.as_deref()) {
            mx = mx.max(v);
            any = true;
        }
        nulls += s.null_count;
    }
    any.then_some((Some(mn), Some(mx), nulls))
}

/// f64 analogue of [`agg_int`] (compares as f64, not as bit patterns).
fn agg_float(
    stats: &[crate::page::PageStat],
    decode: fn(Option<&[u8]>) -> Option<f64>,
) -> Option<(Option<f64>, Option<f64>, u64)> {
    let (mut mn, mut mx, mut nulls) = (f64::INFINITY, f64::NEG_INFINITY, 0u64);
    let mut any = false;
    for s in stats {
        if let Some(v) = decode(s.min.as_deref()) {
            mn = mn.min(v);
            any = true;
        }
        if let Some(v) = decode(s.max.as_deref()) {
            mx = mx.max(v);
            any = true;
        }
        nulls += s.null_count;
    }
    any.then_some((Some(mn), Some(mx), nulls))
}

/// The four maintained secondary-index maps, keyed by column id.
type SecondaryIndexes = (
    HashMap<u16, BitmapIndex>,
    HashMap<u16, AnnIndex>,
    HashMap<u16, FmIndex>,
    HashMap<u16, SparseIndex>,
    HashMap<u16, MinHashIndex>,
    HashMap<u16, Bm25Index>,
);

fn empty_indexes(schema: &Schema) -> SecondaryIndexes {
    let mut bitmap = HashMap::new();
    let mut ann = HashMap::new();
    let mut fm = HashMap::new();
    let mut sparse = HashMap::new();
    let mut minhash = HashMap::new();
    let mut bm25 = HashMap::new();
    for idef in &schema.indexes {
        match idef.kind {
            IndexKind::Bitmap => {
                bitmap.insert(idef.column_id, BitmapIndex::new());
            }
            IndexKind::Ann => {
                let dim = schema
                    .columns
                    .iter()
                    .find(|c| c.id == idef.column_id)
                    .and_then(|c| match c.ty {
                        TypeId::Embedding { dim } => Some(dim as usize),
                        _ => None,
                    })
                    .unwrap_or(0);
                let options = idef.options.ann.clone().unwrap_or_default();
                ann.insert(
                    idef.column_id,
                    AnnIndex::with_full_options(
                        dim,
                        options.m,
                        options.ef_construction,
                        options.ef_search,
                        &options,
                    ),
                );
            }
            IndexKind::FmIndex => {
                fm.insert(idef.column_id, FmIndex::new());
            }
            IndexKind::Sparse => {
                sparse.insert(idef.column_id, SparseIndex::new());
            }
            IndexKind::MinHash => {
                let options = idef.options.minhash.clone().unwrap_or_default();
                minhash.insert(
                    idef.column_id,
                    MinHashIndex::with_options(options.permutations, options.bands),
                );
            }
            IndexKind::Bm25 => {
                let options = idef.options.bm25.clone().unwrap_or_default();
                bm25.insert(idef.column_id, Bm25Index::with_options(options));
            }
            _ => {}
        }
    }
    (bitmap, ann, fm, sparse, minhash, bm25)
}

const ALTER_COLUMN_PROTECTED_FLAGS: u32 = ColumnFlags::PRIMARY_KEY
    | ColumnFlags::AUTO_INCREMENT
    | ColumnFlags::ENCRYPTED
    | ColumnFlags::ENCRYPTED_INDEXABLE
    | ColumnFlags::EMBEDDING_BINARY_QUANTIZED;

fn validate_alter_column_flags(old: ColumnFlags, new: ColumnFlags) -> Result<()> {
    if (old.bits() ^ new.bits()) & ALTER_COLUMN_PROTECTED_FLAGS != 0 {
        return Err(MongrelError::Schema(
            "ALTER COLUMN may only change NULLABLE; primary key, auto-increment, encryption, and embedding flags are immutable".into(),
        ));
    }
    Ok(())
}

fn validate_alter_column_type(
    schema: &Schema,
    old: &ColumnDef,
    next: &ColumnDef,
    has_stored_versions: bool,
) -> Result<()> {
    if old.ty == next.ty {
        return Ok(());
    }
    if schema.indexes.iter().any(|i| i.column_id == old.id) {
        return Err(MongrelError::Schema(format!(
            "ALTER COLUMN TYPE is not supported for indexed column '{}'",
            old.name
        )));
    }
    if !has_stored_versions || storage_compatible_type_change(old.ty.clone(), next.ty.clone()) {
        return Ok(());
    }
    Err(MongrelError::Schema(format!(
        "ALTER COLUMN TYPE from {:?} to {:?} requires an empty column or a representation-compatible type",
        old.ty, next.ty
    )))
}

fn storage_compatible_type_change(old: TypeId, new: TypeId) -> bool {
    matches!(
        (old, new),
        (TypeId::Int64, TypeId::TimestampNanos) | (TypeId::TimestampNanos, TypeId::Int64)
    )
}

/// True when every row carries an `Int64` PK value and the sequence is
/// strictly increasing — no intra-batch duplicate is possible. The row-major
/// mirror of `native_int64_strictly_increasing` (the `bulk_pk_winner_indices`
/// fast path), used by `apply_put_rows_inner` to skip upsert probing for
/// append-style batches.
fn rows_pk_strictly_increasing(rows: &[Row], pk_id: u16) -> bool {
    let mut prev: Option<i64> = None;
    for r in rows {
        match r.columns.get(&pk_id) {
            Some(Value::Int64(v)) => {
                if prev.is_some_and(|p| p >= *v) {
                    return false;
                }
                prev = Some(*v);
            }
            _ => return false,
        }
    }
    true
}

fn index_bm25_version(index: &mut Bm25Index, definition: &IndexDef, schema: &Schema, row: &Row) {
    let included = !row.deleted
        && definition.predicate.as_ref().is_none_or(|predicate| {
            let columns = row.columns.iter().map(|(&id, value)| (id, value)).collect();
            let names = schema
                .columns
                .iter()
                .map(|c| (c.name.as_str(), c.id))
                .collect();
            eval_partial_predicate(predicate, &columns, &names)
        });
    let text = match row.columns.get(&definition.column_id) {
        Some(Value::Bytes(bytes)) if included => Some(bytes.as_slice()),
        _ => None,
    };
    index.insert_version(
        row.row_id,
        VersionStamp {
            epoch: row.committed_epoch,
            commit_ts: row.commit_ts,
        },
        text,
    );
}

#[allow(clippy::too_many_arguments)]
fn index_into(
    schema: &Schema,
    row: &Row,
    hot: &mut HotIndex,
    bitmap: &mut HashMap<u16, BitmapIndex>,
    ann: &mut HashMap<u16, AnnIndex>,
    fm: &mut HashMap<u16, FmIndex>,
    sparse: &mut HashMap<u16, SparseIndex>,
    minhash: &mut HashMap<u16, MinHashIndex>,
) {
    for idef in &schema.indexes {
        let Some(val) = row.columns.get(&idef.column_id) else {
            if idef.kind == IndexKind::Ann {
                if let Some(a) = ann.get_mut(&idef.column_id) {
                    a.invalidate_row(row.row_id);
                }
            }
            continue;
        };
        match idef.kind {
            IndexKind::Bitmap => {
                if let Some(b) = bitmap.get_mut(&idef.column_id) {
                    b.insert(val.encode_key(), row.row_id);
                }
            }
            IndexKind::Ann => {
                if let Some(a) = ann.get_mut(&idef.column_id) {
                    let mut inserted = false;
                    if let Some(v) = val.as_embedding() {
                        let mut eligible = true;
                        if let Some(meta) = val.generated_embedding_metadata() {
                            // P1.5-T3: pending/failed generated vectors stay out of ANN.
                            if !crate::embedding_jobs::embedding_status_is_ann_eligible(meta.status)
                                || a.bind_or_check_semantic_identity(&meta.semantic_identity)
                                    .is_err()
                            {
                                eligible = false;
                            }
                        }
                        if eligible {
                            a.insert_validated(v, row.row_id);
                            inserted = true;
                        }
                    }
                    if !inserted {
                        a.invalidate_row(row.row_id);
                    }
                }
            }
            IndexKind::FmIndex => {
                if let (Some(f), Value::Bytes(b)) = (fm.get_mut(&idef.column_id), val) {
                    f.insert(b.clone(), row.row_id);
                }
            }
            IndexKind::Sparse => {
                if let (Some(s), Value::Bytes(b)) = (sparse.get_mut(&idef.column_id), val) {
                    // A sparse vector is stored as a bincode'd `Vec<(u32, f32)>`
                    // in a Bytes column (SPLADE weights in, retrieval out).
                    if let Ok(terms) = bincode::deserialize::<Vec<(u32, f32)>>(b) {
                        s.insert(&terms, row.row_id);
                    }
                }
            }
            IndexKind::MinHash => {
                if let (Some(mh), Value::Bytes(b)) = (minhash.get_mut(&idef.column_id), val) {
                    // The set is a JSON array (the Kit's `set_similarity` shape);
                    // tokenize + hash its members into the MinHash signature.
                    let tokens = crate::index::token_hashes_from_bytes(b);
                    mh.insert(&tokens, row.row_id);
                }
            }
            _ => {}
        }
    }
    if let Some(pk_col) = schema.primary_key() {
        if let Some(pk_val) = row.columns.get(&pk_col.id) {
            hot.insert(pk_val.encode_key(), row.row_id);
        }
    }
}

/// Index a row into a single specific index (used for partial indexes where
/// only matching indexes should receive the row).
#[allow(clippy::too_many_arguments)]
fn index_into_single(
    idef: &IndexDef,
    _schema: &Schema,
    row: &Row,
    _hot: &mut HotIndex,
    bitmap: &mut HashMap<u16, BitmapIndex>,
    ann: &mut HashMap<u16, AnnIndex>,
    fm: &mut HashMap<u16, FmIndex>,
    sparse: &mut HashMap<u16, SparseIndex>,
    minhash: &mut HashMap<u16, MinHashIndex>,
) {
    let Some(val) = row.columns.get(&idef.column_id) else {
        if idef.kind == IndexKind::Ann {
            if let Some(a) = ann.get_mut(&idef.column_id) {
                a.invalidate_row(row.row_id);
            }
        }
        return;
    };
    match idef.kind {
        IndexKind::Bitmap => {
            if let Some(b) = bitmap.get_mut(&idef.column_id) {
                b.insert(val.encode_key(), row.row_id);
            }
        }
        IndexKind::Ann => {
            if let Some(a) = ann.get_mut(&idef.column_id) {
                let mut inserted = false;
                if let Some(v) = val.as_embedding() {
                    let mut eligible = true;
                    if let Some(meta) = val.generated_embedding_metadata() {
                        // P1.5-T3: pending/failed generated vectors stay out of ANN.
                        if !crate::embedding_jobs::embedding_status_is_ann_eligible(meta.status)
                            || a.bind_or_check_semantic_identity(&meta.semantic_identity)
                                .is_err()
                        {
                            eligible = false;
                        }
                    }
                    if eligible {
                        a.insert_validated(v, row.row_id);
                        inserted = true;
                    }
                }
                if !inserted {
                    a.invalidate_row(row.row_id);
                }
            }
        }
        IndexKind::FmIndex => {
            if let (Some(f), Value::Bytes(b)) = (fm.get_mut(&idef.column_id), val) {
                f.insert(b.clone(), row.row_id);
            }
        }
        IndexKind::Sparse => {
            if let (Some(s), Value::Bytes(b)) = (sparse.get_mut(&idef.column_id), val) {
                if let Ok(terms) = bincode::deserialize::<Vec<(u32, f32)>>(b) {
                    s.insert(&terms, row.row_id);
                }
            }
        }
        IndexKind::MinHash => {
            if let (Some(mh), Value::Bytes(b)) = (minhash.get_mut(&idef.column_id), val) {
                let tokens = crate::index::token_hashes_from_bytes(b);
                mh.insert(&tokens, row.row_id);
            }
        }
        _ => {}
    }
}

/// Evaluate a partial-index predicate against a row. Supports the most common
/// patterns: `"column IS NOT NULL"` and `"column IS NULL"`. More complex
/// expressions require a full SQL evaluator in core (future work); the
/// predicate string is stored verbatim and this function provides a pragmatic
/// subset. Returns `true` if the row should be indexed.
fn eval_partial_predicate(
    pred: &str,
    columns_map: &HashMap<u16, &Value>,
    name_to_id: &HashMap<&str, u16>,
) -> bool {
    let lower = pred.trim().to_ascii_lowercase();
    // Pattern: "column_name IS NOT NULL"
    if let Some(rest) = lower.strip_suffix(" is not null") {
        let col_name = rest.trim();
        if let Some(col_id) = name_to_id.get(col_name) {
            return columns_map
                .get(col_id)
                .is_some_and(|v| !matches!(v, Value::Null));
        }
    }
    // Pattern: "column_name IS NULL"
    if let Some(rest) = lower.strip_suffix(" is null") {
        let col_name = rest.trim();
        if let Some(col_id) = name_to_id.get(col_name) {
            return columns_map
                .get(col_id)
                .is_none_or(|v| matches!(v, Value::Null));
        }
    }
    // Unknown predicate syntax: index the row (conservative — better to
    // over-index than to miss rows).
    true
}

/// Per-element index key for the typed bulk-index path (Phase 14.2): mirrors
/// `index_into` on a `tokenized_for_indexes(row)` — encodes the element the way
/// [`Value::encode_key`] would, then applies the column's
/// `ENCRYPTED_INDEXABLE` tokenization (HMAC-eq / OPE) so bitmap/HOT keys match
/// what the incremental path stores. Returns `None` for null slots.
#[allow(dead_code)]
fn bulk_index_key(
    column_keys: &HashMap<u16, ([u8; 32], u8)>,
    column_id: u16,
    ty: TypeId,
    col: &columnar::NativeColumn,
    i: usize,
) -> Option<Vec<u8>> {
    let encoded = columnar::encode_key_native(ty, col, i)?;
    {
        use crate::encryption::{hmac_token, ope_token_f64, ope_token_i64, SCHEME_HMAC_EQ};
        if let Some((key, scheme)) = column_keys.get(&column_id) {
            return Some(match (*scheme, col) {
                (SCHEME_HMAC_EQ, _) => hmac_token(key, &encoded).to_vec(),
                (_, columnar::NativeColumn::Int64 { data, .. }) => {
                    ope_token_i64(key, data[i]).to_vec()
                }
                (_, columnar::NativeColumn::Float64 { data, .. }) => {
                    ope_token_f64(key, data[i]).to_vec()
                }
                _ => hmac_token(key, &encoded).to_vec(),
            });
        }
    }
    Some(encoded)
}

pub(crate) fn write_schema(dir: &Path, schema: &Schema) -> Result<()> {
    write_schema_with_after(dir, schema, || {})
}

pub(crate) fn write_schema_durable(
    root: &crate::durable_file::DurableRoot,
    schema: &Schema,
) -> Result<()> {
    write_schema_durable_with_after(root, schema, || {})
}

fn write_schema_with_after<F>(dir: &Path, schema: &Schema, after_publish: F) -> Result<()>
where
    F: FnOnce(),
{
    let json = serde_json::to_string_pretty(schema)
        .map_err(|e| MongrelError::Schema(format!("encode schema: {e}")))?;
    crate::durable_file::write_atomic_with_after(
        &dir.join(SCHEMA_FILENAME),
        json.as_bytes(),
        after_publish,
    )?;
    Ok(())
}

fn write_schema_durable_with_after<F>(
    root: &crate::durable_file::DurableRoot,
    schema: &Schema,
    after_publish: F,
) -> Result<()>
where
    F: FnOnce(),
{
    let json = serde_json::to_string_pretty(schema)
        .map_err(|error| MongrelError::Schema(format!("encode schema: {error}")))?;
    root.write_atomic_with_after(SCHEMA_FILENAME, json.as_bytes(), after_publish)?;
    Ok(())
}

fn checkpoint_current_schema(table: &mut Table) -> Result<()> {
    let mut schema_published = false;
    let schema_result = match table._root_guard.as_deref() {
        Some(root) => write_schema_durable_with_after(root, &table.schema, || {
            schema_published = true;
        }),
        None => write_schema_with_after(&table.dir, &table.schema, || {
            schema_published = true;
        }),
    };
    if schema_result.is_err() && !schema_published {
        return schema_result;
    }
    match table.persist_manifest(table.current_epoch()) {
        Ok(()) => Ok(()),
        Err(manifest_error) => Err(match schema_result {
            Ok(()) => manifest_error,
            Err(schema_error) => MongrelError::Other(format!(
                "schema publication sync failed ({schema_error}); matching manifest publication also failed ({manifest_error})"
            )),
        }),
    }
}

fn read_schema(dir: &Path) -> Result<Schema> {
    let file = crate::durable_file::open_regular_nofollow(&dir.join(SCHEMA_FILENAME))?;
    read_schema_file(file)
}

fn read_schema_file(file: std::fs::File) -> Result<Schema> {
    const MAX_SCHEMA_BYTES: u64 = 16 * 1024 * 1024;
    use std::io::Read;

    let length = file.metadata()?.len();
    if length > MAX_SCHEMA_BYTES {
        return Err(MongrelError::ResourceLimitExceeded {
            resource: "schema bytes",
            requested: usize::try_from(length).unwrap_or(usize::MAX),
            limit: MAX_SCHEMA_BYTES as usize,
        });
    }
    let mut bytes = Vec::with_capacity(length as usize);
    file.take(MAX_SCHEMA_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != length {
        return Err(MongrelError::Schema(
            "schema length changed while reading".into(),
        ));
    }
    serde_json::from_slice(&bytes).map_err(|e| MongrelError::Schema(format!("decode schema: {e}")))
}

fn preflight_standalone_open(
    dir: &Path,
    runs_root: Option<&crate::durable_file::DurableRoot>,
    idx_root: Option<&crate::durable_file::DurableRoot>,
    manifest: &Manifest,
    schema: &Schema,
    records: &[crate::wal::Record],
    kek: Option<Arc<Kek>>,
) -> Result<Option<global_idx::LoadedIndexes>> {
    crate::wal::validate_shared_transaction_framing(records)?;
    if manifest.schema_id > schema.schema_id
        || manifest.flushed_epoch > manifest.current_epoch
        || manifest.global_idx_epoch > manifest.current_epoch
        || manifest.next_row_id == u64::MAX
        || manifest.auto_inc_next < 0
        || manifest.auto_inc_next == i64::MAX
        || (schema.auto_increment_column().is_none() && manifest.auto_inc_next != 0)
    {
        return Err(MongrelError::InvalidArgument(
            "manifest counters or schema identity are invalid".into(),
        ));
    }
    let mut run_ids = HashSet::new();
    let mut maximum_row_id = None::<u64>;
    for run in &manifest.runs {
        if run.run_id >= u64::MAX as u128
            || !run_ids.insert(run.run_id)
            || run.epoch_created > manifest.current_epoch
        {
            return Err(MongrelError::InvalidArgument(
                "manifest contains an invalid or duplicate active run".into(),
            ));
        }
        let mut reader = match runs_root {
            Some(root) => RunReader::open_file(
                root.open_regular(format!("r-{}.sr", run.run_id as u64))?,
                schema.clone(),
                kek.clone(),
            )?,
            None => RunReader::open(
                dir.join(RUNS_DIR)
                    .join(format!("r-{}.sr", run.run_id as u64)),
                schema.clone(),
                kek.clone(),
            )?,
        };
        let header = reader.header();
        if header.run_id != run.run_id
            || header.level != run.level
            || header.row_count != run.row_count
            || !header.is_uniform_epoch() && header.epoch_created != run.epoch_created
            || header.is_uniform_epoch() && header.epoch_created != 0
            || header.schema_id > schema.schema_id
        {
            return Err(MongrelError::InvalidArgument(format!(
                "run {} differs from its manifest",
                run.run_id
            )));
        }
        if header.row_count != 0 {
            maximum_row_id = Some(
                maximum_row_id.map_or(header.max_row_id, |value| value.max(header.max_row_id)),
            );
        }
        reader.validate_all_pages()?;
    }
    if maximum_row_id.is_some_and(|maximum| manifest.next_row_id <= maximum) {
        return Err(MongrelError::InvalidArgument(
            "manifest next_row_id does not advance beyond persisted rows".into(),
        ));
    }
    for run in &manifest.retiring {
        if run.run_id >= u64::MAX as u128
            || run.retire_epoch > manifest.current_epoch
            || !run_ids.insert(run.run_id)
        {
            return Err(MongrelError::InvalidArgument(
                "manifest contains an invalid or duplicate retired run".into(),
            ));
        }
    }
    let idx_dek = kek.as_ref().map(|key| key.derive_idx_key());
    let loaded_idx = match idx_root {
        Some(root) => global_idx::read_root(root, manifest.table_id, schema, idx_dek.as_deref())?,
        None => global_idx::read(dir, manifest.table_id, schema, idx_dek.as_deref())?,
    };

    let committed = records
        .iter()
        .filter_map(|record| match record.op {
            Op::TxnCommit { epoch, .. } => Some((record.txn_id, epoch)),
            _ => None,
        })
        .collect::<HashMap<_, _>>();
    for record in records {
        let Some(&commit_epoch) = committed.get(&record.txn_id) else {
            continue;
        };
        match &record.op {
            Op::Put { table_id, rows } => {
                if *table_id != manifest.table_id {
                    return Err(MongrelError::CorruptWal {
                        offset: record.seq.0,
                        reason: format!(
                            "private WAL record references table {table_id}, expected {}",
                            manifest.table_id
                        ),
                    });
                }
                if commit_epoch <= manifest.flushed_epoch {
                    continue;
                }
                let rows: Vec<Row> =
                    bincode::deserialize(rows).map_err(|error| MongrelError::CorruptWal {
                        offset: record.seq.0,
                        reason: format!("committed Put payload could not be decoded: {error}"),
                    })?;
                for row in rows {
                    if row.deleted || row.row_id.0 == u64::MAX {
                        return Err(MongrelError::CorruptWal {
                            offset: record.seq.0,
                            reason: "committed Put contains an invalid row identity".into(),
                        });
                    }
                    let cells = row.columns.into_iter().collect::<Vec<_>>();
                    schema
                        .validate_values(&cells)
                        .map_err(|error| MongrelError::CorruptWal {
                            offset: record.seq.0,
                            reason: format!("committed Put violates table schema: {error}"),
                        })?;
                    if schema.auto_increment_column().is_some_and(|column| {
                        matches!(
                            cells.iter().find(|(id, _)| *id == column.id),
                            Some((_, Value::Int64(value))) if *value == i64::MAX
                        )
                    }) {
                        return Err(MongrelError::CorruptWal {
                            offset: record.seq.0,
                            reason: "committed Put exhausts AUTO_INCREMENT".into(),
                        });
                    }
                }
            }
            Op::Delete { table_id, .. } | Op::TruncateTable { table_id }
                if *table_id != manifest.table_id =>
            {
                return Err(MongrelError::CorruptWal {
                    offset: record.seq.0,
                    reason: format!(
                        "private WAL record references table {table_id}, expected {}",
                        manifest.table_id
                    ),
                });
            }
            Op::TxnCommit { added_runs, .. } if !added_runs.is_empty() => {
                return Err(MongrelError::CorruptWal {
                    offset: record.seq.0,
                    reason: "private WAL contains shared spilled-run metadata".into(),
                });
            }
            _ => {}
        }
    }
    Ok(loaded_idx)
}

fn next_wal_segment(wal_dir: &Path) -> Result<PathBuf> {
    Ok(wal_dir.join(format!("seg-{:06}.wal", next_wal_number(wal_dir)?)))
}

fn wal_segment_number(path: &Path) -> Option<u64> {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .and_then(|stem| stem.strip_prefix("seg-"))
        .and_then(|number| number.parse().ok())
}

fn latest_wal_segment(wal_dir: &Path) -> Result<Option<PathBuf>> {
    let n = list_wal_numbers(wal_dir)?;
    Ok(n.map(|max| wal_dir.join(format!("seg-{max:06}.wal"))))
}

fn next_wal_number(wal_dir: &Path) -> Result<u32> {
    list_wal_numbers(wal_dir)?
        .map(|maximum| {
            maximum
                .checked_add(1)
                .ok_or_else(|| MongrelError::Full("WAL segment namespace exhausted".into()))
        })
        .unwrap_or(Ok(0))
}

fn list_wal_numbers(wal_dir: &Path) -> Result<Option<u32>> {
    let mut max_n = None;
    let entries = match std::fs::read_dir(wal_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(s) = fname.to_str() else {
            continue;
        };
        let Some(stripped) = s.strip_prefix("seg-") else {
            continue;
        };
        let Some(number) = stripped.strip_suffix(".wal") else {
            return Err(MongrelError::CorruptWal {
                offset: 0,
                reason: format!("malformed WAL segment name {s:?}"),
            });
        };
        let n = number
            .parse::<u32>()
            .map_err(|_| MongrelError::CorruptWal {
                offset: 0,
                reason: format!("malformed WAL segment name {s:?}"),
            })?;
        if s != format!("seg-{n:06}.wal") || !entry.file_type()?.is_file() {
            return Err(MongrelError::CorruptWal {
                offset: n as u64,
                reason: format!("noncanonical or nonregular WAL segment {s:?}"),
            });
        }
        max_n = Some(max_n.map(|m: u32| m.max(n)).unwrap_or(n));
    }
    Ok(max_n)
}

// =========================================================================
// REM-001: full HLC authority across multi-run merge paths.
//
// These tests are the canonical inversion fixture from spec §6.1 / §9:
//
//   Run A:  epoch=low    HLC=high   payload="newer-by-HLC"
//   Run B:  epoch=high   HLC=low    payload="older-by-HLC"
//   Snapshot: epoch=10   HLC=600
//   Expected winner: "newer-by-HLC"
//
// Before the fix, every affected path stored `Option<(Epoch, ...)>` and
// picked the cross-run winner by `epoch > best_epoch`. An epoch-only fold
// selects Run B (high epoch) over Run A (low epoch), even though the HLC
// watermark is above both rows' stamps and HLC is the authority.
//
// The fix threads `commit_ts` through every cross-run fold via
// `crate::epoch::VersionStamp`; the run APIs return metadata-preserving
// `VersionedColumnValue` / `VersionVisibility` structs so the engine merge
// can compare candidates by full version stamp instead of epoch alone.
//
// The tests live inside this module so they can exercise private helpers
// (`values_for_rids_at`, `eligible_candidate_ids`, `rebuild_indexes_from_runs`).
// =========================================================================

#[cfg(test)]
mod rem001_multi_run_hlc_authority {
    use super::*;
    use crate::epoch::{Epoch, Snapshot, VersionStamp};
    use crate::memtable::{Row, Value};
    use crate::query::{Condition, Query};
    use crate::schema::{ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId};
    use mongreldb_types::hlc::HlcTimestamp;
    use tempfile::tempdir;

    fn hlc(physical_micros: u64) -> HlcTimestamp {
        HlcTimestamp {
            physical_micros,
            logical: 0,
            node_tiebreaker: 1,
        }
    }

    fn pk_schema() -> Schema {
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
                    name: "name".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: Vec::new(),
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    fn pk_schema_with_bitmap() -> Schema {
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
                    name: "name".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            // Bitmap index on `name` so we can verify BitmapEq membership
            // reflects the HLC-winning run after the index rebuild.
            indexes: vec![IndexDef {
                name: "name_bitmap".into(),
                column_id: 2,
                kind: IndexKind::Bitmap,
                predicate: None,
                options: Default::default(),
            }],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    fn encode_put(table_id: u64, row: &Row) -> Vec<u8> {
        use crate::database::StagedTxnWrite;
        bincode::serialize(&StagedTxnWrite::Put {
            table_id,
            rows: bincode::serialize(&vec![row.clone()]).expect("encode row"),
        })
        .expect("encode payload")
    }

    /// Build the canonical two-run inversion:
    ///
    /// 1. apply the HLC-newer row first (lower committed_epoch because the
    ///    commit happens before any other write);
    /// 2. force-flush → `Run A` with `(epoch=1, HLC=500, payload="newer-by-HLC")`;
    /// 3. apply the HLC-older row second (higher committed_epoch because the
    ///    commit advances `epoch.visible()`);
    /// 4. force-flush → `Run B` with `(epoch=2, HLC=400, payload="older-by-HLC")`.
    ///
    /// After both flushes the table owns two immutable `.sr` files; Run A
    /// holds the HLC-newer payload, Run B holds the HLC-older payload, and
    /// Run B has the higher epoch because it was written later. Epoch-only
    /// cross-run folding picks Run B; HLC authority picks Run A.
    fn build_inverted_database(dir: &std::path::Path, schema: Schema) -> crate::Database {
        let db = crate::Database::create(dir).unwrap();
        db.create_table("t", schema).unwrap();
        let table_id = db.table_id("t").unwrap();
        let rid = RowId(7);

        let newer = Row::new_with_hlc(rid, Epoch(1), hlc(500))
            .with_column(1, Value::Int64(7))
            .with_column(2, Value::Bytes(b"newer-by-HLC".to_vec()));
        let older = Row::new_with_hlc(rid, Epoch(2), hlc(400))
            .with_column(1, Value::Int64(7))
            .with_column(2, Value::Bytes(b"older-by-HLC".to_vec()));

        db.apply_staged_txn_writes(1, &[encode_put(table_id, &newer)], hlc(500))
            .expect("first apply");
        {
            let table = db.table("t").unwrap();
            table.lock().force_flush().expect("flush run A");
        }

        db.apply_staged_txn_writes(2, &[encode_put(table_id, &older)], hlc(400))
            .expect("second apply");
        {
            let table = db.table("t").unwrap();
            table.lock().force_flush().expect("flush run B");
        }

        db
    }

    /// TTL fixture: HLC-newer row carries a far-future `ttl_ts`; HLC-older
    /// row carries a far-past `ttl_ts`. The TTL eligibility path must read
    /// the timestamp from the HLC-newer run (live), not from the HLC-older
    /// run (expired), and admit the rid.
    fn build_inverted_ttl_database(dir: &std::path::Path) -> crate::Database {
        let db = crate::Database::create(dir).unwrap();
        db.create_table("t", ttl_schema()).unwrap();
        let table_id = db.table_id("t").unwrap();
        let rid = RowId(7);
        let read_time_ns: i64 = 1_000_000_000;
        let newer = Row::new_with_hlc(rid, Epoch(1), hlc(500))
            .with_column(1, Value::Int64(7))
            .with_column(2, Value::Bytes(b"newer-by-HLC".to_vec()))
            .with_column(3, Value::Int64(read_time_ns + 60 * 1_000_000_000));
        let older = Row::new_with_hlc(rid, Epoch(2), hlc(400))
            .with_column(1, Value::Int64(7))
            .with_column(2, Value::Bytes(b"older-by-HLC".to_vec()))
            .with_column(3, Value::Int64(read_time_ns - 60 * 1_000_000_000));

        db.apply_staged_txn_writes(1, &[encode_put(table_id, &newer)], hlc(500))
            .expect("first apply");
        {
            let table = db.table("t").unwrap();
            table.lock().force_flush().expect("flush run A");
        }
        db.apply_staged_txn_writes(2, &[encode_put(table_id, &older)], hlc(400))
            .expect("second apply");
        {
            let table = db.table("t").unwrap();
            table.lock().force_flush().expect("flush run B");
        }

        db
    }

    fn ttl_schema() -> Schema {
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
                    name: "name".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 3,
                    name: "ttl_ts".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: Vec::new(),
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    #[test]
    fn multi_run_rows_for_rids_uses_hlc_winner_when_epoch_is_inverted() {
        let dir = tempdir().unwrap();
        let db = build_inverted_database(dir.path(), pk_schema());
        let table = db.table("t").unwrap();
        let table = table.lock();
        // HLC-pinned snapshot at HLC=600 — both rows are visible, the
        // HLC-newer (Run A) must win. An epoch-only fold would silently
        // return Run B's "older-by-HLC" payload because its epoch=2 > 1.
        let snap = Snapshot::at_hlc(Epoch(10), hlc(600));
        let rows = table
            .rows_for_rids(&[7], snap)
            .expect("rows_for_rids across two runs");
        assert_eq!(rows.len(), 1, "one row materialised across two runs");
        assert_eq!(
            rows[0].columns.get(&2),
            Some(&Value::Bytes(b"newer-by-HLC".to_vec())),
            "multi-run rows_for_rids must honor HLC authority"
        );
    }

    #[test]
    fn multi_run_projected_column_uses_hlc_winner_when_epoch_is_inverted() {
        let dir = tempdir().unwrap();
        let db = build_inverted_database(dir.path(), pk_schema());
        let table = db.table("t").unwrap();
        let table = table.lock();
        let snap = Snapshot::at_hlc(Epoch(10), hlc(600));
        let projected = table
            .values_for_rids_at(&[7], 2, snap, i64::MAX)
            .expect("values_for_rids_at across two runs");
        assert_eq!(projected.len(), 1);
        assert_eq!(
            projected[0].1,
            Value::Bytes(b"newer-by-HLC".to_vec()),
            "multi-run projection must pick the HLC-newer column"
        );
    }

    #[test]
    fn ann_candidate_eligibility_uses_hlc_winner_across_runs() {
        let dir = tempdir().unwrap();
        let db = build_inverted_database(dir.path(), pk_schema());
        let table = db.table("t").unwrap();
        let table = table.lock();
        let snap = Snapshot::at_hlc(Epoch(10), hlc(600));
        // ANN/Sparse/MinHash all funnel through `eligible_candidate_ids`.
        // The HLC-newer row must survive the visibility fold.
        let eligible = table
            .eligible_candidate_ids(&[RowId(7)], 2, snap, None)
            .expect("eligibility across runs");
        assert!(
            eligible.contains(&RowId(7)),
            "HLC-newer rid must remain eligible across runs"
        );
    }

    #[test]
    fn ttl_inverted_run_is_admitted_via_values_for_rids_at() {
        let dir = tempdir().unwrap();
        let db = build_inverted_ttl_database(dir.path());
        let table = db.table("t").unwrap();
        let table = table.lock();
        let snap = Snapshot::at_hlc(Epoch(10), hlc(600));
        let now_ns: i64 = 1_000_000_000;
        // HLC-newer row's ttl_ts = now+60s (live); HLC-older row's ttl_ts =
        // now-60s (expired). The TTL eligibility path must read the
        // timestamp from the HLC-newer run (live) and surface the rid.
        let projected = table
            .values_for_rids_at(&[7], 2, snap, now_ns)
            .expect("ttl-aware projection");
        assert_eq!(projected.len(), 1, "TTL must admit the HLC-newer row");
        assert_eq!(
            projected[0].1,
            Value::Bytes(b"newer-by-HLC".to_vec()),
            "TTL must be read from the HLC-newer run; older run's timestamp is expired"
        );
    }

    #[test]
    fn hot_candidate_inspection_uses_full_snapshot_for_run_versions() {
        // The HOT-fallback inspection path. `inspect_row_at` is invoked via
        // `Table::get` for rid-resolved lookups (the same merge logic
        // applies); the test exercises the production read path and asserts
        // the HLC-newer payload wins across runs.
        let dir = tempdir().unwrap();
        let db = build_inverted_database(dir.path(), pk_schema());
        let table = db.table("t").unwrap();
        let table = table.lock();
        let snap = Snapshot::at_hlc(Epoch(10), hlc(600));
        let row = table
            .get(RowId(7), snap)
            .expect("Table::get across two runs");
        assert_eq!(
            row.columns.get(&2),
            Some(&Value::Bytes(b"newer-by-HLC".to_vec())),
            "Table::get must surface the HLC-newer winner"
        );
    }

    #[test]
    fn learned_range_rebuild_indexes_only_hlc_visible_winners() {
        // The learned-range rebuild path (`build_learned_ranges_inner`) is
        // only exercised when the table has exactly one run; we therefore
        // exercise the more general `rebuild_indexes_from_runs` path, which
        // performs the global merge. After rebuild the projected column for
        // rid=7 must come from the HLC-newer run even though Run B was
        // iterated last.
        let dir = tempdir().unwrap();
        let db = build_inverted_database(dir.path(), pk_schema());
        let handle = db.table("t").unwrap();
        let mut table = handle.lock();
        table.rebuild_indexes_from_runs().expect("rebuild");
        let snap = Snapshot::at_hlc(Epoch(10), hlc(600));
        let rows = table
            .rows_for_rids(&[7], snap)
            .expect("post-rebuild rows_for_rids");
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].columns.get(&2),
            Some(&Value::Bytes(b"newer-by-HLC".to_vec())),
            "post-rebuild row must be the HLC-newer winner"
        );
    }

    #[test]
    fn rebuild_indexes_uses_global_hlc_winners_not_run_iteration_order() {
        // REM-001 §7.6: after `rebuild_indexes` the primary-key lookup and
        // the Bitmap index membership must both reflect the HLC-winning run,
        // not whichever run was iterated last.
        //
        // Close + reopen preservation of the HLC-newer winner is covered by
        // `sorted_run_hlc_visibility::reopen_from_disk_preserves_hlc_visibility`
        // (and by the merged `pk_equality_fallback` path through `Table::get`).
        // Re-running it on top of `rebuild_indexes` would require writing two
        // `Op::Put` records for the same rid across two WAL segments, which
        // trips the recovery-time duplicate-row-id guard — that guard is
        // orthogonal to REM-001 and would mask the actual fix we want to
        // exercise here.
        let dir = tempdir().unwrap();
        let db = build_inverted_database(dir.path(), pk_schema_with_bitmap());
        let handle = db.table("t").unwrap();
        let mut table = handle.lock();
        table.rebuild_indexes_from_runs().expect("rebuild");
        let snap = Snapshot::at_hlc(Epoch(10), hlc(600));
        // 1. PK lookup resolves to the HLC winner.
        let row = table.get(RowId(7), snap).expect("post-rebuild Table::get");
        assert_eq!(
            row.columns.get(&2),
            Some(&Value::Bytes(b"newer-by-HLC".to_vec())),
            "PK lookup must resolve to the HLC-newer winner"
        );
        // 2. Bitmap membership: name="newer-by-HLC" must contain rid=7
        //    and name="older-by-HLC" must NOT (the older version was
        //    suppressed by the global merge before indexing).
        let query_newer = Query::new().and(Condition::BitmapEq {
            column_id: 2,
            value: b"newer-by-HLC".to_vec(),
        });
        let rows_newer = table.query(&query_newer).expect("bitmap eq newer");
        let rids_newer: Vec<u64> = rows_newer.iter().map(|r| r.row_id.0).collect();
        assert!(
            rids_newer.contains(&7),
            "bitmap must include the HLC-newer value (got {rids_newer:?})"
        );
        let query_older = Query::new().and(Condition::BitmapEq {
            column_id: 2,
            value: b"older-by-HLC".to_vec(),
        });
        let rows_older = table.query(&query_older).expect("bitmap eq older");
        let rids_older: Vec<u64> = rows_older.iter().map(|r| r.row_id.0).collect();
        assert!(
            !rids_older.contains(&7),
            "bitmap must NOT include the HLC-older value (got {rids_older:?})"
        );
    }

    #[test]
    fn version_stamp_is_newer_than_matches_snapshot_rule() {
        // Unit test for the new VersionStamp helper: HLC-newer wins despite
        // a smaller epoch; both-unstamped falls back to epoch.
        let early = hlc(100);
        let late = hlc(200);
        let newer = VersionStamp {
            epoch: Epoch(9),
            commit_ts: Some(late),
        };
        let older = VersionStamp {
            epoch: Epoch(50),
            commit_ts: Some(early),
        };
        assert!(newer.is_newer_than(older));
        assert!(!older.is_newer_than(newer));
        let a = VersionStamp {
            epoch: Epoch(5),
            commit_ts: None,
        };
        let b = VersionStamp {
            epoch: Epoch(4),
            commit_ts: None,
        };
        assert!(a.is_newer_than(b));
    }
}

// =========================================================================
// `rebuild_indexes` determinism. The graph-backed ANN backends (HNSW,
// DiskANN) and the PQ/IVF trainers are insertion-order sensitive, so the
// rebuild must feed them in a canonical order. Draining the winner
// `HashMap` directly made every process build a different graph — and get
// a different recall — from identical table state, which is what made the
// churn nightly fail non-reproducibly on `ann_hnsw_binary_sign`.
// The tests live inside this module to reach the private `ann` field.
// =========================================================================

#[cfg(test)]
mod rebuild_indexes_determinism_tests {
    use super::*;
    use crate::memtable::Value;
    use crate::schema::{AnnOptions, IndexOptions, TypeId};
    use tempfile::tempdir;

    fn binary_sign_hnsw_schema() -> Schema {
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
                    name: "embedding".into(),
                    ty: TypeId::Embedding { dim: 8 },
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
                    ann: Some(AnnOptions::default()),
                    ..IndexOptions::default()
                },
            }],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    /// Deterministic sign-pattern embeddings: `pk` selects one of the 256
    /// 8-bit signatures and `salt` flips one bit, so re-puts of the same
    /// primary key carry a different vector (stale nodes in the graph).
    fn embedding(pk: i64, salt: u8) -> Vec<f32> {
        (0..8)
            .map(|bit| {
                let set = ((pk as u8) ^ salt) & (1 << bit) != 0;
                if set {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect()
    }

    #[test]
    fn embedding_pages_are_reused_across_readers_and_isolated_by_run() {
        let dir = tempdir().unwrap();
        let db = crate::Database::create(dir.path()).unwrap();
        db.create_table("t", binary_sign_hnsw_schema()).unwrap();
        let handle = db.table("t").unwrap();
        let mut table = handle.lock();
        for salt in [0, 1] {
            let value = Value::Embedding(embedding(1, salt));
            table
                .put(vec![(1, Value::Int64(1)), (2, value.clone())])
                .unwrap();
            table.commit().unwrap();
            table.force_flush().unwrap();
            let run = table.run_refs.last().unwrap().run_id;
            table.embedding_pages.reset_stats();
            for _ in 0..2 {
                let mut reader = table.open_reader(run).unwrap();
                let (positions, _) = reader
                    .visible_positions_with_rids_at(table.snapshot())
                    .unwrap();
                assert_eq!(positions.len(), 1);
                assert_eq!(
                    reader
                        .materialize_batch_columns(&positions, Some(&[2]))
                        .unwrap()[0]
                        .columns[&2],
                    value
                );
            }
            assert!(table.embedding_pages.stats().hits > 0);
            assert!(table.embedding_pages.used_bytes() <= EMBEDDING_CACHE_CAPACITY);
        }
    }

    #[test]
    fn rebuild_indexes_yields_identical_ann_checkpoint_for_identical_state() {
        let dir = tempdir().unwrap();
        let db = crate::Database::create(dir.path()).unwrap();
        db.create_table("t", binary_sign_hnsw_schema()).unwrap();
        let handle = db.table("t").unwrap();
        let mut table = handle.lock();

        // Spread the rows across a durable run and the memtable, and re-put
        // some primary keys so the rebuild folds multiple versions per rid.
        for pk in 1..=400_i64 {
            table
                .put(vec![
                    (1, Value::Int64(pk)),
                    (2, Value::Embedding(embedding(pk, 0))),
                ])
                .expect("put");
        }
        table.commit().expect("commit");
        table.force_flush().expect("flush");
        for pk in 1..=200_i64 {
            table
                .put(vec![
                    (1, Value::Int64(pk)),
                    (2, Value::Embedding(embedding(pk, 0x5a))),
                ])
                .expect("re-put");
        }
        table.commit().expect("commit");

        table.rebuild_indexes().expect("first rebuild");
        let first = table.ann[&2].freeze();
        table.rebuild_indexes().expect("second rebuild");
        let second = table.ann[&2].freeze();

        // 600 rows means a coincidentally canonical HashMap order is
        // impossible; any difference is the iteration order leaking into
        // the graph.
        assert!(
            !first.is_empty(),
            "ANN checkpoint must be populated after rebuild"
        );
        assert_eq!(
            first, second,
            "rebuild_indexes must index winners in a canonical order so the \
             ANN graph is reproducible for identical table state"
        );
    }

    #[test]
    fn single_retriever_sparse_fast_path_matches_generic_reference() {
        use crate::query::{
            Condition, Fusion, NamedRetriever, Query, Retriever, SearchAfter, SearchRequest,
        };
        use crate::schema::{ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema};
        use crate::security::{ColumnMask, MaskStrategy, PolicyCommand, RowPolicy, SecurityExpr};

        let dir = tempdir().unwrap();
        let db = crate::Database::create(dir.path()).unwrap();
        let schema = Schema {
            schema_id: 0,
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
                    name: "bucket".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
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
                ColumnDef {
                    id: 4,
                    name: "secret".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 5,
                    name: "ts".into(),
                    ty: TypeId::TimestampNanos,
                    flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![
                IndexDef {
                    name: "idx_bucket".into(),
                    column_id: 2,
                    kind: IndexKind::Bitmap,
                    predicate: None,
                    options: IndexOptions::default(),
                },
                IndexDef {
                    name: "idx_sparse".into(),
                    column_id: 3,
                    kind: IndexKind::Sparse,
                    predicate: None,
                    options: IndexOptions::default(),
                },
            ],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        };
        db.create_table("docs", schema).unwrap();
        let handle = db.table("docs").unwrap();

        let enc_sparse = |terms: &[(u32, f32)]| bincode::serialize(&terms.to_vec()).unwrap();
        let now_ns = unix_nanos_now();

        // Populate across 2 flushed runs + live memtable overlay + deletes + nulls + TTL.
        {
            let mut t = handle.lock();
            for i in 0..60i64 {
                let mut terms = vec![(1, 1.0), (2, ((i % 7) as f32) * 0.5)];
                if i % 3 == 0 {
                    terms.push((3, 2.5));
                }
                if i % 11 == 0 {
                    terms.push((4, -1.0)); // negative weight
                }
                t.put(vec![
                    (1, Value::Int64(i)),
                    (2, Value::Int64(i % 10)),
                    (3, Value::Bytes(enc_sparse(&terms))),
                    (
                        4,
                        if i % 9 == 0 {
                            Value::Null
                        } else {
                            Value::Bytes(format!("sec_{i}").into_bytes())
                        },
                    ),
                    (
                        5,
                        Value::Int64(if i % 13 == 0 {
                            now_ns - 10_000_000_000 // expired under 1s TTL
                        } else {
                            now_ns + 60_000_000_000
                        }),
                    ),
                ])
                .unwrap();
            }
            t.commit().unwrap();
            t.force_flush().unwrap();

            // Second run with updates + new rows.
            for i in 60..90i64 {
                let terms = vec![(1, 1.0), (2, ((i % 5) as f32) * 0.75), (3, 1.0)];
                t.put(vec![
                    (1, Value::Int64(i)),
                    (2, Value::Int64(i % 10)),
                    (3, Value::Bytes(enc_sparse(&terms))),
                    (4, Value::Bytes(format!("sec_{i}").into_bytes())),
                    (5, Value::Int64(now_ns + 60_000_000_000)),
                ])
                .unwrap();
            }
            // Delete several rows in run 2.
            for rid in [1u64, 5, 10, 15, 20] {
                t.delete(RowId(rid)).unwrap();
            }
            t.commit().unwrap();
            t.force_flush().unwrap();

            // Live memtable overlay rows + one replacement.
            t.put(vec![
                (1, Value::Int64(95)),
                (2, Value::Int64(0)),
                (3, Value::Bytes(enc_sparse(&[(1, 3.0), (2, 2.0)]))),
                (4, Value::Bytes(b"sec_overlay".to_vec())),
                (5, Value::Int64(now_ns + 60_000_000_000)),
            ])
            .unwrap();
            t.commit().unwrap();
        }

        let assert_parity = |table: &mut Table,
                             req: &SearchRequest,
                             snap: Snapshot,
                             after: Option<SearchAfter>,
                             label: &str| {
            let (fast, fast_trace) = crate::trace::QueryTrace::capture(|| {
                table.search_at_with_filters_and_context(req, snap, None, None, None, after)
            });
            let (generic, generic_trace) = crate::trace::QueryTrace::capture(|| {
                with_forced_generic_search_path(|| {
                    table.search_at_with_filters_and_context(req, snap, None, None, None, after)
                })
            });
            let fast = fast.unwrap_or_else(|e| panic!("{label}: fast failed: {e}"));
            let generic = generic.unwrap_or_else(|e| panic!("{label}: generic failed: {e}"));
            assert_eq!(
                fast_trace.single_retriever_fast_path,
                !label.ends_with("_999"),
                "{label}: single_retriever_fast_path mismatch"
            );
            assert!(
                !generic_trace.single_retriever_fast_path,
                "{label}: generic unexpectedly took fast path"
            );
            assert_eq!(fast.len(), generic.len(), "{label}: hit count mismatch");
            for (i, (a, b)) in fast.iter().zip(generic.iter()).enumerate() {
                assert_eq!(a.row_id, b.row_id, "{label}[{i}]: row_id");
                assert_eq!(a.cells, b.cells, "{label}[{i}]: cells");
                assert_eq!(
                    a.fused_score.to_bits(),
                    b.fused_score.to_bits(),
                    "{label}[{i}]: fused_score"
                );
                assert_eq!(
                    a.final_score.to_bits(),
                    b.final_score.to_bits(),
                    "{label}[{i}]: final_score"
                );
                assert_eq!(a.final_rank, b.final_rank, "{label}[{i}]: final_rank");
                assert_eq!(
                    a.components.len(),
                    b.components.len(),
                    "{label}[{i}]: components len"
                );
                for (ca, cb) in a.components.iter().zip(b.components.iter()) {
                    assert_eq!(ca.retriever_name, cb.retriever_name);
                    assert_eq!(ca.rank, cb.rank);
                    assert_eq!(ca.contribution.to_bits(), cb.contribution.to_bits());
                }
            }
            (fast, fast_trace)
        };

        {
            let mut t = handle.lock();
            let snap = t.snapshot();
            // 1. Unfiltered, k=1, 10, 100, duplicate query tokens, missing token, various projections.
            for k in [1usize, 10, 100] {
                for (proj_name, proj) in [
                    ("id_only", Some(vec![1])),
                    ("empty", Some(vec![])),
                    ("reordered", Some(vec![4, 1])),
                    ("duplicate", Some(vec![1, 4, 1])),
                    ("full", None),
                ] {
                    let req = SearchRequest {
                        must: vec![],
                        retrievers: vec![NamedRetriever {
                            name: "sp".into(),
                            weight: 1.0,
                            retriever: Retriever::Sparse {
                                column_id: 3,
                                query: vec![(1, 1.0), (2, 1.0), (2, 0.5), (4, 1.0), (999, 5.0)],
                                k,
                            },
                        }],
                        fusion: Fusion::ReciprocalRank { constant: 60 },
                        rerank: None,
                        limit: k.min(25),
                        projection: proj,
                    };
                    let (_, trace) =
                        assert_parity(&mut t, &req, snap, None, &format!("k={k}_{proj_name}"));
                    assert_eq!(trace.sparse_scoring_passes, 1);
                }
            }

            // 2. Selective hard filters forcing multi-step widening — MUST still score postings ONCE!
            for bucket in [0i64, 7, 999] {
                let req = SearchRequest {
                    must: vec![Condition::BitmapEq {
                        column_id: 2,
                        value: Value::Int64(bucket).encode_key(),
                    }],
                    retrievers: vec![NamedRetriever {
                        name: "sp".into(),
                        weight: 1.5,
                        retriever: Retriever::Sparse {
                            column_id: 3,
                            query: vec![(1, 1.0), (2, 1.0), (3, 1.0)],
                            k: 8,
                        },
                    }],
                    fusion: Fusion::ReciprocalRank { constant: 60 },
                    rerank: None,
                    limit: 8,
                    projection: Some(vec![1, 2]),
                };
                let (_, trace) =
                    assert_parity(&mut t, &req, snap, None, &format!("filter_bucket_{bucket}"));
                if bucket != 999 {
                    assert_eq!(
                        trace.sparse_scoring_passes, 1,
                        "widening must not rescan postings"
                    );
                }
            }

            // 3. Zero retriever weight & floating-point tie-breaking (tiny weight / huge constant).
            let zero_req = SearchRequest {
                must: vec![],
                retrievers: vec![NamedRetriever {
                    name: "sp".into(),
                    weight: 0.0,
                    retriever: Retriever::Sparse {
                        column_id: 3,
                        query: vec![(1, 1.0)],
                        k: 10,
                    },
                }],
                fusion: Fusion::ReciprocalRank { constant: 60 },
                rerank: None,
                limit: 10,
                projection: Some(vec![1]),
            };
            let (zero_hits, _) = assert_parity(&mut t, &zero_req, snap, None, "zero_weight");
            assert!(zero_hits.is_empty());

            // 4. Cursor pagination (`search_after`) across 3 pages.
            let page_req = SearchRequest {
                must: vec![],
                retrievers: vec![NamedRetriever {
                    name: "sp".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 3,
                        query: vec![(1, 1.0), (2, 1.0)],
                        k: 30,
                    },
                }],
                fusion: Fusion::ReciprocalRank { constant: 60 },
                rerank: None,
                limit: 5,
                projection: Some(vec![1, 4]),
            };
            let (p1, _) = assert_parity(&mut t, &page_req, snap, None, "page1");
            assert_eq!(p1.len(), 5);
            let after1 = SearchAfter {
                final_score: p1.last().unwrap().final_score,
                row_id: p1.last().unwrap().row_id,
                returned_count: 5,
            };
            let (p2, _) = assert_parity(&mut t, &page_req, snap, Some(after1), "page2");
            assert_eq!(p2.len(), 5);
            assert_ne!(p1[0].row_id, p2[0].row_id);

            // 5. TTL expiration enforcement matches generic path.
            t.set_ttl("ts", 1_000_000_000).unwrap();
            let ttl_req = SearchRequest {
                must: vec![],
                retrievers: vec![NamedRetriever {
                    name: "sp".into(),
                    weight: 1.0,
                    retriever: Retriever::Sparse {
                        column_id: 3,
                        query: vec![(1, 1.0), (3, 1.0)],
                        k: 20,
                    },
                }],
                fusion: Fusion::ReciprocalRank { constant: 60 },
                rerank: None,
                limit: 20,
                projection: Some(vec![1]),
            };
            let (ttl_hits, _) = assert_parity(&mut t, &ttl_req, snap, None, "ttl_active");
            for hit in &ttl_hits {
                let Some((_, Value::Int64(id))) = hit.cells.first() else {
                    panic!("expected id cell");
                };
                assert!(id % 13 != 0 || *id >= 60, "expired row {id} leaked");
            }
            t.clear_ttl().unwrap();
        }

        // 6. Database-level RLS + column mask + duplicate projection column masking!
        db.enable_auth("admin", "admin-pw").unwrap();
        db.create_user("alice", "alice-pw").unwrap();
        db.create_role("reader").unwrap();
        db.grant_permission(
            "reader",
            crate::auth::Permission::Select {
                table: "docs".into(),
            },
        )
        .unwrap();
        db.grant_role("alice", "reader").unwrap();
        db.set_security_catalog(crate::security::SecurityCatalog {
            rls_tables: vec!["docs".into()],
            policies: vec![RowPolicy {
                name: "bucket_zero".into(),
                table: "docs".into(),
                command: PolicyCommand::Select,
                subjects: vec!["reader".into()],
                permissive: true,
                using: Some(SecurityExpr::ColumnEqValue {
                    column: 2,
                    value: Value::Int64(0),
                }),
                with_check: None,
            }],
            masks: vec![ColumnMask {
                name: "mask_secret".into(),
                table: "docs".into(),
                column: 4,
                strategy: MaskStrategy::Redact {
                    replacement: "***".into(),
                },
                exempt_subjects: vec![],
            }],
        })
        .unwrap();

        let alice = db
            .authenticate_principal("alice", "alice-pw")
            .unwrap()
            .expect("alice principal");
        // Policy column (2) is NOT in projection [1, 4, 4] (duplicate masked column 4!).
        let rls_req = SearchRequest {
            must: vec![],
            retrievers: vec![NamedRetriever {
                name: "sp".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 3,
                    query: vec![(1, 1.0), (2, 1.0)],
                    k: 10,
                },
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            limit: 10,
            projection: Some(vec![1, 4, 4]),
        };
        let rls_hits = db
            .search_for_principal_with_context("docs", &rls_req, Some(&alice), None)
            .unwrap();
        assert!(
            !rls_hits.is_empty(),
            "RLS should admit bucket==0 rows even when col 2 is unprojected"
        );
        let mut checked_non_null_mask = 0usize;
        for hit in &rls_hits {
            let Value::Int64(id) = hit.cells[0].1 else {
                panic!("expected id");
            };
            assert!(id % 10 == 0 || id == 95, "RLS leaked row {id}");
            if id == 0 {
                // Row 0 had Value::Null in column 4; projected NULL cells are
                // preserved explicitly and MaskStrategy::Redact keeps NULL as NULL.
                assert_eq!(hit.cells.len(), 3);
                assert_eq!(hit.cells[1], (4, Value::Null));
                assert_eq!(hit.cells[2], (4, Value::Null));
            } else {
                // BOTH occurrences of duplicate masked column 4 must be redacted!
                assert_eq!(hit.cells.len(), 3);
                assert_eq!(hit.cells[1].0, 4);
                assert_eq!(hit.cells[2].0, 4);
                assert_eq!(hit.cells[1].1, Value::Bytes(b"***".to_vec()));
                assert_eq!(hit.cells[2].1, Value::Bytes(b"***".to_vec()));
                checked_non_null_mask += 1;
            }
        }
        assert!(checked_non_null_mask > 0);

        // Boolean projected query respects RLS + masks + projection without leaking unprojected columns.
        drop(handle);
        drop(db);
        let alice_db =
            crate::Database::open_with_credentials(dir.path(), "alice", "alice-pw").unwrap();
        let q = Query::new().and(Condition::SparseMatch {
            column_id: 3,
            query: vec![(1, 1.0), (2, 1.0)],
            k: 20,
        });
        let q_rows = alice_db
            .query_for_current_principal("docs", &q, Some(&[1, 4]))
            .unwrap();
        assert!(!q_rows.is_empty());
        for row in &q_rows {
            assert!(row.columns.contains_key(&1));
            assert!(!row.columns.contains_key(&2));
            assert!(!row.columns.contains_key(&3));
            let Some(&Value::Int64(id)) = row.columns.get(&1) else {
                panic!("expected id");
            };
            assert!(id % 10 == 0 || id == 95, "Boolean RLS leaked row {id}");
            if id != 0 {
                assert_eq!(row.columns.get(&4), Some(&Value::Bytes(b"***".to_vec())));
            }
        }
    }

    #[test]
    fn single_run_clean_head_hlc_and_range_scan_respect_snapshot_and_overlay() {
        use crate::query::{Condition, Query};
        let dir = tempdir().unwrap();
        let db = crate::Database::create(dir.path()).unwrap();
        let schema = Schema {
            schema_id: 0,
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
                    name: "tenant".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 3,
                    name: "ts".into(),
                    ty: TypeId::TimestampNanos,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 4,
                    name: "vec".into(),
                    ty: TypeId::Embedding { dim: 64 },
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![
                IndexDef {
                    name: "idx_tenant".into(),
                    column_id: 2,
                    kind: IndexKind::Bitmap,
                    predicate: None,
                    options: IndexOptions::default(),
                },
                IndexDef {
                    name: "idx_ts".into(),
                    column_id: 3,
                    kind: IndexKind::LearnedRange,
                    predicate: None,
                    options: IndexOptions::default(),
                },
                IndexDef {
                    name: "idx_vec".into(),
                    column_id: 4,
                    kind: IndexKind::Ann,
                    predicate: None,
                    options: IndexOptions {
                        ann: Some(AnnOptions::default()),
                        ..IndexOptions::default()
                    },
                },
            ],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        };
        db.create_table("items", schema).unwrap();
        db.set_history_retention_epochs(10).unwrap();

        let snap_before_flush = db.visible_snapshot();
        let mut rid70 = RowId(0);
        {
            let h = db.table("items").unwrap();
            let mut t = h.lock();
            for i in 1..=200i64 {
                let mut v = vec![0.0f32; 64];
                v[(i as usize) % 64] = 1.0;
                v[((i as usize) * 7) % 64] += 0.25;
                let rid = t
                    .put(vec![
                        (1, Value::Int64(i)),
                        (2, Value::Int64(1)),
                        (3, Value::Int64(i * 10)),
                        (4, Value::Embedding(v)),
                    ])
                    .unwrap();
                if i == 70 {
                    rid70 = rid;
                }
            }
            t.commit().unwrap();
            t.force_flush().unwrap();
        }
        let snap_after_flush = db.visible_snapshot();

        // Historical snapshot BEFORE flush must see 0 rows (single_run_clean_head MUST reject it).
        let q = Query::new()
            .and(Condition::BitmapEq {
                column_id: 2,
                value: 1i64.to_be_bytes().to_vec(),
            })
            .and(Condition::Range {
                column_id: 3,
                lo: 500,
                hi: 1000,
            });
        let rows_before = db
            .query_for_current_principal_at_snapshot("items", &q, Some(&[1, 3]), snap_before_flush)
            .unwrap();
        assert!(rows_before.is_empty());

        // Snapshot AFTER flush sees exact range 50..=100 (51 rows) via single-run clean head.
        let rows_after = db
            .query_for_current_principal_at_snapshot("items", &q, Some(&[1, 3]), snap_after_flush)
            .unwrap();
        assert_eq!(rows_after.len(), 51);

        // Now add an overlay update (move id=60 out of range) AND an overlay delete (id=70).
        {
            let h = db.table("items").unwrap();
            let mut t = h.lock();
            let mut v = vec![0.0f32; 64];
            v[0] = 1.0;
            t.put(vec![
                (1, Value::Int64(60)),
                (2, Value::Int64(1)),
                (3, Value::Int64(99999)),
                (4, Value::Embedding(v)),
            ])
            .unwrap();
            t.delete(rid70).unwrap();
            t.commit().unwrap();
        }
        let snap_after_overlay = db.visible_snapshot();

        // Old snapshot STILL sees all 51 rows; new snapshot sees 49 rows (60 moved, 70 deleted).
        let rows_old = db
            .query_for_current_principal_at_snapshot("items", &q, Some(&[1, 3]), snap_after_flush)
            .unwrap();
        assert_eq!(rows_old.len(), 51);
        let rows_new = db
            .query_for_current_principal_at_snapshot("items", &q, Some(&[1, 3]), snap_after_overlay)
            .unwrap();
        assert_eq!(rows_new.len(), 49);
        assert!(!rows_new
            .iter()
            .any(|r| matches!(r.columns.get(&1), Some(Value::Int64(60 | 70)))));
    }
}
