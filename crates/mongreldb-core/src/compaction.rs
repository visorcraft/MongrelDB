//! Tiered compaction (Phase 5) with snapshot retention.
//!
//! Merges all sorted runs into one, dropping superseded versions and tombstones
//! — but preserving the version each pinned read snapshot still needs. Identical
//! re-encoded pages reuse their content hash, so the page cache keeps hitting.
//!
//! # HLC visibility (P0.5-T3)
//!
//! When versions carry `commit_ts`, newest-version selection uses
//! [`crate::epoch::Snapshot::version_is_newer`] so HLC order wins over local
//! epoch order. Physical reclamation still consults the epoch GC floor
//! ([`Table::min_active_snapshot`]) until every pin source projects a durable
//! HLC (`GcFloor` is diagnostic until that cutover). Sorted-run materialisation
//! currently drops `commit_ts` (no system column yet), so run-resident versions
//! are retained under epoch rules only after spill.

use crate::engine::{CheckpointOptions, RunCompression, Table};
use crate::epoch::{Epoch, MaintenanceReceipt, Snapshot};
use crate::manifest::RunRef;
use crate::memtable::Row;
use crate::sorted_run::RunWriter;
use crate::{ExecutionControl, MongrelError, Result};
use std::collections::HashMap;
use std::path::Path;

impl Table {
    /// Background-compaction run-count threshold (§5.9). When a table accumulates
    /// at least this many sorted runs, every multi-run query pays decode work
    /// proportional to the run count; `maybe_compact` collapses them back to one.
    /// Conservative so a steady write stream doesn't compact too eagerly.
    pub const AUTO_COMPACT_RUN_THRESHOLD: usize = 8;

    /// Maximum number of L0 runs permitted to overlap one another before
    /// compaction is forced (TODO §1.2 closure gate). L0 is the mutable-run
    /// spill tier — every flush that exceeds the mutable-run spill threshold
    /// produces a fresh L0 run, and once their row-id ranges start to pile up
    /// the read path pays decode work proportional to the overlap. Compaction
    /// collapses every L0 (and any L1+ disjoint from the result) into a single
    /// L1 run with a disjoint range.
    pub const MAX_L0_OVERLAPPING_RUNS: usize = 64;

    /// Whether this table would benefit from compaction right now — the
    /// query-cost signal for §5.9. Pure run-count topology (no per-query
    /// bookkeeping): once runs have accumulated past the threshold, scans and
    /// pushdown queries are paying multi-run fallback cost, so compaction is
    /// worthwhile. A daemon (or any long-lived holder) polls this.
    pub fn should_compact(&self) -> bool {
        if self.run_refs().len() >= Self::AUTO_COMPACT_RUN_THRESHOLD {
            return true;
        }
        // Force-compact before the L0 overlap cap is exceeded. Reading the
        // count is O(runs) and cheaper than a TTL scan, so it can run on every
        // `should_compact` poll without bookkeeping.
        if self.l0_run_count() >= Self::MAX_L0_OVERLAPPING_RUNS {
            return true;
        }
        self.ttl().is_some()
            && !self.run_refs().is_empty()
            && self.has_expired_run_rows().unwrap_or(false)
    }

    /// Number of run-refs currently at L0 (mutable-run spill tier).
    pub fn l0_run_count(&self) -> usize {
        self.run_refs().iter().filter(|rr| rr.level == 0).count()
    }

    /// `true` when `candidate` (min_row_id, max_row_id) overlaps any L1+ run
    /// still alive after `retire` is removed. L1+ runs must stay disjoint so
    /// the read path can binary-search the level and only open the single
    /// covering run. `retire` is the set of run-ids this compaction is about
    /// to supersede — the freshly merged L1 will replace them, so a
    /// self-overlap against them is expected and ignored.
    fn l1_range_overlaps(
        &self,
        min_row_id: u64,
        max_row_id: u64,
        retire: &std::collections::HashSet<u128>,
    ) -> bool {
        if min_row_id > max_row_id {
            return false;
        }
        for rr in self.run_refs() {
            if rr.level < 1 || retire.contains(&rr.run_id) {
                continue;
            }
            if let Some((lo, hi)) = self.run_row_id_range(rr.run_id) {
                // Two closed intervals [a, b] and [c, d] overlap iff a <= d
                // and c <= b. Empty existing ranges (row_count == 0) trivially
                // do not overlap.
                if rr.row_count == 0 {
                    continue;
                }
                if min_row_id <= hi && lo <= max_row_id {
                    return true;
                }
            }
        }
        false
    }

    fn has_expired_run_rows(&self) -> Result<bool> {
        self.has_expired_run_rows_inner(None)
    }

    fn has_expired_run_rows_inner(&self, control: Option<&ExecutionControl>) -> Result<bool> {
        let now_nanos = crate::engine::unix_nanos_now();
        for (run_index, run) in self.run_refs().iter().enumerate() {
            if run_index % 256 == 0 {
                if let Some(control) = control {
                    control.checkpoint()?;
                }
            }
            let mut reader = self.open_reader(run.run_id)?;
            for (row_index, row) in reader.all_rows()?.iter().enumerate() {
                if row_index % 256 == 0 {
                    if let Some(control) = control {
                        control.checkpoint()?;
                    }
                }
                if self.row_expired_at(row, now_nanos) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Compaction as a query optimization (§5.9): if [`should_compact`] reports
    /// that runs have accumulated past the cost threshold, run [`compact`] and
    /// return `true`; otherwise no-op and return `false`. Safe to call
    /// periodically from a background task — [`compact`] is itself a no-op below
    /// two runs and honors snapshot retention. Returns whether a compaction ran.
    pub fn maybe_compact(&mut self) -> Result<bool> {
        if !self.should_compact() {
            return Ok(false);
        }
        self.compact()?;
        Ok(true)
    }

    /// Merge all runs into a single level-1 run, dropping superseded versions
    /// and tombstones — **but preserving** the version each pinned snapshot
    /// still needs. No-op if there are fewer than two runs, unless a one-run
    /// TTL table has expired payloads to reclaim.
    pub fn compact(&mut self) -> Result<()> {
        self.compact_with_options(CheckpointOptions::default())
    }

    /// Merge all runs into a single level-1 run using the operation-scoped
    /// compression policy in `options`.
    pub fn compact_with_options(&mut self, options: CheckpointOptions) -> Result<()> {
        let control = ExecutionControl::new(None);
        self.compact_controlled_with_receipt_and_options(&control, options, 0, || true)
            .map(|_| ())
    }

    /// Called only after the strict checkpoint flush has drained both overlays.
    ///
    /// An append-only table — one physical row per live row, no TTL, default
    /// compression — keeps every flushed run. Merging would decode every
    /// stored payload and, when a non-bitmap index or a reader pin blocked
    /// `indexes_complete` reuse, rebuild every index from those payloads. Each
    /// later checkpoint then costs proportional to all data ever written.
    /// Runs stay put until the L0 overlap cap. Tombstones, superseded
    /// versions, TTL expiry, a non-default compression policy, or that cap
    /// still merge.
    pub(crate) fn compact_for_checkpoint(&mut self, options: CheckpointOptions) -> Result<()> {
        if self.checkpoint_can_keep_runs(options) {
            return Ok(());
        }
        self.compact_with_options(options)
    }

    fn checkpoint_can_keep_runs(&self, options: CheckpointOptions) -> bool {
        if options.compression != RunCompression::Default || self.ttl().is_some() {
            return false;
        }
        if self.run_refs().len() >= Self::MAX_L0_OVERLAPPING_RUNS {
            return false;
        }
        let mut physical = 0u64;
        for run in self.run_refs() {
            physical = match physical.checked_add(run.row_count) {
                Some(sum) => sum,
                None => return false,
            };
        }
        // A tombstone or an older version makes the physical row count
        // diverge from the live row count. Those have to be merged so
        // retention and index membership stay exact.
        physical == self.live_count
    }

    /// Build replacement output cooperatively. Live state is unchanged until
    /// `before_publish` succeeds. No cancellation checkpoint runs after that
    /// manifest-publication boundary.
    #[doc(hidden)]
    pub fn compact_controlled<F>(
        &mut self,
        control: &ExecutionControl,
        before_publish: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> bool,
    {
        self.compact_controlled_with_receipt(control, before_publish)
            .map(|(changed, _)| changed)
    }

    /// Build replacement output cooperatively and return the exact table
    /// snapshot used by the compaction. No receipt is returned for a no-op.
    #[doc(hidden)]
    pub fn compact_controlled_with_receipt<F>(
        &mut self,
        control: &ExecutionControl,
        before_publish: F,
    ) -> Result<(bool, Option<MaintenanceReceipt>)>
    where
        F: FnOnce() -> bool,
    {
        self.compact_controlled_with_receipt_and_options(
            control,
            CheckpointOptions::default(),
            0,
            before_publish,
        )
    }

    fn compact_controlled_with_receipt_and_options<F>(
        &mut self,
        control: &ExecutionControl,
        options: CheckpointOptions,
        first_run: usize,
        before_publish: F,
    ) -> Result<(bool, Option<MaintenanceReceipt>)>
    where
        F: FnOnce() -> bool,
    {
        let _table_dir_pin = self.pin_active_mounted_table()?;
        let compression = options
            .compression
            .resolve_for_compaction(self.compaction_zstd_level())?;
        control.checkpoint()?;
        let maintenance_epoch = self.current_epoch();
        // The merge below makes every mutable-run row durable in the
        // replacement run, and publishing advances the WAL replay gate
        // (`flushed_epoch`) to `maintenance_epoch` so replay does not
        // re-apply (and double-index) those rows. The gate is a single epoch,
        // so both steps are only safe once every committed row is inside the
        // merge input. When no mutations are pending, every memtable row is
        // committed: drain them into the mutable run so the input is complete
        // (a committed row's stamp never exceeds the visible watermark).
        // When mutations ARE pending, committed and uncommitted rows may
        // interleave in the memtable — on a mounted table the shared epoch
        // authority can advance past a pending row's stamp — so the merge
        // must exclude both in-memory tiers and the gate must stay put:
        // nothing beyond it may become run-resident.
        let pending_uncommitted = self.has_pending_mutations();
        if !pending_uncommitted {
            self.drain_committed_memtable_rows(maintenance_epoch);
        }
        let reclaim_ttl = self.ttl().is_some() && self.has_expired_run_rows_inner(Some(control))?;
        if self.run_refs().len() < 2 && !reclaim_ttl {
            return Ok((false, None));
        }
        let min_active = self.min_active_snapshot();
        let mut retained = self.run_refs().to_vec();
        let old_refs = retained.split_off(first_run);
        // A partial merge can overlap the row-id range of an older L1 run.
        // Keep its output at L0, where overlapping ranges are allowed.
        let level = u8::from(first_run == 0);
        let now_nanos = crate::engine::unix_nanos_now();
        let mutable_rows = if !pending_uncommitted && self.mutable_run_len() > 0 {
            self.snapshot_mutable_run()
        } else {
            Vec::new()
        };

        let mut all: HashMap<u64, Vec<Row>> = HashMap::new();
        let mut scanned = 0_usize;
        for rr in &old_refs {
            control.checkpoint()?;
            let mut reader = self.open_reader(rr.run_id)?;
            for row in reader.all_rows()? {
                if scanned.is_multiple_of(256) {
                    control.checkpoint()?;
                }
                scanned += 1;
                all.entry(row.row_id.0).or_default().push(row);
            }
        }
        for row in mutable_rows {
            if scanned.is_multiple_of(256) {
                control.checkpoint()?;
            }
            scanned += 1;
            all.entry(row.row_id.0).or_default().push(row);
        }

        let mut rows = Vec::new();
        let mut current_live_count = 0u64;
        for (row_index, (_, mut versions)) in all.into_iter().enumerate() {
            if row_index % 256 == 0 {
                control.checkpoint()?;
            }
            // Epoch-ascending for the floor partition in select_keep (physical
            // reclamation is still epoch-gated). Newest-live selection uses HLC
            // via version_is_newer when stamps are present (P0.5-T3).
            versions.sort_by_key(|row| row.committed_epoch);
            let Some(newest) = versions
                .iter()
                .max_by(|a, b| cmp_version_order(a, b))
                .cloned()
            else {
                continue;
            };
            let newest_epoch = newest.committed_epoch;
            if !newest.deleted && !self.row_expired_at(&newest, now_nanos) {
                current_live_count += 1;
            }
            for row in select_keep(&versions, min_active) {
                if self.row_expired_at(&row, now_nanos) {
                    if is_same_version(&row, &newest)
                        && min_active.is_some_and(|epoch| newest_epoch > epoch)
                    {
                        let mut tombstone = row;
                        tombstone.deleted = true;
                        tombstone.columns.clear();
                        rows.push(tombstone);
                    }
                } else {
                    rows.push(row);
                }
            }
        }
        rows.sort_by_key(|row| (row.row_id, row.committed_epoch));
        let replacement_max_ts = rows.iter().filter_map(|r| r.commit_ts).max();

        let mut staged_run = None;
        if !rows.is_empty() {
            // L1+ ranges must remain disjoint after retiring the inputs.
            let retire: std::collections::HashSet<u128> =
                old_refs.iter().map(|rr| rr.run_id).collect();
            let new_min = rows.first().map(|r| r.row_id.0).unwrap_or(0);
            let new_max = rows.last().map(|r| r.row_id.0).unwrap_or(0);
            if level == 1 && self.l1_range_overlaps(new_min, new_max, &retire) {
                return Err(MongrelError::InvalidArgument(format!(
                    "compaction would publish an L1 run overlapping an existing L1+ \
                     range [{new_min}, {new_max}]; wait for prior compactions to retire"
                )));
            }

            let run_id = self.alloc_run_id()?;
            let final_name = format!("r-{run_id}.sr");
            let stage_name = format!(
                "{final_name}.compact-stage-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            );
            let kek = self.kek();
            let mut writer =
                RunWriter::new(self.schema(), run_id as u128, maintenance_epoch, level)
                    .clean(min_active.is_none())
                    .with_compression(compression);
            if let Some(k) = &kek {
                writer = writer.with_encryption(k.as_ref(), self.indexable_column_specs());
            }
            let header = match self.create_run_entry(Path::new(&stage_name))? {
                Some(file) => writer.write_file(file, &rows),
                None => writer.write(self.runs_dir().join(&stage_name), &rows),
            };
            let header = match header {
                Ok(header) => header,
                Err(error) => {
                    let _ = self.remove_run_entry(Path::new(&stage_name));
                    return Err(error);
                }
            };
            staged_run = Some((
                stage_name,
                final_name,
                RunRef {
                    run_id: run_id as u128,
                    level,
                    epoch_created: header.epoch_created,
                    row_count: header.row_count,
                },
            ));
        }

        if let Err(error) = control.checkpoint() {
            if let Some((stage_name, _, _)) = staged_run {
                let _ = self.remove_run_entry(Path::new(&stage_name));
            }
            return Err(error);
        }
        if !before_publish() {
            if let Some((stage_name, _, _)) = staged_run {
                let _ = self.remove_run_entry(Path::new(&stage_name));
            }
            return Err(MongrelError::Cancelled);
        }
        if self.is_detached_mounted() {
            if let Some((stage_name, _, _)) = staged_run {
                let _ = self.remove_run_entry(Path::new(&stage_name));
            }
            return Err(MongrelError::NotFound(format!(
                "table {} was dropped or replaced",
                self.table_id()
            )));
        }

        // Publish the staged file before changing any live topology. A failed
        // rename or directory sync can leave only an unreferenced run file;
        // the old manifest, mutable run, and in-memory refs remain intact.
        let replacement_ref = if let Some((stage_name, final_name, staged_ref)) = staged_run {
            self.publish_run_entry(Path::new(&stage_name), Path::new(&final_name))?;
            Some(staged_ref)
        } else {
            None
        };

        if !pending_uncommitted && self.mutable_run_len() > 0 {
            self.drain_mutable_run();
        }
        self.live_count = current_live_count + retained.iter().map(|r| r.row_count).sum::<u64>();
        if let Some(ref staged) = replacement_ref {
            self.record_run_max_commit_ts(staged.run_id, replacement_max_ts);
        }
        retained.extend(replacement_ref);
        self.set_run_refs(retained);
        for run in &old_refs {
            self.retire_run(run.run_id, maintenance_epoch.0);
        }

        // One live winner per input row proves that no history, tombstone
        // or TTL expiry needs index repair. Pins cannot need a different
        // version in this case, for every index kind: membership is by row
        // id, and no row id was dropped. Rebuilding would rescan every
        // payload column. A dropped or superseded version still rebuilds
        // with pin-aware discovery.
        let preserve_live_indexes =
            self.indexes_complete() && !pending_uncommitted && current_live_count == scanned as u64;
        // The new manifest must explicitly reject the old global-index
        // checkpoint.  Compaction does not advance the data epoch, so leaving
        // the old epoch stamped here could make reopen accept indexes for the
        // superseded runs.
        self.prepare_indexes_for_run_replacement();
        // The published run set includes all committed rows through
        // `maintenance_epoch` unless pending mutations kept the in-memory
        // tiers out of the merge. In that case the gate must stay put.
        // Advance the WAL replay gate past the merged content — before the
        // manifest makes the new topology durable — so reopen does not
        // re-apply and double-index rows that are already run-resident.
        // Read-only replicas never replay a WAL, so there is no gate to move.
        if let Err(error) = (|| {
            if !pending_uncommitted && !self.wal_is_read_only() {
                self.mark_flushed(maintenance_epoch)?;
            }
            if self.is_detached_mounted() {
                return Err(MongrelError::NotFound(format!(
                    "table {} was dropped or replaced",
                    self.table_id()
                )));
            }
            self.persist_manifest(maintenance_epoch)
        })() {
            if matches!(error, MongrelError::NotFound(_)) || self.is_detached_mounted() {
                return Err(MongrelError::NotFound(format!(
                    "table {} was dropped or replaced",
                    self.table_id()
                )));
            }
            self.poison_after_maintenance_publish_failure();
            return Err(MongrelError::CommitOutcomeUnknown {
                epoch: maintenance_epoch.0,
                message: format!("compaction manifest publication failed: {error}"),
            });
        }
        self.clear_result_cache();
        self.bump_data_generation();
        self.reset_historical_deltas_now();

        // The replacement topology is durable.  Index rebuild failures do not
        // make row data uncertain: keep the indexes marked incomplete so the
        // next indexed operation or reopen rebuilds them from the new runs.
        // Learned-range indexes are not maintained incrementally, so refresh
        // them from the replacement run even when the other indexes are kept.
        let reindex = if preserve_live_indexes {
            crate::trace::QueryTrace::record(|trace| {
                if trace.index_rebuild != crate::trace::IndexRebuild::Rebuilt {
                    trace.index_rebuild = crate::trace::IndexRebuild::AlreadyComplete;
                }
            });
            self.rebuild_bm25(None)
                .and_then(|_| self.build_learned_ranges())
        } else {
            self.rebuild_indexes_from_runs()
                .and_then(|_| self.build_learned_ranges())
        };
        if let Err(error) = reindex {
            return Err(MongrelError::DurableCommit {
                epoch: maintenance_epoch.0,
                message: format!("compaction committed but index rebuild failed: {error}"),
            });
        }
        self.finish_indexes_for_run_replacement();
        self.checkpoint_indexes(maintenance_epoch);
        // Issue 4 / spec §8.4 step 5: republish the run-lookup directory so
        // the next open fast-paths point lookups against the post-compaction
        // run set. A directory publish failure is logged but does not poison
        // the compaction — the manifest is already durable, and the next
        // flush will rebuild the directory lazily.
        let _ = mongreldb_fault::inject("compaction.replacement_publication");
        if let Err(error) = self.publish_run_lookup_directory() {
            // Mark the directory incomplete so the read path falls back to
            // range scans until a future publish succeeds.
            self.lookup_metrics
                .directory_incomplete
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.lookup_metrics
                .directory_lookup_fallback
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Best-effort log via the trace shape; tests that arm the fault
            // hook will assert the metric moved.
            let _ = error;
        }
        Ok((
            true,
            Some(MaintenanceReceipt {
                epoch: maintenance_epoch,
            }),
        ))
    }
}

/// Compare two versions for recency: HLC when both stamped, else local epoch.
fn cmp_version_order(a: &Row, b: &Row) -> std::cmp::Ordering {
    if Snapshot::version_is_newer(
        a.committed_epoch,
        a.commit_ts,
        b.committed_epoch,
        b.commit_ts,
    ) {
        std::cmp::Ordering::Greater
    } else if Snapshot::version_is_newer(
        b.committed_epoch,
        b.commit_ts,
        a.committed_epoch,
        a.commit_ts,
    ) {
        std::cmp::Ordering::Less
    } else {
        a.committed_epoch
            .cmp(&b.committed_epoch)
            .then_with(|| a.commit_ts.cmp(&b.commit_ts))
    }
}

fn is_same_version(a: &Row, b: &Row) -> bool {
    a.committed_epoch == b.committed_epoch && a.commit_ts == b.commit_ts
}

/// Versions to keep for one `RowId` given the oldest queryable snapshot. Every
/// transition at or after the floor is retained, plus the boundary version
/// visible at the floor. With no floor, only the current live version remains
/// (chosen by HLC when stamps are present — P0.5-T3 / P0.5-X8).
///
/// `vers` must be sorted ascending by `committed_epoch` (the floor partition
/// is still epoch-based; see module residual). HLC-only pins without epoch
/// projection still report ZERO on [`crate::epoch::GcFloor`] and do not lower
/// this floor.
fn select_keep(vers: &[Row], min_active: Option<Epoch>) -> Vec<Row> {
    let Some(newest) = vers.iter().max_by(|a, b| cmp_version_order(a, b)).cloned() else {
        return Vec::new();
    };
    match min_active {
        None => {
            if newest.deleted {
                Vec::new()
            } else {
                vec![newest]
            }
        }
        Some(min_e) => {
            let recent_start = vers.partition_point(|row| row.committed_epoch < min_e);
            let mut keep = vers[recent_start..].to_vec();
            if recent_start > 0 && keep.first().is_none_or(|row| row.committed_epoch > min_e) {
                let boundary = vers[recent_start - 1].clone();
                if keep.is_empty() && boundary.deleted {
                    return Vec::new();
                }
                keep.insert(0, boundary);
            }
            // Rid-reuse guard: when a rid is tombstoned and then re-allocated to
            // a new pk at the same committed_epoch, both versions sit at that
            // epoch with no way for the sort key to break the tie. If the
            // version chosen as the "boundary" above is a live row while a
            // tombstone sits at the same epoch, the live row would survive into
            // the new run even though the tombstone was the last write to the
            // old pk. Drop the whole rid so the live row cannot leak into a
            // range/hit set — pinned snapshots still see the tombstone as
            // `deleted=true` (the run reader's MVCC pass would too, but only
            // for the older "deleted" column; a rid reuse leaves the same
            // physical rid serving a different row, which `visible_rows` and
            // range scans must reject).
            if keep.len() == 1
                && !keep[0].deleted
                && vers
                    .iter()
                    .any(|r| r.deleted && r.committed_epoch == keep[0].committed_epoch)
            {
                return Vec::new();
            }
            keep
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{ColumnDef, ColumnFlags, Schema, TypeId};
    use crate::{Database, Snapshot, Value};
    use tempfile::tempdir;

    fn schema() -> Schema {
        Schema {
            schema_id: 1,
            columns: vec![ColumnDef {
                id: 1,
                name: "v".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                default_value: None,
                embedding_source: None,
            }],
            indexes: Vec::new(),
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    #[test]
    fn compaction_merges_runs_and_gcs_tombstoned_row() {
        let dir = tempdir().unwrap();
        let mut db = Table::create(dir.path(), schema(), 1).unwrap();
        // Spill every flush to a run (this test exercises run-level merging).
        db.set_mutable_run_spill_bytes(1);
        let mut ids = Vec::new();
        for i in 1..=5i64 {
            ids.push(db.put(vec![(1, Value::Int64(i))]).unwrap());
        }
        db.flush().unwrap();
        db.delete(ids[2]).unwrap();
        db.flush().unwrap();
        db.put(vec![(1, Value::Int64(60))]).unwrap();
        db.flush().unwrap();
        assert_eq!(db.run_count(), 3);

        db.compact().unwrap();
        assert_eq!(db.run_count(), 1);
        let rows = db.visible_rows(db.snapshot()).unwrap();
        let row_ids: Vec<u64> = rows.iter().map(|r| r.row_id.0).collect();
        assert!(!row_ids.contains(&ids[2].0), "tombstoned row must be GC'd");
        assert_eq!(rows.len(), 5);
    }

    #[test]
    fn pinned_snapshot_survives_compaction() {
        let dir = tempdir().unwrap();
        let mut db = Table::create(dir.path(), schema(), 1).unwrap();
        let r = db.put(vec![(1, Value::Int64(1))]).unwrap();
        db.flush().unwrap(); // run 1: live version of r

        // Pin a snapshot that sees the live version.
        let pinned = db.pin_snapshot();
        assert_eq!(
            db.get(r, pinned)
                .and_then(|row| row.columns.get(&1).cloned()),
            Some(Value::Int64(1))
        );

        // Delete r, flush a second run, then compact with the pin still active.
        db.delete(r).unwrap();
        db.commit().unwrap();
        db.flush().unwrap(); // run 2: tombstone for r
        db.compact().unwrap(); // merges run1 + run2

        // Pinned snapshot must still see the live version (retention kept it).
        assert_eq!(
            db.get(r, pinned)
                .and_then(|row| row.columns.get(&1).cloned()),
            Some(Value::Int64(1))
        );
        // Current snapshot sees the tombstone → row is gone.
        assert_eq!(
            db.get(r, db.snapshot())
                .and_then(|row| row.columns.get(&1).cloned()),
            None
        );

        // Release the pin; the next compaction may GC the live version.
        db.unpin_snapshot(pinned);
        db.compact().unwrap();
        assert_eq!(
            db.get(r, db.snapshot())
                .and_then(|row| row.columns.get(&1).cloned()),
            None
        );
    }

    /// Schema with a Sparse secondary index on a bincode-packed
    /// `Vec<(u32, f32)>` Bytes column (the engine's sparse wire format).
    fn sparse_schema() -> Schema {
        Schema {
            schema_id: 1,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "v".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "terms".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![crate::schema::IndexDef {
                name: "terms_sparse".into(),
                column_id: 2,
                kind: crate::schema::IndexKind::Sparse,
                predicate: None,
                options: Default::default(),
            }],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    #[test]
    fn compaction_advances_wal_gate_over_merged_mutable_run_content() {
        // Regression: compaction makes mutable-run content durable in the
        // replacement run; without advancing the WAL replay gate
        // (`flushed_epoch`) to match, the next open replayed those commits and
        // re-indexed rows that were already run-resident — Sparse dot-product
        // scores double-counted (2×) after close+reopen.
        let dir = tempdir().unwrap();
        let mut db = Table::create(dir.path(), sparse_schema(), 1).unwrap();
        let pack = |terms: &[(u32, f32)]| Value::Bytes(bincode::serialize(terms).unwrap());
        // Two spilled runs so compaction really merges.
        db.set_mutable_run_spill_bytes(1);
        db.put(vec![(1, Value::Int64(1)), (2, pack(&[(1, 1.0)]))])
            .unwrap();
        db.commit().unwrap();
        db.flush().unwrap();
        db.put(vec![(1, Value::Int64(2)), (2, pack(&[(1, 0.5)]))])
            .unwrap();
        db.commit().unwrap();
        db.flush().unwrap();
        assert_eq!(db.run_count(), 2);

        // A third committed row that never reaches a sorted run before the
        // compaction: with the watermark raised, `flush` only drains the
        // memtable into the in-memory mutable run.
        db.set_mutable_run_spill_bytes(u64::MAX);
        let rid_c = db
            .put(vec![(1, Value::Int64(3)), (2, pack(&[(1, 2.0)]))])
            .unwrap();
        db.commit().unwrap();
        db.flush().unwrap();
        assert_eq!(db.run_count(), 2, "no spill past the raised watermark");

        // The merge carries rid_c; the WAL gate must cover it afterwards.
        db.compact().unwrap();
        assert_eq!(db.run_count(), 1);
        db.close().unwrap(); // memtable and mutable run are empty: no flush
        let mut db = Table::open(dir.path()).unwrap();

        let hits = db
            .retrieve_at(
                &crate::query::Retriever::Sparse {
                    column_id: 2,
                    query: vec![(1u32, 1.0)],
                    k: 10,
                },
                db.snapshot(),
                None,
            )
            .unwrap();
        let by_rid: std::collections::HashMap<u64, f64> = hits
            .into_iter()
            .map(|h| match h.score {
                crate::query::RetrieverScore::SparseDotProduct(d) => (h.row_id.0, d),
                _ => (h.row_id.0, f64::NAN),
            })
            .collect();
        assert_eq!(by_rid.len(), 3, "each row indexed exactly once: {by_rid:?}");
        assert_eq!(by_rid[&rid_c.0], 2.0, "replayed rid would score 4.0");
    }

    #[test]
    fn controlled_compaction_cancel_before_publish_preserves_live_state() {
        let dir = tempdir().unwrap();
        let mut table = Table::create(dir.path(), schema(), 1).unwrap();
        table.set_mutable_run_spill_bytes(1);
        table.put(vec![(1, Value::Int64(1))]).unwrap();
        table.flush().unwrap();
        table.put(vec![(1, Value::Int64(2))]).unwrap();
        table.flush().unwrap();
        let before_refs: Vec<_> = table
            .run_refs()
            .iter()
            .map(|run| (run.run_id, run.level, run.epoch_created, run.row_count))
            .collect();

        let error = table
            .compact_controlled(&ExecutionControl::new(None), || false)
            .unwrap_err();
        assert!(matches!(error, MongrelError::Cancelled));
        let after_refs: Vec<_> = table
            .run_refs()
            .iter()
            .map(|run| (run.run_id, run.level, run.epoch_created, run.row_count))
            .collect();
        assert_eq!(after_refs, before_refs);
        assert_eq!(table.visible_rows(table.snapshot()).unwrap().len(), 2);
        assert!(std::fs::read_dir(table.runs_dir())
            .unwrap()
            .all(|entry| !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .contains("compact-stage")));
    }

    #[test]
    fn compaction_manifest_failure_poisons_standalone_table_until_reopen() {
        let dir = tempdir().unwrap();
        let mut table = Table::create(dir.path(), schema(), 1).unwrap();
        table.set_mutable_run_spill_bytes(1);
        table.put(vec![(1, Value::Int64(1))]).unwrap();
        table.flush().unwrap();
        table.put(vec![(1, Value::Int64(2))]).unwrap();
        table.flush().unwrap();
        let manifest = dir.path().join(crate::manifest::MANIFEST_FILENAME);
        let saved_manifest = dir.path().join("_mf.saved");
        std::fs::rename(&manifest, &saved_manifest).unwrap();
        std::fs::create_dir(&manifest).unwrap();

        let error = table.compact().unwrap_err();
        assert!(matches!(error, MongrelError::CommitOutcomeUnknown { .. }));
        assert_eq!(table.visible_rows(table.snapshot()).unwrap().len(), 2);
        assert!(table
            .put(vec![(1, Value::Int64(3))])
            .unwrap_err()
            .to_string()
            .contains("reopen required"));

        drop(table);
        std::fs::remove_dir(&manifest).unwrap();
        std::fs::rename(saved_manifest, manifest).unwrap();
        let reopened = Table::open(dir.path()).unwrap();
        assert_eq!(reopened.visible_rows(reopened.snapshot()).unwrap().len(), 2);
    }

    #[test]
    fn compaction_manifest_failure_poisons_mounted_database() {
        let dir = tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        let table_id = db.create_table("items", schema()).unwrap();
        let handle = db.table("items").unwrap();
        {
            let mut table = handle.lock();
            table.set_mutable_run_spill_bytes(1);
            table.put(vec![(1, Value::Int64(1))]).unwrap();
            table.flush().unwrap();
            table.put(vec![(1, Value::Int64(2))]).unwrap();
            table.flush().unwrap();
        }
        let manifest = dir
            .path()
            .join("tables")
            .join(table_id.to_string())
            .join(crate::manifest::MANIFEST_FILENAME);
        let saved_manifest = manifest.with_extension("saved");
        std::fs::rename(&manifest, &saved_manifest).unwrap();
        std::fs::create_dir(&manifest).unwrap();

        let error = handle.lock().compact().unwrap_err();
        assert!(matches!(error, MongrelError::CommitOutcomeUnknown { .. }));
        assert!(db
            .create_table("blocked", schema())
            .unwrap_err()
            .to_string()
            .contains("database poisoned"));
    }

    #[test]
    fn _snapshot_import_used() {
        let _ = Snapshot::at(Epoch(0));
    }

    fn hlc(physical_micros: u64) -> mongreldb_types::hlc::HlcTimestamp {
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros,
            logical: 0,
            node_tiebreaker: 1,
        }
    }

    fn stamped(id: u64, epoch: u64, ts: mongreldb_types::hlc::HlcTimestamp, v: i64) -> Row {
        crate::memtable::Row::new_with_hlc(crate::rowid::RowId(id), Epoch(epoch), ts)
            .with_column(1, Value::Int64(v))
    }

    /// P0.5-X8 (HLC): when versions carry commit_ts, select_keep retains the
    /// HLC-newest live version under no pin — even if that version has a lower
    /// local epoch than an older-HLC rewrite.
    #[test]
    fn select_keep_preserves_hlc_visibility_under_inverted_epoch_order() {
        let early = hlc(100);
        let mid = hlc(150);
        let late = hlc(200);
        // Must be epoch-ascending for the floor partition.
        let mut versions = vec![
            stamped(1, 1, late, 99),  // high HLC, low epoch
            stamped(1, 2, mid, 50),   // mid HLC
            stamped(1, 50, early, 1), // low HLC, high epoch
        ];
        versions.sort_by_key(|row| row.committed_epoch);
        // No pin: only the HLC-newest live version remains (late, epoch 1).
        let kept = select_keep(&versions, None);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].commit_ts, Some(late));
        assert_eq!(kept[0].committed_epoch, Epoch(1));
        assert_eq!(kept[0].columns.get(&1), Some(&Value::Int64(99)));

        // Epoch floor at 2: retain epoch >= 2. Physical floor is still
        // epoch-gated (P0.5-T6 residual); HLC-newest at epoch 1 is not kept
        // when a version exists exactly at the floor.
        let kept = select_keep(&versions, Some(Epoch(2)));
        assert!(kept.iter().any(|r| r.commit_ts == Some(mid)));
        assert!(kept.iter().any(|r| r.commit_ts == Some(early)));
        assert!(!kept.iter().any(|r| r.commit_ts == Some(late)));

        // Floor between versions (epoch 10): recent starts at epoch 50, so the
        // boundary version just below the floor (epoch 2, mid) is retained.
        let kept = select_keep(&versions, Some(Epoch(10)));
        assert!(kept.iter().any(|r| r.commit_ts == Some(early)));
        assert!(
            kept.iter().any(|r| r.commit_ts == Some(mid)),
            "boundary version below floor must be retained"
        );
        assert!(!kept.iter().any(|r| r.commit_ts == Some(late)));
    }

    #[test]
    fn cmp_version_order_prefers_hlc_when_both_stamped() {
        let early = stamped(1, 99, hlc(100), 1);
        let late = stamped(1, 1, hlc(200), 2);
        assert_eq!(cmp_version_order(&early, &late), std::cmp::Ordering::Less);
        assert_eq!(
            cmp_version_order(&late, &early),
            std::cmp::Ordering::Greater
        );
        // Unstamped falls back to epoch.
        let a = crate::memtable::Row::new(crate::rowid::RowId(1), Epoch(1));
        let b = crate::memtable::Row::new(crate::rowid::RowId(1), Epoch(3));
        assert_eq!(cmp_version_order(&a, &b), std::cmp::Ordering::Less);
    }
}
