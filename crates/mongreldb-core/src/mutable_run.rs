//! Mutable run tier — the LSM layer between the Bε-tree memtable and the
//! immutable `.sr` sorted runs (Phase 11.1).
//!
//! A flush drains the live memtable into this in-memory tier instead of
//! immediately writing a new sorted run. The tier is a [`crate::pma::Pma`] keyed
//! by the composite `(RowId, Epoch)` version key, so it stays sorted (the
//! natural order `RunWriter` consumes) and absorbs further flushes in place with
//! amortized `O(log² n)` inserts — exactly the "cache-oblivious mutable sorted
//! run" described in §2. Only once the tier crosses a byte watermark does it
//! spill to an immutable sorted run on disk, coalescing many small flushes into
//! one larger run (fewer runs ⇒ fewer reader merges ⇒ faster scans).
//!
//! MVCC semantics mirror [`crate::memtable::Memtable`]: every version is kept,
//! keyed by `(RowId, Epoch)`. Product visibility prefers HLC via
//! [`crate::epoch::Snapshot::observes_row`] / [`crate::epoch::Snapshot::version_is_newer`]
//! when versions carry `commit_ts` (P0.5-T3). Epoch-only APIs remain for
//! legacy dual-model call sites. The tier is purely in-memory and rebuilds
//! from WAL replay on reopen, so it carries no on-disk state of its own.

use crate::epoch::{Epoch, Snapshot};
use crate::memtable::Row;
use crate::pma::Pma;
use crate::rowid::RowId;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::Arc;

/// Composite version key — identical to the memtable's, so all versions of one
/// `RowId` sort contiguously in ascending-epoch order.
type VersionKey = (RowId, Epoch);

/// The PMA-backed mutable run tier. Holds flushed-but-not-yet-spilled rows in
/// sorted `(RowId, Epoch)` order.
#[derive(Clone)]
struct MutableRunSegment {
    pma: Pma<VersionKey, Row>,
    byte_size: u64,
}

#[derive(Clone)]
pub struct MutableRun {
    frozen: Arc<Vec<Arc<MutableRunSegment>>>,
    active: MutableRunSegment,
    byte_size: u64,
    max_commit_ts: Option<mongreldb_types::hlc::HlcTimestamp>,
}

impl Default for MutableRun {
    fn default() -> Self {
        Self::new()
    }
}

impl MutableRun {
    pub fn new() -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: MutableRunSegment {
                pma: Pma::new(),
                byte_size: 0,
            },
            byte_size: 0,
            max_commit_ts: None,
        }
    }

    /// Fold drained memtable rows (already ascending by `(RowId, Epoch)`) into
    /// the tier via one bulk merge + re-spread — far cheaper than per-element
    /// inserts, which would cluster at the tail on sorted input.
    pub fn insert_many(&mut self, rows: Vec<Row>) {
        let mut max_ts = self.max_commit_ts;
        let batch: Vec<(VersionKey, Row)> = rows
            .into_iter()
            .map(|r| {
                let bytes = r.estimated_bytes();
                self.byte_size = self.byte_size.saturating_add(bytes);
                self.active.byte_size = self.active.byte_size.saturating_add(bytes);
                if let Some(ts) = r.commit_ts {
                    max_ts = Some(max_ts.map_or(ts, |cur| cur.max(ts)));
                }
                ((r.row_id, r.committed_epoch), r)
            })
            .collect();
        self.max_commit_ts = max_ts;
        self.active.pma.extend_sorted(batch);
    }

    /// Highest HLC commit timestamp currently stored in this mutable run.
    pub(crate) fn max_commit_ts(&self) -> Option<mongreldb_types::hlc::HlcTimestamp> {
        self.max_commit_ts
    }

    /// Number of stored versions.
    pub fn len(&self) -> usize {
        self.active.pma.len()
            + self
                .frozen
                .iter()
                .map(|segment| segment.pma.len())
                .sum::<usize>()
    }

    pub fn is_empty(&self) -> bool {
        self.active.pma.is_empty() && self.frozen.is_empty()
    }

    /// Approximate bytes held — the spill-threshold signal.
    pub fn approx_bytes(&self) -> u64 {
        self.byte_size
    }

    /// Newest version of `row_id` with `epoch <= snapshot` (including
    /// tombstones). Legacy epoch-only entry point; prefer
    /// [`Self::get_version_at`] when the caller holds a full [`Snapshot`].
    pub fn get_version(&self, row_id: RowId, snapshot_epoch: Epoch) -> Option<(Epoch, Row)> {
        self.get_version_at(row_id, Snapshot::at(snapshot_epoch))
    }

    /// Newest version of `row_id` visible under `snapshot` (including
    /// tombstones), using HLC authority when stamps are present (P0.5-T3).
    /// Seeks to `row_id`'s versions via the PMA's gappy binary search.
    /// Visit every stored version of `row_id`, including tombstones.
    pub(crate) fn visit_versions(&self, row_id: RowId, mut visit: impl FnMut(Row)) {
        for pma in self
            .frozen
            .iter()
            .map(|segment| &segment.pma)
            .chain(std::iter::once(&self.active.pma))
        {
            for ((rid, _epoch), row) in pma.iter_from(&(row_id, Epoch::ZERO)) {
                if *rid != row_id {
                    break;
                }
                visit(row.clone());
            }
        }
    }

    /// True if any stored version (live or tombstone) of `row_id` exists in
    /// the mutable-run tier, without cloning any `Row`.
    pub(crate) fn contains_row_id(&self, row_id: RowId) -> bool {
        for pma in self
            .frozen
            .iter()
            .map(|segment| &segment.pma)
            .chain(std::iter::once(&self.active.pma))
        {
            if let Some(((rid, _), _)) = pma.iter_from(&(row_id, Epoch::ZERO)).next() {
                if *rid == row_id {
                    return true;
                }
            }
        }
        false
    }

    /// Zero-clone counterpart of [`Self::get_version_at`]: borrows the newest
    /// visible `&Row` (including tombstones) directly from the underlying PMA.
    pub(crate) fn get_version_ref_at<'a>(
        &'a self,
        row_id: RowId,
        snapshot: Snapshot,
    ) -> Option<&'a Row> {
        let mut best: Option<&'a Row> = None;
        for pma in self
            .frozen
            .iter()
            .map(|segment| &segment.pma)
            .chain(std::iter::once(&self.active.pma))
        {
            let end_epoch = if snapshot.uses_hlc_authority() {
                Epoch(u64::MAX)
            } else {
                snapshot.epoch
            };
            for ((rid, _epoch), row) in pma.iter_from(&(row_id, Epoch::ZERO)) {
                if *rid != row_id {
                    break;
                }
                if !snapshot.uses_hlc_authority() && row.committed_epoch > end_epoch {
                    break;
                }
                if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                    continue;
                }
                if best.is_none_or(|current| {
                    crate::epoch::version_supersedes(
                        row.committed_epoch,
                        row.commit_ts,
                        current.committed_epoch,
                        current.commit_ts,
                    )
                }) {
                    best = Some(row);
                }
            }
        }
        best
    }

    pub fn get_version_at(&self, row_id: RowId, snapshot: Snapshot) -> Option<(Epoch, Row)> {
        let mut best: Option<Row> = None;
        for pma in self
            .frozen
            .iter()
            .map(|segment| &segment.pma)
            .chain(std::iter::once(&self.active.pma))
        {
            // Under HLC authority, stamped rows may be visible regardless of
            // local epoch order — scan every version of this row_id.
            let end_epoch = if snapshot.uses_hlc_authority() {
                Epoch(u64::MAX)
            } else {
                snapshot.epoch
            };
            for ((rid, _epoch), row) in pma.iter_from(&(row_id, Epoch::ZERO)) {
                if *rid != row_id {
                    break;
                }
                // Stop early on pure-legacy scans once past the epoch pin.
                if !snapshot.uses_hlc_authority() && row.committed_epoch > end_epoch {
                    break;
                }
                if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                    continue;
                }
                if best.as_ref().is_none_or(|current| {
                    crate::epoch::version_supersedes(
                        row.committed_epoch,
                        row.commit_ts,
                        current.committed_epoch,
                        current.commit_ts,
                    )
                }) {
                    best = Some(row.clone());
                }
            }
        }
        best.map(|row| (row.committed_epoch, row))
    }

    /// Newest visible version per `RowId` at `snapshot` (including tombstones),
    /// ascending by `RowId`. Legacy epoch-only entry point; prefer
    /// [`Self::visible_versions_at`].
    pub fn visible_versions(&self, snapshot_epoch: Epoch) -> Vec<Row> {
        self.visible_versions_at(Snapshot::at(snapshot_epoch))
    }

    /// Newest visible version per `RowId` under a full [`Snapshot`], including
    /// tombstones. HLC-stamped versions use HLC order (P0.5-T3).
    pub fn visible_versions_at(&self, snapshot: Snapshot) -> Vec<Row> {
        self.newest_visible_map(snapshot).into_values().collect()
    }

    /// Newest visible version per `RowId` as an ordered map (ascending RowId).
    /// Prefer draining this in batches for controlled scans instead of a full
    /// intermediate `Vec`.
    pub(crate) fn newest_visible_map(&self, snapshot: Snapshot) -> BTreeMap<RowId, Row> {
        let mut by_row: BTreeMap<RowId, Row> = BTreeMap::new();
        for pma in self
            .frozen
            .iter()
            .map(|segment| &segment.pma)
            .chain(std::iter::once(&self.active.pma))
        {
            for ((_rid, _epoch), row) in pma.iter() {
                if !snapshot.observes_row(row.committed_epoch, row.commit_ts) {
                    continue;
                }
                by_row
                    .entry(row.row_id)
                    .and_modify(|existing| {
                        if crate::epoch::version_supersedes(
                            row.committed_epoch,
                            row.commit_ts,
                            existing.committed_epoch,
                            existing.commit_ts,
                        ) {
                            *existing = row.clone();
                        }
                    })
                    .or_insert_with(|| row.clone());
            }
        }
        by_row
    }

    /// Visit every stored version's metadata across frozen + active PMAs in
    /// physical write order (oldest first) without cloning full `Row` payloads.
    pub(crate) fn for_each_version_meta(
        &self,
        mut visit: impl FnMut(RowId, Epoch, Option<mongreldb_types::hlc::HlcTimestamp>, bool),
    ) {
        for pma in self
            .frozen
            .iter()
            .map(|segment| &segment.pma)
            .chain(std::iter::once(&self.active.pma))
        {
            for ((_rid, _epoch), row) in pma.iter() {
                visit(row.row_id, row.committed_epoch, row.commit_ts, row.deleted);
            }
        }
    }

    /// Visit every stored version whose `committed_epoch >= min_epoch` in
    /// physical write order (oldest first), optionally filtered to `only_rids`.
    pub(crate) fn for_each_version_since_epoch(
        &self,
        min_epoch: Epoch,
        only_rids: Option<&std::collections::HashSet<RowId>>,
        mut visit: impl FnMut(Row),
    ) {
        if only_rids.is_some_and(|set| set.is_empty()) {
            return;
        }
        for pma in self
            .frozen
            .iter()
            .map(|segment| &segment.pma)
            .chain(std::iter::once(&self.active.pma))
        {
            for ((_rid, _epoch), row) in pma.iter() {
                if row.committed_epoch < min_epoch {
                    continue;
                }
                if only_rids.is_some_and(|set| !set.contains(&row.row_id)) {
                    continue;
                }
                visit(row.clone());
            }
        }
    }

    /// Borrowing ordered iterator over the newest visible version of each
    /// `RowId` under `snapshot` (including tombstones). Mirrors
    /// [`Self::newest_visible_map`] but never clones the row bytes — the
    /// yielded `&Row` borrows from the underlying `Pma`s for the cursor's
    /// lifetime. The cursor dedups to one entry per `RowId` (the newest
    /// visible version), iterating them in ascending `RowId` order, exactly
    /// like draining the [`Self::newest_visible_map`] `BTreeMap`.
    pub fn newest_visible_iter<'a>(
        &'a self,
        snapshot: &Snapshot,
    ) -> MutableRunVisibleVersionCursor<'a> {
        let snap = *snapshot;
        let mut sources: Vec<Box<dyn Iterator<Item = &'a (VersionKey, Row)> + 'a>> = self
            .frozen
            .iter()
            .map(|segment| Box::new(segment.pma.iter()) as Box<_>)
            .chain(std::iter::once(Box::new(self.active.pma.iter()) as Box<_>))
            .collect();
        let mut heap = BinaryHeap::new();
        for (index, source) in sources.iter_mut().enumerate() {
            if let Some(((rid, _epoch), row)) = source.next() {
                heap.push(PmaHead {
                    rid: *rid,
                    index,
                    row,
                });
            }
        }
        MutableRunVisibleVersionCursor {
            sources,
            heap,
            snapshot: snap,
            current: None,
            last_examined: 0,
            peak_examined: 0,
        }
    }

    pub(crate) fn seal(&mut self) {
        if self.active.pma.is_empty() {
            return;
        }
        let active = std::mem::replace(
            &mut self.active,
            MutableRunSegment {
                pma: Pma::new(),
                byte_size: 0,
            },
        );
        Arc::make_mut(&mut self.frozen).push(Arc::new(active));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            self.consolidate();
        }
    }

    fn consolidate(&mut self) {
        let sizes: Vec<usize> = self
            .frozen
            .iter()
            .map(|segment| usize::try_from(segment.byte_size).unwrap_or(usize::MAX))
            .collect();
        let Some((start, end)) = crate::select_tiered_suffix_merge_range(
            &sizes,
            crate::FOREGROUND_DELTA_MERGE_MAX_BYTES,
        ) else {
            return;
        };
        let mut rows = Vec::new();
        let mut byte_size = 0u64;
        for segment in &self.frozen[start..end] {
            byte_size = byte_size.saturating_add(segment.byte_size);
            rows.extend(segment.pma.iter().map(|(_, row)| row.clone()));
        }
        rows.sort_by_key(|row| (row.row_id, row.committed_epoch));
        let mut pma = Pma::new();
        pma.extend_sorted(
            rows.into_iter()
                .map(|row| ((row.row_id, row.committed_epoch), row))
                .collect(),
        );
        let merged = Arc::new(MutableRunSegment { pma, byte_size });
        let frozen = Arc::make_mut(&mut self.frozen);
        frozen.splice(start..end, std::iter::once(merged));
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_count(&self) -> usize {
        self.frozen.len()
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_ptr(&self, idx: usize) -> Option<*const ()> {
        self.frozen
            .get(idx)
            .map(|segment| Arc::as_ptr(segment) as *const ())
    }

    /// Snapshot every version in ascending `(RowId, Epoch)` order without
    /// modifying the mutable run. Used by spill paths so a failed run write
    /// never discards committed rows before durable publication.
    pub fn snapshot_sorted(&self) -> Vec<Row> {
        let mut out = self
            .frozen
            .iter()
            .flat_map(|segment| segment.pma.iter().map(|(_, row)| row.clone()))
            .chain(self.active.pma.iter().map(|(_, row)| row.clone()))
            .collect::<Vec<_>>();
        out.sort_by_key(|row| (row.row_id, row.committed_epoch));
        out
    }

    /// Clear all versions after they have been durably published into a run.
    pub fn clear(&mut self) {
        self.frozen = Arc::new(Vec::new());
        self.active = MutableRunSegment {
            pma: Pma::new(),
            byte_size: 0,
        };
        self.byte_size = 0;
        self.max_commit_ts = None;
    }

    /// Drain every version in ascending `(RowId, Epoch)` order — the order
    /// `RunWriter::write` requires when spilling to an immutable run.
    pub fn drain_sorted(&mut self) -> Vec<Row> {
        let out = self.snapshot_sorted();
        self.clear();
        out
    }
}

#[derive(Clone, Copy)]
struct PmaHead<'a> {
    rid: RowId,
    index: usize,
    row: &'a Row,
}

impl PartialEq for PmaHead<'_> {
    fn eq(&self, other: &Self) -> bool {
        (self.rid, self.index) == (other.rid, other.index)
    }
}
impl Eq for PmaHead<'_> {}
impl PartialOrd for PmaHead<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for PmaHead<'_> {
    fn cmp(&self, other: &Self) -> Ordering {
        (other.rid, other.index).cmp(&(self.rid, self.index))
    }
}

/// Borrowing cursor produced by [`MutableRun::newest_visible_iter`].
/// Yields `(RowId, Epoch, &Row)` tuples in ascending `RowId` order, one tuple
/// per `RowId` — the newest visible version under the snapshot at cursor
/// construction. The `&Row` borrows from the underlying `Pma`; do not retain
/// the reference past the cursor or past any mutation of the `MutableRun`.
pub struct MutableRunVisibleVersionCursor<'a> {
    sources: Vec<Box<dyn Iterator<Item = &'a (VersionKey, Row)> + 'a>>,
    heap: BinaryHeap<PmaHead<'a>>,
    snapshot: Snapshot,
    current: Option<(RowId, Epoch, &'a Row)>,
    /// Number of source versions examined during the last `next()` call.
    pub(crate) last_examined: usize,
    /// Peak `last_examined` across all calls so far.
    pub(crate) peak_examined: usize,
}

impl<'a> MutableRunVisibleVersionCursor<'a> {
    /// Advance to the next `RowId` having at least one visible version under
    /// `self.snapshot`, checking cooperative cancellation via `control` every
    /// 256 examined versions (and skipping invisible-only `RowId` groups
    /// without truncating the stream).
    pub(crate) fn next_controlled(
        &mut self,
        control: &crate::ExecutionControl,
    ) -> crate::Result<Option<(RowId, Epoch, &'a Row)>> {
        self.next_controlled_with_context(control, None)
    }

    pub(crate) fn next_controlled_with_context(
        &mut self,
        control: &crate::ExecutionControl,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> crate::Result<Option<(RowId, Epoch, &'a Row)>> {
        if let Some(current) = self.current.take() {
            return Ok(Some(current));
        }
        control.checkpoint()?;
        self.last_examined = 0;
        let mut total_examined = 0usize;
        loop {
            let Some(PmaHead { rid, index, row }) = self.heap.pop() else {
                self.peak_examined = self.peak_examined.max(self.last_examined);
                return Ok(None);
            };
            self.last_examined += 1;
            total_examined += 1;
            if total_examined.is_multiple_of(256) {
                control.checkpoint()?;
            }
            if let Some(ctx) = context {
                ctx.consume(1)?;
            }
            if let Some(((next_rid, _), next_row)) = self.sources[index].next() {
                self.heap.push(PmaHead {
                    rid: *next_rid,
                    index,
                    row: next_row,
                });
            }
            let mut best = if self
                .snapshot
                .observes_row(row.committed_epoch, row.commit_ts)
            {
                Some(row)
            } else {
                None
            };
            while self.heap.peek().is_some_and(|h| h.rid == rid) {
                let head = self.heap.pop().unwrap();
                self.last_examined += 1;
                total_examined += 1;
                if total_examined.is_multiple_of(256) {
                    control.checkpoint()?;
                }
                if let Some(ctx) = context {
                    ctx.consume(1)?;
                }
                if let Some(((next_rid, _), next_row)) = self.sources[head.index].next() {
                    self.heap.push(PmaHead {
                        rid: *next_rid,
                        index: head.index,
                        row: next_row,
                    });
                }
                if self
                    .snapshot
                    .observes_row(head.row.committed_epoch, head.row.commit_ts)
                    && best.is_none_or(|current| {
                        crate::epoch::version_supersedes(
                            head.row.committed_epoch,
                            head.row.commit_ts,
                            current.committed_epoch,
                            current.commit_ts,
                        )
                    })
                {
                    best = Some(head.row);
                }
            }
            if let Some(row) = best {
                self.peak_examined = self.peak_examined.max(self.last_examined);
                return Ok(Some((row.row_id, row.committed_epoch, row)));
            }
        }
    }
}

impl<'a> Iterator for MutableRunVisibleVersionCursor<'a> {
    type Item = (RowId, Epoch, &'a Row);

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(current) = self.current.take() {
            return Some(current);
        }
        self.last_examined = 0;
        loop {
            let Some(PmaHead { rid, index, row }) = self.heap.pop() else {
                self.peak_examined = self.peak_examined.max(self.last_examined);
                return None;
            };
            self.last_examined += 1;
            if let Some(((next_rid, _), next_row)) = self.sources[index].next() {
                self.heap.push(PmaHead {
                    rid: *next_rid,
                    index,
                    row: next_row,
                });
            }
            let mut best = if self
                .snapshot
                .observes_row(row.committed_epoch, row.commit_ts)
            {
                Some(row)
            } else {
                None
            };
            while self.heap.peek().is_some_and(|h| h.rid == rid) {
                let head = self.heap.pop().unwrap();
                self.last_examined += 1;
                if let Some(((next_rid, _), next_row)) = self.sources[head.index].next() {
                    self.heap.push(PmaHead {
                        rid: *next_rid,
                        index: head.index,
                        row: next_row,
                    });
                }
                if self
                    .snapshot
                    .observes_row(head.row.committed_epoch, head.row.commit_ts)
                    && best.is_none_or(|current| {
                        crate::epoch::version_supersedes(
                            head.row.committed_epoch,
                            head.row.commit_ts,
                            current.committed_epoch,
                            current.commit_ts,
                        )
                    })
                {
                    best = Some(head.row);
                }
            }
            if let Some(row) = best {
                self.peak_examined = self.peak_examined.max(self.last_examined);
                return Some((row.row_id, row.committed_epoch, row));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memtable::Value;

    fn row(id: u64, epoch: u64, v: i64) -> Row {
        Row::new(RowId(id), Epoch(epoch)).with_column(1, Value::Int64(v))
    }

    fn tomb(id: u64, epoch: u64) -> Row {
        Row {
            row_id: RowId(id),
            committed_epoch: Epoch(epoch),
            columns: std::collections::HashMap::new(),
            deleted: true,
            commit_ts: None,
        }
    }

    fn int_of(r: &Row) -> i64 {
        match r.columns.get(&1) {
            Some(Value::Int64(x)) => *x,
            _ => panic!("expected Int64 column"),
        }
    }

    #[test]
    fn get_version_returns_newest_visible() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![row(1, 1, 10), row(1, 3, 30), row(1, 9, 90)]);
        // Snapshot before the 9 version sees the 3 version.
        assert_eq!(int_of(&mr.get_version(RowId(1), Epoch(5)).unwrap().1), 30);
        // Latest snapshot sees the newest.
        assert_eq!(int_of(&mr.get_version(RowId(1), Epoch(9)).unwrap().1), 90);
        // No version at/before epoch 0.
        assert!(mr.get_version(RowId(1), Epoch(0)).is_none());
        // Missing row.
        assert!(mr.get_version(RowId(2), Epoch(100)).is_none());
    }

    #[test]
    fn tombstone_is_returned_as_a_version() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![row(1, 1, 10), tomb(1, 2)]);
        let v = mr.get_version(RowId(1), Epoch(5)).unwrap().1;
        assert!(v.deleted);
        // Before the tombstone the live version is visible.
        let v0 = mr.get_version(RowId(1), Epoch(1)).unwrap().1;
        assert!(!v0.deleted);
    }

    #[test]
    fn sealed_generations_share_rows_and_consolidate() {
        let mut writer = MutableRun::new();
        for id in 0..crate::MAX_READ_GENERATION_LAYERS as u64 + 2 {
            writer.insert_many(vec![row(id, id + 1, id as i64)]);
            writer.seal();
        }
        assert!(writer.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let generation = writer.clone();
        writer.insert_many(vec![row(99, 99, 99)]);
        assert!(generation.get_version(RowId(99), Epoch(99)).is_none());
        assert!(writer.get_version(RowId(99), Epoch(99)).is_some());
    }

    #[test]
    fn visible_versions_dedups_to_newest_ascending() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![
            row(3, 1, 30),
            row(1, 1, 10),
            row(2, 9, 20), // future relative to snapshot 5
            row(1, 3, 11), // newer version of row 1
            row(3, 2, 31),
        ]);
        let out = mr.visible_versions(Epoch(5));
        let got: Vec<(u64, i64)> = out.iter().map(|r| (r.row_id.0, int_of(r))).collect();
        assert_eq!(got, vec![(1, 11), (3, 31)], "row 2 hidden, newest wins");
    }

    #[test]
    fn drain_sorted_is_ascending_version_order_and_empties() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![row(3, 1, 0), row(1, 2, 0), row(1, 1, 0), row(2, 1, 0)]);
        let out = mr.drain_sorted();
        let keys: Vec<(u64, u64)> = out
            .iter()
            .map(|r| (r.row_id.0, r.committed_epoch.0))
            .collect();
        assert_eq!(keys, vec![(1, 1), (1, 2), (2, 1), (3, 1)]);
        assert!(mr.is_empty());
        assert_eq!(mr.approx_bytes(), 0);
    }

    #[test]
    fn many_inserts_stay_queryable() {
        let mut mr = MutableRun::new();
        let mut rows = Vec::new();
        for i in 0..500u64 {
            rows.push(row(i, 1, i as i64));
        }
        mr.insert_many(rows);
        assert_eq!(mr.len(), 500);
        for i in 0..500u64 {
            assert_eq!(
                int_of(&mr.get_version(RowId(i), Epoch(1)).unwrap().1),
                i as i64
            );
        }
        assert!(mr.approx_bytes() > 0);
    }

    fn hlc(physical_micros: u64) -> mongreldb_types::hlc::HlcTimestamp {
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros,
            logical: 0,
            node_tiebreaker: 1,
        }
    }

    fn hlc_row(id: u64, epoch: u64, ts: mongreldb_types::hlc::HlcTimestamp, v: i64) -> Row {
        Row::new_with_hlc(RowId(id), Epoch(epoch), ts).with_column(1, Value::Int64(v))
    }

    #[test]
    fn hlc_visibility_is_authoritative_when_stamped() {
        let mut mr = MutableRun::new();
        let early = hlc(100);
        let late = hlc(200);
        mr.insert_many(vec![hlc_row(1, 1, early, 1), hlc_row(1, 2, late, 2)]);
        let snap = Snapshot::at_hlc(Epoch(99), early);
        let versions = mr.visible_versions_at(snap);
        assert_eq!(versions.len(), 1);
        assert_eq!(int_of(&versions[0]), 1);
        assert_eq!(int_of(&mr.get_version_at(RowId(1), snap).unwrap().1), 1);
        let snap2 = Snapshot::at_hlc(Epoch(1), late);
        assert_eq!(int_of(&mr.visible_versions_at(snap2)[0]), 2);
        assert_eq!(int_of(&mr.get_version_at(RowId(1), snap2).unwrap().1), 2);
    }

    #[test]
    fn snapshot_hlc_hides_later_commit_ts_even_if_epoch_higher() {
        let mut mr = MutableRun::new();
        let early = hlc(100);
        let late = hlc(200);
        // Lower epoch, later HLC would win under epoch-only newest-of-visible;
        // HLC authority must hide it under an early pin.
        mr.insert_many(vec![hlc_row(1, 1, late, 99), hlc_row(1, 50, early, 1)]);
        let snap = Snapshot::at_hlc(Epoch(99), early);
        let versions = mr.visible_versions_at(snap);
        assert_eq!(versions.len(), 1);
        assert_eq!(int_of(&versions[0]), 1);
        assert_eq!(versions[0].commit_ts, Some(early));
        assert_eq!(int_of(&mr.get_version_at(RowId(1), snap).unwrap().1), 1);
    }

    #[test]
    fn epoch_only_snapshot_sees_hlc_stamped_rows_by_epoch() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![hlc_row(1, 1, hlc(50), 1), row(2, 1, 2)]);
        let legacy = Snapshot::at(Epoch(99));
        let versions = mr.visible_versions_at(legacy);
        assert_eq!(
            versions.len(),
            2,
            "dual-model: epoch pin sees HLC rows by epoch"
        );
        assert!(mr.get_version_at(RowId(1), legacy).is_some());
        assert!(mr.get_version_at(RowId(2), legacy).is_some());
    }

    /// `crate::types` doesn't expose a `from_raw` constructor; this is the
    /// test-local equivalent used by the HLC-vs-epoch newness assertion.
    fn hlc_from_raw(raw: u64) -> mongreldb_types::hlc::HlcTimestamp {
        mongreldb_types::hlc::HlcTimestamp {
            physical_micros: raw,
            logical: 0,
            node_tiebreaker: 1,
        }
    }

    #[test]
    fn newest_visible_iter_empty_yields_nothing() {
        let mr = MutableRun::new();
        let snap = Snapshot::at(Epoch(99));
        let got: Vec<_> = mr.newest_visible_iter(&snap).collect();
        assert!(got.is_empty());
    }

    #[test]
    fn newest_visible_iter_single_insert_yields_one() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![row(7, 1, 70)]);
        let snap = Snapshot::at(Epoch(1));
        let got: Vec<_> = mr.newest_visible_iter(&snap).collect();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].0, RowId(7));
        assert_eq!(got[0].1, Epoch(1));
        assert_eq!(int_of(got[0].2), 70);
    }

    #[test]
    fn newest_visible_iter_newer_epoch_wins_for_same_rowid() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![row(1, 1, 10), row(1, 3, 30), row(1, 9, 90)]);
        let snap = Snapshot::at(Epoch(99));
        let got: Vec<(u64, u64, i64)> = mr
            .newest_visible_iter(&snap)
            .map(|(rid, epoch, row)| (rid.0, epoch.0, int_of(row)))
            .collect();
        assert_eq!(got, vec![(1, 9, 90)]);
    }

    #[test]
    fn newest_visible_iter_tombstone_suppresses_older_live_version() {
        let mut mr = MutableRun::new();
        mr.insert_many(vec![row(1, 1, 10), tomb(1, 2)]);
        let snap = Snapshot::at(Epoch(5));
        let got: Vec<(u64, u64, bool)> = mr
            .newest_visible_iter(&snap)
            .map(|(rid, epoch, row)| (rid.0, epoch.0, row.deleted))
            .collect();
        assert_eq!(got, vec![(1, 2, true)], "tombstone is the newest");
        // Pre-tombstone snapshot still sees the live version.
        let snap_early = Snapshot::at(Epoch(1));
        let got_early: Vec<(u64, u64, bool)> = mr
            .newest_visible_iter(&snap_early)
            .map(|(rid, epoch, row)| (rid.0, epoch.0, row.deleted))
            .collect();
        assert_eq!(got_early, vec![(1, 1, false)]);
    }

    #[test]
    fn newest_visible_iter_hlc_vs_epoch_newness() {
        let mut mr = MutableRun::new();
        // Lower epoch, but later HLC — wins under HLC authority because both
        // versions carry an HLC stamp. `from_raw(raw)` builds the stamp.
        mr.insert_many(vec![
            hlc_row(1, 50, hlc_from_raw(100), 7),
            hlc_row(1, 1, hlc_from_raw(200), 42),
        ]);
        let snap = Snapshot::at_hlc(Epoch(99), hlc_from_raw(250));
        let got: Vec<(u64, u64, i64, Option<mongreldb_types::hlc::HlcTimestamp>)> = mr
            .newest_visible_iter(&snap)
            .map(|(rid, epoch, row)| (rid.0, epoch.0, int_of(row), row.commit_ts))
            .collect();
        assert_eq!(
            got,
            vec![(1, 1, 42, Some(hlc_from_raw(200)))],
            "HLC newer wins over epoch-newer when both stamped"
        );
    }

    #[test]
    fn newest_visible_iter_skips_invisible_lower_row_ids_and_preserves_tombstones() {
        let mut mr = MutableRun::new();
        // RowId(1) and RowId(2) exist ONLY at epoch 10 (invisible to snapshot 5),
        // ahead of visible live RowId(10) and visible tombstone RowId(12).
        mr.insert_many(vec![
            row(1, 10, 100),
            row(2, 11, 200),
            row(10, 3, 10),
            tomb(12, 4),
            row(15, 12, 150),
            row(20, 5, 20),
        ]);
        let snap = Snapshot::at(Epoch(5));
        let got: Vec<(u64, u64, bool)> = mr
            .newest_visible_iter(&snap)
            .map(|(rid, epoch, r)| (rid.0, epoch.0, r.deleted))
            .collect();
        assert_eq!(
            got,
            vec![(10, 3, false), (12, 4, true), (20, 5, false)],
            "invisible lower RowIds must be skipped without truncating later visible rows/tombstones"
        );

        let control = crate::ExecutionControl::new(None);
        let mut controlled = mr.newest_visible_iter(&snap);
        let mut got_ctrl = Vec::new();
        while let Some((rid, epoch, r)) = controlled.next_controlled(&control).unwrap() {
            got_ctrl.push((rid.0, epoch.0, r.deleted));
        }
        assert_eq!(got_ctrl, got);

        // Pre-cancelled ExecutionControl must fail immediately with Cancelled.
        let cancelled = crate::ExecutionControl::new(None);
        cancelled.cancel(crate::CancellationReason::ClientRequest);
        let mut c_iter = mr.newest_visible_iter(&snap);
        assert!(matches!(
            c_iter.next_controlled(&cancelled),
            Err(crate::MongrelError::Cancelled)
        ));

        // Trailing invisible versions on heap exhaustion must still update `peak_examined`
        // on plain `Iterator::next()` (matching `next_controlled`).
        let mut mr_trailing = MutableRun::new();
        mr_trailing.insert_many(vec![row(1, 10, 1), row(2, 11, 2), row(3, 12, 3)]);
        let mut plain = mr_trailing.newest_visible_iter(&snap);
        assert!(plain.next().is_none());
        assert_eq!(plain.peak_examined, 3);
    }

    #[test]
    fn tiered_delta_consolidation_keeps_large_mutable_run_base_shared_and_ref_matches_owned() {
        let mut mr = MutableRun::new();
        let payload = vec![0xCDu8; 2048];
        let base_rows: Vec<Row> = (0..600u64)
            .map(|i| {
                Row::new(RowId(i + 1), Epoch(1))
                    .with_column(1, Value::Int64(i as i64))
                    .with_column(2, Value::Bytes(payload.clone()))
            })
            .collect();
        mr.insert_many(base_rows);
        mr.seal();
        let base_ptr = mr.frozen_layer_ptr(0).expect("frozen base present");

        for step in 0..24u64 {
            let mut batch = vec![row(100_000 + step, step + 2, step as i64)];
            if step == 5 {
                batch.push(tomb(1, step + 2));
            }
            mr.insert_many(batch);
            mr.seal();
            assert_eq!(
                mr.frozen_layer_ptr(0),
                Some(base_ptr),
                "step {step}: large frozen[0] MutableRun base must remain shared"
            );
        }

        for snap in [
            Snapshot::at(Epoch(1)),
            Snapshot::at(Epoch(10)),
            Snapshot::at(Epoch(30)),
        ] {
            for rid in [
                RowId(1),
                RowId(2),
                RowId(100_000),
                RowId(100_023),
                RowId(999_999),
            ] {
                let owned = mr.get_version_at(rid, snap);
                let borrowed = mr.get_version_ref_at(rid, snap);
                match (&owned, borrowed) {
                    (None, None) => {}
                    (Some((e, r1)), Some(r2)) => {
                        assert_eq!(*e, r2.committed_epoch);
                        assert_eq!(r1.deleted, r2.deleted);
                        assert_eq!(r1.columns, r2.columns);
                    }
                    _ => panic!("get_version_ref_at mismatch for {rid:?} at {snap:?}"),
                }
            }
        }
    }

    #[test]
    fn sustained_oversized_mutable_run_seals_stay_bounded_under_hard_cap() {
        let mut mr = MutableRun::new();
        let big = vec![0x22u8; 64 * 1024];
        let base_rows: Vec<Row> = (0..24u64)
            .map(|i| Row::new(RowId(i + 1), Epoch(1)).with_column(1, Value::Bytes(big.clone())))
            .collect();
        mr.insert_many(base_rows);
        mr.seal();
        let base_ptr = mr.frozen_layer_ptr(0).expect("huge base present");

        let mut rid = 1_000u64;
        for step in 0..40u64 {
            let batch: Vec<Row> = (0..10)
                .map(|_| {
                    let r = Row::new(RowId(rid), Epoch(step + 2))
                        .with_column(1, Value::Bytes(big.clone()));
                    rid += 1;
                    r
                })
                .collect();
            mr.insert_many(batch);
            mr.seal();
            assert!(mr.frozen_layer_count() < crate::HARD_MAX_FROZEN_LAYERS);
            assert_eq!(mr.frozen_layer_ptr(0), Some(base_ptr));
        }
        assert!(mr.get_version(RowId(1), Epoch(100)).is_some());
        assert!(mr.get_version(RowId(rid - 1), Epoch(100)).is_some());
    }
}
