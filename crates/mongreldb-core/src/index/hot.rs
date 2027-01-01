//! Height-Optimized Trie — the planned in-memory primary-key index.
//!
//! HOT has fewer pointer chases and better cache behavior than a plain ART. The
//! real trie compaction is a Phase-2 deliverable; this module ships a correct
//! `BTreeMap`-backed stand-in with the same surface so the engine can run end
//! to end today.

use crate::rowid::RowId;
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

/// Primary-key index: `key bytes → RowId`.
#[derive(Clone)]
pub(crate) struct HotSegment {
    inserted: BTreeMap<Vec<u8>, RowId>,
    removed: HashSet<Vec<u8>>,
}

#[derive(Clone)]
pub struct HotIndex {
    frozen: Arc<Vec<Arc<HotSegment>>>,
    active: HotSegment,
}

impl Default for HotIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl HotIndex {
    pub fn new() -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: HotSegment {
                inserted: BTreeMap::new(),
                removed: HashSet::new(),
            },
        }
    }

    /// Map (or re-map) `key` to `row_id`. Last writer wins.
    pub fn insert(&mut self, key: Vec<u8>, row_id: RowId) {
        self.active.removed.remove(&key);
        self.active.inserted.insert(key, row_id);
    }

    pub fn get(&self, key: &[u8]) -> Option<RowId> {
        if let Some(row_id) = self.active.inserted.get(key) {
            return Some(*row_id);
        }
        if self.active.removed.contains(key) {
            return None;
        }
        for segment in self.frozen.iter().rev() {
            if let Some(row_id) = segment.inserted.get(key) {
                return Some(*row_id);
            }
            if segment.removed.contains(key) {
                return None;
            }
        }
        None
    }

    pub fn remove(&mut self, key: &[u8]) -> Option<RowId> {
        let previous = self.get(key);
        self.active.inserted.remove(key);
        self.active.removed.insert(key.to_vec());
        previous
    }

    pub fn len(&self) -> usize {
        self.entries().len()
    }

    pub fn is_empty(&self) -> bool {
        self.active.inserted.is_empty() && self.active.removed.is_empty() && self.frozen.is_empty()
    }

    /// Snapshot the `(key, row_id)` pairs for checkpointing to `_idx/global.idx`.
    pub fn entries(&self) -> Vec<(Vec<u8>, RowId)> {
        let mut entries = BTreeMap::new();
        for segment in self
            .frozen
            .iter()
            .map(Arc::as_ref)
            .chain(std::iter::once(&self.active))
        {
            for key in &segment.removed {
                entries.remove(key);
            }
            entries.extend(
                segment
                    .inserted
                    .iter()
                    .map(|(key, row_id)| (key.clone(), *row_id)),
            );
        }
        entries.into_iter().collect()
    }

    /// Rebuild from a snapshot produced by [`HotIndex::entries`] (itself
    /// already ascending — a `BTreeMap` iterates in key order). `.collect()`
    /// drives `BTreeMap`'s bulk-build `FromIterator`, which is dramatically
    /// faster than the equivalent one-at-a-time `insert()` loop for a large,
    /// already-sorted checkpoint (the common case: this is on the
    /// `Table::open` hot path, reloading a persisted `_idx/global.idx`).
    pub fn from_entries(entries: Vec<(Vec<u8>, RowId)>) -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: HotSegment {
                inserted: entries.into_iter().collect(),
                removed: HashSet::new(),
            },
        }
    }

    pub(crate) fn seal(&mut self) {
        if self.active.inserted.is_empty() && self.active.removed.is_empty() {
            return;
        }
        let active = std::mem::replace(
            &mut self.active,
            HotSegment {
                inserted: BTreeMap::new(),
                removed: HashSet::new(),
            },
        );
        Arc::make_mut(&mut self.frozen).push(Arc::new(active));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            self.consolidate();
        }
    }

    /// Wave 3 P2.2: capture frozen HOT segments for lock-free background
    /// compaction when >= 2 frozen layers exist.
    pub(crate) fn snapshot_frozen_layers(&self) -> Option<Arc<Vec<Arc<HotSegment>>>> {
        if self.frozen.len() < 2 {
            return None;
        }
        Some(Arc::clone(&self.frozen))
    }

    pub(crate) fn compact_frozen_outside_lock(
        layers: &[Arc<HotSegment>],
        control: Option<&crate::ExecutionControl>,
    ) -> crate::Result<Option<Arc<HotSegment>>> {
        let mut inserted = BTreeMap::new();
        for (idx, segment) in layers.iter().enumerate() {
            if idx & 15 == 0 {
                if let Some(ctrl) = control {
                    ctrl.checkpoint()?;
                }
            }
            for key in &segment.removed {
                inserted.remove(key);
            }
            for (key, row_id) in &segment.inserted {
                inserted.insert(key.clone(), *row_id);
            }
        }
        if inserted.is_empty() {
            Ok(None)
        } else {
            Ok(Some(Arc::new(HotSegment {
                inserted,
                removed: HashSet::new(),
            })))
        }
    }

    pub(crate) fn try_splice_compacted_prefix(
        &mut self,
        captured: &[Arc<HotSegment>],
        replacement: Option<Arc<HotSegment>>,
    ) -> bool {
        if captured.len() < 2
            || self.frozen.len() < captured.len()
            || !self
                .frozen
                .iter()
                .zip(captured.iter())
                .all(|(a, b)| Arc::ptr_eq(a, b))
        {
            return false;
        }
        let suffix = &self.frozen[captured.len()..];
        let mut next = Vec::with_capacity(suffix.len() + usize::from(replacement.is_some()));
        if let Some(seg) = replacement {
            next.push(seg);
        }
        next.extend(suffix.iter().cloned());
        self.frozen = Arc::new(next);
        true
    }

    fn consolidate(&mut self) {
        let sizes: Vec<usize> = self
            .frozen
            .iter()
            .map(|seg| seg.inserted.len().saturating_add(seg.removed.len()))
            .collect();
        let Some((start, end)) = crate::select_tiered_suffix_merge_range(
            &sizes,
            crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES,
        ) else {
            return;
        };
        let mut inserted = BTreeMap::new();
        let mut removed = HashSet::new();
        for segment in &self.frozen[start..end] {
            for key in &segment.removed {
                inserted.remove(key);
                if start > 0 {
                    removed.insert(key.clone());
                }
            }
            for (key, row_id) in &segment.inserted {
                removed.remove(key);
                inserted.insert(key.clone(), *row_id);
            }
        }
        let frozen = Arc::make_mut(&mut self.frozen);
        if inserted.is_empty() && removed.is_empty() {
            frozen.drain(start..end);
        } else {
            let merged = Arc::new(HotSegment { inserted, removed });
            frozen.splice(start..end, std::iter::once(merged));
        }
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_count(&self) -> usize {
        self.frozen.len()
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_ptr(&self, idx: usize) -> Option<*const ()> {
        self.frozen
            .get(idx)
            .map(|seg| Arc::as_ptr(seg) as *const ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_get() {
        let mut h = HotIndex::new();
        h.insert(b"alice".to_vec(), RowId(1));
        h.insert(b"bob".to_vec(), RowId(2));
        assert_eq!(h.get(b"alice"), Some(RowId(1)));
        assert_eq!(h.get(b"bob"), Some(RowId(2)));
        assert_eq!(h.get(b"carol"), None);
        h.insert(b"alice".to_vec(), RowId(9));
        assert_eq!(h.get(b"alice"), Some(RowId(9)));
    }

    #[test]
    fn sealed_generations_share_entries_and_consolidate() {
        let mut writer = HotIndex::new();
        for id in 0..crate::MAX_READ_GENERATION_LAYERS as u64 + 2 {
            writer.insert(id.to_be_bytes().to_vec(), RowId(id));
            writer.seal();
        }
        assert!(writer.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let generation = writer.clone();
        writer.insert(b"new".to_vec(), RowId(99));
        assert_eq!(generation.get(b"new"), None);
        assert_eq!(writer.get(b"new"), Some(RowId(99)));
    }

    #[test]
    fn tiered_delta_consolidation_keeps_large_hot_base_shared_with_removals() {
        let mut h = HotIndex::new();
        let mut reference = BTreeMap::new();
        let base_count = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES + 128;
        for i in 0..base_count as u64 {
            let key = i.to_be_bytes().to_vec();
            h.insert(key.clone(), RowId(i + 1));
            reference.insert(key, RowId(i + 1));
        }
        h.seal();
        let base_ptr = h.frozen_layer_ptr(0).expect("frozen base present");

        for step in 0..24u64 {
            let rem_key = step.to_be_bytes().to_vec();
            assert_eq!(h.remove(&rem_key), reference.remove(&rem_key));
            if step % 3 == 0 {
                h.insert(rem_key.clone(), RowId(500_000 + step));
                reference.insert(rem_key, RowId(500_000 + step));
            }
            let fresh = (1_000_000 + step).to_be_bytes().to_vec();
            h.insert(fresh.clone(), RowId(1_000_000 + step));
            reference.insert(fresh, RowId(1_000_000 + step));
            h.seal();
            assert_eq!(
                h.frozen_layer_ptr(0),
                Some(base_ptr),
                "step {step}: large frozen[0] HotIndex base must stay shared"
            );
        }

        for step in 0..24u64 {
            let key = step.to_be_bytes().to_vec();
            assert_eq!(h.get(&key), reference.get(&key).copied());
        }
        assert_eq!(h.entries(), reference.into_iter().collect::<Vec<_>>());
    }

    #[test]
    fn sustained_oversized_hot_seals_stay_bounded_under_hard_cap() {
        let mut h = HotIndex::new();
        let huge_base = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES * 2;
        for i in 0..huge_base as u64 {
            h.insert(i.to_be_bytes().to_vec(), RowId(i + 1));
        }
        h.seal();
        let base_ptr = h.frozen_layer_ptr(0).expect("huge base present");

        let chunk = (crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES / 2) + 64;
        let mut next_key = huge_base as u64 + 1;
        for _step in 0..40u64 {
            for _ in 0..chunk {
                h.insert(next_key.to_be_bytes().to_vec(), RowId(next_key));
                next_key += 1;
            }
            h.seal();
            assert!(h.frozen_layer_count() < crate::HARD_MAX_FROZEN_LAYERS);
            assert_eq!(h.frozen_layer_ptr(0), Some(base_ptr));
        }
        assert_eq!(h.get(&0u64.to_be_bytes()), Some(RowId(1)));
        assert_eq!(
            h.get(&(next_key - 1).to_be_bytes()),
            Some(RowId(next_key - 1))
        );
    }
}
