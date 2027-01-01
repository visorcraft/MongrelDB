//! Roaring-bitmap secondary index — `value bytes → row-id set`.
//!
//! Best for low-cardinality columns (equality, IN, GROUP BY). Multiple indexes
//! intersect with cheap SIMD bitmap ops in the shared [`RowId`] space.

use crate::row_id_set::RowIdSet;
use crate::rowid::RowId;
use roaring::{RoaringBitmap, RoaringTreemap};
use std::collections::HashMap;
use std::sync::Arc;

/// Immutable delta segment for 32-bit `RowId`s: tracks both additions and
/// removals so [`BitmapIndex::remove`] never deep-clones a large frozen base
/// map (Wave 2 P1.5) and [`BitmapIndex::seal`] merges only bounded small
/// delta suffixes (Wave 2 P1.3).
pub(crate) type FrozenBitmapSnapshot = (
    Option<Arc<Vec<Arc<BitmapSegment>>>>,
    Option<Arc<Vec<Arc<HighBitmapSegment>>>>,
);

pub(crate) type CompactedBitmapLayer = (Option<Arc<BitmapSegment>>, Option<Arc<HighBitmapSegment>>);

#[derive(Clone, Default)]
pub(crate) struct BitmapSegment {
    added: HashMap<Vec<u8>, RoaringBitmap>,
    removed: HashMap<Vec<u8>, RoaringBitmap>,
    approx_entries: usize,
}

impl BitmapSegment {
    fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }
}

/// Immutable delta segment for 64-bit `RowId`s (`> u32::MAX`).
#[derive(Clone, Default)]
pub(crate) struct HighBitmapSegment {
    added: HashMap<Vec<u8>, RoaringTreemap>,
    removed: HashMap<Vec<u8>, RoaringTreemap>,
    approx_entries: usize,
}

impl HighBitmapSegment {
    fn is_empty(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty()
    }
}

/// Distinct 4-byte prefix for keys containing 64-bit `RowId`s (`> u32::MAX`).
/// Standard `RoaringBitmap` serialized streams always begin with little-endian
/// cookie `12346` or `12347`, never `b"RT64"`.
const BITMAP_TREEMAP_MAGIC: &[u8; 4] = b"RT64";

/// `value → row-id set`. Values are type-aware encoded bytes (lexicographically
/// comparable), matching the encoding used for page min/max.
///
/// Row IDs `< 2^32` stay in compact 32-bit `RoaringBitmap` layers with zero
/// overhead; row IDs `>= 2^32` (e.g. clustered `WITHOUT ROWID` tables) spill
/// into sharded 64-bit `RoaringTreemap` layers seamlessly.
#[derive(Clone)]
pub struct BitmapIndex {
    frozen: Arc<Vec<Arc<BitmapSegment>>>,
    active: BitmapSegment,
    high_frozen: Arc<Vec<Arc<HighBitmapSegment>>>,
    high_active: HighBitmapSegment,
}

impl Default for BitmapIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl BitmapIndex {
    pub fn new() -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: BitmapSegment::default(),
            high_frozen: Arc::new(Vec::new()),
            high_active: HighBitmapSegment::default(),
        }
    }

    pub fn insert(&mut self, value: Vec<u8>, row_id: RowId) {
        if let Ok(id32) = u32::try_from(row_id.0) {
            if let Some(rem) = self.active.removed.get_mut(&value) {
                if rem.remove(id32) {
                    self.active.approx_entries = self.active.approx_entries.saturating_sub(1);
                    if rem.is_empty() {
                        self.active.removed.remove(&value);
                    }
                }
            }
            if self.active.added.entry(value).or_default().insert(id32) {
                self.active.approx_entries = self.active.approx_entries.saturating_add(1);
            }
        } else {
            if let Some(rem) = self.high_active.removed.get_mut(&value) {
                if rem.remove(row_id.0) {
                    self.high_active.approx_entries =
                        self.high_active.approx_entries.saturating_sub(1);
                    if rem.is_empty() {
                        self.high_active.removed.remove(&value);
                    }
                }
            }
            if self
                .high_active
                .added
                .entry(value)
                .or_default()
                .insert(row_id.0)
            {
                self.high_active.approx_entries = self.high_active.approx_entries.saturating_add(1);
            }
        }
    }

    /// True if `id32` is currently live in the frozen layers for `value`
    /// (checking newest-to-oldest so removal deltas mask older additions).
    fn frozen_contains_32(&self, value: &[u8], id32: u32) -> bool {
        for layer in self.frozen.iter().rev() {
            if layer.removed.get(value).is_some_and(|bm| bm.contains(id32)) {
                return false;
            }
            if layer.added.get(value).is_some_and(|bm| bm.contains(id32)) {
                return true;
            }
        }
        false
    }

    fn high_frozen_contains(&self, value: &[u8], id: u64) -> bool {
        for layer in self.high_frozen.iter().rev() {
            if layer.removed.get(value).is_some_and(|tm| tm.contains(id)) {
                return false;
            }
            if layer.added.get(value).is_some_and(|tm| tm.contains(id)) {
                return true;
            }
        }
        false
    }

    /// Remove `row_id` from the set for `value` across the active layer and any
    /// sealed generations in O(layers) WITHOUT deep-cloning frozen layers
    /// (Wave 2 P1.5: records a lightweight removal delta in `self.active.removed`
    /// whenever the membership lives in an immutable frozen layer).
    ///
    /// Returns whether the id was present in any layer.
    pub fn remove(&mut self, value: &[u8], row_id: RowId) -> bool {
        if let Ok(id32) = u32::try_from(row_id.0) {
            if self
                .active
                .removed
                .get(value)
                .is_some_and(|bm| bm.contains(id32))
            {
                return false;
            }
            let mut removed_active = false;
            if let Some(bm) = self.active.added.get_mut(value) {
                if bm.remove(id32) {
                    removed_active = true;
                    self.active.approx_entries = self.active.approx_entries.saturating_sub(1);
                    if bm.is_empty() {
                        self.active.added.remove(value);
                    }
                }
            }
            let in_frozen = self.frozen_contains_32(value, id32);
            if in_frozen
                && self
                    .active
                    .removed
                    .entry(value.to_vec())
                    .or_default()
                    .insert(id32)
            {
                self.active.approx_entries = self.active.approx_entries.saturating_add(1);
            }
            return removed_active || in_frozen;
        }

        if self
            .high_active
            .removed
            .get(value)
            .is_some_and(|tm| tm.contains(row_id.0))
        {
            return false;
        }
        let mut removed_active = false;
        if let Some(tm) = self.high_active.added.get_mut(value) {
            if tm.remove(row_id.0) {
                removed_active = true;
                self.high_active.approx_entries = self.high_active.approx_entries.saturating_sub(1);
                if tm.is_empty() {
                    self.high_active.added.remove(value);
                }
            }
        }
        let in_frozen = self.high_frozen_contains(value, row_id.0);
        if in_frozen
            && self
                .high_active
                .removed
                .entry(value.to_vec())
                .or_default()
                .insert(row_id.0)
        {
            self.high_active.approx_entries = self.high_active.approx_entries.saturating_add(1);
        }
        removed_active || in_frozen
    }

    /// True if any layer currently associates `value` with `row_id`.
    #[cfg(test)]
    pub fn contains(&self, value: &[u8], row_id: RowId) -> bool {
        if let Ok(id32) = u32::try_from(row_id.0) {
            if self
                .active
                .removed
                .get(value)
                .is_some_and(|bm| bm.contains(id32))
            {
                return false;
            }
            if self
                .active
                .added
                .get(value)
                .is_some_and(|bm| bm.contains(id32))
            {
                return true;
            }
            return self.frozen_contains_32(value, id32);
        }
        if self
            .high_active
            .removed
            .get(value)
            .is_some_and(|tm| tm.contains(row_id.0))
        {
            return false;
        }
        if self
            .high_active
            .added
            .get(value)
            .is_some_and(|tm| tm.contains(row_id.0))
        {
            return true;
        }
        self.high_frozen_contains(value, row_id.0)
    }

    /// The 32-bit row-id set for `value` (empty if absent).
    pub fn get(&self, value: &[u8]) -> RoaringBitmap {
        if self.frozen.is_empty() {
            return self.active.added.get(value).cloned().unwrap_or_default();
        }
        let mut rows = RoaringBitmap::new();
        for layer in self.frozen.iter() {
            if let Some(rem) = layer.removed.get(value) {
                rows -= rem;
            }
            if let Some(add) = layer.added.get(value) {
                rows |= add;
            }
        }
        if let Some(rem) = self.active.removed.get(value) {
            rows -= rem;
        }
        if let Some(add) = self.active.added.get(value) {
            rows |= add;
        }
        rows
    }

    fn get_high(&self, value: &[u8]) -> Option<RoaringTreemap> {
        if self.high_active.is_empty() && self.high_frozen.is_empty() {
            return None;
        }
        let mut rows: Option<RoaringTreemap> = None;
        for layer in self.high_frozen.iter() {
            if let Some(rem) = layer.removed.get(value) {
                if let Some(acc) = &mut rows {
                    *acc -= rem;
                }
            }
            if let Some(add) = layer.added.get(value) {
                match &mut rows {
                    Some(acc) => *acc |= add,
                    None => rows = Some(add.clone()),
                }
            }
        }
        if let Some(rem) = self.high_active.removed.get(value) {
            if let Some(acc) = &mut rows {
                *acc -= rem;
            }
        }
        if let Some(add) = self.high_active.added.get(value) {
            match &mut rows {
                Some(acc) => *acc |= add,
                None => rows = Some(add.clone()),
            }
        }
        rows.filter(|tm| !tm.is_empty())
    }

    /// Full 64-bit row-id set for `value` (covering both 32-bit and high-bit ids).
    pub fn get_u64(&self, value: &[u8]) -> RoaringTreemap {
        let low = self.get(value);
        let mut out = self.get_high(value).unwrap_or_default();
        for id in low.iter() {
            out.insert(u64::from(id));
        }
        out
    }

    /// Resolve a single key into a [`RowIdSet`], keeping the zero-overhead
    /// 32-bit `RoaringBitmap` representation whenever no high-bit ids exist.
    pub(crate) fn get_row_id_set(&self, value: &[u8]) -> RowIdSet {
        let low = self.get(value);
        let Some(high) = self.get_high(value) else {
            return RowIdSet::from_roaring(low);
        };
        let mut ids = Vec::with_capacity(low.len() as usize + high.len() as usize);
        ids.extend(low.iter().map(u64::from));
        ids.extend(high.iter());
        RowIdSet::from_sorted(ids)
    }

    /// Union the row-id sets for every key yielded by `keys` into a [`RowIdSet`].
    pub(crate) fn union_keys_row_id_set<'a>(
        &self,
        keys: impl IntoIterator<Item = &'a [u8]>,
    ) -> RowIdSet {
        let mut low = RoaringBitmap::new();
        let mut high: Option<RoaringTreemap> = None;
        for key in keys {
            low |= self.get(key);
            if let Some(tm) = self.get_high(key) {
                match &mut high {
                    Some(acc) => *acc |= tm,
                    None => high = Some(tm),
                }
            }
        }
        let Some(high) = high else {
            return RowIdSet::from_roaring(low);
        };
        let mut ids = Vec::with_capacity(low.len() as usize + high.len() as usize);
        ids.extend(low.iter().map(u64::from));
        ids.extend(high.iter());
        RowIdSet::from_sorted(ids)
    }

    /// Intersection of several sets — the workhorse of multi-condition queries.
    pub fn intersect(sets: &[RoaringBitmap]) -> RoaringBitmap {
        match sets {
            [] => RoaringBitmap::new(),
            [first, rest @ ..] => {
                let mut acc = first.clone();
                for s in rest {
                    acc &= s;
                }
                acc
            }
        }
    }

    pub fn value_count(&self) -> usize {
        self.keys().len()
    }

    /// All distinct live (non-empty) values (keys) in this index — Phase 17.2 broadcast join.
    pub fn keys(&self) -> Vec<Vec<u8>> {
        let mut keys = std::collections::HashSet::new();
        keys.extend(self.active.added.keys().cloned());
        for layer in self.frozen.iter() {
            keys.extend(layer.added.keys().cloned());
        }
        keys.extend(self.high_active.added.keys().cloned());
        for layer in self.high_frozen.iter() {
            keys.extend(layer.added.keys().cloned());
        }
        let mut removed_keys: std::collections::HashSet<&[u8]> = std::collections::HashSet::new();
        removed_keys.extend(self.active.removed.keys().map(Vec::as_slice));
        for layer in self.frozen.iter() {
            removed_keys.extend(layer.removed.keys().map(Vec::as_slice));
        }
        removed_keys.extend(self.high_active.removed.keys().map(Vec::as_slice));
        for layer in self.high_frozen.iter() {
            removed_keys.extend(layer.removed.keys().map(Vec::as_slice));
        }
        if removed_keys.is_empty() {
            return keys.into_iter().collect();
        }
        keys.into_iter()
            .filter(|k| {
                !removed_keys.contains(k.as_slice())
                    || !self.get(k).is_empty()
                    || self.get_high(k).is_some()
            })
            .collect()
    }

    /// Snapshot `(value_bytes → serialized bitmap)` pairs for checkpointing to
    /// `_idx/global.idx`. Keys containing only 32-bit ids emit standard
    /// `RoaringBitmap` bytes; keys with any id `> u32::MAX` emit `RT64` +
    /// `RoaringTreemap` bytes.
    pub fn entries(&self) -> Vec<(Vec<u8>, Vec<u8>)> {
        self.keys()
            .into_iter()
            .map(|k| {
                let low = self.get(&k);
                if let Some(mut high) = self.get_high(&k) {
                    for id in low.iter() {
                        high.insert(u64::from(id));
                    }
                    let mut bytes = Vec::from(BITMAP_TREEMAP_MAGIC.as_slice());
                    high.serialize_into(&mut bytes)
                        .expect("roaring treemap serialize is infallible for Vec");
                    (k, bytes)
                } else {
                    let mut bytes = Vec::new();
                    low.serialize_into(&mut bytes)
                        .expect("roaring serialize is infallible for Vec");
                    (k, bytes)
                }
            })
            .collect()
    }

    /// Rebuild from a snapshot produced by [`BitmapIndex::entries`].
    pub fn from_entries(
        entries: Vec<(Vec<u8>, Vec<u8>)>,
    ) -> std::result::Result<Self, &'static str> {
        let mut active = BitmapSegment::default();
        let mut high_active = HighBitmapSegment::default();
        for (k, bytes) in entries {
            if let Some(rest) = bytes.strip_prefix(BITMAP_TREEMAP_MAGIC) {
                let tm = RoaringTreemap::deserialize_from(rest)
                    .map_err(|_| "bad bitmap treemap bytes")?;
                let mut low = RoaringBitmap::new();
                let mut high = RoaringTreemap::new();
                for id in tm.iter() {
                    if let Ok(id32) = u32::try_from(id) {
                        low.insert(id32);
                    } else {
                        high.insert(id);
                    }
                }
                if !low.is_empty() {
                    active.approx_entries =
                        active.approx_entries.saturating_add(low.len() as usize);
                    active.added.insert(k.clone(), low);
                }
                if !high.is_empty() {
                    high_active.approx_entries = high_active
                        .approx_entries
                        .saturating_add(high.len() as usize);
                    high_active.added.insert(k, high);
                }
            } else {
                let bm =
                    RoaringBitmap::deserialize_from(&bytes[..]).map_err(|_| "bad bitmap bytes")?;
                if !bm.is_empty() {
                    active.approx_entries = active.approx_entries.saturating_add(bm.len() as usize);
                    active.added.insert(k, bm);
                }
            }
        }
        Ok(Self {
            frozen: Arc::new(Vec::new()),
            active,
            high_frozen: Arc::new(Vec::new()),
            high_active,
        })
    }

    pub(crate) fn seal(&mut self) {
        if !self.active.is_empty() {
            let active = std::mem::take(&mut self.active);
            Arc::make_mut(&mut self.frozen).push(Arc::new(active));
            if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
                self.consolidate();
            }
        }
        if !self.high_active.is_empty() {
            let high_active = std::mem::take(&mut self.high_active);
            Arc::make_mut(&mut self.high_frozen).push(Arc::new(high_active));
            if self.high_frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
                self.consolidate_high();
            }
        }
    }

    /// Wave 3 P2.2: capture frozen low/high bitmap layers for lock-free
    /// background compaction when either tier has >= 2 frozen layers.
    pub(crate) fn snapshot_frozen_layers(&self) -> Option<FrozenBitmapSnapshot> {
        let low = (self.frozen.len() >= 2).then(|| Arc::clone(&self.frozen));
        let high = (self.high_frozen.len() >= 2).then(|| Arc::clone(&self.high_frozen));
        if low.is_none() && high.is_none() {
            None
        } else {
            Some((low, high))
        }
    }

    pub(crate) fn compact_frozen_low_outside_lock(
        layers: &[Arc<BitmapSegment>],
        control: Option<&crate::ExecutionControl>,
    ) -> crate::Result<Option<Arc<BitmapSegment>>> {
        let mut merged = BitmapSegment::default();
        for (idx, layer) in layers.iter().enumerate() {
            if idx & 15 == 0 {
                if let Some(ctrl) = control {
                    ctrl.checkpoint()?;
                }
            }
            for (key, rem) in &layer.removed {
                if let Some(add) = merged.added.get_mut(key) {
                    *add -= rem;
                    if add.is_empty() {
                        merged.added.remove(key);
                    }
                }
            }
            for (key, add) in &layer.added {
                *merged.added.entry(key.clone()).or_default() |= add;
            }
        }
        merged.approx_entries = merged.added.values().map(|b| b.len() as usize).sum();
        Ok((!merged.is_empty()).then(|| Arc::new(merged)))
    }

    pub(crate) fn compact_frozen_high_outside_lock(
        layers: &[Arc<HighBitmapSegment>],
        control: Option<&crate::ExecutionControl>,
    ) -> crate::Result<Option<Arc<HighBitmapSegment>>> {
        let mut merged = HighBitmapSegment::default();
        for (idx, layer) in layers.iter().enumerate() {
            if idx & 15 == 0 {
                if let Some(ctrl) = control {
                    ctrl.checkpoint()?;
                }
            }
            for (key, rem) in &layer.removed {
                if let Some(add) = merged.added.get_mut(key) {
                    *add -= rem;
                    if add.is_empty() {
                        merged.added.remove(key);
                    }
                }
            }
            for (key, add) in &layer.added {
                *merged.added.entry(key.clone()).or_default() |= add;
            }
        }
        merged.approx_entries = merged.added.values().map(|b| b.len() as usize).sum();
        Ok((!merged.is_empty()).then(|| Arc::new(merged)))
    }

    pub(crate) fn try_splice_compacted_prefix(
        &mut self,
        captured_low: Option<&[Arc<BitmapSegment>]>,
        replacement_low: Option<Arc<BitmapSegment>>,
        captured_high: Option<&[Arc<HighBitmapSegment>]>,
        replacement_high: Option<Arc<HighBitmapSegment>>,
    ) -> bool {
        let mut changed = false;
        if let Some(cap) = captured_low {
            if cap.len() >= 2
                && self.frozen.len() >= cap.len()
                && self
                    .frozen
                    .iter()
                    .zip(cap.iter())
                    .all(|(a, b)| Arc::ptr_eq(a, b))
            {
                let suffix = &self.frozen[cap.len()..];
                let mut next =
                    Vec::with_capacity(suffix.len() + usize::from(replacement_low.is_some()));
                if let Some(seg) = replacement_low {
                    next.push(seg);
                }
                next.extend(suffix.iter().cloned());
                self.frozen = Arc::new(next);
                changed = true;
            }
        }
        if let Some(cap) = captured_high {
            if cap.len() >= 2
                && self.high_frozen.len() >= cap.len()
                && self
                    .high_frozen
                    .iter()
                    .zip(cap.iter())
                    .all(|(a, b)| Arc::ptr_eq(a, b))
            {
                let suffix = &self.high_frozen[cap.len()..];
                let mut next =
                    Vec::with_capacity(suffix.len() + usize::from(replacement_high.is_some()));
                if let Some(seg) = replacement_high {
                    next.push(seg);
                }
                next.extend(suffix.iter().cloned());
                self.high_frozen = Arc::new(next);
                changed = true;
            }
        }
        changed
    }

    fn consolidate(&mut self) {
        let sizes: Vec<usize> = self
            .frozen
            .iter()
            .map(|l| l.approx_entries.max(1))
            .collect();
        let Some((start, end)) = crate::select_tiered_suffix_merge_range(
            &sizes,
            crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES,
        ) else {
            return;
        };
        let mut merged = BitmapSegment::default();
        for layer in &self.frozen[start..end] {
            for (key, rem) in &layer.removed {
                if let Some(add) = merged.added.get_mut(key) {
                    *add -= rem;
                    if add.is_empty() {
                        merged.added.remove(key);
                    }
                }
                if start > 0 {
                    *merged.removed.entry(key.clone()).or_default() |= rem;
                }
            }
            for (key, add) in &layer.added {
                if let Some(rem) = merged.removed.get_mut(key) {
                    *rem -= add;
                    if rem.is_empty() {
                        merged.removed.remove(key);
                    }
                }
                *merged.added.entry(key.clone()).or_default() |= add;
            }
        }
        merged.approx_entries = merged
            .added
            .values()
            .map(|b| b.len() as usize)
            .sum::<usize>()
            .saturating_add(merged.removed.values().map(|b| b.len() as usize).sum());
        let mut next = Vec::with_capacity(self.frozen.len() - (end - start) + 1);
        next.extend(self.frozen[..start].iter().cloned());
        if !merged.is_empty() {
            next.push(Arc::new(merged));
        }
        next.extend(self.frozen[end..].iter().cloned());
        self.frozen = Arc::new(next);
    }

    fn consolidate_high(&mut self) {
        let sizes: Vec<usize> = self
            .high_frozen
            .iter()
            .map(|l| l.approx_entries.max(1))
            .collect();
        let Some((start, end)) = crate::select_tiered_suffix_merge_range(
            &sizes,
            crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES,
        ) else {
            return;
        };
        let mut merged = HighBitmapSegment::default();
        for layer in &self.high_frozen[start..end] {
            for (key, rem) in &layer.removed {
                if let Some(add) = merged.added.get_mut(key) {
                    *add -= rem;
                    if add.is_empty() {
                        merged.added.remove(key);
                    }
                }
                if start > 0 {
                    *merged.removed.entry(key.clone()).or_default() |= rem;
                }
            }
            for (key, add) in &layer.added {
                if let Some(rem) = merged.removed.get_mut(key) {
                    *rem -= add;
                    if rem.is_empty() {
                        merged.removed.remove(key);
                    }
                }
                *merged.added.entry(key.clone()).or_default() |= add;
            }
        }
        merged.approx_entries = merged
            .added
            .values()
            .map(|b| b.len() as usize)
            .sum::<usize>()
            .saturating_add(merged.removed.values().map(|b| b.len() as usize).sum());
        let mut next = Vec::with_capacity(self.high_frozen.len() - (end - start) + 1);
        next.extend(self.high_frozen[..start].iter().cloned());
        if !merged.is_empty() {
            next.push(Arc::new(merged));
        }
        next.extend(self.high_frozen[end..].iter().cloned());
        self.high_frozen = Arc::new(next);
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_count(&self) -> usize {
        self.frozen.len().max(self.high_frozen.len())
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_ptr(&self, idx: usize) -> Option<*const ()> {
        self.frozen.get(idx).map(|l| Arc::as_ptr(l) as *const ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_get_and_intersect() {
        let mut color = BitmapIndex::new();
        color.insert(b"red".to_vec(), RowId(1));
        color.insert(b"red".to_vec(), RowId(3));
        color.insert(b"blue".to_vec(), RowId(3));

        let mut region = BitmapIndex::new();
        region.insert(b"us".to_vec(), RowId(1));
        region.insert(b"us".to_vec(), RowId(3));
        region.insert(b"eu".to_vec(), RowId(2));

        let red = color.get(b"red");
        let us = region.get(b"us");
        let both = BitmapIndex::intersect(&[red, us]);
        let ids: Vec<u32> = both.iter().collect();
        assert_eq!(ids, vec![1, 3]);
    }

    #[test]
    fn remove_drops_membership_across_active_and_sealed() {
        let mut idx = BitmapIndex::new();
        idx.insert(b"tok".to_vec(), RowId(1));
        idx.insert(b"tok".to_vec(), RowId(2));
        idx.seal();
        idx.insert(b"tok".to_vec(), RowId(3));
        assert!(idx.contains(b"tok", RowId(1)));
        assert!(idx.remove(b"tok", RowId(1)));
        assert!(!idx.contains(b"tok", RowId(1)));
        assert!(idx.contains(b"tok", RowId(2)));
        assert!(idx.contains(b"tok", RowId(3)));
        assert!(idx.remove(b"tok", RowId(3)));
        assert!(!idx.contains(b"tok", RowId(3)));
        assert!(!idx.remove(b"missing", RowId(9)));
    }

    #[test]
    fn sealed_generations_share_bitmaps_and_consolidate() {
        let mut writer = BitmapIndex::new();
        for id in 0..crate::MAX_READ_GENERATION_LAYERS as u64 + 2 {
            writer.insert(b"all".to_vec(), RowId(id));
            writer.seal();
        }
        assert!(writer.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let generation = writer.clone();
        writer.insert(b"new".to_vec(), RowId(99));
        assert!(generation.get(b"new").is_empty());
        assert!(writer.get(b"new").contains(99));
    }

    #[test]
    fn supports_64_bit_clustered_row_ids_across_seal_remove_and_checkpoint() {
        let hi1 = RowId((1u64 << 40) + 7);
        let hi2 = RowId((1u64 << 55) + 99);
        let lo = RowId(42);

        let mut idx = BitmapIndex::new();
        idx.insert(b"k".to_vec(), lo);
        idx.insert(b"k".to_vec(), hi1);
        idx.seal();
        idx.insert(b"k".to_vec(), hi2);
        idx.insert(b"only_hi".to_vec(), hi2);

        assert!(idx.contains(b"k", lo));
        assert!(idx.contains(b"k", hi1));
        assert!(idx.contains(b"k", hi2));
        assert_eq!(
            idx.get_row_id_set(b"k").into_sorted_vec(),
            vec![42, hi1.0, hi2.0]
        );

        // Checkpoint round-trip preserves both 32-bit and 64-bit ids.
        let entries = idx.entries();
        let restored = BitmapIndex::from_entries(entries).expect("valid bitmap entries");
        assert_eq!(
            restored.get_row_id_set(b"k").into_sorted_vec(),
            vec![42, hi1.0, hi2.0]
        );
        assert_eq!(
            restored.get_row_id_set(b"only_hi").into_sorted_vec(),
            vec![hi2.0]
        );

        // Remove across sealed and active high layers.
        assert!(idx.remove(b"k", hi1));
        assert!(!idx.contains(b"k", hi1));
        assert_eq!(idx.get_row_id_set(b"k").into_sorted_vec(), vec![42, hi2.0]);
    }

    #[test]
    fn removal_deltas_never_clone_frozen_base_and_prune_empty_keys() {
        let mut idx = BitmapIndex::new();
        let mut reference: HashMap<Vec<u8>, std::collections::BTreeSet<u64>> = HashMap::new();
        let base_count = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES + 128;
        for i in 0..base_count as u64 {
            let key = format!("k{i:05}").into_bytes();
            idx.insert(key.clone(), RowId(i + 1));
            reference.entry(key).or_default().insert(i + 1);
        }
        // Also seed a 64-bit RowId in high_frozen.
        let hi_base = RowId((1u64 << 42) + 1);
        idx.insert(b"hi_key".to_vec(), hi_base);
        reference
            .entry(b"hi_key".to_vec())
            .or_default()
            .insert(hi_base.0);
        idx.seal();
        let base_ptr = idx.frozen_layer_ptr(0).expect("frozen base present");

        // 24 tiny delta/removal/reinsert + seal rounds: frozen[0] must NEVER be cloned!
        for step in 0..24u64 {
            let target_key = format!("k{step:05}").into_bytes();
            let target_rid = RowId(step + 1);
            assert!(idx.remove(&target_key, target_rid));
            assert!(!idx.remove(&target_key, target_rid));
            reference.remove(&target_key);
            assert_eq!(
                idx.frozen_layer_ptr(0),
                Some(base_ptr),
                "remove() must record a removal delta without cloning frozen[0]"
            );

            // Re-insert every 4th removed key with a new row id (and re-insert original on step 8).
            if step % 4 == 0 {
                let readd = if step == 8 {
                    target_rid
                } else {
                    RowId(100_000 + step)
                };
                idx.insert(target_key.clone(), readd);
                reference
                    .entry(target_key.clone())
                    .or_default()
                    .insert(readd.0);
            }
            // Add a fresh delta key too.
            let fresh_key = format!("fresh{step:02}").into_bytes();
            idx.insert(fresh_key.clone(), RowId(200_000 + step));
            reference
                .entry(fresh_key)
                .or_default()
                .insert(200_000 + step);

            idx.seal();
            assert_eq!(
                idx.frozen_layer_ptr(0),
                Some(base_ptr),
                "step {step}: tiered seal must leave large frozen[0] untouched"
            );
        }

        // Remove the 64-bit key completely and verify empty-key pruning.
        assert!(idx.remove(b"hi_key", hi_base));
        reference.remove(b"hi_key".as_slice());
        assert!(!idx.contains(b"hi_key", hi_base));
        assert!(idx.get_row_id_set(b"hi_key").is_empty());

        let live_keys: std::collections::HashSet<Vec<u8>> = idx.keys().into_iter().collect();
        let expected_keys: std::collections::HashSet<Vec<u8>> = reference.keys().cloned().collect();
        assert_eq!(live_keys, expected_keys);
        assert_eq!(idx.value_count(), expected_keys.len());

        // Verify checkpoint round-trip matches reference for sampled & mutated keys.
        let restored = BitmapIndex::from_entries(idx.entries()).expect("valid entries");
        assert_eq!(restored.value_count(), expected_keys.len());
        for step in 0..24u64 {
            let key = format!("k{step:05}").into_bytes();
            let expected: Vec<u64> = reference
                .get(&key)
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            assert_eq!(idx.get_row_id_set(&key).into_sorted_vec(), expected);
            assert_eq!(restored.get_row_id_set(&key).into_sorted_vec(), expected);
        }
    }

    #[test]
    fn sustained_oversized_seals_stay_bounded_under_hard_cap() {
        // Wave 2 P1-03: 40 consecutive oversized seals (`> max_merge_work / 2`
        // entries each) must NEVER grow frozen layers without bound, while
        // keeping an even larger frozen[0] base shared untouched.
        let mut idx = BitmapIndex::new();
        let huge_base = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES * 2;
        for i in 0..huge_base as u64 {
            idx.insert(b"base".to_vec(), RowId(i + 1));
        }
        idx.seal();
        let base_ptr = idx.frozen_layer_ptr(0).expect("huge base present");

        let chunk = (crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES / 2) + 128;
        let mut next_id = huge_base as u64 + 1;
        for step in 0..40u64 {
            let key = format!("ov_{step:02}").into_bytes();
            for _ in 0..chunk {
                idx.insert(key.clone(), RowId(next_id));
                next_id += 1;
            }
            idx.seal();
            assert!(
                idx.frozen_layer_count() < crate::HARD_MAX_FROZEN_LAYERS,
                "step {step}: frozen layers {} exceeded hard cap {}",
                idx.frozen_layer_count(),
                crate::HARD_MAX_FROZEN_LAYERS
            );
            assert_eq!(
                idx.frozen_layer_ptr(0),
                Some(base_ptr),
                "step {step}: huge frozen[0] base stays shared when smaller pairs merge"
            );
        }
        assert_eq!(idx.get(b"base").len() as usize, huge_base);
        assert_eq!(idx.get(b"ov_00").len() as usize, chunk);
        assert_eq!(idx.get(b"ov_39").len() as usize, chunk);
    }
}
