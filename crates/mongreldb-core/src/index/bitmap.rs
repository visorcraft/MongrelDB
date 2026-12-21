//! Roaring-bitmap secondary index — `value bytes → row-id set`.
//!
//! Best for low-cardinality columns (equality, IN, GROUP BY). Multiple indexes
//! intersect with cheap SIMD bitmap ops in the shared [`RowId`] space.

use crate::row_id_set::RowIdSet;
use crate::rowid::RowId;
use roaring::{RoaringBitmap, RoaringTreemap};
use std::collections::HashMap;
use std::sync::Arc;

type BitmapLayer = HashMap<Vec<u8>, RoaringBitmap>;
type HighBitmapLayer = HashMap<Vec<u8>, RoaringTreemap>;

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
    frozen: Arc<Vec<Arc<BitmapLayer>>>,
    active: BitmapLayer,
    high_frozen: Arc<Vec<Arc<HighBitmapLayer>>>,
    high_active: HighBitmapLayer,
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
            active: HashMap::new(),
            high_frozen: Arc::new(Vec::new()),
            high_active: HashMap::new(),
        }
    }

    pub fn insert(&mut self, value: Vec<u8>, row_id: RowId) {
        if let Ok(id32) = u32::try_from(row_id.0) {
            self.active.entry(value).or_default().insert(id32);
        } else {
            self.high_active.entry(value).or_default().insert(row_id.0);
        }
    }

    /// Remove `row_id` from the set for `value` across the active layer and any
    /// sealed generations. Used by secondary-index delta maintenance when a
    /// row is replaced or an indexed column changes.
    ///
    /// Returns whether the id was present in any layer.
    pub fn remove(&mut self, value: &[u8], row_id: RowId) -> bool {
        if let Ok(id32) = u32::try_from(row_id.0) {
            let mut removed = false;
            if let Some(bm) = self.active.get_mut(value) {
                removed |= bm.remove(id32);
                if bm.is_empty() {
                    self.active.remove(value);
                }
            }
            // Sealed generations are shared; copy-on-write only the layers that
            // actually contain this membership so readers keep stable snapshots.
            let mut new_frozen: Option<Vec<Arc<BitmapLayer>>> = None;
            for (i, layer) in self.frozen.iter().enumerate() {
                if layer.get(value).is_some_and(|bm| bm.contains(id32)) {
                    let layers = new_frozen
                        .get_or_insert_with(|| self.frozen.iter().cloned().collect::<Vec<_>>());
                    let mut owned = (*layers[i]).clone();
                    if let Some(bm) = owned.get_mut(value) {
                        if bm.remove(id32) {
                            removed = true;
                            if bm.is_empty() {
                                owned.remove(value);
                            }
                        }
                    }
                    layers[i] = Arc::new(owned);
                }
            }
            if let Some(layers) = new_frozen {
                self.frozen = Arc::new(layers);
            }
            return removed;
        }

        let mut removed = false;
        if let Some(tm) = self.high_active.get_mut(value) {
            removed |= tm.remove(row_id.0);
            if tm.is_empty() {
                self.high_active.remove(value);
            }
        }
        let mut new_high_frozen: Option<Vec<Arc<HighBitmapLayer>>> = None;
        for (i, layer) in self.high_frozen.iter().enumerate() {
            if layer.get(value).is_some_and(|tm| tm.contains(row_id.0)) {
                let layers = new_high_frozen
                    .get_or_insert_with(|| self.high_frozen.iter().cloned().collect::<Vec<_>>());
                let mut owned = (*layers[i]).clone();
                if let Some(tm) = owned.get_mut(value) {
                    if tm.remove(row_id.0) {
                        removed = true;
                        if tm.is_empty() {
                            owned.remove(value);
                        }
                    }
                }
                layers[i] = Arc::new(owned);
            }
        }
        if let Some(layers) = new_high_frozen {
            self.high_frozen = Arc::new(layers);
        }
        removed
    }

    /// Drop `row_id` from every key. Used to repair replayed replacements
    /// whose intermediate bitmap keys are no longer the visible value.
    pub fn remove_row_id(&mut self, row_id: RowId) {
        for key in self.keys() {
            self.remove(&key, row_id);
        }
    }

    /// True if any layer currently associates `value` with `row_id`.
    #[cfg(test)]
    pub fn contains(&self, value: &[u8], row_id: RowId) -> bool {
        if let Ok(id32) = u32::try_from(row_id.0) {
            if self.active.get(value).is_some_and(|bm| bm.contains(id32)) {
                return true;
            }
            return self
                .frozen
                .iter()
                .any(|layer| layer.get(value).is_some_and(|bm| bm.contains(id32)));
        }
        if self
            .high_active
            .get(value)
            .is_some_and(|tm| tm.contains(row_id.0))
        {
            return true;
        }
        self.high_frozen
            .iter()
            .any(|layer| layer.get(value).is_some_and(|tm| tm.contains(row_id.0)))
    }

    /// The 32-bit row-id set for `value` (empty if absent).
    pub fn get(&self, value: &[u8]) -> RoaringBitmap {
        let mut rows = self.active.get(value).cloned().unwrap_or_default();
        for layer in self.frozen.iter() {
            if let Some(layer_rows) = layer.get(value) {
                rows |= layer_rows;
            }
        }
        rows
    }

    fn get_high(&self, value: &[u8]) -> Option<RoaringTreemap> {
        if self.high_active.is_empty() && self.high_frozen.is_empty() {
            return None;
        }
        let mut rows: Option<RoaringTreemap> = self.high_active.get(value).cloned();
        for layer in self.high_frozen.iter() {
            if let Some(layer_rows) = layer.get(value) {
                match &mut rows {
                    Some(acc) => *acc |= layer_rows,
                    None => rows = Some(layer_rows.clone()),
                }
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

    /// All distinct values (keys) in this index — Phase 17.2 broadcast join.
    pub fn keys(&self) -> Vec<Vec<u8>> {
        let mut keys = std::collections::HashSet::new();
        keys.extend(self.active.keys().cloned());
        for layer in self.frozen.iter() {
            keys.extend(layer.keys().cloned());
        }
        keys.extend(self.high_active.keys().cloned());
        for layer in self.high_frozen.iter() {
            keys.extend(layer.keys().cloned());
        }
        keys.into_iter().collect()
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
        let mut active = HashMap::new();
        let mut high_active = HashMap::new();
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
                    active.insert(k.clone(), low);
                }
                if !high.is_empty() {
                    high_active.insert(k, high);
                }
            } else {
                let bm =
                    RoaringBitmap::deserialize_from(&bytes[..]).map_err(|_| "bad bitmap bytes")?;
                active.insert(k, bm);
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

    fn consolidate(&mut self) {
        let mut merged = HashMap::<Vec<u8>, RoaringBitmap>::new();
        for layer in self.frozen.iter() {
            for (key, rows) in layer.iter() {
                *merged.entry(key.clone()).or_default() |= rows;
            }
        }
        self.frozen = Arc::new(vec![Arc::new(merged)]);
    }

    fn consolidate_high(&mut self) {
        let mut merged = HashMap::<Vec<u8>, RoaringTreemap>::new();
        for layer in self.high_frozen.iter() {
            for (key, rows) in layer.iter() {
                *merged.entry(key.clone()).or_default() |= rows;
            }
        }
        self.high_frozen = Arc::new(vec![Arc::new(merged)]);
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_count(&self) -> usize {
        self.frozen.len().max(self.high_frozen.len())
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
}
