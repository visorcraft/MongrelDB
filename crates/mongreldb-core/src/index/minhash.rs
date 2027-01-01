//! MinHash / LSH set-similarity index (`IndexKind::MinHash`).
//!
//! Serves the set-similarity / dedup-join primitive sub-linearly. A column
//! declared with this index holds a set as a JSON array (the Kit's
//! `set_similarity` representation); at index time we tokenize each row's set,
//! hash the members to 64-bit token hashes, and reduce them to a fixed-width
//! MinHash **signature** (an unbiased estimator of Jaccard similarity). Rows are
//! bucketed by **LSH bands** so a query only has to score candidates that share
//! a band bucket, not the whole table.
//!
//! Results are *approximate* (LSH recall < 100%): the index returns a candidate
//! set ranked by estimated Jaccard. Callers that need exact top-k re-verify the
//! candidates against the stored sets (see the Kit's `set_similarity`).

use crate::rowid::RowId;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Number of hash permutations in a signature (estimator resolution).
const NUM_PERM: usize = 128;
/// Number of LSH bands. `NUM_PERM / NUM_BANDS` rows per band. With 128/32 the
/// candidate threshold (P≈0.5) sits near Jaccard ≈ 0.3826.
const NUM_BANDS: usize = 32;

/// Stable v1 hash for a string set member.
pub fn minhash_token_hash(token: &str) -> u64 {
    minhash_member_hash_v1(&serde_json::Value::String(token.into())).unwrap()
}

/// Stable, typed XXH3-64 hash contract for public raw-member queries and
/// persisted MinHash-derived index state.
pub fn minhash_member_hash_v1(member: &serde_json::Value) -> Result<u64, &'static str> {
    let mut canonical = Vec::new();
    match member {
        serde_json::Value::String(value) => {
            canonical.push(0x01);
            canonical.extend_from_slice(value.as_bytes());
        }
        serde_json::Value::Number(value) => {
            canonical.push(0x02);
            canonical.extend_from_slice(value.to_string().as_bytes());
        }
        serde_json::Value::Bool(value) => {
            canonical.extend_from_slice(&[0x03, u8::from(*value)]);
        }
        _ => return Err("set member must be a string, number, or boolean"),
    }
    Ok(xxhash_rust::xxh3::xxh3_64_with_seed(&canonical, 0))
}

/// Tokenize a set-valued column cell (a JSON array, or a JSON string holding
/// one — matching the Kit's `set_similarity` storage) into a deduplicated set
/// of token hashes. Non-array / unparseable cells yield the empty set.
pub fn token_hashes_from_bytes(bytes: &[u8]) -> Vec<u64> {
    let arr = match serde_json::from_slice::<serde_json::Value>(bytes) {
        Ok(serde_json::Value::Array(a)) => a,
        Ok(serde_json::Value::String(s)) => match serde_json::from_str::<serde_json::Value>(&s) {
            Ok(serde_json::Value::Array(a)) => a,
            _ => return Vec::new(),
        },
        _ => return Vec::new(),
    };
    let mut set = HashSet::new();
    for member in arr {
        if let Ok(hash) = minhash_member_hash_v1(&member) {
            set.insert(hash);
        }
    }
    set.into_iter().collect()
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn coefficient(i: usize) -> (u64, u64) {
    let a = splitmix64(0xA5A5_0000 ^ (i as u64).wrapping_mul(2)) | 1;
    let b = splitmix64(0x5A5A_0000 ^ ((i as u64).wrapping_mul(2) + 1));
    (a, b)
}

/// MinHash signature (`NUM_PERM` u32 mins) of a set of token hashes. `None` for
/// the empty set.
fn signature(token_hashes: &[u64], permutations: usize) -> Option<Vec<u32>> {
    if token_hashes.is_empty() {
        return None;
    }
    let mut sig = vec![u32::MAX; permutations];
    for &h in token_hashes {
        for (i, slot) in sig.iter_mut().enumerate() {
            let (a, b) = coefficient(i);
            let p = a.wrapping_mul(h).wrapping_add(b);
            let v = (p >> 32) as u32;
            if v < *slot {
                *slot = v;
            }
        }
    }
    Some(sig)
}

fn signature_with_context(
    token_hashes: &[u64],
    permutations: usize,
    context: Option<&crate::query::AiExecutionContext>,
) -> crate::Result<Option<Vec<u32>>> {
    if token_hashes.is_empty() {
        return Ok(None);
    }
    let mut signature = vec![u32::MAX; permutations];
    for &token_hash in token_hashes {
        if let Some(context) = context {
            context.consume(crate::query::work_units(
                permutations,
                crate::query::VECTOR_WORK_QUANTUM,
            ))?;
        }
        for (index, slot) in signature.iter_mut().enumerate() {
            let (a, b) = coefficient(index);
            *slot = (*slot).min((a.wrapping_mul(token_hash).wrapping_add(b) >> 32) as u32);
        }
    }
    Ok(Some(signature))
}

/// LSH bucket key for band `b` of a signature.
fn band_key(b: usize, sig: &[u32], rows_per_band: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (b as u64).hash(&mut h);
    let lo = b * rows_per_band;
    sig[lo..lo + rows_per_band].hash(&mut h);
    h.finish()
}

pub(crate) type FrozenMinHashSnapshot = (Arc<Vec<Arc<MinHashSegment>>>, usize, usize);

#[derive(Clone)]
pub(crate) struct MinHashSegment {
    /// Per-row signatures, in insertion order.
    sigs: Vec<(RowId, Vec<u32>)>,
    /// LSH band bucket → indices into `sigs`. Derived from `sigs`; rebuilt on
    /// restore rather than checkpointed.
    buckets: HashMap<u64, Vec<u32>>,
}

impl MinHashSegment {
    fn new() -> Self {
        Self {
            sigs: Vec::new(),
            buckets: HashMap::new(),
        }
    }

    fn insert(&mut self, row_id: RowId, signature: Vec<u32>, permutations: usize, bands: usize) {
        let index = self.sigs.len() as u32;
        for band in 0..bands {
            self.buckets
                .entry(band_key(band, &signature, permutations / bands))
                .or_default()
                .push(index);
        }
        self.sigs.push((row_id, signature));
    }

    fn candidates(&self, signature: &[u32], permutations: usize, bands: usize) -> HashSet<u32> {
        let mut candidates = HashSet::new();
        for band in 0..bands {
            if let Some(indices) =
                self.buckets
                    .get(&band_key(band, signature, permutations / bands))
            {
                candidates.extend(indices.iter().copied());
            }
        }
        candidates
    }
}

#[derive(Clone)]
pub struct MinHashIndex {
    permutations: usize,
    bands: usize,
    frozen: Arc<Vec<Arc<MinHashSegment>>>,
    active: MinHashSegment,
}

impl MinHashIndex {
    pub fn new() -> Self {
        Self::with_options(NUM_PERM, NUM_BANDS)
    }

    pub fn with_options(permutations: usize, bands: usize) -> Self {
        assert!(permutations > 0 && bands > 0 && permutations.is_multiple_of(bands));
        Self {
            permutations,
            bands,
            frozen: Arc::new(Vec::new()),
            active: MinHashSegment::new(),
        }
    }

    /// Index a row's set (as token hashes). Empty sets are skipped.
    pub fn insert(&mut self, token_hashes: &[u64], row_id: RowId) {
        let Some(sig) = signature(token_hashes, self.permutations) else {
            return;
        };
        self.active
            .insert(row_id, sig, self.permutations, self.bands);
    }

    /// Compute the query signature while charging `context` work units.
    pub(crate) fn query_signature_with_context(
        &self,
        query_token_hashes: &[u64],
        context: Option<&crate::query::AiExecutionContext>,
    ) -> crate::Result<Option<Vec<u32>>> {
        signature_with_context(query_token_hashes, self.permutations, context)
    }

    /// Collect deduplicated candidate row ids sharing at least one LSH band
    /// bucket with `qsig`, charging band/bucket traversal and enforcing
    /// `MAX_RAW_INDEX_CANDIDATES` identically to [`Self::search_with_context`].
    pub(crate) fn candidate_row_ids_for_sig_with_context(
        &self,
        qsig: &[u32],
        context: Option<&crate::query::AiExecutionContext>,
    ) -> crate::Result<Vec<RowId>> {
        let mut candidates = HashSet::new();
        for segment in self.layers() {
            for band in 0..self.bands {
                if let Some(context) = context {
                    context.consume(1)?;
                }
                if let Some(indices) =
                    segment
                        .buckets
                        .get(&band_key(band, qsig, self.permutations / self.bands))
                {
                    for &index in indices {
                        if let Some(context) = context {
                            context.consume(1)?;
                        }
                        let row_id = segment.sigs[index as usize].0;
                        if !candidates.contains(&row_id)
                            && candidates.len() >= crate::query::MAX_RAW_INDEX_CANDIDATES
                        {
                            return Err(crate::MongrelError::WorkBudgetExceeded);
                        }
                        candidates.insert(row_id);
                    }
                }
            }
        }
        let mut out: Vec<RowId> = candidates.into_iter().collect();
        out.sort_unstable();
        Ok(out)
    }

    /// Score a materialized cell against `qsig`, requiring at least one shared
    /// LSH band bucket so visible-cell re-scoring matches index semantics, and
    /// charging parse/signature/comparison work to `context`.
    pub(crate) fn score_visible_bytes_with_sig_and_context(
        &self,
        qsig: &[u32],
        bytes: &[u8],
        context: Option<&crate::query::AiExecutionContext>,
    ) -> crate::Result<Option<f32>> {
        if let Some(context) = context {
            context.consume(crate::query::work_units(
                bytes.len(),
                crate::query::PARSE_WORK_QUANTUM,
            ))?;
        }
        let tokens = token_hashes_from_bytes(bytes);
        let Some(dsig) = signature_with_context(&tokens, self.permutations, context)? else {
            return Ok(None);
        };
        let rows_per_band = self.permutations / self.bands;
        let shares_band = (0..self.bands).any(|band| {
            band_key(band, qsig, rows_per_band) == band_key(band, &dsig, rows_per_band)
        });
        if !shares_band {
            return Ok(None);
        }
        if let Some(context) = context {
            context.consume(crate::query::work_units(
                self.permutations,
                crate::query::VECTOR_WORK_QUANTUM,
            ))?;
        }
        let matches = dsig
            .iter()
            .zip(qsig.iter())
            .filter(|(left, right)| left == right)
            .count();
        Ok(Some(matches as f32 / self.permutations as f32))
    }

    /// Candidate row ids for a query set, ranked by estimated Jaccard (highest
    /// first), truncated to `k`. Candidates are the rows sharing ≥1 LSH band
    /// bucket with the query — a sub-linear subset of the table.
    pub fn search(&self, query_token_hashes: &[u64], k: usize) -> Vec<(RowId, f32)> {
        self.search_filtered(query_token_hashes, k, |_| true)
    }

    pub fn search_filtered(
        &self,
        query_token_hashes: &[u64],
        k: usize,
        allowed: impl Fn(RowId) -> bool,
    ) -> Vec<(RowId, f32)> {
        let Some(qsig) = signature(query_token_hashes, self.permutations) else {
            return Vec::new();
        };
        let mut scored = HashMap::<RowId, f32>::new();
        for segment in self.layers() {
            for index in segment.candidates(&qsig, self.permutations, self.bands) {
                let (row_id, signature) = &segment.sigs[index as usize];
                if allowed(*row_id) {
                    let matches = signature
                        .iter()
                        .zip(&qsig)
                        .filter(|(left, right)| left == right)
                        .count();
                    let score = matches as f32 / self.permutations as f32;
                    scored
                        .entry(*row_id)
                        .and_modify(|current| *current = current.max(score))
                        .or_insert(score);
                }
            }
        }
        let mut scored: Vec<_> = scored.into_iter().collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored.truncate(k);
        scored
    }

    pub fn search_with_context(
        &self,
        query_token_hashes: &[u64],
        k: usize,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> crate::Result<Vec<(RowId, f32)>> {
        let Some(qsig) = signature_with_context(query_token_hashes, self.permutations, context)?
        else {
            return Ok(Vec::new());
        };
        let mut scored = HashMap::<RowId, f32>::new();
        for segment in self.layers() {
            let mut candidates = HashSet::new();
            let mut candidate_rows = HashSet::new();
            for band in 0..self.bands {
                if let Some(context) = context {
                    context.consume(1)?;
                }
                if let Some(indices) =
                    segment
                        .buckets
                        .get(&band_key(band, &qsig, self.permutations / self.bands))
                {
                    for &index in indices {
                        if let Some(context) = context {
                            context.consume(1)?;
                        }
                        let row_id = segment.sigs[index as usize].0;
                        if !scored.contains_key(&row_id)
                            && !candidate_rows.contains(&row_id)
                            && scored.len() + candidate_rows.len()
                                >= crate::query::MAX_RAW_INDEX_CANDIDATES
                        {
                            return Err(crate::MongrelError::WorkBudgetExceeded);
                        }
                        candidates.insert(index);
                        candidate_rows.insert(row_id);
                    }
                }
            }
            for index in candidates {
                if let Some(context) = context {
                    context.consume(crate::query::work_units(
                        self.permutations,
                        crate::query::VECTOR_WORK_QUANTUM,
                    ))?;
                }
                let (row_id, signature) = &segment.sigs[index as usize];
                let matches = signature
                    .iter()
                    .zip(&qsig)
                    .filter(|(left, right)| left == right)
                    .count();
                let score = matches as f32 / self.permutations as f32;
                scored
                    .entry(*row_id)
                    .and_modify(|current| *current = current.max(score))
                    .or_insert(score);
            }
        }
        let mut scored: Vec<_> = scored.into_iter().collect();
        let order = |left: &(RowId, f32), right: &(RowId, f32)| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        };
        if scored.len() > k {
            scored.select_nth_unstable_by(k, order);
            scored.truncate(k);
        }
        scored.sort_by(order);
        Ok(scored)
    }

    pub fn candidate_row_ids(&self, query_token_hashes: &[u64]) -> Vec<RowId> {
        let Some(signature) = signature(query_token_hashes, self.permutations) else {
            return Vec::new();
        };
        let mut candidates = HashSet::new();
        for segment in self.layers() {
            for index in segment.candidates(&signature, self.permutations, self.bands) {
                candidates.insert(segment.sigs[index as usize].0);
            }
        }
        candidates.into_iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.active.sigs.is_empty() && self.frozen.is_empty()
    }

    pub fn options(&self) -> (usize, usize) {
        (self.permutations, self.bands)
    }

    /// Snapshot the signatures for checkpointing (buckets are derived).
    pub fn entries(&self) -> Vec<(RowId, Vec<u32>)> {
        self.layers()
            .flat_map(|segment| segment.sigs.iter().cloned())
            .collect()
    }

    /// Rebuild from a snapshot produced by [`MinHashIndex::entries`].
    pub fn from_entries(entries: Vec<(RowId, Vec<u32>)>) -> Self {
        Self::from_entries_with_options(entries, NUM_PERM, NUM_BANDS)
    }

    pub fn from_entries_with_options(
        entries: Vec<(RowId, Vec<u32>)>,
        permutations: usize,
        bands: usize,
    ) -> Self {
        let mut idx = Self::with_options(permutations, bands);
        for (rid, sig) in entries {
            idx.active.insert(rid, sig, permutations, bands);
        }
        idx
    }

    /// Maximum MinHash permutations accepted from persisted snapshots (matches schema).
    pub const MAX_MINHASH_PERMUTATIONS: usize = 4096;
    /// Maximum MinHash LSH bands accepted from persisted snapshots (matches schema).
    pub const MAX_MINHASH_BANDS: usize = 1024;
    /// Upper bound on row entries accepted from a persisted MinHash snapshot.
    pub const MAX_MINHASH_SNAPSHOT_ENTRIES: usize = 16_777_216;

    pub fn snapshot(&self) -> MinHashSnapshot {
        MinHashSnapshot {
            permutations: self.permutations,
            bands: self.bands,
            entries: self.entries(),
        }
    }

    pub fn from_snapshot(snapshot: MinHashSnapshot) -> Self {
        Self::from_entries_with_options(snapshot.entries, snapshot.permutations, snapshot.bands)
    }

    /// Fallible, schema-aware snapshot constructor validating all MinHash
    /// configuration invariants, signature widths, and entry ceilings before
    /// installing the index (never panics on untrusted checkpoint bytes).
    pub fn try_from_snapshot(
        snapshot: MinHashSnapshot,
        expected_options: Option<&crate::schema::MinHashOptions>,
    ) -> crate::Result<Self> {
        let permutations = snapshot.permutations;
        let bands = snapshot.bands;
        if permutations == 0
            || permutations > Self::MAX_MINHASH_PERMUTATIONS
            || bands == 0
            || bands > Self::MAX_MINHASH_BANDS
            || !permutations.is_multiple_of(bands)
        {
            return Err(crate::MongrelError::InvalidArgument(format!(
                "invalid MinHash snapshot options: permutations={permutations}, bands={bands}"
            )));
        }
        if let Some(opts) = expected_options {
            if permutations != opts.permutations || bands != opts.bands {
                return Err(crate::MongrelError::InvalidArgument(format!(
                    "MinHash snapshot options ({permutations}/{bands}) do not match schema ({}/{})",
                    opts.permutations, opts.bands
                )));
            }
        }
        if snapshot.entries.len() > Self::MAX_MINHASH_SNAPSHOT_ENTRIES
            || u32::try_from(snapshot.entries.len()).is_err()
        {
            return Err(crate::MongrelError::ResourceLimitExceeded {
                resource: "MinHash snapshot entries",
                requested: snapshot.entries.len(),
                limit: Self::MAX_MINHASH_SNAPSHOT_ENTRIES,
            });
        }
        for (_, sig) in &snapshot.entries {
            if sig.len() != permutations {
                return Err(crate::MongrelError::InvalidArgument(format!(
                    "MinHash snapshot signature length {} != expected {permutations}",
                    sig.len()
                )));
            }
        }
        let mut idx = Self::with_options(permutations, bands);
        idx.active
            .sigs
            .try_reserve_exact(snapshot.entries.len())
            .map_err(|_| crate::MongrelError::ResourceLimitExceeded {
                resource: "MinHash snapshot reservation",
                requested: snapshot.entries.len(),
                limit: Self::MAX_MINHASH_SNAPSHOT_ENTRIES,
            })?;
        for (rid, sig) in snapshot.entries {
            idx.active.insert(rid, sig, permutations, bands);
        }
        Ok(idx)
    }

    fn layers(&self) -> impl Iterator<Item = &MinHashSegment> {
        self.frozen
            .iter()
            .map(Arc::as_ref)
            .chain(std::iter::once(&self.active))
    }

    pub(crate) fn seal(&mut self) {
        if self.active.sigs.is_empty() {
            return;
        }
        let active = std::mem::replace(&mut self.active, MinHashSegment::new());
        Arc::make_mut(&mut self.frozen).push(Arc::new(active));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            self.consolidate();
        }
    }

    /// Wave 3 P2.2: capture frozen MinHash segments for lock-free background
    /// compaction when >= 2 frozen layers exist.
    pub(crate) fn snapshot_frozen_layers(&self) -> Option<FrozenMinHashSnapshot> {
        if self.frozen.len() < 2 {
            return None;
        }
        Some((Arc::clone(&self.frozen), self.permutations, self.bands))
    }

    pub(crate) fn compact_frozen_outside_lock(
        layers: &[Arc<MinHashSegment>],
        permutations: usize,
        bands: usize,
        control: Option<&crate::ExecutionControl>,
    ) -> crate::Result<Arc<MinHashSegment>> {
        let mut segment = MinHashSegment::new();
        let mut step = 0usize;
        for layer in layers {
            for (row_id, signature) in &layer.sigs {
                if step & 255 == 0 {
                    if let Some(ctrl) = control {
                        ctrl.checkpoint()?;
                    }
                }
                step += 1;
                segment.insert(*row_id, signature.clone(), permutations, bands);
            }
        }
        Ok(Arc::new(segment))
    }

    pub(crate) fn try_splice_compacted_prefix(
        &mut self,
        captured: &[Arc<MinHashSegment>],
        replacement: Arc<MinHashSegment>,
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
        let mut next = Vec::with_capacity(suffix.len() + 1);
        next.push(replacement);
        next.extend(suffix.iter().cloned());
        self.frozen = Arc::new(next);
        true
    }

    fn consolidate(&mut self) {
        let sizes: Vec<usize> = self.frozen.iter().map(|seg| seg.sigs.len()).collect();
        let Some((start, end)) = crate::select_tiered_suffix_merge_range(
            &sizes,
            crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES,
        ) else {
            return;
        };
        let mut segment = MinHashSegment::new();
        for layer in &self.frozen[start..end] {
            for (row_id, signature) in &layer.sigs {
                segment.insert(*row_id, signature.clone(), self.permutations, self.bands);
            }
        }
        let frozen = Arc::make_mut(&mut self.frozen);
        frozen.splice(start..end, std::iter::once(Arc::new(segment)));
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

impl Default for MinHashIndex {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub struct MinHashSnapshot {
    pub permutations: usize,
    pub bands: usize,
    pub entries: MinHashEntries,
}

/// Checkpoint payload type (kept explicit for the global-index serde).
pub type MinHashEntries = Vec<(RowId, Vec<u32>)>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_typed_hash_vectors() {
        let fixtures: Vec<serde_json::Value> =
            serde_json::from_str(include_str!("../../../../docs/ai/minhash-v1-golden.json"))
                .unwrap();
        for fixture in fixtures {
            let expected = fixture["expected"]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap();
            assert_eq!(
                minhash_member_hash_v1(&fixture["member"]).unwrap(),
                expected
            );
        }
        assert_ne!(
            minhash_token_hash("1"),
            minhash_member_hash_v1(&serde_json::json!(1)).unwrap()
        );
        assert_ne!(
            minhash_token_hash("true"),
            minhash_member_hash_v1(&serde_json::json!(true)).unwrap()
        );
    }

    #[test]
    fn custom_options_survive_snapshot() {
        let mut index = MinHashIndex::with_options(64, 16);
        let query = set(&["a", "b", "c", "d"]);
        index.insert(&query, RowId(7));
        let restored = MinHashIndex::from_snapshot(index.snapshot());
        assert_eq!(restored.options(), (64, 16));
        assert_eq!(restored.search(&query, 1)[0].0, RowId(7));
        assert_eq!(restored.search(&query, 1)[0].1, 1.0);
    }

    #[test]
    fn sealed_generations_merge_signatures_and_consolidate() {
        let mut writer = MinHashIndex::with_options(64, 16);
        let query = set(&["a", "b", "c"]);
        for id in 0..crate::MAX_READ_GENERATION_LAYERS as u64 + 2 {
            writer.insert(&query, RowId(id));
            writer.seal();
        }
        assert!(writer.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let generation = writer.clone();
        writer.insert(&query, RowId(99));
        assert!(!generation.candidate_row_ids(&query).contains(&RowId(99)));
        assert!(writer.candidate_row_ids(&query).contains(&RowId(99)));
    }

    #[test]
    fn exact_verification_cannot_recover_an_lsh_miss() {
        let base = set(&["a", "b", "c", "d"]);
        let mut index = MinHashIndex::with_options(1, 1);
        index.insert(&base, RowId(1));
        let missed = (0..100)
            .map(|candidate| set(&["a", "b", "c", &format!("x{candidate}")]))
            .find(|query| index.search(query, 1).is_empty())
            .expect("one-permutation LSH must miss a near set in this fixture");
        assert_eq!(
            base.iter().filter(|token| missed.contains(token)).count(),
            3
        );
        assert!(index.search(&missed, 1).is_empty());
    }

    fn set(tokens: &[&str]) -> Vec<u64> {
        tokens.iter().map(|t| minhash_token_hash(t)).collect()
    }

    #[test]
    fn similar_sets_are_candidates_and_rank_by_jaccard() {
        let mut idx = MinHashIndex::new();
        idx.insert(&set(&["a", "b", "c", "d"]), RowId(1)); // identical to query
        idx.insert(&set(&["a", "b", "c", "e"]), RowId(2)); // 3/5 overlap
        idx.insert(&set(&["x", "y", "z", "w"]), RowId(3)); // disjoint
                                                           // A near-identical big set that shares no *band* is still fine to miss;
                                                           // the identical one must always be found.
        let hits = idx.search(&set(&["a", "b", "c", "d"]), 10);
        let ids: Vec<u64> = hits.iter().map(|(r, _)| r.0).collect();
        assert!(ids.contains(&1), "identical set must be a candidate");
        // The identical set ranks first with estimate ~1.0.
        assert_eq!(hits[0].0, RowId(1));
        assert!(hits[0].1 > 0.95);
        // The disjoint set should not outrank the overlapping ones if present.
        assert!(!ids.contains(&3) || hits.last().unwrap().0 == RowId(3));
    }

    #[test]
    fn checkpoint_roundtrip_preserves_search() {
        let mut idx = MinHashIndex::new();
        idx.insert(&set(&["a", "b", "c", "d"]), RowId(1));
        idx.insert(&set(&["a", "b", "c", "e"]), RowId(2));
        let restored = MinHashIndex::from_entries(idx.entries());
        let a = idx.search(&set(&["a", "b", "c", "d"]), 5);
        let b = restored.search(&set(&["a", "b", "c", "d"]), 5);
        assert_eq!(a, b);
    }

    #[test]
    fn hot_bucket_spends_budget_while_expanding() {
        let query = set(&["common"]);
        let mut index = MinHashIndex::with_options(4, 1);
        for row_id in 0..1_000 {
            index.insert(&query, RowId(row_id));
        }
        let context = crate::query::AiExecutionContext::new(None, 2);
        assert!(matches!(
            index.search_with_context(&query, 1, Some(&context)),
            Err(crate::MongrelError::WorkBudgetExceeded)
        ));
    }

    #[test]
    fn maximum_member_query_stops_during_signature_creation() {
        let index = MinHashIndex::new();
        let query = vec![7; crate::query::MAX_SET_MEMBERS];
        let context = crate::query::AiExecutionContext::new(None, 1);
        assert!(matches!(
            index.search_with_context(&query, 1, Some(&context)),
            Err(crate::MongrelError::WorkBudgetExceeded)
        ));
        assert_eq!(context.consumed_work(), 0);
    }

    #[test]
    fn tokenizes_json_array_bytes() {
        let direct = token_hashes_from_bytes(br#"["a","b","c"]"#);
        assert_eq!(direct.len(), 3);
        // A JSON string holding an array is also accepted.
        let quoted = token_hashes_from_bytes(br#""[\"a\",\"b\",\"c\"]""#);
        assert_eq!(quoted.len(), 3);
        // Order-independent: same set → same hashes.
        let mut a = direct.clone();
        let mut b = token_hashes_from_bytes(br#"["c","b","a"]"#);
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
    }

    #[test]
    fn tiered_delta_consolidation_keeps_large_minhash_base_shared() {
        let mut idx = MinHashIndex::with_options(4, 2);
        let base_count = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES + 64;
        for i in 0..base_count as u64 {
            let tokens = [i.wrapping_mul(31), i.wrapping_mul(17).wrapping_add(7)];
            idx.insert(&tokens, RowId(i + 1));
        }
        idx.seal();
        let base_ptr = idx.frozen_layer_ptr(0).expect("frozen base present");

        let query = set(&["delta_alpha", "delta_beta"]);
        for step in 0..24u64 {
            idx.insert(&query, RowId(100_000 + step));
            idx.seal();
            assert_eq!(
                idx.frozen_layer_ptr(0),
                Some(base_ptr),
                "step {step}: large frozen[0] MinHash base must stay shared"
            );
        }
        assert_eq!(idx.entries().len(), base_count + 24);
        let hits = idx.candidate_row_ids(&query);
        for step in 0..24u64 {
            assert!(hits.contains(&RowId(100_000 + step)));
        }
    }

    #[test]
    fn sustained_oversized_minhash_seals_stay_bounded_under_hard_cap() {
        let mut idx = MinHashIndex::with_options(4, 2);
        let huge_base = crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES * 2;
        for i in 0..huge_base as u64 {
            let tokens = [i.wrapping_mul(31), i.wrapping_mul(17).wrapping_add(7)];
            idx.insert(&tokens, RowId(i + 1));
        }
        idx.seal();
        let base_ptr = idx.frozen_layer_ptr(0).expect("huge base present");

        let chunk = (crate::FOREGROUND_DELTA_MERGE_MAX_ENTRIES / 2) + 64;
        let mut next_id = huge_base as u64 + 1;
        let q = set(&["hardcap_a", "hardcap_b"]);
        for _step in 0..40u64 {
            for j in 0..chunk {
                if j == 0 {
                    idx.insert(&q, RowId(next_id));
                } else {
                    idx.insert(&[next_id, next_id.wrapping_add(3)], RowId(next_id));
                }
                next_id += 1;
            }
            idx.seal();
            assert!(idx.frozen_layer_count() < crate::HARD_MAX_FROZEN_LAYERS);
            assert_eq!(idx.frozen_layer_ptr(0), Some(base_ptr));
        }
        assert_eq!(idx.entries().len(), huge_base + 40 * chunk);
        assert_eq!(idx.candidate_row_ids(&q).len(), 40);
    }
}
