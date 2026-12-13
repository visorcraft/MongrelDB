//! Sparse inverted index for SPLADE-style learned-sparse retrieval.
//!
//! Each document is a sparse vector `(token → weight)`; the index is an inverted
//! list `token → [(row_id, weight)]`. A query (also a sparse vector) scores
//! documents by sparse dot product over shared tokens and returns the top-k.
//! Real SPLADE produces these sparse vectors from a trained model; here any
//! tokenizer works (the demo uses a hashing trick), so the retrieval machinery
//! is model-agnostic — plug in real SPLADE weights as the sparse vectors.
//!
//! Like the other indexes, results resolve to the shared [`crate::rowid::RowId`]
//! space, so `sparse_match ∩ fm_contains ∩ bitmap_eq` composes in one query.

use crate::rowid::RowId;
use crate::Result;
use std::collections::HashMap;
use std::sync::Arc;

type Postings = HashMap<u32, Vec<(RowId, f32)>>;

/// Inverted index over weighted sparse vectors, keyed by token id.
#[derive(Clone)]
pub struct SparseIndex {
    frozen: Arc<Vec<Arc<Postings>>>,
    active: Postings,
}

impl SparseIndex {
    pub fn new() -> Self {
        Self {
            frozen: Arc::new(Vec::new()),
            active: HashMap::new(),
        }
    }

    /// Insert a document's sparse vector (`terms` need not be sorted; duplicate
    /// tokens within one doc accumulate).
    pub fn insert(&mut self, terms: &[(u32, f32)], row_id: RowId) {
        for &(token, weight) in terms {
            self.active.entry(token).or_default().push((row_id, weight));
        }
    }

    /// Top-k row ids by sparse dot product with `query` (highest score first).
    pub fn search(&self, query: &[(u32, f32)], k: usize) -> Vec<(RowId, f64)> {
        self.search_filtered(query, k, |_| true)
    }

    pub fn search_filtered(
        &self,
        query: &[(u32, f32)],
        k: usize,
        allowed: impl Fn(RowId) -> bool,
    ) -> Vec<(RowId, f64)> {
        let mut scores: HashMap<u64, f64> = HashMap::new();
        for &(token, q_weight) in query {
            for postings in self.layers() {
                if let Some(list) = postings.get(&token) {
                    for &(rid, d_weight) in list {
                        if allowed(rid) {
                            *scores.entry(rid.0).or_insert(0.0) +=
                                f64::from(q_weight) * f64::from(d_weight);
                        }
                    }
                }
            }
        }
        let mut ranked: Vec<(RowId, f64)> = scores
            .into_iter()
            .map(|(rid, score)| (RowId(rid), score))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(k);
        ranked
    }

    pub fn search_with_context(
        &self,
        query: &[(u32, f32)],
        k: usize,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>> {
        let mut scores: HashMap<u64, f64> = HashMap::new();
        for &(token, q_weight) in query {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            for postings in self.layers() {
                if let Some(list) = postings.get(&token) {
                    for chunk in list.chunks(256) {
                        if let Some(context) = context {
                            context.consume(chunk.len())?;
                        }
                        for &(rid, d_weight) in chunk {
                            if !scores.contains_key(&rid.0)
                                && scores.len() >= crate::query::MAX_RAW_INDEX_CANDIDATES
                            {
                                return Err(crate::MongrelError::WorkBudgetExceeded);
                            }
                            *scores.entry(rid.0).or_insert(0.0) +=
                                f64::from(q_weight) * f64::from(d_weight);
                        }
                    }
                }
            }
        }
        let mut ranked: Vec<_> = scores
            .into_iter()
            .map(|(rid, score)| (RowId(rid), score))
            .collect();
        if let Some(context) = context {
            context.consume(ranked.len())?;
        }
        let order = |left: &(RowId, f64), right: &(RowId, f64)| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        };
        if ranked.len() > k {
            ranked.select_nth_unstable_by(k, order);
            ranked.truncate(k);
        }
        ranked.sort_by(order);
        Ok(ranked)
    }

    pub fn candidate_row_ids(&self, query: &[(u32, f32)]) -> Vec<RowId> {
        let mut row_ids = std::collections::HashSet::new();
        for (token, _) in query {
            for postings in self.layers() {
                if let Some(list) = postings.get(token) {
                    row_ids.extend(list.iter().map(|(row_id, _)| *row_id));
                }
            }
        }
        row_ids.into_iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty() && self.frozen.is_empty()
    }

    /// Snapshot the inverted lists for checkpointing to `_idx/global.idx`.
    pub fn entries(&self) -> Vec<(u32, Vec<(RowId, f32)>)> {
        let mut entries = HashMap::<u32, Vec<(RowId, f32)>>::new();
        for postings in self.layers() {
            for (token, list) in postings {
                entries.entry(*token).or_default().extend(list);
            }
        }
        entries.into_iter().collect()
    }

    /// Rebuild from a snapshot produced by [`SparseIndex::entries`].
    pub fn from_entries(entries: Vec<(u32, Vec<(RowId, f32)>)>) -> Self {
        let mut active = HashMap::new();
        for (t, list) in entries {
            active.insert(t, list);
        }
        Self {
            frozen: Arc::new(Vec::new()),
            active,
        }
    }

    fn layers(&self) -> impl Iterator<Item = &Postings> {
        self.frozen
            .iter()
            .map(Arc::as_ref)
            .chain(std::iter::once(&self.active))
    }

    pub(crate) fn seal(&mut self) {
        if self.active.is_empty() {
            return;
        }
        Arc::make_mut(&mut self.frozen).push(Arc::new(std::mem::take(&mut self.active)));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            self.consolidate();
        }
    }

    fn consolidate(&mut self) {
        let entries = self.entries();
        let mut postings = HashMap::new();
        for (token, list) in entries {
            postings.insert(token, list);
        }
        self.frozen = Arc::new(vec![Arc::new(postings)]);
    }

    #[cfg(test)]
    pub(crate) fn frozen_layer_count(&self) -> usize {
        self.frozen.len()
    }
}

impl Default for SparseIndex {
    fn default() -> Self {
        Self::new()
    }
}

const FNV1A_32_OFFSET_BASIS: u32 = 0x811c_9dc5;
const FNV1A_32_PRIME: u32 = 0x0100_0193;
const SPARSE_TF_SATURATION_K: f32 = 1.2;
const SPARSE_IDENT_DIGIT_BOOST: f32 = 1.6;

#[inline]
fn fnv1a_32_bytes(bytes: &[u8]) -> u32 {
    let mut hash = FNV1A_32_OFFSET_BASIS;
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(FNV1A_32_PRIME);
    }
    hash
}

/// Tokenize UTF-8 (or arbitrary) `text` into sparse `(term_id, weight)` pairs:
/// - splits on any character that is not alphanumeric or `'_'`,
/// - lowercases tokens,
/// - hashes each token with FNV-1a 32-bit (modulo `vocab_mod` when `vocab_mod > 0`),
/// - applies TF saturation `tf / (tf + 1.2)` per distinct token,
/// - applies a `1.6x` boost for tokens containing digits or `'_'`,
/// - sums colliding buckets and sorts deterministically by `term_id`.
pub fn sparse_terms_from_text_v1(text: &[u8], vocab_mod: u32) -> Vec<(u32, f32)> {
    if text.is_empty() {
        return Vec::new();
    }

    // Fast path for pure ASCII text (zero UTF-8 decoding or per-token String allocs).
    if text.is_ascii() {
        // Track exact lowercased tokens via (fnv1a_32_hash, token_slice) or small
        // Vec key? Collisions between distinct tokens within a single short chunk
        // are astronomically rare, but to keep TF counting exact even under 32-bit
        // collisions, accumulate counts keyed by lowercased bytes using a single
        // reusable scratch buffer + HashMap<Vec<u8>, (u32, bool)>.
        let mut counts: HashMap<Vec<u8>, (u32, bool)> = HashMap::new();
        let mut scratch: Vec<u8> = Vec::with_capacity(32);
        let mut has_boost = false;
        let flush = |counts: &mut HashMap<Vec<u8>, (u32, bool)>,
                     scratch: &mut Vec<u8>,
                     has_boost: &mut bool| {
            if scratch.is_empty() {
                return;
            }
            if let Some((cnt, boost)) = counts.get_mut(scratch.as_slice()) {
                *cnt = cnt.saturating_add(1);
                *boost |= *has_boost;
            } else {
                counts.insert(scratch.clone(), (1, *has_boost));
            }
            scratch.clear();
            *has_boost = false;
        };
        for &b in text {
            if b.is_ascii_alphanumeric() || b == b'_' {
                if b.is_ascii_digit() || b == b'_' {
                    has_boost = true;
                }
                scratch.push(b.to_ascii_lowercase());
            } else {
                flush(&mut counts, &mut scratch, &mut has_boost);
            }
        }
        flush(&mut counts, &mut scratch, &mut has_boost);
        let mut sorted: Vec<(Vec<u8>, (u32, bool))> = counts.into_iter().collect();
        sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut acc: HashMap<u32, f64> = HashMap::with_capacity(sorted.len());
        for (tok, (cnt, boost)) in sorted {
            let mut tid = fnv1a_32_bytes(&tok);
            if vocab_mod != 0 {
                tid %= vocab_mod;
            }
            let tf = cnt as f32;
            let mut wt = tf / (tf + SPARSE_TF_SATURATION_K);
            if boost {
                wt *= SPARSE_IDENT_DIGIT_BOOST;
            }
            *acc.entry(tid).or_insert(0.0) += f64::from(wt);
        }
        let mut out: Vec<(u32, f32)> = acc.into_iter().map(|(tid, w)| (tid, w as f32)).collect();
        out.sort_unstable_by_key(|&(tid, _)| tid);
        return out;
    }

    let s = String::from_utf8_lossy(text);
    let mut counts: HashMap<String, (u32, bool)> = HashMap::new();
    let mut scratch = String::with_capacity(32);
    let mut has_boost = false;
    let flush_str =
        |counts: &mut HashMap<String, (u32, bool)>, scratch: &mut String, has_boost: &mut bool| {
            if scratch.is_empty() {
                return;
            }
            if let Some((cnt, boost)) = counts.get_mut(scratch.as_str()) {
                *cnt = cnt.saturating_add(1);
                *boost |= *has_boost;
            } else {
                counts.insert(scratch.clone(), (1, *has_boost));
            }
            scratch.clear();
            *has_boost = false;
        };
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '_' {
            if ch.is_numeric() || ch == '_' {
                has_boost = true;
            }
            for lc in ch.to_lowercase() {
                scratch.push(lc);
            }
        } else {
            flush_str(&mut counts, &mut scratch, &mut has_boost);
        }
    }
    flush_str(&mut counts, &mut scratch, &mut has_boost);

    let mut sorted: Vec<(String, (u32, bool))> = counts.into_iter().collect();
    sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut acc: HashMap<u32, f64> = HashMap::with_capacity(sorted.len());
    for (tok, (cnt, boost)) in sorted {
        let mut tid = fnv1a_32_bytes(tok.as_bytes());
        if vocab_mod != 0 {
            tid %= vocab_mod;
        }
        let tf = cnt as f32;
        let mut wt = tf / (tf + SPARSE_TF_SATURATION_K);
        if boost {
            wt *= SPARSE_IDENT_DIGIT_BOOST;
        }
        *acc.entry(tid).or_insert(0.0) += f64::from(wt);
    }
    let mut out: Vec<(u32, f32)> = acc.into_iter().map(|(tid, w)| (tid, w as f32)).collect();
    out.sort_unstable_by_key(|&(tid, _)| tid);
    out
}

/// Encode `text` using [`sparse_terms_from_text_v1`] directly into exact
/// bincode 1.x bytes for `Vec<(u32, f32)>`, matching `SparseIndex`'s column
/// format.
pub fn encode_sparse_text_v1(text: &[u8], vocab_mod: u32) -> Vec<u8> {
    let terms = sparse_terms_from_text_v1(text, vocab_mod);
    let mut out = Vec::with_capacity(8 + terms.len() * 8);
    out.extend_from_slice(&(terms.len() as u64).to_le_bytes());
    for (tid, wt) in terms {
        out.extend_from_slice(&tid.to_le_bytes());
        out.extend_from_slice(&wt.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_by_sparse_overlap() {
        let mut idx = SparseIndex::new();
        // doc 0: {a:2, b:1}; doc 1: {a:1, c:3}; doc 2: {b:5}
        idx.insert(&[(1, 2.0), (2, 1.0)], RowId(0));
        idx.insert(&[(1, 1.0), (3, 3.0)], RowId(1));
        idx.insert(&[(2, 5.0)], RowId(2));
        // query {a:1, b:1}: doc0 = 2*1+1*1=3, doc1 = 1*1=1, doc2 = 5*1=5
        let top = idx.search(&[(1, 1.0), (2, 1.0)], 3);
        assert_eq!(top[0], (RowId(2), 5.0));
        assert_eq!(top[1], (RowId(0), 3.0));
        assert_eq!(top[2], (RowId(1), 1.0));
    }

    #[test]
    fn unique_candidates_stop_at_raw_ceiling() {
        let mut idx = SparseIndex::new();
        for row_id in 0..=crate::query::MAX_RAW_INDEX_CANDIDATES {
            idx.insert(&[(1, 1.0)], RowId(row_id as u64));
        }
        let context = crate::query::AiExecutionContext::new(None, usize::MAX);
        assert!(matches!(
            idx.search_with_context(&[(1, 1.0)], 1, Some(&context)),
            Err(crate::MongrelError::WorkBudgetExceeded)
        ));
    }

    #[test]
    fn sealed_generations_merge_postings_and_consolidate() {
        let mut writer = SparseIndex::new();
        for id in 0..crate::MAX_READ_GENERATION_LAYERS as u64 + 2 {
            writer.insert(&[(1, 1.0)], RowId(id));
            writer.seal();
        }
        assert!(writer.frozen_layer_count() < crate::MAX_READ_GENERATION_LAYERS);
        let generation = writer.clone();
        writer.insert(&[(1, 10.0)], RowId(99));
        assert!(!generation
            .candidate_row_ids(&[(1, 1.0)])
            .contains(&RowId(99)));
        assert!(writer.candidate_row_ids(&[(1, 1.0)]).contains(&RowId(99)));
    }

    #[test]
    fn sparse_encode_text_v1_matches_bincode_and_weights() {
        let encoded = encode_sparse_text_v1(b"Hello hello foo_bar v2!", 0);
        let decoded: Vec<(u32, f32)> = bincode::deserialize(&encoded).unwrap();
        assert_eq!(decoded.len(), 3);

        let tid_hello = fnv1a_32_bytes(b"hello");
        let tid_foo = fnv1a_32_bytes(b"foo_bar");
        let tid_v2 = fnv1a_32_bytes(b"v2");

        let by_tid: HashMap<u32, f32> = decoded.iter().copied().collect();
        // "hello" appears twice -> 2 / (2 + 1.2)
        assert!((by_tid[&tid_hello] - (2.0 / 3.2)).abs() < 1e-6);
        // "foo_bar" has '_' -> 1 / (1 + 1.2) * 1.6
        assert!((by_tid[&tid_foo] - (1.0 / 2.2 * 1.6)).abs() < 1e-6);
        // "v2" has digit -> 1 / (1 + 1.2) * 1.6
        assert!((by_tid[&tid_v2] - (1.0 / 2.2 * 1.6)).abs() < 1e-6);

        // Modulo bucketing bounds every term id strictly below vocab_mod.
        let modded: Vec<(u32, f32)> =
            bincode::deserialize(&encode_sparse_text_v1(b"alpha beta gamma_1", 128)).unwrap();
        assert!(modded
            .iter()
            .all(|&(tid, wt)| tid < 128 && wt.is_finite() && wt > 0.0));
        assert!(modded.windows(2).all(|w| w[0].0 < w[1].0));

        // Empty or punctuation-only input encodes cleanly as empty Vec.
        let empty: Vec<(u32, f32)> =
            bincode::deserialize(&encode_sparse_text_v1(b"--- !!!", 1024)).unwrap();
        assert!(empty.is_empty());

        // Feeds directly into SparseIndex search.
        let mut idx = SparseIndex::new();
        idx.insert(&decoded, RowId(7));
        let q = sparse_terms_from_text_v1(b"foo_bar", 0);
        let hits = idx.search(&q, 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, RowId(7));
    }

    #[test]
    fn sparse_encode_text_v1_is_deterministic_under_hash_collisions() {
        // Force every distinct token to collide into bucket 0 (`vocab_mod = 1`)
        // and verify output is byte-identical across repeated runs.
        let baseline = encode_sparse_text_v1(b"a b c c d_1 e_2 f3 g h i j", 1);
        let terms: Vec<(u32, f32)> = bincode::deserialize(&baseline).unwrap();
        assert_eq!(terms.len(), 1);
        assert_eq!(terms[0].0, 0);
        for _ in 0..64 {
            assert_eq!(
                encode_sparse_text_v1(b"a b c c d_1 e_2 f3 g h i j", 1),
                baseline
            );
        }
    }
}
