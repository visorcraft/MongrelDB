//! Tool-call-native query surface.
//!
//! A [`Query`] is a conjunction of [`Condition`]s. Each condition resolves to a
//! set of row ids in the shared [`crate::rowid::RowId`] space (PK exact, bitmap
//! equality, ANN semantic, FM substring, or a column range). [`crate::Table`]
//! intersects the sets and materializes the survivors — letting an agent express
//! `semsearch ∩ fm_contains ∩ cat_in`, which no SQL FTS pipeline can.

/// Hard safety ceilings shared by every public query surface.
pub const MAX_FINAL_LIMIT: usize = 10_000;
pub const MAX_QUERY_OFFSET: usize = 100_000;
pub const MAX_RETRIEVER_K: usize = 100_000;
pub const MAX_RETRIEVERS: usize = 32;
pub const MAX_SPARSE_TERMS: usize = 65_536;
pub const MAX_SET_MEMBERS: usize = 65_536;
pub const MAX_SET_MEMBER_BYTES: usize = 1024 * 1024;
pub const MAX_SET_INPUT_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_PROJECTION_COLUMNS: usize = 4_096;
pub const MAX_HARD_CONDITIONS: usize = 256;
pub const MAX_RETRIEVER_WEIGHT: f64 = 1_000_000.0;
pub const MAX_FUSED_CANDIDATES: usize = 250_000;
pub const MAX_RAW_INDEX_CANDIDATES: usize = 250_000;
pub const MAX_RETRIEVER_NAME_BYTES: usize = 128;
pub(crate) const VECTOR_WORK_QUANTUM: usize = 64;
pub(crate) const HAMMING_WORK_QUANTUM: usize = 64;
/// Work quantum for dense float-component distance accounting (one unit per
/// this many `f32` components inspected during ANN search).
pub(crate) const FLOAT_WORK_QUANTUM: usize = 64;
pub(crate) const PARSE_WORK_QUANTUM: usize = 64;

pub(crate) fn work_units(items: usize, quantum: usize) -> usize {
    items.div_ceil(quantum).max(1)
}

/// Cooperative deadline, cancellation, and work-budget state for expensive
/// AI queries. Index loops call `checkpoint` and charge work with `consume`.
#[derive(Debug, Clone)]
pub struct AiExecutionContext {
    control: crate::ExecutionControl,
    query_time_nanos: i64,
    initial_work: usize,
    max_fused_candidates: usize,
    remaining_work: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl AiExecutionContext {
    pub fn new(deadline: Option<std::time::Instant>, work_budget: usize) -> Self {
        Self {
            control: crate::ExecutionControl::new(deadline),
            query_time_nanos: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos().min(i64::MAX as u128) as i64)
                .unwrap_or(0),
            initial_work: work_budget,
            max_fused_candidates: MAX_FUSED_CANDIDATES,
            remaining_work: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(work_budget)),
        }
    }

    pub fn with_timeout(timeout: std::time::Duration, work_budget: usize) -> Self {
        Self::new(Some(std::time::Instant::now() + timeout), work_budget)
    }

    pub fn with_limits(
        timeout: std::time::Duration,
        work_budget: usize,
        max_fused_candidates: usize,
    ) -> Self {
        let mut context = Self::with_timeout(timeout, work_budget);
        context.max_fused_candidates = max_fused_candidates.min(MAX_FUSED_CANDIDATES);
        context
    }

    pub fn with_control(
        control: crate::ExecutionControl,
        work_budget: usize,
        max_fused_candidates: usize,
    ) -> Self {
        Self {
            control,
            query_time_nanos: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos().min(i64::MAX as u128) as i64)
                .unwrap_or(0),
            initial_work: work_budget,
            max_fused_candidates: max_fused_candidates.min(MAX_FUSED_CANDIDATES),
            remaining_work: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(work_budget)),
        }
    }

    pub fn cancel(&self) {
        self.control
            .cancel(crate::CancellationReason::ClientRequest);
    }

    pub fn checkpoint(&self) -> crate::Result<()> {
        self.control.checkpoint()
    }

    pub(crate) fn control(&self) -> &crate::ExecutionControl {
        &self.control
    }

    pub fn consume(&self, work: usize) -> crate::Result<()> {
        self.checkpoint()?;
        let result = self.remaining_work.try_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |remaining| remaining.checked_sub(work),
        );
        if result.is_err() {
            return Err(crate::MongrelError::WorkBudgetExceeded);
        }
        self.checkpoint()
    }

    pub fn consumed_work(&self) -> usize {
        self.initial_work.saturating_sub(
            self.remaining_work
                .load(std::sync::atomic::Ordering::Acquire),
        )
    }

    pub fn work_limit(&self) -> usize {
        self.initial_work
    }

    pub fn remaining_duration(&self) -> Option<std::time::Duration> {
        self.control.remaining_duration()
    }

    pub fn execution_control(&self) -> &crate::ExecutionControl {
        &self.control
    }

    pub fn query_time_nanos(&self) -> i64 {
        self.query_time_nanos
    }

    pub fn with_query_time_nanos(&self, query_time_nanos: i64) -> Self {
        let mut context = self.clone();
        context.query_time_nanos = query_time_nanos;
        context
    }

    pub fn max_fused_candidates(&self) -> usize {
        self.max_fused_candidates
    }
}

/// One predicate over the row-id space.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Condition {
    /// Primary-key exact match (encoded key bytes).
    Pk(Vec<u8>),
    /// Low-cardinality equality via the roaring bitmap index.
    BitmapEq { column_id: u16, value: Vec<u8> },
    /// Multi-value equality via the roaring bitmap index (Phase 13.5). Resolves
    /// to the **union** of `bitmap[col].get(v)` for each value — the index-
    /// accelerated equivalent of `col IN (v1, v2, …)` or a semi-join's runtime
    /// value set.
    BitmapIn {
        column_id: u16,
        values: Vec<Vec<u8>>,
    },
    /// Prefix match on a Bytes column with a bitmap index: all row-ids whose
    /// indexed value starts with `prefix`. Exact (no residual needed) — the
    /// bitmap's distinct keys are enumerated and filtered by prefix. Tighter
    /// than `FmContains` for anchored `LIKE 'prefix%'`. (§5.6)
    BytesPrefix { column_id: u16, prefix: Vec<u8> },
    /// Semantic search via the binary-quantized ANN index.
    Ann {
        column_id: u16,
        query: Vec<f32>,
        k: usize,
    },
    /// Arbitrary substring via the FM index (no tokenization).
    FmContains { column_id: u16, pattern: Vec<u8> },
    /// Multi-segment FM intersection for `LIKE '%seg1%seg2%...'` (Priority 12).
    /// Resolves to the **intersection** of FM lookups for each segment — a much
    /// tighter superset than the single longest segment. DataFusion still
    /// re-applies the real wildcard semantics (`Inexact` pushdown).
    FmContainsAll {
        column_id: u16,
        patterns: Vec<Vec<u8>>,
    },
    /// Inclusive integer range (served by scanning the int column, later by the
    /// learned PGM index / page-index pruning). Exclusive bounds (`>`,`<`) are
    /// expressed exactly via ±1 in the translator.
    Range { column_id: u16, lo: i64, hi: i64 },
    /// Floating-point range with per-bound inclusivity (exact for `>`/`<`/`>=`/
    /// `<=`/`BETWEEN`), served the same way as [`Condition::Range`].
    RangeF64 {
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
    },
    /// SPLADE-style sparse retrieval: top-k row ids by sparse dot product over
    /// shared tokens. `query` is a sparse vector `(token id → weight)`.
    SparseMatch {
        column_id: u16,
        query: Vec<(u32, f32)>,
        k: usize,
    },
    /// MinHash/LSH set-similarity: candidate row ids whose set is similar to
    /// `query` (a set of 64-bit token hashes), ranked by estimated Jaccard,
    /// truncated to `k`. Approximate (LSH recall) — the caller re-verifies.
    MinHashSimilar {
        column_id: u16,
        query: Vec<u64>,
        k: usize,
    },
    /// Rows where `column_id` is NULL. Resolved by decoding the column and
    /// collecting null positions — a column scan, but no row materialization.
    /// Page-stat aware: pages with `null_count == 0` are skipped.
    IsNull { column_id: u16 },
    /// Rows where `column_id` is NOT NULL. The complement of [`Self::IsNull`].
    /// Page-stat aware: pages with `null_count == row_count` are skipped.
    IsNotNull { column_id: u16 },
}

/// Ordered candidate generator. Unlike [`Condition`], retrieval preserves the
/// index score and rank.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Retriever {
    Ann {
        column_id: u16,
        query: Vec<f32>,
        k: usize,
    },
    Sparse {
        column_id: u16,
        query: Vec<(u32, f32)>,
        k: usize,
    },
    MinHash {
        column_id: u16,
        members: Vec<SetMember>,
        k: usize,
    },
    Bm25 {
        column_id: u16,
        query: String,
        k: usize,
    },
    LearnedSparse {
        column_id: u16,
        query: String,
        k: usize,
    },
}

impl Retriever {
    pub fn column_id(&self) -> u16 {
        match self {
            Self::Ann { column_id, .. }
            | Self::Sparse { column_id, .. }
            | Self::MinHash { column_id, .. }
            | Self::LearnedSparse { column_id, .. }
            | Self::Bm25 { column_id, .. } => *column_id,
        }
    }
}

pub fn encode_sparse_vector(terms: &[(u32, f32)]) -> crate::Result<Vec<u8>> {
    Ok(bincode::serialize(terms)?)
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum SetMember {
    String(String),
    Number(serde_json::Number),
    Boolean(bool),
}

impl SetMember {
    pub(crate) fn encoded_len(&self) -> usize {
        match self {
            Self::String(value) => value.len(),
            Self::Number(value) => value.to_string().len(),
            Self::Boolean(_) => 1,
        }
    }

    pub fn hash_v1(&self) -> u64 {
        let value = match self {
            Self::String(value) => serde_json::Value::String(value.clone()),
            Self::Number(value) => serde_json::Value::Number(value.clone()),
            Self::Boolean(value) => serde_json::Value::Bool(*value),
        };
        crate::index::minhash_member_hash_v1(&value).expect("SetMember is always scalar")
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RetrieverScore {
    AnnHammingDistance(u32),
    /// Cosine distance (`1 - cosine_similarity`) from a Dense ANN index.
    /// Ranking is ascending (lower is better), same as Hamming.
    AnnCosineDistance(f32),
    SparseDotProduct(f64),
    MinHashEstimatedJaccard(f32),
    Bm25(f64),
}

/// ANN candidate distance from the index before exact-vector reranking.
///
/// Ranking is ascending for both variants (lower is better). A single result
/// set comes from one ANN index mode, so mixed variants are invalid.
#[derive(Debug, Clone, Copy)]
pub enum AnnCandidateDistance {
    Hamming(u32),
    Cosine(f32),
}

impl PartialEq for AnnCandidateDistance {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Hamming(a), Self::Hamming(b)) => a == b,
            (Self::Cosine(a), Self::Cosine(b)) => a.total_cmp(b) == std::cmp::Ordering::Equal,
            _ => false,
        }
    }
}

impl Eq for AnnCandidateDistance {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum VectorMetric {
    Cosine,
    DotProduct,
    Euclidean,
}

#[derive(Debug, Clone)]
pub struct AnnRerankRequest {
    pub column_id: u16,
    pub query: Vec<f32>,
    pub candidate_k: usize,
    pub limit: usize,
    pub metric: VectorMetric,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnRerankHit {
    pub row_id: crate::RowId,
    pub candidate_distance: AnnCandidateDistance,
    pub exact_score: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetrieverHit {
    pub row_id: crate::RowId,
    /// One-based rank.
    pub rank: usize,
    pub score: RetrieverScore,
}

#[derive(Debug, Clone)]
pub struct SetSimilarityRequest {
    pub column_id: u16,
    pub members: Vec<SetMember>,
    pub candidate_k: usize,
    pub min_jaccard: f32,
    pub limit: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SetSimilarityHit {
    pub row_id: crate::RowId,
    pub estimated_jaccard: f32,
    pub exact_jaccard: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SetSimilarityTrace {
    pub candidate_generation_us: u64,
    pub gather_us: u64,
    pub parse_us: u64,
    pub score_us: u64,
    pub candidate_count: usize,
    pub verified_count: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SearchRequest {
    pub must: Vec<Condition>,
    pub retrievers: Vec<NamedRetriever>,
    pub fusion: Fusion,
    pub rerank: Option<Rerank>,
    pub limit: usize,
    pub projection: Option<Vec<u16>>,
}

#[derive(Debug, Clone, Copy)]
pub struct SearchAfter {
    pub final_score: f64,
    pub row_id: crate::RowId,
    pub returned_count: usize,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Rerank {
    ExactVector {
        embedding_column: u16,
        query: Vec<f32>,
        metric: VectorMetric,
        candidate_limit: usize,
        weight: f64,
    },
    CrossEncoder {
        text_column: u16,
        query: String,
        provider: crate::EmbeddingProviderRef,
        candidate_limit: usize,
        weight: f64,
    },
    AdjacentPairs {
        candidate_limit: usize,
        weight: f64,
    },
}

impl SearchRequest {
    /// These modes require local authorization and a single pinned generation.
    pub fn requires_local_search(&self) -> bool {
        matches!(self.fusion, Fusion::WeightedZScore)
            || matches!(
                self.rerank,
                Some(Rerank::CrossEncoder { .. } | Rerank::AdjacentPairs { .. })
            )
            || self
                .retrievers
                .iter()
                .any(|leg| matches!(leg.retriever, Retriever::LearnedSparse { .. }))
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct NamedRetriever {
    pub name: String,
    pub weight: f64,
    pub retriever: Retriever,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum Fusion {
    ReciprocalRank { constant: u32 },
    WeightedZScore,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ComponentScore {
    pub retriever_name: std::sync::Arc<str>,
    pub rank: usize,
    pub raw_score: RetrieverScore,
    pub contribution: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub row_id: crate::RowId,
    pub cells: Vec<(u16, crate::Value)>,
    pub components: Vec<ComponentScore>,
    pub fused_score: f64,
    pub exact_rerank_score: Option<f32>,
    pub final_score: f64,
    /// One-based rank after optional reranking.
    pub final_rank: usize,
}

/// A conjunctive query. Empty ⇒ all rows.
#[derive(Debug, Clone, Default)]
pub struct Query {
    pub conditions: Vec<Condition>,
    pub limit: Option<usize>,
    pub offset: usize,
}

impl Query {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn and(mut self, c: Condition) -> Self {
        self.conditions.push(c);
        self
    }
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }
    pub fn with_offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }
    pub fn pk(key: Vec<u8>) -> Self {
        Self::new().and(Condition::Pk(key))
    }
}

/// Canonical 64-bit cache key for a conjunctive native query + optional
/// projection at `epoch` (Phase 19.1 / 19.6). Conditions are commutative (they
/// are ANDed), so each condition is hashed into its own 64-bit digest, the
/// digests are sorted, then folded together — two queries with the same
/// semantics in a different order produce the same key. Within a condition,
/// `BitmapIn` values are deduped+sorted and the `SparseMatch` query is sorted
/// by token id. `epoch` is folded in so a `commit()` (which bumps it) orphans
/// every prior entry without an explicit sweep.
pub fn canonical_query_key(
    conditions: &[Condition],
    projection: Option<&[u16]>,
    epoch: u64,
) -> u64 {
    canonical_query_key_with_version(QUERY_CACHE_KEY_VERSION, conditions, projection, epoch)
}

const QUERY_CACHE_KEY_VERSION: u64 = 2;

fn canonical_query_key_with_version(
    version: u64,
    conditions: &[Condition],
    projection: Option<&[u16]>,
    epoch: u64,
) -> u64 {
    let fold = |seed: u64, b: u64| -> u64 { seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(b) };
    let mut acc = fold(0xA5A5_A5A5_A5A5_A5A5, version);
    acc = fold(acc, epoch);
    // Order-independent: per-condition digests, sorted, then folded.
    let mut digests: Vec<u64> = conditions.iter().map(hash_condition).collect();
    digests.sort_unstable();
    let n = digests.len() as u64;
    acc = fold(acc, n);
    for d in digests {
        acc = fold(acc, d);
    }
    // Projection: sorted column ids (None ⇒ "all columns", distinct from any
    // explicit projection incl. one listing every column, by intent).
    match projection {
        Some(p) => {
            let mut p = p.to_vec();
            p.sort_unstable();
            p.dedup();
            acc = fold(acc, 0x5E);
            acc = fold(acc, p.len() as u64);
            for id in p {
                acc = fold(acc, id as u64);
            }
        }
        None => {
            acc = fold(acc, 0xA5);
        }
    }
    acc
}

/// Hash a single condition into a 64-bit digest (order-independent w.r.t. its
/// siblings; see [`canonical_query_key`]). Floats are hashed via `to_bits` for
/// determinism.
fn hash_condition(c: &Condition) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    match c {
        Condition::Pk(k) => {
            0u8.hash(&mut h);
            k.hash(&mut h);
        }
        Condition::BitmapEq { column_id, value } => {
            1u8.hash(&mut h);
            column_id.hash(&mut h);
            value.hash(&mut h);
        }
        Condition::BitmapIn { column_id, values } => {
            2u8.hash(&mut h);
            column_id.hash(&mut h);
            let mut v: Vec<&Vec<u8>> = values.iter().collect();
            v.sort();
            v.dedup();
            v.len().hash(&mut h);
            for b in v {
                b.hash(&mut h);
            }
        }
        Condition::Ann {
            column_id,
            query,
            k,
        } => {
            3u8.hash(&mut h);
            column_id.hash(&mut h);
            k.hash(&mut h);
            for f in query {
                f.to_bits().hash(&mut h);
            }
        }
        Condition::FmContains { column_id, pattern } => {
            4u8.hash(&mut h);
            column_id.hash(&mut h);
            pattern.hash(&mut h);
        }
        Condition::FmContainsAll {
            column_id,
            patterns,
        } => {
            5u8.hash(&mut h);
            column_id.hash(&mut h);
            let mut sorted: Vec<&[u8]> = patterns.iter().map(|p| p.as_slice()).collect();
            sorted.sort();
            sorted.dedup();
            sorted.len().hash(&mut h);
            for p in sorted {
                p.hash(&mut h);
            }
        }
        Condition::Range { column_id, lo, hi } => {
            6u8.hash(&mut h);
            column_id.hash(&mut h);
            lo.hash(&mut h);
            hi.hash(&mut h);
        }
        Condition::RangeF64 {
            column_id,
            lo,
            lo_inclusive,
            hi,
            hi_inclusive,
        } => {
            7u8.hash(&mut h);
            column_id.hash(&mut h);
            lo.to_bits().hash(&mut h);
            lo_inclusive.hash(&mut h);
            hi.to_bits().hash(&mut h);
            hi_inclusive.hash(&mut h);
        }
        Condition::SparseMatch {
            column_id,
            query,
            k,
        } => {
            8u8.hash(&mut h);
            column_id.hash(&mut h);
            k.hash(&mut h);
            let mut q: Vec<(u32, u32)> = query.iter().map(|(t, w)| (*t, w.to_bits())).collect();
            q.sort_by_key(|(t, _)| *t);
            for (t, wb) in q {
                t.hash(&mut h);
                wb.hash(&mut h);
            }
        }
        Condition::MinHashSimilar {
            column_id,
            query,
            k,
        } => {
            9u8.hash(&mut h);
            column_id.hash(&mut h);
            k.hash(&mut h);
            let mut q = query.clone();
            q.sort_unstable();
            q.dedup();
            for t in q {
                t.hash(&mut h);
            }
        }
        Condition::IsNull { column_id } => {
            10u8.hash(&mut h);
            column_id.hash(&mut h);
        }
        Condition::IsNotNull { column_id } => {
            11u8.hash(&mut h);
            column_id.hash(&mut h);
        }
        Condition::BytesPrefix { column_id, prefix } => {
            12u8.hash(&mut h);
            column_id.hash(&mut h);
            prefix.hash(&mut h);
        }
    }
    h.finish()
}

const CURSOR_REQUEST_HASH_VERSION: u64 = 1;

fn cursor_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn cursor_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn cursor_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn cursor_bytes(out: &mut Vec<u8>, value: &[u8]) {
    cursor_u64(out, value.len() as u64);
    out.extend_from_slice(value);
}

fn cursor_condition(condition: &Condition) -> Vec<u8> {
    let mut out = Vec::new();
    match condition {
        Condition::Pk(value) => {
            out.push(0);
            cursor_bytes(&mut out, value);
        }
        Condition::BitmapEq { column_id, value } => {
            out.push(1);
            cursor_u16(&mut out, *column_id);
            cursor_bytes(&mut out, value);
        }
        Condition::BitmapIn { column_id, values } => {
            out.push(2);
            cursor_u16(&mut out, *column_id);
            let mut values = values.clone();
            values.sort();
            values.dedup();
            cursor_u64(&mut out, values.len() as u64);
            for value in values {
                cursor_bytes(&mut out, &value);
            }
        }
        Condition::Ann {
            column_id,
            query,
            k,
        } => {
            out.push(3);
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, *k as u64);
            cursor_u64(&mut out, query.len() as u64);
            for value in query {
                cursor_u32(&mut out, value.to_bits());
            }
        }
        Condition::FmContains { column_id, pattern } => {
            out.push(4);
            cursor_u16(&mut out, *column_id);
            cursor_bytes(&mut out, pattern);
        }
        Condition::FmContainsAll {
            column_id,
            patterns,
        } => {
            out.push(5);
            cursor_u16(&mut out, *column_id);
            let mut patterns = patterns.clone();
            patterns.sort();
            patterns.dedup();
            cursor_u64(&mut out, patterns.len() as u64);
            for pattern in patterns {
                cursor_bytes(&mut out, &pattern);
            }
        }
        Condition::Range { column_id, lo, hi } => {
            out.push(6);
            cursor_u16(&mut out, *column_id);
            out.extend_from_slice(&lo.to_le_bytes());
            out.extend_from_slice(&hi.to_le_bytes());
        }
        Condition::RangeF64 {
            column_id,
            lo,
            lo_inclusive,
            hi,
            hi_inclusive,
        } => {
            out.push(7);
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, lo.to_bits());
            out.push(u8::from(*lo_inclusive));
            cursor_u64(&mut out, hi.to_bits());
            out.push(u8::from(*hi_inclusive));
        }
        Condition::SparseMatch {
            column_id,
            query,
            k,
        } => {
            out.push(8);
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, *k as u64);
            let mut query: Vec<_> = query
                .iter()
                .map(|(token, weight)| (*token, weight.to_bits()))
                .collect();
            query.sort_unstable();
            cursor_u64(&mut out, query.len() as u64);
            for (token, weight) in query {
                cursor_u32(&mut out, token);
                cursor_u32(&mut out, weight);
            }
        }
        Condition::MinHashSimilar {
            column_id,
            query,
            k,
        } => {
            out.push(9);
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, *k as u64);
            let mut query = query.clone();
            query.sort_unstable();
            query.dedup();
            cursor_u64(&mut out, query.len() as u64);
            for value in query {
                cursor_u64(&mut out, value);
            }
        }
        Condition::IsNull { column_id } => {
            out.push(10);
            cursor_u16(&mut out, *column_id);
        }
        Condition::IsNotNull { column_id } => {
            out.push(11);
            cursor_u16(&mut out, *column_id);
        }
        Condition::BytesPrefix { column_id, prefix } => {
            out.push(12);
            cursor_u16(&mut out, *column_id);
            cursor_bytes(&mut out, prefix);
        }
    }
    out
}

fn cursor_conditions(out: &mut Vec<u8>, conditions: &[Condition]) {
    let mut encoded: Vec<_> = conditions.iter().map(cursor_condition).collect();
    encoded.sort();
    encoded.dedup();
    cursor_u64(out, encoded.len() as u64);
    for condition in encoded {
        cursor_bytes(out, &condition);
    }
}

fn cursor_projection(out: &mut Vec<u8>, projection: Option<&[u16]>) {
    match projection {
        Some(projection) => {
            out.push(1);
            let mut projection = projection.to_vec();
            projection.sort_unstable();
            projection.dedup();
            cursor_u64(out, projection.len() as u64);
            for column in projection {
                cursor_u16(out, column);
            }
        }
        None => out.push(0),
    }
}

fn cursor_set_member(member: &SetMember) -> Vec<u8> {
    let mut out = Vec::new();
    match member {
        SetMember::String(value) => {
            out.push(0);
            cursor_bytes(&mut out, value.as_bytes());
        }
        SetMember::Number(value) => {
            out.push(1);
            cursor_bytes(&mut out, value.to_string().as_bytes());
        }
        SetMember::Boolean(value) => {
            out.push(2);
            out.push(u8::from(*value));
        }
    }
    out
}

fn cursor_retriever(retriever: &Retriever) -> Vec<u8> {
    let mut out = Vec::new();
    match retriever {
        Retriever::Ann {
            column_id,
            query,
            k,
        } => {
            out.push(0);
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, *k as u64);
            cursor_u64(&mut out, query.len() as u64);
            for value in query {
                cursor_u32(&mut out, value.to_bits());
            }
        }
        Retriever::Sparse {
            column_id,
            query,
            k,
        } => {
            out.push(1);
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, *k as u64);
            let mut query: Vec<_> = query
                .iter()
                .map(|(token, weight)| (*token, weight.to_bits()))
                .collect();
            query.sort_unstable();
            cursor_u64(&mut out, query.len() as u64);
            for (token, weight) in query {
                cursor_u32(&mut out, token);
                cursor_u32(&mut out, weight);
            }
        }
        Retriever::MinHash {
            column_id,
            members,
            k,
        } => {
            out.push(2);
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, *k as u64);
            let mut members: Vec<_> = members.iter().map(cursor_set_member).collect();
            members.sort();
            members.dedup();
            cursor_u64(&mut out, members.len() as u64);
            for member in members {
                cursor_bytes(&mut out, &member);
            }
        }
        Retriever::Bm25 {
            column_id,
            query,
            k,
        }
        | Retriever::LearnedSparse {
            column_id,
            query,
            k,
        } => {
            out.push(if matches!(retriever, Retriever::Bm25 { .. }) {
                3
            } else {
                4
            });
            cursor_u16(&mut out, *column_id);
            cursor_u64(&mut out, *k as u64);
            cursor_bytes(&mut out, query.as_bytes());
        }
    }
    out
}

fn cursor_sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}

/// Versioned, canonical request hash for native-query cursor binding.
pub fn canonical_query_cursor_hash(
    table: &str,
    conditions: &[Condition],
    projection: Option<&[u16]>,
) -> [u8; 32] {
    let mut out = Vec::new();
    cursor_u64(&mut out, CURSOR_REQUEST_HASH_VERSION);
    out.push(0);
    cursor_bytes(&mut out, table.as_bytes());
    cursor_conditions(&mut out, conditions);
    cursor_projection(&mut out, projection);
    cursor_sha256(&out)
}

/// Versioned, canonical request hash for scored-search cursor binding.
pub fn canonical_search_cursor_hash(table: &str, request: &SearchRequest) -> [u8; 32] {
    let mut out = Vec::new();
    cursor_u64(&mut out, CURSOR_REQUEST_HASH_VERSION);
    out.push(1);
    cursor_bytes(&mut out, table.as_bytes());
    cursor_conditions(&mut out, &request.must);
    let mut retrievers: Vec<Vec<u8>> = request
        .retrievers
        .iter()
        .map(|named| {
            let mut encoded = Vec::new();
            cursor_bytes(&mut encoded, named.name.as_bytes());
            cursor_u64(&mut encoded, named.weight.to_bits());
            cursor_bytes(&mut encoded, &cursor_retriever(&named.retriever));
            encoded
        })
        .collect();
    retrievers.sort();
    cursor_u64(&mut out, retrievers.len() as u64);
    for retriever in retrievers {
        cursor_bytes(&mut out, &retriever);
    }
    match request.fusion {
        Fusion::WeightedZScore => out.push(1),
        Fusion::ReciprocalRank { constant } => {
            out.push(0);
            cursor_u32(&mut out, constant);
        }
    }
    match &request.rerank {
        Some(Rerank::CrossEncoder {
            text_column,
            query,
            provider,
            candidate_limit,
            weight,
        }) => {
            out.push(2);
            cursor_u16(&mut out, *text_column);
            cursor_bytes(&mut out, query.as_bytes());
            cursor_bytes(
                &mut out,
                &bincode::serialize(provider).expect("serializable model identity"),
            );
            cursor_u64(&mut out, *candidate_limit as u64);
            cursor_u64(&mut out, weight.to_bits());
        }
        Some(Rerank::AdjacentPairs {
            candidate_limit,
            weight,
        }) => {
            out.push(3);
            cursor_u64(&mut out, *candidate_limit as u64);
            cursor_u64(&mut out, weight.to_bits());
        }
        Some(Rerank::ExactVector {
            embedding_column,
            query,
            metric,
            candidate_limit,
            weight,
        }) => {
            out.push(1);
            cursor_u16(&mut out, *embedding_column);
            out.push(match metric {
                VectorMetric::Cosine => 0,
                VectorMetric::DotProduct => 1,
                VectorMetric::Euclidean => 2,
            });
            cursor_u64(&mut out, *candidate_limit as u64);
            cursor_u64(&mut out, weight.to_bits());
            cursor_u64(&mut out, query.len() as u64);
            for value in query {
                cursor_u32(&mut out, value.to_bits());
            }
        }
        None => out.push(0),
    }
    cursor_projection(&mut out, request.projection.as_deref());
    cursor_sha256(&out)
}

/// Extract the column IDs referenced by a slice of conditions (Phase 19.1
/// hardening (c)). `Pk` references no user column (it's a row-id lookup) so it
/// contributes nothing. Used for conservative column-based cache invalidation:
/// a commit touching any of these columns may change the result.
pub fn condition_columns(conditions: &[Condition]) -> Vec<u16> {
    let mut cols: Vec<u16> = conditions
        .iter()
        .filter_map(|c| match c {
            Condition::Pk(_) => None,
            Condition::BitmapEq { column_id, .. }
            | Condition::BitmapIn { column_id, .. }
            | Condition::BytesPrefix { column_id, .. }
            | Condition::Ann { column_id, .. }
            | Condition::FmContains { column_id, .. }
            | Condition::FmContainsAll { column_id, .. }
            | Condition::Range { column_id, .. }
            | Condition::RangeF64 { column_id, .. }
            | Condition::SparseMatch { column_id, .. }
            | Condition::MinHashSimilar { column_id, .. }
            | Condition::IsNull { column_id }
            | Condition::IsNotNull { column_id } => Some(*column_id),
        })
        .collect();
    cols.sort_unstable();
    cols.dedup();
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_chains() {
        let q = Query::pk(b"k".to_vec()).and(Condition::Range {
            column_id: 1,
            lo: 0,
            hi: 10,
        });
        assert_eq!(q.conditions.len(), 2);
    }

    #[test]
    fn ann_candidate_distance_variants_are_metric_distinct() {
        assert_eq!(
            AnnCandidateDistance::Hamming(3),
            AnnCandidateDistance::Hamming(3)
        );
        assert_ne!(
            AnnCandidateDistance::Hamming(0),
            AnnCandidateDistance::Cosine(0.0)
        );
        assert_eq!(
            AnnCandidateDistance::Cosine(0.25),
            AnnCandidateDistance::Cosine(0.25)
        );
    }

    /// Phase 19.6: order-independent canonicalization — the same conditions in a
    /// different order, and a `BitmapIn` with shuffled/duplicate values, all
    /// produce the same key.
    #[test]
    fn canonical_key_is_order_independent() {
        let e = 7u64;
        let a = Query::new()
            .and(Condition::Range {
                column_id: 1,
                lo: 0,
                hi: 10,
            })
            .and(Condition::BitmapEq {
                column_id: 2,
                value: b"x".to_vec(),
            });
        let b = Query::new()
            .and(Condition::BitmapEq {
                column_id: 2,
                value: b"x".to_vec(),
            })
            .and(Condition::Range {
                column_id: 1,
                lo: 0,
                hi: 10,
            });
        assert_eq!(
            canonical_query_key(&a.conditions, None, e),
            canonical_query_key(&b.conditions, None, e),
            "condition order must not affect the key"
        );

        let minhash = Condition::MinHashSimilar {
            column_id: 4,
            query: vec![3, 1, 1, 2],
            k: 5,
        };
        let minhash_canonical = Condition::MinHashSimilar {
            column_id: 4,
            query: vec![1, 2, 3],
            k: 5,
        };
        assert_eq!(
            canonical_query_key(std::slice::from_ref(&minhash), None, e),
            canonical_query_key(&[minhash_canonical], None, e),
        );

        let fm = Condition::FmContainsAll {
            column_id: 4,
            patterns: vec![b"b".to_vec(), b"a".to_vec(), b"a".to_vec()],
        };
        let fm_canonical = Condition::FmContainsAll {
            column_id: 4,
            patterns: vec![b"a".to_vec(), b"b".to_vec()],
        };
        assert_eq!(
            canonical_query_key(std::slice::from_ref(&fm), None, e),
            canonical_query_key(&[fm_canonical], None, e),
        );
        assert_ne!(
            canonical_query_key(std::slice::from_ref(&fm), None, e),
            canonical_query_key(std::slice::from_ref(&minhash), None, e),
        );
        assert_ne!(
            canonical_query_key_with_version(1, &a.conditions, None, e),
            canonical_query_key_with_version(2, &a.conditions, None, e),
        );

        // BitmapIn dedup + sort.
        let ordered = Condition::BitmapIn {
            column_id: 3,
            values: vec![b"a".to_vec(), b"b".to_vec(), b"c".to_vec()],
        };
        let shuffled = Condition::BitmapIn {
            column_id: 3,
            values: vec![b"c".to_vec(), b"a".to_vec(), b"a".to_vec(), b"b".to_vec()],
        };
        assert_eq!(
            canonical_query_key(std::slice::from_ref(&ordered), None, e),
            canonical_query_key(&[shuffled], None, e),
            "BitmapIn values must dedup+sort"
        );

        // Epoch changes the key (invalidation).
        assert_ne!(
            canonical_query_key(&a.conditions, None, e),
            canonical_query_key(&a.conditions, None, e + 1),
            "epoch must fold into the key"
        );

        // Projection None vs explicit differs (by intent).
        let proj = vec![1u16, 2];
        assert_ne!(
            canonical_query_key(&a.conditions, None, e),
            canonical_query_key(&a.conditions, Some(&proj), e),
            "None projection must differ from an explicit projection"
        );
        // Projection order-independence.
        let proj_rev = vec![2u16, 1];
        assert_eq!(
            canonical_query_key(&a.conditions, Some(&proj), e),
            canonical_query_key(&a.conditions, Some(&proj_rev), e),
        );

        let budget = AiExecutionContext::new(None, 2);
        budget.consume(1).unwrap();
        assert!(matches!(
            budget.consume(2),
            Err(crate::MongrelError::WorkBudgetExceeded)
        ));
        budget.cancel();
        assert!(matches!(
            budget.checkpoint(),
            Err(crate::MongrelError::Cancelled)
        ));

        let expired = AiExecutionContext::new(
            Some(std::time::Instant::now() - std::time::Duration::from_millis(1)),
            1,
        );
        assert!(matches!(
            expired.checkpoint(),
            Err(crate::MongrelError::DeadlineExceeded)
        ));

        let parent = crate::ExecutionControl::new(None);
        let child = AiExecutionContext::with_control(
            parent.child_with_deadline(None),
            10,
            MAX_FUSED_CANDIDATES,
        );
        parent.cancel(crate::CancellationReason::SessionClosed);
        assert!(matches!(
            child.checkpoint(),
            Err(crate::MongrelError::Cancelled)
        ));
    }

    #[test]
    fn cursor_request_hashes_are_canonical_and_semantic() {
        let a = vec![
            Condition::BitmapIn {
                column_id: 2,
                values: vec![b"b".to_vec(), b"a".to_vec(), b"a".to_vec()],
            },
            Condition::Range {
                column_id: 3,
                lo: 1,
                hi: 9,
            },
        ];
        let b = vec![
            Condition::Range {
                column_id: 3,
                lo: 1,
                hi: 9,
            },
            Condition::BitmapIn {
                column_id: 2,
                values: vec![b"a".to_vec(), b"b".to_vec()],
            },
        ];
        assert_eq!(
            canonical_query_cursor_hash("docs", &a, Some(&[2, 1, 2])),
            canonical_query_cursor_hash("docs", &b, Some(&[1, 2])),
        );
        assert_ne!(
            canonical_query_cursor_hash("docs", &a, Some(&[1, 2])),
            canonical_query_cursor_hash("other", &a, Some(&[1, 2])),
        );

        let search = SearchRequest {
            must: a,
            retrievers: vec![NamedRetriever {
                name: "dense".into(),
                weight: 1.0,
                retriever: Retriever::Ann {
                    column_id: 4,
                    query: vec![1.0, -1.0],
                    k: 10,
                },
            }],
            fusion: Fusion::ReciprocalRank { constant: 60 },
            rerank: None,
            limit: 1,
            projection: Some(vec![2, 1]),
        };
        let mut next_page = search.clone();
        next_page.limit = 20;
        next_page.projection = Some(vec![1, 2]);
        assert_eq!(
            canonical_search_cursor_hash("docs", &search),
            canonical_search_cursor_hash("docs", &next_page),
            "page size and projection order must not change search identity",
        );
        next_page.retrievers[0].weight = 2.0;
        assert_ne!(
            canonical_search_cursor_hash("docs", &search),
            canonical_search_cursor_hash("docs", &next_page),
        );
    }
}
