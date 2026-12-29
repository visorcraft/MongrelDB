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

use crate::global_idx::section::{SectionDesc, SectionFile};
use crate::rowid::RowId;
use crate::{MongrelError, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

type Postings = HashMap<u32, Vec<(RowId, f32)>>;
/// `(token_id, postings)` snapshot item returned by [`SparseIndex::try_entries`].
pub type SparseTokenPostings = (u32, Vec<(RowId, f32)>);

/// Target logical posting block size in v8 checkpoints: `2730 * 12 = 32_760`
/// bytes so every block boundary is an exact multiple of the 12-byte packed
/// posting width (`row_id: u64 LE || weight_bits: u32 LE`).
pub(crate) const SPARSE_DEFAULT_BLOCK_BYTES: u64 = 2_730 * 12;
pub(crate) const SPARSE_POSTING_WIDTH: u64 = 12;
pub(crate) const SPARSE_TOKEN_DIR_HEADER_LEN: usize = 32;
pub(crate) const SPARSE_TOKEN_DIR_ENTRY_LEN: usize = 24;
const MAX_CACHED_POSTING_BLOCKS: usize = 256;
/// Explicit decoded-byte budget enforced alongside `MAX_CACHED_POSTING_BLOCKS`.
const MAX_CACHED_POSTING_BYTES: usize = 8 * 1024 * 1024;
/// Upper bound on token directory entries accepted from untrusted checkpoints.
const MAX_SPARSE_TOKEN_DIR_ENTRIES: usize = 16_777_216;
/// Cap on per-token Vec preallocation before validating the underlying postings.
const MAX_POSTING_LIST_PREALLOC: usize = 4_096;

#[derive(Debug, Clone, Copy)]
struct TokenDirEntry {
    token_id: u32,
    posting_count: u32,
    stream_offset: u64,
    byte_length: u64,
}

struct DecodedTokenDir {
    block_bytes: u64,
    total_stream_bytes: u64,
    entries: Vec<TokenDirEntry>,
}

struct PostingBlockCache {
    map: HashMap<usize, Arc<Vec<u8>>>,
    order: VecDeque<usize>,
    cached_bytes: usize,
}

impl PostingBlockCache {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
            cached_bytes: 0,
        }
    }

    fn get(&self, idx: usize) -> Option<Arc<Vec<u8>>> {
        self.map.get(&idx).cloned()
    }

    fn insert(&mut self, idx: usize, bytes: Arc<Vec<u8>>) {
        if self.map.contains_key(&idx) {
            return;
        }
        let block_len = bytes.len();
        if block_len > MAX_CACHED_POSTING_BYTES {
            return;
        }
        while self.map.len() >= MAX_CACHED_POSTING_BLOCKS
            || self.cached_bytes.saturating_add(block_len) > MAX_CACHED_POSTING_BYTES
        {
            let Some(evict) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.map.remove(&evict) {
                self.cached_bytes = self.cached_bytes.saturating_sub(removed.len());
            }
        }
        self.order.push_back(idx);
        self.cached_bytes = self.cached_bytes.saturating_add(block_len);
        self.map.insert(idx, bytes);
    }
}

/// Immutable disk-backed sparse inverted-index layer addressed through a v8
/// global index checkpoint. Performs zero posting payload reads on `open()` and
/// authenticates every token directory / posting block lazily on demand via
/// safe positioned reads (`pread` / `read_exact_at`).
pub(crate) struct PersistedSparse {
    section_file: Arc<SectionFile>,
    token_dir_desc: SectionDesc,
    posting_blocks: Vec<SectionDesc>,
    total_postings: u64,
    token_dir: std::sync::OnceLock<Arc<DecodedTokenDir>>,
    token_dir_init_lock: parking_lot::Mutex<()>,
    block_cache: parking_lot::Mutex<PostingBlockCache>,
}

impl PersistedSparse {
    pub(crate) fn new(
        section_file: Arc<SectionFile>,
        token_dir_desc: SectionDesc,
        posting_blocks: Vec<SectionDesc>,
        total_postings: u64,
    ) -> Self {
        Self {
            section_file,
            token_dir_desc,
            posting_blocks,
            total_postings,
            token_dir: std::sync::OnceLock::new(),
            token_dir_init_lock: parking_lot::Mutex::new(()),
            block_cache: parking_lot::Mutex::new(PostingBlockCache::new()),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.total_postings == 0 && self.posting_blocks.is_empty()
    }

    fn load_token_dir(&self) -> Result<Arc<DecodedTokenDir>> {
        if let Some(cached) = self.token_dir.get() {
            return Ok(Arc::clone(cached));
        }
        let _init_guard = self.token_dir_init_lock.lock();
        if let Some(cached) = self.token_dir.get() {
            return Ok(Arc::clone(cached));
        }
        let raw = self.section_file.read_section(&self.token_dir_desc)?;
        if raw.len() < SPARSE_TOKEN_DIR_HEADER_LEN {
            return Err(MongrelError::InvalidArgument(
                "persisted sparse token directory truncated".into(),
            ));
        }
        let block_bytes = u64::from_le_bytes(raw[0..8].try_into().unwrap());
        let total_postings = u64::from_le_bytes(raw[8..16].try_into().unwrap());
        let total_stream_bytes = u64::from_le_bytes(raw[16..24].try_into().unwrap());
        let token_count = u64::from_le_bytes(raw[24..32].try_into().unwrap());
        if block_bytes < SPARSE_POSTING_WIDTH
            || !block_bytes.is_multiple_of(SPARSE_POSTING_WIDTH)
            || total_postings != self.total_postings
            || total_postings.checked_mul(SPARSE_POSTING_WIDTH) != Some(total_stream_bytes)
        {
            return Err(MongrelError::InvalidArgument(
                "persisted sparse token directory header invariants violated".into(),
            ));
        }
        let expected_blocks = if total_stream_bytes == 0 {
            0usize
        } else {
            usize::try_from(total_stream_bytes.div_ceil(block_bytes)).map_err(|_| {
                MongrelError::InvalidArgument("persisted sparse block count overflow".into())
            })?
        };
        if expected_blocks != self.posting_blocks.len() {
            return Err(MongrelError::InvalidArgument(format!(
                "persisted sparse posting block count {} != expected {expected_blocks}",
                self.posting_blocks.len()
            )));
        }
        // Validate every posting block descriptor's decoded length & posting count.
        for (b, desc) in self.posting_blocks.iter().enumerate() {
            let block_start = (b as u64).checked_mul(block_bytes).ok_or_else(|| {
                MongrelError::InvalidArgument("persisted sparse block offset overflow".into())
            })?;
            let block_end = block_start
                .saturating_add(block_bytes)
                .min(total_stream_bytes);
            let expected_block_bytes = block_end.saturating_sub(block_start);
            if expected_block_bytes == 0
                || !expected_block_bytes.is_multiple_of(SPARSE_POSTING_WIDTH)
                || desc.decoded_length != expected_block_bytes
                || desc.aux_u64 != expected_block_bytes / SPARSE_POSTING_WIDTH
            {
                return Err(MongrelError::InvalidArgument(format!(
                    "persisted sparse posting block {b} metadata mismatch: decoded={} aux_u64={} expected_bytes={expected_block_bytes}",
                    desc.decoded_length, desc.aux_u64
                )));
            }
        }
        let expected_len = (SPARSE_TOKEN_DIR_HEADER_LEN as u64)
            .checked_add(
                token_count
                    .checked_mul(SPARSE_TOKEN_DIR_ENTRY_LEN as u64)
                    .ok_or_else(|| {
                        MongrelError::InvalidArgument(
                            "persisted sparse token directory length overflow".into(),
                        )
                    })?,
            )
            .ok_or_else(|| {
                MongrelError::InvalidArgument(
                    "persisted sparse token directory length overflow".into(),
                )
            })?;
        if raw.len() as u64 != expected_len {
            return Err(MongrelError::InvalidArgument(
                "persisted sparse token directory size mismatch".into(),
            ));
        }
        let token_count_usize = usize::try_from(token_count).map_err(|_| {
            MongrelError::InvalidArgument("persisted sparse token count overflow".into())
        })?;
        if token_count_usize > MAX_SPARSE_TOKEN_DIR_ENTRIES {
            return Err(MongrelError::ResourceLimitExceeded {
                resource: "persisted sparse token directory entries",
                requested: token_count_usize,
                limit: MAX_SPARSE_TOKEN_DIR_ENTRIES,
            });
        }
        let mut entries = Vec::new();
        entries.try_reserve_exact(token_count_usize).map_err(|_| {
            MongrelError::ResourceLimitExceeded {
                resource: "persisted sparse token directory reservation",
                requested: token_count_usize,
                limit: MAX_SPARSE_TOKEN_DIR_ENTRIES,
            }
        })?;
        let mut prev_token: Option<u32> = None;
        let mut counted_postings = 0u64;
        let mut expected_stream_offset = 0u64;
        for i in 0..token_count_usize {
            let base = SPARSE_TOKEN_DIR_HEADER_LEN + i * SPARSE_TOKEN_DIR_ENTRY_LEN;
            let token_id = u32::from_le_bytes(raw[base..base + 4].try_into().unwrap());
            let posting_count = u32::from_le_bytes(raw[base + 4..base + 8].try_into().unwrap());
            let stream_offset = u64::from_le_bytes(raw[base + 8..base + 16].try_into().unwrap());
            let byte_length = u64::from_le_bytes(raw[base + 16..base + 24].try_into().unwrap());
            if prev_token.is_some_and(|prev| token_id <= prev) {
                return Err(MongrelError::InvalidArgument(
                    "persisted sparse token directory is not strictly sorted".into(),
                ));
            }
            prev_token = Some(token_id);
            if posting_count == 0
                || stream_offset != expected_stream_offset
                || !stream_offset.is_multiple_of(SPARSE_POSTING_WIDTH)
                || u64::from(posting_count).checked_mul(SPARSE_POSTING_WIDTH) != Some(byte_length)
                || stream_offset
                    .checked_add(byte_length)
                    .is_none_or(|end| end > total_stream_bytes)
            {
                return Err(MongrelError::InvalidArgument(
                    "persisted sparse token directory entry out of bounds or non-contiguous".into(),
                ));
            }
            expected_stream_offset = stream_offset.checked_add(byte_length).ok_or_else(|| {
                MongrelError::InvalidArgument("persisted sparse stream offset overflow".into())
            })?;
            counted_postings = counted_postings
                .checked_add(u64::from(posting_count))
                .ok_or_else(|| {
                    MongrelError::InvalidArgument("persisted sparse posting count overflow".into())
                })?;
            entries.push(TokenDirEntry {
                token_id,
                posting_count,
                stream_offset,
                byte_length,
            });
        }
        if counted_postings != total_postings || expected_stream_offset != total_stream_bytes {
            return Err(MongrelError::InvalidArgument(
                "persisted sparse token directory does not exactly cover posting stream".into(),
            ));
        }
        let decoded = Arc::new(DecodedTokenDir {
            block_bytes,
            total_stream_bytes,
            entries,
        });
        let _ = self.token_dir.set(Arc::clone(&decoded));
        Ok(decoded)
    }

    fn load_block(&self, block_idx: usize, expected_len: usize) -> Result<Arc<Vec<u8>>> {
        self.read_block(block_idx, expected_len, true)
    }

    /// `cache == false` reads the block for a checkpoint rewrite without
    /// warming the cache pinned readers share. Filling that cache here made
    /// a later query on the old generation look like the block was already
    /// resident.
    fn read_block(
        &self,
        block_idx: usize,
        expected_len: usize,
        cache: bool,
    ) -> Result<Arc<Vec<u8>>> {
        if cache {
            if let Some(cached) = self.block_cache.lock().get(block_idx) {
                if cached.len() != expected_len {
                    return Err(MongrelError::InvalidArgument(
                        "persisted sparse posting block length mismatch".into(),
                    ));
                }
                return Ok(cached);
            }
        }
        let desc = self.posting_blocks.get(block_idx).ok_or_else(|| {
            MongrelError::InvalidArgument(format!(
                "persisted sparse block {block_idx} out of bounds"
            ))
        })?;
        if cache {
            crate::trace::OpenProfile::record(|p| {
                p.sparse_posting_blocks_read = p.sparse_posting_blocks_read.saturating_add(1);
            });
            crate::trace::QueryTrace::record(|t| {
                t.sparse_posting_blocks_read = t.sparse_posting_blocks_read.saturating_add(1);
            });
        }
        let bytes = self.section_file.read_section(desc)?;
        if bytes.len() != expected_len {
            return Err(MongrelError::InvalidArgument(format!(
                "persisted sparse posting block {block_idx} len {} != expected {expected_len}",
                bytes.len()
            )));
        }
        let arc = Arc::new(bytes);
        if cache {
            self.block_cache.lock().insert(block_idx, Arc::clone(&arc));
        }
        Ok(arc)
    }

    fn visit_entry_postings(
        &self,
        dir: &DecodedTokenDir,
        entry: TokenDirEntry,
        context: Option<&crate::query::AiExecutionContext>,
        cache: bool,
        visit: &mut impl FnMut(RowId, f32) -> Result<()>,
    ) -> Result<()> {
        let start = entry.stream_offset;
        let end = start + entry.byte_length;
        if start == end {
            return Ok(());
        }
        let block_bytes = dir.block_bytes;
        let first_block = (start / block_bytes) as usize;
        let last_block = ((end - 1) / block_bytes) as usize;
        for b in first_block..=last_block {
            if let Some(ctx) = context {
                ctx.checkpoint()?;
            }
            let block_stream_start = (b as u64) * block_bytes;
            let block_stream_end = (block_stream_start + block_bytes).min(dir.total_stream_bytes);
            let expected_block_len = (block_stream_end - block_stream_start) as usize;
            let block = self.read_block(b, expected_block_len, cache)?;
            let slice_lo = (start.max(block_stream_start) - block_stream_start) as usize;
            let slice_hi = (end.min(block_stream_end) - block_stream_start) as usize;
            let slice = &block[slice_lo..slice_hi];
            // Process in 256-posting chunks (256 * 12 = 3072 bytes) matching owned accounting.
            for chunk in slice.chunks(256 * SPARSE_POSTING_WIDTH as usize) {
                let count = chunk.len() / SPARSE_POSTING_WIDTH as usize;
                if let Some(ctx) = context {
                    ctx.consume(count)?;
                }
                for rec in chunk.as_chunks::<{ SPARSE_POSTING_WIDTH as usize }>().0 {
                    let rid = RowId(u64::from_le_bytes(rec[0..8].try_into().unwrap()));
                    let weight = f32::from_bits(u32::from_le_bytes(rec[8..12].try_into().unwrap()));
                    visit(rid, weight)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn try_visit_postings(
        &self,
        token: u32,
        context: Option<&crate::query::AiExecutionContext>,
        visit: &mut impl FnMut(RowId, f32) -> Result<()>,
    ) -> Result<()> {
        let dir = self.load_token_dir()?;
        if dir.entries.is_empty() {
            return Ok(());
        }
        let Ok(pos) = dir
            .entries
            .binary_search_by_key(&token, |entry| entry.token_id)
        else {
            return Ok(());
        };
        self.visit_entry_postings(&dir, dir.entries[pos], context, true, visit)
    }

    pub(crate) fn try_all_entries(&self) -> Result<Vec<SparseTokenPostings>> {
        let dir = self.load_token_dir()?;
        let mut out = Vec::new();
        out.try_reserve_exact(dir.entries.len()).map_err(|_| {
            MongrelError::ResourceLimitExceeded {
                resource: "persisted sparse entries",
                requested: dir.entries.len(),
                limit: MAX_SPARSE_TOKEN_DIR_ENTRIES,
            }
        })?;
        for &entry in &dir.entries {
            let prealloc = (entry.posting_count as usize).min(MAX_POSTING_LIST_PREALLOC);
            let mut list = Vec::new();
            list.try_reserve_exact(prealloc)
                .map_err(|_| MongrelError::ResourceLimitExceeded {
                    resource: "persisted sparse posting list",
                    requested: prealloc,
                    limit: MAX_POSTING_LIST_PREALLOC,
                })?;
            self.visit_entry_postings(&dir, entry, None, false, &mut |rid, weight| {
                list.push((rid, weight));
                Ok(())
            })?;
            out.push((entry.token_id, list));
        }
        Ok(out)
    }

    /// Exhaustively authenticate and validate the token directory (even when
    /// reporting zero postings) and every persisted posting block.
    pub(crate) fn verify_all(&self) -> Result<()> {
        let dir = self.load_token_dir()?;
        for b in 0..self.posting_blocks.len() {
            let block_stream_start = (b as u64) * dir.block_bytes;
            let block_stream_end =
                (block_stream_start + dir.block_bytes).min(dir.total_stream_bytes);
            let expected_len = (block_stream_end - block_stream_start) as usize;
            let _ = self.load_block(b, expected_len)?;
        }
        Ok(())
    }
}

#[derive(Clone)]
enum SparseLayer {
    Owned(Arc<Postings>),
    Persisted(Arc<PersistedSparse>),
}

impl SparseLayer {
    fn is_empty(&self) -> bool {
        match self {
            Self::Owned(map) => map.is_empty(),
            Self::Persisted(p) => p.is_empty(),
        }
    }

    fn try_visit_postings(
        &self,
        token: u32,
        context: Option<&crate::query::AiExecutionContext>,
        visit: &mut impl FnMut(RowId, f32) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Owned(map) => {
                if let Some(list) = map.get(&token) {
                    for chunk in list.chunks(256) {
                        if let Some(ctx) = context {
                            ctx.consume(chunk.len())?;
                        }
                        for &(rid, weight) in chunk {
                            visit(rid, weight)?;
                        }
                    }
                }
                Ok(())
            }
            Self::Persisted(persisted) => persisted.try_visit_postings(token, context, visit),
        }
    }
}

/// Inverted index over weighted sparse vectors, keyed by token id.
#[derive(Clone)]
pub struct SparseIndex {
    frozen: Arc<Vec<SparseLayer>>,
    active: Postings,
}

/// Fast non-cryptographic hasher for internal `u64` RowId keys in sparse
/// scoring accumulators (bounded by `MAX_RAW_INDEX_CANDIDATES`).
#[derive(Default)]
struct U64IdentityHasher(u64);

impl std::hash::Hasher for U64IdentityHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0.wrapping_mul(0x517c_c1b7_2722_0a95)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.rotate_left(5) ^ u64::from(b);
            h = h.wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type FastRowMap<V> = HashMap<u64, V, std::hash::BuildHasherDefault<U64IdentityHasher>>;

/// Maximum RowId eligible for the O(1) generation-stamped dense accumulator.
/// Bounded to keep per-thread scratch well within L2 cache (~768 KiB max when
/// fully grown; starts empty and grows only to the highest observed RowId < cap).
const MAX_DENSE_SPARSE_SLOTS: usize = 65_536;

struct DenseSparseScratch {
    scores: Vec<f64>,
    marks: Vec<u32>,
    touched: Vec<u32>,
    generation: u32,
}

impl DenseSparseScratch {
    const fn new() -> Self {
        Self {
            scores: Vec::new(),
            marks: Vec::new(),
            touched: Vec::new(),
            generation: 0,
        }
    }

    #[inline]
    fn begin(&mut self) -> u32 {
        self.touched.clear();
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.marks.fill(0);
            self.generation = 1;
        }
        self.generation
    }

    #[inline]
    fn ensure_slot(&mut self, idx: usize) {
        if idx >= self.scores.len() {
            let new_len = (idx + 1).next_power_of_two().min(MAX_DENSE_SPARSE_SLOTS);
            self.scores.resize(new_len, 0.0);
            self.marks.resize(new_len, 0);
        }
    }
}

thread_local! {
    static SPARSE_SCRATCH: std::cell::RefCell<DenseSparseScratch> =
        const { std::cell::RefCell::new(DenseSparseScratch::new()) };
}

#[inline]
pub(crate) fn cmp_sparse_candidate(
    left: &(RowId, f64),
    right: &(RowId, f64),
) -> std::cmp::Ordering {
    right
        .1
        .total_cmp(&left.1)
        .then_with(|| left.0.cmp(&right.0))
}

/// Scored sparse candidates supporting incremental top-k prefix selection
/// without rescanning posting lists across widening iterations.
pub(crate) struct SparseCandidates {
    scored: Vec<(RowId, f64)>,
    sorted_prefix: usize,
}

impl SparseCandidates {
    pub(crate) fn into_scores(self) -> Vec<(RowId, f64)> {
        self.scored
    }

    pub(crate) fn len(&self) -> usize {
        self.scored.len()
    }

    pub(crate) fn select_prefix(
        &mut self,
        k: usize,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<&[(RowId, f64)]> {
        let target = k.min(self.scored.len());
        if target <= self.sorted_prefix {
            return Ok(&self.scored[..target]);
        }
        let rem = &mut self.scored[self.sorted_prefix..];
        let need = target - self.sorted_prefix;
        if let Some(context) = context {
            context.checkpoint()?;
            context.consume(rem.len())?;
        }
        if need >= rem.len() || need.saturating_mul(2) >= rem.len() {
            rem.sort_unstable_by(cmp_sparse_candidate);
            self.sorted_prefix = self.scored.len();
        } else {
            rem.select_nth_unstable_by(need, cmp_sparse_candidate);
            rem[..need].sort_unstable_by(cmp_sparse_candidate);
            self.sorted_prefix = target;
        }
        Ok(&self.scored[..target])
    }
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

    /// Fallible top-k row ids by sparse dot product with `query` (highest score
    /// first), propagating any deferred I/O, checksum, or AEAD integrity error
    /// on persisted layers.
    pub fn try_search(&self, query: &[(u32, f32)], k: usize) -> Result<Vec<(RowId, f64)>> {
        self.try_search_filtered(query, k, |_| true)
    }

    /// Fallible filtered top-k sparse search propagating integrity errors on
    /// persisted layers cleanly.
    pub fn try_search_filtered(
        &self,
        query: &[(u32, f32)],
        k: usize,
        allowed: impl Fn(RowId) -> bool,
    ) -> Result<Vec<(RowId, f64)>> {
        let mut scores: FastRowMap<f64> = FastRowMap::default();
        for &(token, q_weight) in query {
            let qw = f64::from(q_weight);
            self.try_visit_postings(token, None, |rid, d_weight| {
                if allowed(rid) {
                    *scores.entry(rid.0).or_insert(0.0) += qw * f64::from(d_weight);
                }
                Ok(())
            })?;
        }
        let mut ranked: Vec<(RowId, f64)> = scores
            .into_iter()
            .map(|(rid, score)| (RowId(rid), score))
            .collect();
        if ranked.len() > k {
            ranked.select_nth_unstable_by(k, cmp_sparse_candidate);
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(cmp_sparse_candidate);
        Ok(ranked)
    }

    /// Top-k row ids by sparse dot product with `query` (highest score first).
    ///
    /// For persisted v8 indexes, prefer [`Self::try_search`] to handle deferred
    /// storage/integrity errors without panicking.
    pub fn search(&self, query: &[(u32, f32)], k: usize) -> Vec<(RowId, f64)> {
        self.try_search(query, k).unwrap_or_else(|e| {
            panic!("persisted SparseIndex integrity/I/O error (use SparseIndex::try_search): {e}")
        })
    }

    /// Filtered top-k sparse search. For persisted v8 indexes, prefer
    /// [`Self::try_search_filtered`].
    pub fn search_filtered(
        &self,
        query: &[(u32, f32)],
        k: usize,
        allowed: impl Fn(RowId) -> bool,
    ) -> Vec<(RowId, f64)> {
        self.try_search_filtered(query, k, allowed)
            .unwrap_or_else(|e| {
                panic!(
                    "persisted SparseIndex integrity/I/O error (use SparseIndex::try_search_filtered): {e}"
                )
            })
    }

    /// Visit all postings for `token` across every persisted, frozen, and active
    /// layer in deterministic layer order, propagating I/O, checksum, or AEAD
    /// corruption errors cleanly.
    pub(crate) fn try_visit_postings(
        &self,
        token: u32,
        context: Option<&crate::query::AiExecutionContext>,
        mut visit: impl FnMut(RowId, f32) -> Result<()>,
    ) -> Result<()> {
        for layer in self.frozen.iter() {
            layer.try_visit_postings(token, context, &mut visit)?;
        }
        if let Some(list) = self.active.get(&token) {
            for chunk in list.chunks(256) {
                if let Some(ctx) = context {
                    ctx.consume(chunk.len())?;
                }
                for &(rid, weight) in chunk {
                    visit(rid, weight)?;
                }
            }
        }
        Ok(())
    }

    /// Collect deduplicated candidate row IDs matching any query token in a
    /// single posting pass (charging traversal work once), sorted by `RowId`.
    pub(crate) fn candidate_row_ids_with_context(
        &self,
        query: &[(u32, f32)],
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<RowId>> {
        let mut seen: FastRowMap<()> = FastRowMap::default();
        for &(token, _) in query {
            if let Some(context) = context {
                context.checkpoint()?;
            }
            self.try_visit_postings(token, context, |rid, _| {
                if !seen.contains_key(&rid.0) {
                    if seen.len() >= crate::query::MAX_RAW_INDEX_CANDIDATES {
                        return Err(crate::MongrelError::WorkBudgetExceeded);
                    }
                    seen.insert(rid.0, ());
                }
                Ok(())
            })?;
        }
        let mut out: Vec<RowId> = seen.into_keys().map(RowId).collect();
        out.sort_unstable();
        Ok(out)
    }

    /// Score all matching candidates once in posting traversal order, returning
    /// an incremental top-k selector that avoids rescanning postings on widening.
    pub(crate) fn score_candidates(
        &self,
        query: &[(u32, f32)],
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<SparseCandidates> {
        use std::collections::hash_map::Entry;
        crate::trace::QueryTrace::record(|trace| {
            trace.sparse_scoring_passes = trace.sparse_scoring_passes.saturating_add(1);
        });
        SPARSE_SCRATCH.with(|cell| {
            let Ok(mut scratch) = cell.try_borrow_mut() else {
                // Re-entrant fallback on the same thread: standalone fast hash map.
                let mut scores: FastRowMap<f64> = FastRowMap::default();
                let mut unique_count: usize = 0;
                for &(token, q_weight) in query {
                    if let Some(context) = context {
                        context.checkpoint()?;
                    }
                    let qw = f64::from(q_weight);
                    self.try_visit_postings(token, context, |rid, d_weight| {
                        let delta = qw * f64::from(d_weight);
                        match scores.entry(rid.0) {
                            Entry::Occupied(mut occ) => {
                                *occ.get_mut() += delta;
                            }
                            Entry::Vacant(vac) => {
                                if unique_count >= crate::query::MAX_RAW_INDEX_CANDIDATES {
                                    return Err(crate::MongrelError::WorkBudgetExceeded);
                                }
                                vac.insert(0.0 + delta);
                                unique_count += 1;
                            }
                        }
                        Ok(())
                    })?;
                }
                let scored: Vec<(RowId, f64)> = scores
                    .into_iter()
                    .map(|(rid, score)| (RowId(rid), score))
                    .collect();
                return Ok(SparseCandidates {
                    scored,
                    sorted_prefix: 0,
                });
            };

            let cur_gen = scratch.begin();
            let mut overflow: FastRowMap<f64> = FastRowMap::default();
            let mut unique_count: usize = 0;
            for &(token, q_weight) in query {
                if let Some(context) = context {
                    context.checkpoint()?;
                }
                let qw = f64::from(q_weight);
                self.try_visit_postings(token, context, |rid, d_weight| {
                    let delta = qw * f64::from(d_weight);
                    if rid.0 < MAX_DENSE_SPARSE_SLOTS as u64 {
                        let idx = rid.0 as usize;
                        scratch.ensure_slot(idx);
                        if scratch.marks[idx] == cur_gen {
                            scratch.scores[idx] += delta;
                        } else {
                            if unique_count >= crate::query::MAX_RAW_INDEX_CANDIDATES {
                                return Err(crate::MongrelError::WorkBudgetExceeded);
                            }
                            scratch.marks[idx] = cur_gen;
                            // `0.0 + delta` normalizes `-0.0` identically to
                            // `*entry.or_insert(0.0) += delta`.
                            scratch.scores[idx] = 0.0 + delta;
                            scratch.touched.push(idx as u32);
                            unique_count += 1;
                        }
                    } else {
                        match overflow.entry(rid.0) {
                            Entry::Occupied(mut occ) => {
                                *occ.get_mut() += delta;
                            }
                            Entry::Vacant(vac) => {
                                if unique_count >= crate::query::MAX_RAW_INDEX_CANDIDATES {
                                    return Err(crate::MongrelError::WorkBudgetExceeded);
                                }
                                vac.insert(0.0 + delta);
                                unique_count += 1;
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            let mut scored = Vec::with_capacity(scratch.touched.len() + overflow.len());
            for &idx in &scratch.touched {
                scored.push((RowId(u64::from(idx)), scratch.scores[idx as usize]));
            }
            for (rid, score) in overflow {
                scored.push((RowId(rid), score));
            }
            Ok(SparseCandidates {
                scored,
                sorted_prefix: 0,
            })
        })
    }

    pub fn search_with_context(
        &self,
        query: &[(u32, f32)],
        k: usize,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>> {
        let mut candidates = self.score_candidates(query, context)?;
        if k == 0 {
            if let Some(context) = context {
                context.consume(candidates.len())?;
            }
            return Ok(Vec::new());
        }
        Ok(candidates.select_prefix(k, context)?.to_vec())
    }

    /// Fallible candidate row-id lookup propagating integrity errors on
    /// persisted layers cleanly.
    pub fn try_candidate_row_ids(&self, query: &[(u32, f32)]) -> Result<Vec<RowId>> {
        let mut row_ids = std::collections::HashSet::new();
        for &(token, _) in query {
            self.try_visit_postings(token, None, |row_id, _| {
                row_ids.insert(row_id);
                Ok(())
            })?;
        }
        Ok(row_ids.into_iter().collect())
    }

    /// Candidate row ids sharing any query token. For persisted v8 indexes,
    /// prefer [`Self::try_candidate_row_ids`].
    pub fn candidate_row_ids(&self, query: &[(u32, f32)]) -> Vec<RowId> {
        self.try_candidate_row_ids(query).unwrap_or_else(|e| {
            panic!(
                "persisted SparseIndex integrity/I/O error (use SparseIndex::try_candidate_row_ids): {e}"
            )
        })
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty() && self.frozen.iter().all(SparseLayer::is_empty)
    }

    /// Construct a lazy disk-backed [`SparseIndex`] from a v8 persisted layer.
    /// Retains the persisted handle unconditionally so deferred authentication
    /// and exhaustive `check()` never silently bypass an empty/malformed layer.
    pub(crate) fn from_persisted(persisted: Arc<PersistedSparse>) -> Self {
        Self {
            frozen: Arc::new(vec![SparseLayer::Persisted(persisted)]),
            active: HashMap::new(),
        }
    }

    /// Fallible snapshot of inverted lists (sorted by token id when collected)
    /// for checkpointing to `_idx/global.idx`. Propagates corruption on any
    /// persisted layer instead of silently dropping postings.
    pub fn try_entries(&self) -> Result<Vec<SparseTokenPostings>> {
        let mut entries = HashMap::<u32, Vec<(RowId, f32)>>::new();
        for layer in self.frozen.iter() {
            match layer {
                SparseLayer::Owned(postings) => {
                    for (&token, list) in postings.as_ref() {
                        entries.entry(token).or_default().extend(list);
                    }
                }
                SparseLayer::Persisted(persisted) => {
                    for (token, list) in persisted.try_all_entries()? {
                        entries.entry(token).or_default().extend(list);
                    }
                }
            }
        }
        for (&token, list) in &self.active {
            entries.entry(token).or_default().extend(list);
        }
        Ok(entries.into_iter().collect())
    }

    /// Snapshot the inverted lists for checkpointing to `_idx/global.idx`.
    /// For persisted v8 indexes, prefer [`Self::try_entries`].
    pub fn entries(&self) -> Vec<SparseTokenPostings> {
        self.try_entries().unwrap_or_else(|e| {
            panic!("persisted SparseIndex integrity/I/O error (use SparseIndex::try_entries): {e}")
        })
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

    pub(crate) fn seal(&mut self) {
        if self.active.is_empty() {
            return;
        }
        Arc::make_mut(&mut self.frozen).push(SparseLayer::Owned(Arc::new(std::mem::take(
            &mut self.active,
        ))));
        if self.frozen.len() >= crate::MAX_READ_GENERATION_LAYERS {
            self.consolidate();
        }
    }

    fn consolidate(&mut self) {
        let Ok(entries) = self.try_entries() else {
            return;
        };
        let mut postings = HashMap::new();
        for (token, list) in entries {
            postings.insert(token, list);
        }
        self.frozen = Arc::new(vec![SparseLayer::Owned(Arc::new(postings))]);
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

    #[test]
    fn sparse_candidates_incremental_prefix_matches_full_sort_across_widenings() {
        let mut idx = SparseIndex::new();
        // Mix positive, zero, negative, and tied scores across multiple sealed layers.
        for rid in 0..200u64 {
            let w = ((rid % 17) as f32) - 5.0;
            idx.insert(&[(1, w), (2, (rid % 7) as f32 * 0.5)], RowId(rid));
            if rid % 40 == 39 {
                idx.seal();
            }
        }
        // Duplicate token in query + missing token 999.
        let query = vec![(1, 1.5), (1, -0.5), (2, 2.0), (999, 10.0)];
        let expected_all = idx.search(&query, 500);

        let mut cands = idx.score_candidates(&query, None).unwrap();
        assert_eq!(cands.len(), expected_all.len());
        for breadth in [1usize, 3, 10, 20, 40, 80, 160, 320] {
            let prefix = cands.select_prefix(breadth, None).unwrap();
            let want = &expected_all[..breadth.min(expected_all.len())];
            assert_eq!(
                prefix, want,
                "incremental select_prefix({breadth}) diverged from full sort"
            );
        }
    }

    #[test]
    fn posting_block_cache_enforces_byte_budget_and_oversized_skip() {
        let mut cache = PostingBlockCache::new();
        // A single block larger than the byte budget must not be cached.
        let huge = Arc::new(vec![0u8; MAX_CACHED_POSTING_BYTES + 1]);
        cache.insert(999, huge);
        assert!(cache.get(999).is_none());
        assert_eq!(cache.cached_bytes, 0);

        // Inserting 1 MiB blocks must evict oldest entries once the 8 MiB byte
        // budget is reached, well before hitting the 256-entry count cap.
        let chunk = 1024 * 1024;
        for i in 0..12 {
            cache.insert(i, Arc::new(vec![i as u8; chunk]));
            assert!(
                cache.cached_bytes <= MAX_CACHED_POSTING_BYTES,
                "cached_bytes {} exceeded budget {}",
                cache.cached_bytes,
                MAX_CACHED_POSTING_BYTES
            );
        }
        assert!(cache.get(0).is_none(), "oldest block must be evicted");
        assert!(cache.get(11).is_some(), "newest block must remain cached");
        assert_eq!(cache.map.len(), MAX_CACHED_POSTING_BYTES / chunk);
    }
}
