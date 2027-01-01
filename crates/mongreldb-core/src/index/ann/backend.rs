//! Swappable ANN backend contract.
//!
//! Phase 2 (Dense ANN and swappable algorithms) introduces a pluggable backend
//! layer behind [`AnnIndex`]. Today the only backends are the two HNSW
//! implementations in [`crate::index::hnsw`] (`Hnsw` for BinarySign Hamming and
//! `DenseHnsw` for Dense cosine). DiskANN and IVF will land as additional
//! [`AnnBackend`] implementations without reopening the orchestrator.
//!
//! Each backend owns:
//!
//! - its graph/structure storage and its native vector representation
//!   (BinarySign backends store packed-bit vectors; Dense backends store f32
//!   vectors),
//! - its distance metric (reported via [`AnnBackend::metric`]),
//! - cooperative cancellation/deadline checks during insert and search,
//! - checkpoint freeze/thaw (the [`AnnBackendCheckpoint`] envelope is
//!   serialized into the existing `_idx/global.idx` GCM-encrypted record),
//! - a bounded in-memory base+delta layout (the orchestrator holds an immutable
//!   frozen base plus a small mutable active delta per backend; consolidation
//!   replays `entries()`).
//!
//! The orchestrator ([`super::AnnIndex`]) is responsible for dimension,
//! finite-value and zero-norm validation, and for over-fetch + merge across
//! frozen + active layers, and for truncation/tie-breaking by `RowId`. Backends
//! only ever see already-validated f32 vectors on the insert/search path; the
//! BinarySign quantization (f32 → sign bit) lives in the backend itself so the
//! trait surface is uniform.

use crate::index::ann::product::ProductQuantizer;
use crate::index::hnsw::{DenseHnsw, Hnsw};
use crate::query::AiExecutionContext;
use crate::rowid::RowId;
use crate::Result;
use std::collections::BTreeMap;

/// The distance metric a backend ranks results by. Mirrors [`super::AnnDistance`]
/// but lives in the backend layer so a backend can report its metric before the
/// orchestrator assembles a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackendMetric {
    /// Hamming over packed-bit vectors (BinarySign).
    Hamming,
    /// Cosine distance over full-precision f32 vectors (Dense).
    Cosine,
}

/// A single backend's checkpoint payload. One variant per concrete backend so
/// the orchestrator can dispatch thaw without knowing the backend's internals.
///
/// This is the inner payload of [`super::AnnCheckpointPayload`]; the outer
/// envelope carries the quantization tag so a quantization/payload mismatch
/// fails closed.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) enum AnnBackendCheckpoint {
    /// BinarySign HNSW graph (`bytes_per_vec` packed-bit vectors).
    HnswBinarySign { bytes_per_vec: usize, graph: Hnsw },
    /// Dense cosine HNSW graph (full-precision f32 vectors).
    HnswDense { graph: DenseHnsw },
    /// DiskANN (Vamana) single-layer graph over Dense vectors (Phase 4).
    DiskAnn {
        dim: usize,
        r: usize,
        l: usize,
        beam_width: usize,
        alpha: u32,
        graph: crate::index::ann::diskann::DiskAnnBackend,
    },
    /// Product-quantized flat backend: trained codebook + RowId-keyed codes.
    Product {
        dim: usize,
        num_subvectors: usize,
        bits: u8,
        rerank_factor: usize,
        quantizer: ProductQuantizer,
        codes: BTreeMap<RowId, Vec<u8>>,
    },
    /// IVF backend (Phase 5): trained centroids + per-cell inverted lists.
    Ivf {
        dim: usize,
        nlist: usize,
        nprobe: usize,
        centroids: Vec<Vec<f32>>,
        lists: BTreeMap<usize, Vec<(RowId, Vec<f32>)>>,
        seed: u64,
    },
}

/// Result of a bounded-memory exact streaming top-`k` scan over an ANN backend.
pub(crate) struct ExactScanResult<D> {
    pub(crate) hits: Vec<(RowId, D)>,
    pub(crate) has_more: bool,
}

/// The contract every concrete ANN algorithm implements. The orchestrator
/// ([`super::AnnIndex`]) holds one active instance and zero or more frozen
/// immutable instances (the S1C-003 base+delta layout).
///
/// Implementations are boxed (`Box<dyn AnnBackend>`) so new algorithms land as
/// additional variants without modifying the orchestrator dispatch. Clone is
/// supported via [`AnnBackend::clone_box`].
pub(crate) trait AnnBackend: Send + Sync {
    /// The distance metric this backend ranks by.
    fn metric(&self) -> BackendMetric;

    /// Number of indexed rows.
    fn len(&self) -> usize;

    /// True when this backend currently stores a vector for `row_id`.
    fn contains_row(&self, row_id: RowId) -> bool {
        self.entries().iter().any(|(_, id)| *id == row_id)
    }

    /// True when this backend stores more than one entry for the same `RowId`
    /// (e.g., intra-layer clustered-table updates before seal). Backends with
    /// an O(1) latest-node map override this directly.
    fn has_duplicate_rows(&self) -> bool {
        let entries = self.entries();
        let mut seen = std::collections::HashSet::with_capacity(entries.len());
        entries.iter().any(|(_, id)| !seen.insert(*id))
    }

    /// Borrow the lossless full-precision f32 vector for `row_id` if this
    /// backend stores exact f32 vectors with O(1) lookup (`DenseHnsw`).
    fn exact_f32_vector(&self, _row_id: RowId) -> Option<&[f32]> {
        None
    }

    /// Bounded-memory exact streaming top-`k` scan over all stored vectors
    /// passing `accept`. Returns `Ok(None)` when the backend does not support
    /// streaming exact scans.
    fn exact_scan_filtered(
        &self,
        _query: &[f32],
        _k: usize,
        _context: Option<&AiExecutionContext>,
        _accept: &mut dyn FnMut(RowId) -> bool,
    ) -> Result<Option<ExactScanResult<f64>>> {
        Ok(None)
    }

    /// Build any lazy lookup tables under the AI work budget.
    fn prepare_lookups(&self, _context: Option<&AiExecutionContext>) -> Result<()> {
        Ok(())
    }

    /// Whether the backend holds no rows.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Insert an already-validated f32 vector. The orchestrator guarantees the
    /// slice has the configured dimension and finite values; backends may still
    /// run cooperative cancellation via `checkpoint` (returning early on cancel
    /// or deadline). BinarySign backends quantize f32 → sign bits internally.
    fn insert_validated(
        &mut self,
        vec: &[f32],
        row_id: RowId,
        checkpoint: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()>;

    /// Finish backend-specific training before an active delta becomes frozen.
    fn finalize(&mut self, checkpoint: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        checkpoint()
    }

    /// k-nearest candidates from this backend's graph. Returns raw
    /// `(row_id, distance)` pairs as `f64` so a single return type spans both
    /// metrics; the orchestrator converts to [`super::AnnDistance`] based on
    /// [`metric`](AnnBackend::metric). `ef` is the backend's search beam width.
    fn search(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>>;

    /// Exact scores for `row_ids` using each row's latest stored vector.
    /// Missing ids are skipped. The default walks `entries()` under the AI
    /// work budget; concrete backends override this with O(1) lookups.
    fn score_subset(
        &self,
        query: &[f32],
        row_ids: &[RowId],
        k: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>> {
        if k == 0 || row_ids.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(context) = context {
            context.checkpoint()?;
        }
        let wanted: std::collections::HashSet<RowId> = row_ids.iter().copied().collect();
        let mut latest: std::collections::HashMap<RowId, Vec<u8>> =
            std::collections::HashMap::new();
        for (index, (bytes, row_id)) in self.entries().into_iter().enumerate() {
            if index.is_multiple_of(64) {
                if let Some(context) = context {
                    context.checkpoint()?;
                    context.consume(1)?;
                }
            }
            if wanted.contains(&row_id) {
                latest.insert(row_id, bytes);
            }
        }
        let mut scored = Vec::with_capacity(latest.len());
        for row_id in row_ids {
            let Some(bytes) = latest.get(row_id) else {
                continue;
            };
            let distance = match self.metric() {
                BackendMetric::Hamming => {
                    if let Some(context) = context {
                        context.consume(crate::query::work_units(
                            bytes.len(),
                            crate::query::HAMMING_WORK_QUANTUM,
                        ))?;
                    }
                    let query_bits = super::quantize_f32_to_binary_sign(query, bytes.len());
                    f64::from(hamming_bytes(&query_bits, bytes))
                }
                BackendMetric::Cosine => {
                    if bytes.len() != query.len().saturating_mul(4) {
                        return Err(crate::MongrelError::InvalidArgument(format!(
                            "ANN subset vector length {} does not match query dim {}",
                            bytes.len(),
                            query.len()
                        )));
                    }
                    if let Some(context) = context {
                        context.consume(crate::query::work_units(
                            query.len(),
                            crate::query::FLOAT_WORK_QUANTUM,
                        ))?;
                    }
                    let vector = bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|chunk| f32::from_le_bytes(*chunk))
                        .collect::<Vec<_>>();
                    f64::from(cosine_distance(query, &vector))
                }
            };
            scored.push((*row_id, distance));
        }
        scored.sort_by(|left, right| {
            left.1
                .total_cmp(&right.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        scored.truncate(k);
        Ok(scored)
    }

    /// Iterate `(native_bytes, row_id)` for every stored vector, in insertion
    /// order. Used by consolidation (rebuild a fresh base graph from the union
    /// of frozen layers). For BinarySign backends the bytes are the packed-bit
    /// vector; for Dense backends the bytes are the little-endian f32 vector.
    /// Round-trips through [`rebuild_from_entries`](Self::rebuild_from_entries).
    fn entries(&self) -> Vec<(Vec<u8>, RowId)>;

    /// Serialize this backend's graph for checkpoint. The orchestrator wraps
    /// the returned [`AnnBackendCheckpoint`] in its quantization-tagged envelope.
    fn freeze(&self) -> AnnBackendCheckpoint;

    /// Reconstruct an empty active delta backend with the same construction
    /// parameters (used after sealing the active delta into the frozen list).
    fn empty_active(&self) -> Box<dyn AnnBackend>;

    /// Rebuild a fresh backend of the same kind by replaying `entries()` into a
    /// new instance. Used by consolidation: the merged base must be built from
    /// the same entries in the same order with the same deterministic seed, so
    /// the result matches a base-only build.
    fn rebuild_from_entries(&self, entries: &[(Vec<u8>, RowId)]) -> Box<dyn AnnBackend>;

    /// Clone into a boxed value (so `AnnIndex` can clone its active delta).
    fn clone_box(&self) -> Box<dyn AnnBackend>;

    /// Insert a native stored entry into an already-built graph.
    ///
    /// HNSW and DiskANN accept incremental inserts into a cloned frozen base.
    /// IVF and product-quantized backends return `Err` so consolidation falls
    /// back to a deterministic rebuild.
    fn insert_native_entry(&mut self, _bytes: &[u8], _row_id: RowId) -> Result<()> {
        Err(crate::MongrelError::InvalidArgument(
            "ANN backend does not support incremental native inserts".into(),
        ))
    }
}

// ── Hnsw (BinarySign / Hamming) backend ──────────────────────────────────────

impl AnnBackend for Hnsw {
    fn metric(&self) -> BackendMetric {
        BackendMetric::Hamming
    }

    fn len(&self) -> usize {
        Hnsw::len(self)
    }

    fn contains_row(&self, row_id: RowId) -> bool {
        Hnsw::contains_row(self, row_id)
    }

    fn has_duplicate_rows(&self) -> bool {
        Hnsw::has_duplicate_rows(self)
    }

    fn insert_validated(
        &mut self,
        vec: &[f32],
        row_id: RowId,
        checkpoint: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        checkpoint()?;
        let bits = super::quantize_f32_to_binary_sign(vec, self.bytes_per_vec());
        self.insert(bits, row_id);
        Ok(())
    }

    fn search(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>> {
        let bits = super::quantize_f32_to_binary_sign(query, self.bytes_per_vec());
        Ok(self
            .search_with_context(&bits, k, ef, context)?
            .into_iter()
            .map(|(row_id, distance)| (row_id, f64::from(distance)))
            .collect())
    }

    fn score_subset(
        &self,
        query: &[f32],
        row_ids: &[RowId],
        k: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>> {
        let bits = super::quantize_f32_to_binary_sign(query, self.bytes_per_vec());
        Ok(self
            .score_subset_with_context(&bits, row_ids, k, context)?
            .into_iter()
            .map(|(row_id, distance)| (row_id, f64::from(distance)))
            .collect())
    }

    fn exact_scan_filtered(
        &self,
        query: &[f32],
        k: usize,
        context: Option<&AiExecutionContext>,
        accept: &mut dyn FnMut(RowId) -> bool,
    ) -> Result<Option<ExactScanResult<f64>>> {
        let bits = super::quantize_f32_to_binary_sign(query, self.bytes_per_vec());
        let (hits, has_more) = self.exact_scan_filtered_with_context(&bits, k, context, accept)?;
        Ok(Some(ExactScanResult {
            hits: hits
                .into_iter()
                .map(|(row_id, distance)| (row_id, f64::from(distance)))
                .collect(),
            has_more,
        }))
    }

    fn entries(&self) -> Vec<(Vec<u8>, RowId)> {
        Hnsw::entries(self).collect()
    }

    fn freeze(&self) -> AnnBackendCheckpoint {
        AnnBackendCheckpoint::HnswBinarySign {
            bytes_per_vec: self.bytes_per_vec(),
            graph: self.clone(),
        }
    }

    fn empty_active(&self) -> Box<dyn AnnBackend> {
        let (m, ef_construction) = self.options();
        Box::new(Hnsw::new(self.bytes_per_vec(), m, ef_construction))
    }

    fn rebuild_from_entries(&self, entries: &[(Vec<u8>, RowId)]) -> Box<dyn AnnBackend> {
        let (m, ef_construction) = self.options();
        let mut graph = Hnsw::new(self.bytes_per_vec(), m, ef_construction);
        for (bits, row_id) in entries {
            graph.insert(bits.clone(), *row_id);
        }
        Box::new(graph)
    }

    fn clone_box(&self) -> Box<dyn AnnBackend> {
        Box::new(self.clone())
    }

    fn insert_native_entry(&mut self, bytes: &[u8], row_id: RowId) -> Result<()> {
        self.insert(bytes.to_vec(), row_id);
        Ok(())
    }
}

// ── DenseHnsw (Dense / cosine) backend ───────────────────────────────────────

impl AnnBackend for DenseHnsw {
    fn metric(&self) -> BackendMetric {
        BackendMetric::Cosine
    }

    fn len(&self) -> usize {
        DenseHnsw::len(self)
    }

    fn contains_row(&self, row_id: RowId) -> bool {
        DenseHnsw::contains_row(self, row_id)
    }

    fn has_duplicate_rows(&self) -> bool {
        DenseHnsw::has_duplicate_rows(self)
    }

    fn exact_f32_vector(&self, row_id: RowId) -> Option<&[f32]> {
        DenseHnsw::latest_vector(self, row_id)
    }

    fn exact_scan_filtered(
        &self,
        query: &[f32],
        k: usize,
        context: Option<&AiExecutionContext>,
        accept: &mut dyn FnMut(RowId) -> bool,
    ) -> Result<Option<ExactScanResult<f64>>> {
        let (hits, has_more) = self.exact_scan_filtered_with_context(query, k, context, accept)?;
        Ok(Some(ExactScanResult {
            hits: hits
                .into_iter()
                .map(|(row_id, distance)| (row_id, f64::from(distance)))
                .collect(),
            has_more,
        }))
    }

    fn insert_validated(
        &mut self,
        vec: &[f32],
        row_id: RowId,
        checkpoint: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let mut on_checkpoint = || -> Result<()> { checkpoint() };
        self.insert_with_checkpoint(vec.to_vec(), row_id, &mut on_checkpoint)
    }

    fn search(
        &self,
        query: &[f32],
        k: usize,
        ef: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>> {
        Ok(self
            .search_with_context(query, k, ef, context)?
            .into_iter()
            .map(|(row_id, distance)| (row_id, f64::from(distance)))
            .collect())
    }

    fn score_subset(
        &self,
        query: &[f32],
        row_ids: &[RowId],
        k: usize,
        context: Option<&AiExecutionContext>,
    ) -> Result<Vec<(RowId, f64)>> {
        Ok(self
            .score_subset_with_context(query, row_ids, k, context)?
            .into_iter()
            .map(|(row_id, distance)| (row_id, f64::from(distance)))
            .collect())
    }

    fn entries(&self) -> Vec<(Vec<u8>, RowId)> {
        DenseHnsw::entries(self)
            .map(|(vec, row_id)| (vec_to_le_bytes(&vec), row_id))
            .collect()
    }

    fn freeze(&self) -> AnnBackendCheckpoint {
        AnnBackendCheckpoint::HnswDense {
            graph: self.clone(),
        }
    }

    fn empty_active(&self) -> Box<dyn AnnBackend> {
        let (m, ef_construction) = self.options();
        Box::new(DenseHnsw::new(self.dim(), m, ef_construction))
    }

    fn rebuild_from_entries(&self, entries: &[(Vec<u8>, RowId)]) -> Box<dyn AnnBackend> {
        let (m, ef_construction) = self.options();
        let mut graph = DenseHnsw::new(self.dim(), m, ef_construction);
        for (bytes, row_id) in entries {
            let vec = le_bytes_to_vec(bytes, self.dim());
            graph.insert(vec, *row_id);
        }
        Box::new(graph)
    }

    fn clone_box(&self) -> Box<dyn AnnBackend> {
        Box::new(self.clone())
    }

    fn insert_native_entry(&mut self, bytes: &[u8], row_id: RowId) -> Result<()> {
        let vec = le_bytes_to_vec(bytes, self.dim());
        self.insert(vec, row_id);
        Ok(())
    }
}

fn hamming_bytes(left: &[u8], right: &[u8]) -> u32 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a ^ b).count_ones())
        .sum()
}

fn cosine_distance(left: &[f32], right: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut left_norm = 0.0f64;
    let mut right_norm = 0.0f64;
    for (a, b) in left.iter().zip(right.iter()) {
        let a = f64::from(*a);
        let b = f64::from(*b);
        dot += a * b;
        left_norm += a * a;
        right_norm += b * b;
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        return 1.0;
    }
    (1.0 - (dot / (left_norm.sqrt() * right_norm.sqrt()))) as f32
}

fn vec_to_le_bytes(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for value in vec {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn le_bytes_to_vec(bytes: &[u8], dim: usize) -> Vec<f32> {
    debug_assert_eq!(bytes.len(), dim * 4, "dense checkpoint entry size mismatch");
    (0..dim)
        .map(|i| {
            let offset = i * 4;
            f32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ])
        })
        .collect()
}
