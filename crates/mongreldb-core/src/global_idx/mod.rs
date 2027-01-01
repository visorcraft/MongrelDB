//! Global index checkpoint — `_idx/global.idx`.
//!
//! Format v8 is section-addressable and independently authenticated so
//! [`crate::engine::Table::open`] loads only the fixed header, directory, eager
//! compact indexes, and tiny FM manifests — reading Sparse posting blocks and
//! FM BWT/Wavelet/SA payloads lazily on demand via safe positioned reads.
//!
//! Legacy v7 checkpoints (both plaintext and whole-file encrypted) remain fully
//! readable through [`v7`] and upgrade automatically to v8 on the next
//! authorized checkpoint.

pub(crate) mod section;
pub(crate) mod v7;
pub(crate) mod v8;

use crate::index::ColumnLearnedRange;
use crate::schema::{IndexKind, Schema};
use crate::{MongrelError, Result};
use bincode::Options;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Legacy v7 sentinel magic (`b"MONGRIDX"`). Kept public for back-compat tests.
pub const IDX_MAGIC: [u8; 8] = *b"MONGRIDX";
/// v8 section-addressable checkpoint magic (`b"MONGIDX8"`).
pub const IDX_MAGIC_V8: [u8; 8] = section::V8_MAGIC;

/// Legacy v7 checkpoint format version (still supported for reading & upgrade).
pub const IDX_VERSION_V7: u16 = 7;

/// Current checkpoint format version.
///
/// `8` — section-addressable fixed-width directory, independently authenticated
/// sections (SHA-256 or per-block AES-256-GCM with AAD), lazy disk-backed
/// SparseIndex posting blocks, and lazy per-segment FM-index loading.
pub const IDX_VERSION: u16 = 8;

pub const IDX_DIR: &str = "_idx";
pub const IDX_FILENAME: &str = "global.idx";
pub(crate) const MAX_INDEX_RECORDS: usize = 65_536;

// Record kind bytes for framed index payloads (shared between v7 and v8).
pub(crate) const K_HOT: u8 = 1;
pub(crate) const K_BITMAP: u8 = 3;
pub(crate) const K_FM: u8 = 4;
pub(crate) const K_ANN: u8 = 5;
pub(crate) const K_SPARSE: u8 = 9;
pub(crate) const K_LEARNED: u8 = 10;
pub(crate) const K_MINHASH: u8 = 11;
pub(crate) const K_BM25: u8 = 12;

/// All in-memory secondary indexes bundled for a single checkpoint write.
pub struct IndexSnapshot<'a> {
    pub hot: &'a crate::index::HotIndex,
    pub bitmap: &'a HashMap<u16, crate::index::BitmapIndex>,
    pub ann: &'a HashMap<u16, crate::index::AnnIndex>,
    pub fm: &'a HashMap<u16, crate::index::FmIndex>,
    pub sparse: &'a HashMap<u16, crate::index::SparseIndex>,
    pub minhash: &'a HashMap<u16, crate::index::MinHashIndex>,
    pub learned_range: &'a HashMap<u16, ColumnLearnedRange>,
}

/// A loaded checkpoint plus the epoch and format version it was built at.
pub struct LoadedIndexes {
    pub(crate) format_version: u16,
    pub(crate) bitmap_current_only: bool,
    pub(crate) bm25_loaded: bool,
    pub(crate) clean_secondary_indexes: bool,
    pub epoch_built: u64,
    pub hot: crate::index::HotIndex,
    pub bitmap: HashMap<u16, crate::index::BitmapIndex>,
    pub ann: HashMap<u16, crate::index::AnnIndex>,
    pub fm: HashMap<u16, crate::index::FmIndex>,
    pub sparse: HashMap<u16, crate::index::SparseIndex>,
    pub minhash: HashMap<u16, crate::index::MinHashIndex>,
    pub learned_range: HashMap<u16, ColumnLearnedRange>,
    pub(crate) bm25: HashMap<u16, crate::index::Bm25Index>,
}

/// Path of the checkpoint file under `dir`.
pub fn path(dir: &Path) -> PathBuf {
    dir.join(IDX_DIR).join(IDX_FILENAME)
}

/// Atomically write a v8 global index checkpoint under `dir` bound to
/// `schema_id = 0`.
///
/// Retained for backward compatibility with direct callers using default
/// `Schema { schema_id: 0, .. }`. Callers using schemas with a non-zero
/// `schema.schema_id` MUST call [`write_atomic_with_schema`] so the strict
/// header schema binding matches on [`read`].
pub fn write_atomic(
    dir: &Path,
    table_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    write_atomic_with_schema(dir, table_id, 0, epoch_built, snap, dek)
}

/// Atomically write a v8 global index checkpoint under `dir` bound to an
/// explicit `schema_id` matching `Schema::schema_id`.
pub fn write_atomic_with_schema(
    dir: &Path,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    let table_root = crate::durable_file::DurableRoot::open(dir)?;
    let idx_root = table_root.create_directory_all_pinned(IDX_DIR)?;
    v8::write_atomic_root(&idx_root, table_id, schema_id, epoch_built, snap, dek)
}

pub(crate) fn write_atomic_root_with_bm25(
    idx_root: &crate::durable_file::DurableRoot,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    bm25: &HashMap<u16, crate::index::Bm25Index>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    v8::write_atomic_root_with_bm25(idx_root, table_id, schema_id, epoch_built, snap, bm25, dek)
}

pub(crate) fn write_atomic_with_schema_and_bm25(
    dir: &Path,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    bm25: &HashMap<u16, crate::index::Bm25Index>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    let table_root = crate::durable_file::DurableRoot::open(dir)?;
    let idx_root = table_root.create_directory_all_pinned(IDX_DIR)?;
    v8::write_atomic_root_with_bm25(&idx_root, table_id, schema_id, epoch_built, snap, bm25, dek)
}

/// Read and validate a v8 (lazy) or legacy v7 checkpoint.
pub fn read(
    dir: &Path,
    expected_table_id: u64,
    schema: &Schema,
    dek: Option<&[u8; 32]>,
) -> Result<Option<LoadedIndexes>> {
    let path = path(dir);
    let file = match crate::durable_file::open_regular_nofollow(&path) {
        Ok(file) => file,
        Err(MongrelError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None)
        }
        Err(error) => return Err(error),
    };
    read_file_dispatch(file, expected_table_id, schema, dek, false)
}

pub(crate) fn read_durable_for(
    root: &crate::durable_file::DurableRoot,
    relative_dir: impl AsRef<Path>,
    expected_table_id: u64,
    schema: &Schema,
    dek: Option<&[u8; 32]>,
) -> Result<Option<LoadedIndexes>> {
    let relative = relative_dir.as_ref().join(IDX_DIR).join(IDX_FILENAME);
    let file = match root.open_regular(relative) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    read_file_dispatch(file, expected_table_id, schema, dek, false)
}

pub(crate) fn read_root(
    idx_root: &crate::durable_file::DurableRoot,
    expected_table_id: u64,
    schema: &Schema,
    dek: Option<&[u8; 32]>,
) -> Result<Option<LoadedIndexes>> {
    let file = match idx_root.open_regular(IDX_FILENAME) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    read_file_dispatch(file, expected_table_id, schema, dek, false)
}

/// Exhaustively verify every section and deferred invariant (every sparse
/// posting block and full FM `Built::validate()` inverse-LF check) for offline
/// integrity verification (`Database::check()`).
pub(crate) fn verify_exhaustive(
    dir: &Path,
    expected_table_id: u64,
    schema: &Schema,
    dek: Option<&[u8; 32]>,
) -> Result<Option<LoadedIndexes>> {
    let path = path(dir);
    let file = match crate::durable_file::open_regular_nofollow(&path) {
        Ok(file) => file,
        Err(MongrelError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None)
        }
        Err(error) => return Err(error),
    };
    read_file_dispatch(file, expected_table_id, schema, dek, true)
}

/// Diagnostic helper exposing `(index_kind, section_role, file_offset)` of
/// every section in a v8 checkpoint for corruption-injection tests.
#[doc(hidden)]
pub fn inspect_v8_section_offsets(
    dir: &Path,
    dek: Option<&[u8; 32]>,
) -> Result<Vec<(u8, u8, u64)>> {
    v8::inspect_section_offsets(dir, dek)
}

/// Diagnostic helper writing a legacy v7 checkpoint for cross-version upgrade
/// integration tests.
#[doc(hidden)]
pub fn write_atomic_v7_for_test(
    dir: &Path,
    table_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    v7::write_atomic_v7(dir, table_id, epoch_built, snap, dek)
}

/// Diagnostic helper writing a legacy v8 checkpoint without
/// `V8_FLAG_BITMAP_CURRENT_ONLY` (matching v0.70.3 output) for upgrade tests.
#[doc(hidden)]
pub fn write_atomic_v8_legacy_for_test(
    dir: &Path,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    let table_root = crate::durable_file::DurableRoot::open(dir)?;
    let idx_root = table_root.create_directory_all_pinned(IDX_DIR)?;
    v8::write_atomic_root_with_flags(&idx_root, table_id, schema_id, epoch_built, snap, dek, 0)
}

fn read_file_dispatch(
    file: std::fs::File,
    expected_table_id: u64,
    schema: &Schema,
    dek: Option<&[u8; 32]>,
    exhaustive_verify: bool,
) -> Result<Option<LoadedIndexes>> {
    let len = file.metadata()?.len();
    if len < 8 {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("idx_too_short")
        });
        return Ok(None);
    }
    let mut magic = [0u8; 8];
    #[cfg(unix)]
    let magic_ok = section::read_exact_at(&file, 0, &mut magic).is_ok();
    #[cfg(not(unix))]
    let magic_ok = {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = &file;
        f.seek(SeekFrom::Start(0)).is_ok() && f.read_exact(&mut magic).is_ok()
    };
    if !magic_ok {
        return Ok(None);
    }

    if magic == IDX_MAGIC_V8 {
        return match v8::read_file(
            file.try_clone()?,
            expected_table_id,
            schema,
            dek,
            exhaustive_verify,
        )? {
            v8::V8ReadOutcome::Loaded(loaded) => Ok(Some(*loaded)),
            // Genuine v8 envelope rejected (bad MAC, wrong key, schema mismatch,
            // or corrupt section): NEVER fall through into whole-file v7 read.
            v8::V8ReadOutcome::Rejected => Ok(None),
            // Only fall back to encrypted v7 when header/footer did not form a
            // v8 envelope (the 2^-64 random 12-byte nonce collision case).
            v8::V8ReadOutcome::NotV8 if dek.is_some() => {
                v7::read_file(file, expected_table_id, schema, dek)
            }
            v8::V8ReadOutcome::NotV8 => Ok(None),
        };
    }

    // Legacy v7 plaintext (`MONGRIDX`) or encrypted v7 (random 12B nonce prefix).
    v7::read_file(file, expected_table_id, schema, dek)
}

/// Shared manifest-endorsement verdict used by both `Table::open_in` and
/// `Database::check_inner` so open and offline integrity checking enforce the
/// exact same checkpoint acceptance predicate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CheckpointEndorsement {
    /// Manifest has `global_idx_epoch == 0` (no checkpoint endorsed).
    NotEndorsed,
    /// Loaded checkpoint matches the manifest epoch and covers every run.
    Accepted,
    /// Manifest endorses `expected_epoch > 0`, but no valid checkpoint loaded.
    MissingOrUnreadable { expected_epoch: u64 },
    /// Loaded checkpoint's `epoch_built` disagrees with `manifest.global_idx_epoch`.
    EpochMismatch {
        expected_epoch: u64,
        actual_epoch: u64,
    },
    /// At least one active run has `epoch_created > manifest.global_idx_epoch`.
    StaleVsRuns {
        endorsed_epoch: u64,
        newest_run_epoch: u64,
    },
}

pub(crate) fn evaluate_endorsement(
    manifest_global_idx_epoch: u64,
    newest_run_epoch: u64,
    loaded_epoch: Option<u64>,
) -> CheckpointEndorsement {
    if manifest_global_idx_epoch == 0 {
        return CheckpointEndorsement::NotEndorsed;
    }
    if newest_run_epoch > manifest_global_idx_epoch {
        return CheckpointEndorsement::StaleVsRuns {
            endorsed_epoch: manifest_global_idx_epoch,
            newest_run_epoch,
        };
    }
    match loaded_epoch {
        None => CheckpointEndorsement::MissingOrUnreadable {
            expected_epoch: manifest_global_idx_epoch,
        },
        Some(actual) if actual != manifest_global_idx_epoch => {
            CheckpointEndorsement::EpochMismatch {
                expected_epoch: manifest_global_idx_epoch,
                actual_epoch: actual,
            }
        }
        Some(_) => CheckpointEndorsement::Accepted,
    }
}

pub(crate) fn expected_minhash_options(
    column_id: u16,
    schema: &Schema,
) -> crate::schema::MinHashOptions {
    schema
        .indexes
        .iter()
        .find(|index| index.column_id == column_id && index.kind == IndexKind::MinHash)
        .and_then(|index| index.options.minhash.clone())
        .unwrap_or_default()
}

pub(crate) fn expected_bm25_options(column_id: u16, schema: &Schema) -> crate::index::Bm25Options {
    schema
        .indexes
        .iter()
        .find(|index| index.column_id == column_id && index.kind == IndexKind::Bm25)
        .and_then(|index| index.options.bm25.clone())
        .unwrap_or_default()
}

pub(crate) fn expected_learned_range_epsilon(column_id: u16, schema: &Schema) -> usize {
    schema
        .indexes
        .iter()
        .find(|index| index.column_id == column_id && index.kind == IndexKind::LearnedRange)
        .and_then(|index| index.options.learned_range.as_ref())
        .map(|opts| opts.epsilon)
        .unwrap_or(16)
}

pub(crate) fn decode_bounded<T>(bytes: &[u8]) -> Option<T>
where
    T: serde::de::DeserializeOwned,
{
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
        .deserialize(bytes)
        .ok()
}

pub(crate) fn record_matches_schema_kind(kind: u8, column_id: u16, schema: &Schema) -> bool {
    let expected_kind = match kind {
        K_HOT => return column_id == 0,
        K_BITMAP => IndexKind::Bitmap,
        K_FM => IndexKind::FmIndex,
        K_ANN => IndexKind::Ann,
        K_SPARSE => IndexKind::Sparse,
        K_LEARNED => IndexKind::LearnedRange,
        K_MINHASH => IndexKind::MinHash,
        K_BM25 => IndexKind::Bm25,
        _ => return false,
    };
    schema
        .indexes
        .iter()
        .any(|index| index.column_id == column_id && index.kind == expected_kind)
}

pub(crate) fn validate_ann_schema(
    idx: &crate::index::AnnIndex,
    column_id: u16,
    schema: &Schema,
) -> bool {
    let col_def = schema.columns.iter().find(|c| c.id == column_id);
    let expected_dim = col_def
        .and_then(|c| match c.ty {
            crate::schema::TypeId::Embedding { dim } => Some(dim as usize),
            _ => None,
        })
        .unwrap_or(0);
    let options = schema
        .indexes
        .iter()
        .find(|index| index.column_id == column_id && index.kind == IndexKind::Ann)
        .and_then(|index| index.options.ann.clone())
        .unwrap_or_default();
    if !idx.matches_schema(expected_dim, &options) {
        return false;
    }
    if let Some(source) = col_def.and_then(|c| c.embedding_source.as_ref()) {
        match source {
            crate::embedding::EmbeddingSource::GeneratedSparse { .. } => return false,
            crate::embedding::EmbeddingSource::GeneratedColumnSpec { spec } => {
                let Some(identity) = idx.semantic_identity() else {
                    return idx.is_empty();
                };
                if identity.provider_id != spec.provider_id
                    || identity.model_id != spec.model_id
                    || identity.model_version != spec.model_version
                    || identity.dimension as usize != expected_dim
                {
                    return false;
                }
            }
            crate::embedding::EmbeddingSource::ConfiguredModel {
                provider_id,
                model_id,
                model_version,
            } => {
                if let Some(identity) = idx.semantic_identity() {
                    if identity.provider_id != *provider_id
                        || identity.model_id != *model_id
                        || identity.model_version != *model_version
                        || identity.dimension as usize != expected_dim
                    {
                        return false;
                    }
                }
            }
            _ => {}
        }
    }
    true
}

pub(crate) fn kind_label(kind: u8) -> &'static str {
    match kind {
        K_HOT => "hot_primary",
        K_BITMAP => "bitmap",
        K_FM => "fm",
        K_ANN => "ann",
        K_SPARSE => "sparse",
        K_LEARNED => "learned_range",
        K_MINHASH => "minhash",
        K_BM25 => "bm25",
        _ => "unknown",
    }
}

/// Remove the checkpoint (e.g. when the manifest no longer endorses it).
pub fn remove(dir: &Path) {
    let _ = std::fs::remove_file(path(dir));
}

#[derive(Debug, Clone)]
pub struct IndexRecordSize {
    pub kind: &'static str,
    pub column_id: u16,
    pub payload_bytes: u64,
}

/// Inspect per-index payload sizes in a plaintext checkpoint (v8 or v7).
/// Encrypted checkpoints intentionally return an invalid-magic error.
pub fn plaintext_record_sizes(dir: &Path) -> Result<Vec<IndexRecordSize>> {
    let bytes = std::fs::read(path(dir))?;
    if bytes.get(..8) == Some(&IDX_MAGIC_V8) {
        return v8::plaintext_record_sizes_v8(&bytes);
    }
    v7::plaintext_record_sizes_v7(&bytes)
}

#[cfg(test)]
mod tests {
    use super::section::ZSTD_LEVEL;
    use super::v7::{
        compress_body, decompress_body, GlobalIdxBody, Record, BODY_CODEC_RAW, BODY_CODEC_ZSTD,
    };
    use super::*;
    use crate::index::{AnnIndex, BitmapIndex, FmIndex, HotIndex, SparseIndex};
    use crate::rowid::RowId;
    use crate::schema::{ColumnDef, ColumnFlags, IndexDef, IndexOptions, TypeId};
    use sha2::{Digest, Sha256};
    use tempfile::tempdir;

    fn indexed_schema() -> Schema {
        Schema {
            columns: vec![ColumnDef {
                id: 11,
                name: "embedding".into(),
                ty: TypeId::Embedding { dim: 8 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            }],
            indexes: [
                (7, IndexKind::Bitmap),
                (9, IndexKind::FmIndex),
                (11, IndexKind::Ann),
                (13, IndexKind::Sparse),
                (15, IndexKind::MinHash),
            ]
            .into_iter()
            .map(|(column_id, kind)| IndexDef {
                name: format!("idx_{column_id}"),
                column_id,
                kind,
                predicate: None,
                options: IndexOptions::default(),
            })
            .collect(),
            ..Schema::default()
        }
    }

    fn write_v7_body(dir: &Path, body: &GlobalIdxBody) {
        std::fs::create_dir_all(dir.join(IDX_DIR)).unwrap();
        let body_bytes = bincode::serialize(body).unwrap();
        let framed_body = compress_body(&body_bytes).unwrap();
        let mut bytes = IDX_MAGIC.to_vec();
        bytes.extend(framed_body);
        bytes.extend(IDX_MAGIC);
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend(hash);
        std::fs::write(path(dir), bytes).unwrap();
    }

    #[test]
    fn ann_option_mismatch_discards_checkpoint() {
        let dir = tempdir().unwrap();
        let mut ann_map = HashMap::new();
        let mut ann = AnnIndex::new(8);
        ann.insert(&[1.0; 8], RowId(0)).unwrap();
        ann_map.insert(11u16, ann);
        let hot = HotIndex::new();
        let snap = IndexSnapshot {
            hot: &hot,
            bitmap: &HashMap::new(),
            ann: &ann_map,
            fm: &HashMap::new(),
            sparse: &HashMap::new(),
            minhash: &HashMap::new(),
            learned_range: &HashMap::new(),
        };
        write_atomic(dir.path(), 1, 1, snap, None).unwrap();

        let mut schema = indexed_schema();
        schema.indexes.iter_mut().for_each(|index| {
            if index.kind == IndexKind::Ann {
                index.options.ann = Some(crate::schema::AnnOptions {
                    quantization: crate::schema::AnnQuantization::Dense,
                    ..Default::default()
                });
            }
        });
        assert!(read(dir.path(), 1, &schema, None).unwrap().is_none());
    }

    #[test]
    fn roundtrip_all_index_kinds_v8_lazy_sparse_and_fm() {
        let dir = tempdir().unwrap();

        let mut hot = HotIndex::new();
        hot.insert(b"alice".to_vec(), RowId(1));
        hot.insert(b"bob".to_vec(), RowId(2));

        let mut bitmap = HashMap::new();
        let mut bm = BitmapIndex::new();
        bm.insert(b"red".to_vec(), RowId(1));
        bm.insert(b"red".to_vec(), RowId(3));
        bm.insert(b"blue".to_vec(), RowId(5));
        bitmap.insert(7u16, bm);

        let mut fm_map = HashMap::new();
        let mut fm = FmIndex::new();
        fm.insert(b"the quick brown fox".to_vec(), RowId(1));
        fm.insert(b"fox in socks".to_vec(), RowId(2));
        fm_map.insert(9u16, fm);

        let mut ann_map = HashMap::new();
        let mut ann = AnnIndex::new(8);
        ann.insert(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], RowId(0))
            .unwrap();
        ann.insert(&[-1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], RowId(1))
            .unwrap();
        ann_map.insert(11u16, ann);

        let mut sparse_map = HashMap::new();
        let mut sp = SparseIndex::new();
        sp.insert(&[(1, 2.0), (2, 1.0)], RowId(0));
        sp.insert(&[(1, 1.0)], RowId(1));
        sparse_map.insert(13u16, sp);

        let mut minhash_map = HashMap::new();
        let mut mh = crate::index::MinHashIndex::new();
        let toks = |ts: &[&str]| -> Vec<u64> {
            ts.iter()
                .map(|t| crate::index::minhash_token_hash(t))
                .collect()
        };
        mh.insert(&toks(&["a", "b", "c", "d"]), RowId(0));
        mh.insert(&toks(&["x", "y", "z", "w"]), RowId(1));
        minhash_map.insert(15u16, mh);

        let lr_map = HashMap::<u16, ColumnLearnedRange>::new();

        let snap = IndexSnapshot {
            hot: &hot,
            bitmap: &bitmap,
            ann: &ann_map,
            fm: &fm_map,
            sparse: &sparse_map,
            minhash: &minhash_map,
            learned_range: &lr_map,
        };
        write_atomic(dir.path(), 42, 7, snap, None).unwrap();

        // Capture OpenProfile: v8 open MUST read 0 sparse posting blocks,
        // run 0 FM inverse-LF validations, and call 0 SA-IS rebuilds!
        let (loaded, profile) =
            crate::OpenProfile::capture(|| read(dir.path(), 42, &indexed_schema(), None));
        let loaded = loaded.unwrap().expect("checkpoint present");
        assert_eq!(loaded.format_version, IDX_VERSION);
        assert_eq!(loaded.epoch_built, 7);
        assert_eq!(profile.sparse_posting_blocks_read, 0);
        assert_eq!(profile.fm_inverse_lf_validation_ns, 0);
        assert_eq!(profile.fm_build_inner_calls, 0);

        assert_eq!(loaded.hot.get(b"alice"), Some(RowId(1)));
        assert_eq!(loaded.hot.get(b"bob"), Some(RowId(2)));
        let red = loaded.bitmap[&7].get(b"red");
        let red_ids: Vec<u32> = red.iter().collect();
        assert_eq!(red_ids, vec![1, 3]);
        assert_eq!(loaded.fm[&9].try_locate(b"fox").unwrap().len(), 2);
        let top = loaded.ann[&11]
            .search(&[1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], 1)
            .unwrap();
        assert_eq!(top[0].0, RowId(0));
        let sp_top = loaded.sparse[&13]
            .search_with_context(&[(1, 1.0), (2, 1.0)], 2, None)
            .unwrap();
        assert_eq!(sp_top[0].0, RowId(0));
        let mh_top = loaded.minhash[&15].search(&toks(&["a", "b", "c", "d"]), 5);
        assert_eq!(mh_top[0].0, RowId(0));
        assert!(mh_top[0].1 > 0.95);

        let sizes = plaintext_record_sizes(dir.path()).unwrap();
        assert!(sizes
            .iter()
            .any(|s| s.kind == "sparse" && s.payload_bytes > 0));
        assert!(sizes.iter().any(|s| s.kind == "fm" && s.payload_bytes > 0));
    }

    #[test]
    fn v7_checkpoint_opens_and_upgrades_cleanly_to_v8_for_plaintext_and_encrypted() {
        for encrypted in [false, true] {
            let dir = tempdir().unwrap();
            let dek = encrypted.then_some([0x5Au8; 32]);
            let mut fm_map = HashMap::new();
            let mut fm = FmIndex::new();
            fm.insert(b"legacy v7 document".to_vec(), RowId(3));
            fm_map.insert(9u16, fm);
            let mut sparse_map = HashMap::new();
            let mut sp = SparseIndex::new();
            sp.insert(&[(10, 2.5), (20, 1.0)], RowId(3));
            sparse_map.insert(13u16, sp);
            let hot = HotIndex::new();
            let snap = IndexSnapshot {
                hot: &hot,
                bitmap: &HashMap::new(),
                ann: &HashMap::new(),
                fm: &fm_map,
                sparse: &sparse_map,
                minhash: &HashMap::new(),
                learned_range: &HashMap::new(),
            };
            v7::write_atomic_v7(dir.path(), 7, 5, snap, dek.as_ref()).unwrap();

            let loaded_v7 = read(dir.path(), 7, &indexed_schema(), dek.as_ref())
                .unwrap()
                .expect("v7 checkpoint must open");
            assert_eq!(loaded_v7.format_version, IDX_VERSION_V7);
            assert_eq!(loaded_v7.epoch_built, 5);
            assert_eq!(
                loaded_v7.fm[&9].try_locate(b"legacy").unwrap(),
                vec![RowId(3)]
            );
            assert_eq!(
                loaded_v7.sparse[&13]
                    .search_with_context(&[(10, 1.0)], 5, None)
                    .unwrap()[0]
                    .0,
                RowId(3)
            );

            // Re-checkpoint as v8 and verify encrypted v8 has zero plaintext leakage.
            let snap_v8 = IndexSnapshot {
                hot: &loaded_v7.hot,
                bitmap: &loaded_v7.bitmap,
                ann: &loaded_v7.ann,
                fm: &loaded_v7.fm,
                sparse: &loaded_v7.sparse,
                minhash: &loaded_v7.minhash,
                learned_range: &loaded_v7.learned_range,
            };
            write_atomic(dir.path(), 7, 5, snap_v8, dek.as_ref()).unwrap();
            if encrypted {
                let raw_disk = std::fs::read(path(dir.path())).unwrap();
                assert!(
                    !raw_disk
                        .windows(b"legacy v7".len())
                        .any(|w| w == b"legacy v7"),
                    "encrypted v8 leaked FM plaintext"
                );
            }
            let loaded_v8 = read(dir.path(), 7, &indexed_schema(), dek.as_ref())
                .unwrap()
                .expect("upgraded v8 must open");
            assert_eq!(loaded_v8.format_version, IDX_VERSION);
            assert_eq!(
                loaded_v8.fm[&9].try_locate(b"legacy").unwrap(),
                vec![RowId(3)]
            );
            assert_eq!(
                loaded_v8.sparse[&13]
                    .search_with_context(&[(10, 1.0)], 5, None)
                    .unwrap()[0]
                    .0,
                RowId(3)
            );
        }
    }

    #[test]
    fn late_corruption_in_lazy_sparse_and_fm_sections_propagates_errors() {
        for encrypted in [false, true] {
            let dir = tempdir().unwrap();
            let dek = encrypted.then_some([0x33u8; 32]);
            let mut fm_map = HashMap::new();
            let mut fm = FmIndex::new();
            fm.insert(b"hello_world_sentinel_payload".to_vec(), RowId(1));
            fm_map.insert(9u16, fm);
            let mut sparse_map = HashMap::new();
            let mut sp = SparseIndex::new();
            for rid in 0..500u64 {
                sp.insert(&[(42, 1.5), (99, 0.5)], RowId(rid));
            }
            sparse_map.insert(13u16, sp);
            let hot = HotIndex::new();
            write_atomic(
                dir.path(),
                1,
                2,
                IndexSnapshot {
                    hot: &hot,
                    bitmap: &HashMap::new(),
                    ann: &HashMap::new(),
                    fm: &fm_map,
                    sparse: &sparse_map,
                    minhash: &HashMap::new(),
                    learned_range: &HashMap::new(),
                },
                dek.as_ref(),
            )
            .unwrap();

            // Locate the exact byte offsets of the lazy Sparse posting block and
            // lazy FM segment data via the v8 directory, leaving header, directory,
            // eager HOT, sparse token directory, and FM manifest untouched.
            let p = path(dir.path());
            let lazy_offsets: Vec<usize> = inspect_v8_section_offsets(dir.path(), dek.as_ref())
                .unwrap()
                .into_iter()
                .filter_map(|(kind, role, offset)| {
                    let is_lazy = (kind == K_SPARSE && role == section::ROLE_SPARSE_POSTINGS)
                        || (kind == K_FM && role == section::ROLE_FM_SEGMENT_DATA);
                    is_lazy.then_some(offset as usize)
                })
                .collect();
            assert!(
                lazy_offsets.len() >= 2,
                "expected both lazy sparse posting block and lazy FM segment sections"
            );
            let mut bytes = std::fs::read(&p).unwrap();
            for offset in lazy_offsets {
                bytes[offset] ^= 0xFF;
            }
            std::fs::write(&p, &bytes).unwrap();

            // Open succeeds lazily because header + directory are still intact,
            // but querying the corrupted sparse block OR FM segment MUST return Err
            // (never silent empty results!), and exhaustive verify MUST reject!
            let loaded = read(dir.path(), 1, &indexed_schema(), dek.as_ref())
                .unwrap()
                .expect("directory intact for lazy open");
            assert!(
                loaded.sparse[&13]
                    .search_with_context(&[(42, 1.0)], 5, None)
                    .is_err(),
                "corrupt lazy sparse block must return Err, not empty hits"
            );
            assert!(
                loaded.fm[&9].try_locate(b"hello_world").is_err(),
                "corrupt lazy FM segment must return Err, not empty hits"
            );
            assert!(
                verify_exhaustive(dir.path(), 1, &indexed_schema(), dek.as_ref())
                    .unwrap()
                    .is_none(),
                "exhaustive verify must reject corrupt lazy sections"
            );
        }
    }

    #[test]
    fn read_returns_none_when_absent() {
        let dir = tempdir().unwrap();
        assert!(read(dir.path(), 1, &Schema::default(), None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn old_checkpoint_version_is_rejected_for_rebuild() {
        let dir = tempdir().unwrap();
        let body = GlobalIdxBody {
            format_version: IDX_VERSION_V7 - 1,
            table_id: 1,
            epoch_built: 1,
            records: vec![],
        };
        write_v7_body(dir.path(), &body);
        assert!(read(dir.path(), 1, &Schema::default(), None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn detects_corruption() {
        let dir = tempdir().unwrap();
        let hot = HotIndex::new();
        write_atomic(
            dir.path(),
            1,
            1,
            IndexSnapshot {
                hot: &hot,
                bitmap: &HashMap::new(),
                ann: &HashMap::new(),
                fm: &HashMap::new(),
                sparse: &HashMap::new(),
                minhash: &HashMap::new(),
                learned_range: &HashMap::new(),
            },
            None,
        )
        .unwrap();
        let p = path(dir.path());
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[12] ^= 0xFF;
        std::fs::write(&p, bytes).unwrap();
        assert!(read(dir.path(), 1, &Schema::default(), None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn dense_encrypted_checkpoint_roundtrips_and_rejects_tamper() {
        let dir = tempdir().unwrap();
        let dek = [0x42u8; 32];
        let mut ann_map = HashMap::new();
        let mut ann =
            AnnIndex::with_quantization(8, 8, 32, 16, crate::schema::AnnQuantization::Dense);
        let a = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b = [0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        ann.insert(&a, RowId(0)).unwrap();
        ann.insert(&b, RowId(1)).unwrap();
        ann_map.insert(11u16, ann);
        let hot = HotIndex::new();
        let snap = IndexSnapshot {
            hot: &hot,
            bitmap: &HashMap::new(),
            ann: &ann_map,
            fm: &HashMap::new(),
            sparse: &HashMap::new(),
            minhash: &HashMap::new(),
            learned_range: &HashMap::new(),
        };
        write_atomic(dir.path(), 1, 1, snap, Some(&dek)).unwrap();

        let mut schema = indexed_schema();
        schema.indexes.retain(|index| index.kind == IndexKind::Ann);
        schema.indexes.iter_mut().for_each(|index| {
            if index.kind == IndexKind::Ann {
                index.options.ann = Some(crate::schema::AnnOptions {
                    quantization: crate::schema::AnnQuantization::Dense,
                    m: 8,
                    ef_construction: 32,
                    ef_search: 16,
                    ..Default::default()
                });
            }
        });
        assert!(read(dir.path(), 1, &schema, None).unwrap().is_none());
        assert!(read(dir.path(), 1, &schema, Some(&[0u8; 32]))
            .unwrap()
            .is_none());

        let loaded = read(dir.path(), 1, &schema, Some(&dek)).unwrap().unwrap();
        let hits = loaded.ann[&11].search(&a, 1).unwrap();
        assert_eq!(hits[0].0, RowId(0));
        assert!(matches!(
            hits[0].1,
            crate::index::AnnDistance::Cosine(d) if d.abs() < 1e-5
        ));

        let p = path(dir.path());
        let mut bytes = std::fs::read(&p).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&p, bytes).unwrap();
        assert!(read(dir.path(), 1, &schema, Some(&dek)).unwrap().is_none());
    }

    #[test]
    fn checkpoint_is_bound_to_table_and_schema() {
        let dir = tempdir().unwrap();
        let hot = HotIndex::new();
        let mut bitmap = HashMap::new();
        let mut index = BitmapIndex::new();
        index.insert(b"value".to_vec(), RowId(1));
        bitmap.insert(7, index);
        write_atomic(
            dir.path(),
            42,
            1,
            IndexSnapshot {
                hot: &hot,
                bitmap: &bitmap,
                ann: &HashMap::new(),
                fm: &HashMap::new(),
                sparse: &HashMap::new(),
                minhash: &HashMap::new(),
                learned_range: &HashMap::new(),
            },
            None,
        )
        .unwrap();

        assert!(read(dir.path(), 41, &indexed_schema(), None)
            .unwrap()
            .is_none());
        assert!(read(dir.path(), 42, &Schema::default(), None)
            .unwrap()
            .is_none());
        let mut wrong_schema_id = indexed_schema();
        wrong_schema_id.schema_id = 99;
        assert!(read(dir.path(), 42, &wrong_schema_id, None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn duplicate_and_unknown_records_trigger_rebuild() {
        let dir = tempdir().unwrap();
        let bitmap_payload = bincode::serialize(&Vec::<(Vec<u8>, Vec<u8>)>::new()).unwrap();
        let mut body = GlobalIdxBody {
            format_version: IDX_VERSION_V7,
            table_id: 1,
            epoch_built: 1,
            records: vec![
                Record {
                    kind: K_BITMAP,
                    column_id: 7,
                    payload: bitmap_payload.clone(),
                },
                Record {
                    kind: K_BITMAP,
                    column_id: 7,
                    payload: bitmap_payload,
                },
            ],
        };
        write_v7_body(dir.path(), &body);
        assert!(read(dir.path(), 1, &indexed_schema(), None)
            .unwrap()
            .is_none());

        body.records = vec![Record {
            kind: 255,
            column_id: 7,
            payload: Vec::new(),
        }];
        write_v7_body(dir.path(), &body);
        assert!(read(dir.path(), 1, &indexed_schema(), None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn large_checkpoint_over_64_mib_roundtrips() {
        let dir = tempdir().unwrap();
        let entries: Vec<(Vec<u8>, RowId)> = (0u64..1_700_000)
            .map(|i| {
                let mut key = b"large-key-".to_vec();
                key.extend_from_slice(&i.to_le_bytes());
                key.extend_from_slice(&[0u8; 6]);
                (key, RowId(i))
            })
            .collect();
        let payload = bincode::serialize(&entries).unwrap();
        assert!(payload.len() as u64 > 64 * 1024 * 1024);
        let raw_len = payload.len() as u64;
        let body = GlobalIdxBody {
            format_version: IDX_VERSION_V7,
            table_id: 7,
            epoch_built: 3,
            records: vec![Record {
                kind: K_HOT,
                column_id: 0,
                payload,
            }],
        };
        write_v7_body(dir.path(), &body);
        let file_len = std::fs::metadata(path(dir.path())).unwrap().len();
        assert!(file_len < raw_len);

        let loaded = read(dir.path(), 7, &indexed_schema(), None)
            .unwrap()
            .expect("large v7 checkpoint loads");
        assert_eq!(loaded.epoch_built, 3);
        let mut probe = b"large-key-".to_vec();
        probe.extend_from_slice(&1_699_999u64.to_le_bytes());
        probe.extend_from_slice(&[0u8; 6]);
        assert_eq!(loaded.hot.get(&probe), Some(RowId(1_699_999)));

        let sizes = plaintext_record_sizes(dir.path()).unwrap();
        assert_eq!(sizes.len(), 1);
        assert_eq!(sizes[0].kind, "hot_primary");
        assert!(sizes[0].payload_bytes > 64 * 1024 * 1024);
    }

    #[test]
    fn over_claimed_payload_length_fails_closed() {
        let dir = tempdir().unwrap();
        let body = GlobalIdxBody {
            format_version: IDX_VERSION_V7,
            table_id: 1,
            epoch_built: 1,
            records: vec![Record {
                kind: K_HOT,
                column_id: 0,
                payload: vec![1, 2, 3],
            }],
        };
        let mut body_bytes = bincode::serialize(&body).unwrap();
        let payload_len_offset = 2 + 8 + 8 + 8 + 1 + 2;
        body_bytes[payload_len_offset..payload_len_offset + 8]
            .copy_from_slice(&(1u64 << 40).to_le_bytes());
        let framed = compress_body(&body_bytes).unwrap();
        let mut bytes = IDX_MAGIC.to_vec();
        bytes.extend(framed);
        bytes.extend(IDX_MAGIC);
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend(hash);
        std::fs::create_dir_all(dir.path().join(IDX_DIR)).unwrap();
        std::fs::write(path(dir.path()), bytes).unwrap();
        assert!(read(dir.path(), 1, &indexed_schema(), None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn zip_bomb_and_overclaimed_uncompressed_len_fail_closed() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(IDX_DIR)).unwrap();

        let small = zstd::bulk::compress(b"tiny", ZSTD_LEVEL).unwrap();
        let mut framed = Vec::new();
        framed.extend_from_slice(&BODY_CODEC_ZSTD);
        framed.extend_from_slice(&(1u64 << 40).to_le_bytes());
        framed.extend_from_slice(&small);
        let mut bytes = IDX_MAGIC.to_vec();
        bytes.extend(&framed);
        bytes.extend(IDX_MAGIC);
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend(hash);
        std::fs::write(path(dir.path()), &bytes).unwrap();
        assert!(read(dir.path(), 1, &indexed_schema(), None)
            .unwrap()
            .is_none());

        let zeros = vec![0u8; 32 * 1024 * 1024];
        let bomb = zstd::bulk::compress(&zeros, ZSTD_LEVEL).unwrap();
        assert!(bomb.len() < 16 * 1024);
        let mut framed = Vec::new();
        framed.extend_from_slice(&BODY_CODEC_ZSTD);
        framed.extend_from_slice(&(zeros.len() as u64).to_le_bytes());
        framed.extend_from_slice(&bomb);
        let mut bytes = IDX_MAGIC.to_vec();
        bytes.extend(&framed);
        bytes.extend(IDX_MAGIC);
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend(hash);
        std::fs::write(path(dir.path()), &bytes).unwrap();
        assert!(read(dir.path(), 1, &indexed_schema(), None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn legacy_v6_uncompressed_checkpoint_returns_none() {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join(IDX_DIR)).unwrap();
        let body = GlobalIdxBody {
            format_version: 6,
            table_id: 1,
            epoch_built: 1,
            records: vec![],
        };
        let mut bytes = IDX_MAGIC.to_vec();
        bytes.extend(bincode::serialize(&body).unwrap());
        bytes.extend(IDX_MAGIC);
        let hash: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend(hash);
        std::fs::write(path(dir.path()), &bytes).unwrap();
        assert!(read(dir.path(), 1, &Schema::default(), None)
            .unwrap()
            .is_none());
    }

    #[test]
    fn highly_compressible_body_roundtrips_via_raw_codec() {
        let raw_body = vec![0u8; 18 * 1024 * 1024];
        let framed = compress_body(&raw_body).unwrap();
        assert_eq!(&framed[..4], &BODY_CODEC_RAW);
        let decoded = decompress_body(&framed).expect("RAW1 frame must round-trip");
        assert_eq!(decoded.len(), raw_body.len());

        let mut bad_raw = framed[..64].to_vec();
        bad_raw[4..12].copy_from_slice(&(1000u64).to_le_bytes());
        assert!(decompress_body(&bad_raw).is_none());
    }

    #[test]
    fn database_reopen_discards_prior_cache_and_rebuilds_binary_ann_from_rows() {
        use crate::query::{Retriever, RetrieverScore};
        use crate::schema::{AnnOptions, AnnQuantization};
        use crate::{Database, Value};

        let dir = tempdir().unwrap();
        let db_path = dir.path().to_path_buf();
        let schema = Schema {
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "id".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "embedding".into(),
                    ty: TypeId::Embedding { dim: 4 },
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![IndexDef {
                name: "idx_embedding".into(),
                column_id: 2,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        quantization: AnnQuantization::BinarySign,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            }],
            ..Schema::default()
        };

        let (table_id, expected) = {
            let db = Database::create(&db_path).unwrap();
            db.create_table("docs", schema).unwrap();
            for (id, vector) in [
                (1, vec![1.0, -1.0, 1.0, -1.0]),
                (2, vec![-1.0, 1.0, -1.0, 1.0]),
            ] {
                let mut transaction = db.begin();
                transaction
                    .put(
                        "docs",
                        vec![(1, Value::Int64(id)), (2, Value::Embedding(vector))],
                    )
                    .unwrap();
                transaction.commit().unwrap();
            }
            let handle = db.table("docs").unwrap();
            let mut table = handle.lock();
            table.set_mutable_run_spill_bytes(1);
            table.flush().unwrap();
            let expected = table
                .retrieve(&Retriever::Ann {
                    column_id: 2,
                    query: vec![1.0, -1.0, 1.0, -1.0],
                    k: 2,
                })
                .unwrap()
                .into_iter()
                .map(|hit| (hit.row_id, hit.score))
                .collect::<Vec<_>>();
            (table.table_id(), expected)
        };

        let table_dir = db_path
            .join(crate::database::TABLES_DIR)
            .join(table_id.to_string());
        // Replace with an unsupported v6 checkpoint body so reopen discards and rebuilds.
        let body = GlobalIdxBody {
            format_version: 6,
            table_id,
            epoch_built: 1,
            records: vec![],
        };
        write_v7_body(&table_dir, &body);

        let db = Database::open(&db_path).unwrap();
        let handle = db.table("docs").unwrap();
        let mut table = handle.lock();
        let rebuilt = table
            .retrieve(&Retriever::Ann {
                column_id: 2,
                query: vec![1.0, -1.0, 1.0, -1.0],
                k: 2,
            })
            .unwrap()
            .into_iter()
            .map(|hit| (hit.row_id, hit.score))
            .collect::<Vec<_>>();
        assert_eq!(rebuilt.len(), expected.len());
        for ((actual_row, actual_score), (expected_row, expected_score)) in
            rebuilt.into_iter().zip(expected)
        {
            assert_eq!(actual_row, expected_row);
            assert!(matches!(
                (actual_score, expected_score),
                (
                    RetrieverScore::AnnHammingDistance(actual),
                    RetrieverScore::AnnHammingDistance(expected)
                ) if actual == expected
            ));
        }
    }

    type RawTestSection<'a> = (u8, u8, u16, u32, &'a [u8], u64);

    /// Build a validly checksummed plaintext v8 checkpoint file containing
    /// arbitrary section payloads for structural/integrity rejection testing.
    fn write_raw_plaintext_v8(
        dir: &Path,
        table_id: u64,
        schema_id: u64,
        epoch_built: u64,
        raw_sections: &[RawTestSection<'_>],
    ) {
        use super::section::{
            encode_section_payload, SectionDesc, V8_DIR_ENTRY_LEN, V8_FOOTER_LEN, V8_HEADER_LEN,
            V8_MAGIC,
        };
        std::fs::create_dir_all(dir.join(IDX_DIR)).unwrap();
        let mut file_bytes = vec![0u8; V8_HEADER_LEN];
        let mut descs = Vec::with_capacity(raw_sections.len());
        for &(kind, role, col, ord, raw, aux) in raw_sections {
            let (codec, payload) = encode_section_payload(raw).unwrap();
            let offset = file_bytes.len() as u64;
            let digest: [u8; 32] = Sha256::digest(&payload).into();
            file_bytes.extend_from_slice(&payload);
            descs.push(SectionDesc {
                index_kind: kind,
                section_role: role,
                column_id: col,
                segment_ordinal: ord,
                codec,
                offset,
                stored_length: payload.len() as u64,
                decoded_length: raw.len() as u64,
                aux_u64: aux,
                digest,
            });
        }
        let dir_offset = file_bytes.len() as u64;
        let mut dir_plain = Vec::with_capacity(descs.len() * V8_DIR_ENTRY_LEN);
        for d in &descs {
            d.encode_into(&mut dir_plain);
        }
        file_bytes.extend_from_slice(&dir_plain);
        let dir_len = dir_plain.len() as u64;
        let file_len = file_bytes.len() as u64 + V8_FOOTER_LEN as u64;

        let mut hdr = [0u8; V8_HEADER_LEN];
        hdr[0..8].copy_from_slice(&V8_MAGIC);
        hdr[8..10].copy_from_slice(&IDX_VERSION.to_le_bytes());
        hdr[16..24].copy_from_slice(&table_id.to_le_bytes());
        hdr[24..32].copy_from_slice(&schema_id.to_le_bytes());
        hdr[32..40].copy_from_slice(&epoch_built.to_le_bytes());
        hdr[40..56].copy_from_slice(&[0x5Au8; 16]);
        hdr[56..64].copy_from_slice(&dir_offset.to_le_bytes());
        hdr[64..72].copy_from_slice(&dir_len.to_le_bytes());
        hdr[72..76].copy_from_slice(&(descs.len() as u32).to_le_bytes());
        hdr[80..88].copy_from_slice(&file_len.to_le_bytes());
        file_bytes[..V8_HEADER_LEN].copy_from_slice(&hdr);

        let mut h = Sha256::new();
        h.update(hdr);
        h.update(&dir_plain);
        let dir_tag: [u8; 32] = h.finalize().into();

        file_bytes.extend_from_slice(&V8_MAGIC);
        file_bytes.extend_from_slice(&dir_offset.to_le_bytes());
        file_bytes.extend_from_slice(&dir_tag);
        assert_eq!(file_bytes.len() as u64, file_len);
        std::fs::write(path(dir), &file_bytes).unwrap();
    }

    #[test]
    fn malformed_minhash_and_learned_range_snapshots_rejected_without_panic_v8_and_v7() {
        use super::section::ROLE_WHOLE_INDEX;
        use crate::index::learned_range::ColumnLearnedRangeSnapshot;
        use crate::index::minhash::MinHashSnapshot;
        use crate::index::pgm::PgmIndex;

        let mut schema = indexed_schema();
        schema.indexes.push(IndexDef {
            name: "idx_lr".into(),
            column_id: 17,
            kind: IndexKind::LearnedRange,
            predicate: None,
            options: IndexOptions::default(),
        });

        let malformed_minhashes = vec![
            // bands = 0
            MinHashSnapshot {
                permutations: 128,
                bands: 0,
                entries: vec![],
            },
            // permutations % bands != 0
            MinHashSnapshot {
                permutations: 128,
                bands: 3,
                entries: vec![],
            },
            // valid params but mismatched with schema default (128/32)
            MinHashSnapshot {
                permutations: 64,
                bands: 16,
                entries: vec![(RowId(1), vec![1u32; 64])],
            },
            // undersized signature
            MinHashSnapshot {
                permutations: 128,
                bands: 32,
                entries: vec![(RowId(1), vec![1u32; 4])],
            },
        ];

        for bad in malformed_minhashes {
            let payload = bincode::serialize(&bad).unwrap();
            // v8
            let dir_v8 = tempdir().unwrap();
            write_raw_plaintext_v8(
                dir_v8.path(),
                1,
                schema.schema_id,
                1,
                &[(K_MINHASH, ROLE_WHOLE_INDEX, 15, 0, &payload, 0)],
            );
            assert!(
                read(dir_v8.path(), 1, &schema, None).unwrap().is_none(),
                "malformed v8 MinHash snapshot must be rejected cleanly"
            );
            // v7
            let dir_v7 = tempdir().unwrap();
            let body = GlobalIdxBody {
                format_version: 7,
                table_id: 1,
                epoch_built: 1,
                records: vec![super::v7::Record {
                    kind: K_MINHASH,
                    column_id: 15,
                    payload,
                }],
            };
            write_v7_body(dir_v7.path(), &body);
            assert!(
                read(dir_v7.path(), 1, &schema, None).unwrap().is_none(),
                "malformed v7 MinHash snapshot must be rejected cleanly"
            );
        }

        let valid_lr = ColumnLearnedRange::build_i64_with_epsilon(&[(10, 1), (20, 2), (30, 3)], 16);
        let valid_snap = valid_lr.snapshot();
        let bad_pgm_eps =
            ColumnLearnedRange::build_i64_with_epsilon(&[(10, 1), (20, 2)], 32).snapshot();

        let malformed_lrs = vec![
            // row_ids shorter than keys (would panic on slice indexing)
            ColumnLearnedRangeSnapshot {
                keys: valid_snap.keys.clone(),
                row_ids: vec![1],
                pgm: valid_snap.pgm.clone(),
            },
            // unsorted keys
            ColumnLearnedRangeSnapshot {
                keys: vec![300, 100, 200],
                row_ids: vec![1, 2, 3],
                pgm: PgmIndex::build(&[(100, 0), (200, 1), (300, 2)], 16),
            },
            // mismatched epsilon vs schema default (16)
            bad_pgm_eps,
            // non-empty keys with empty PGM segments
            ColumnLearnedRangeSnapshot {
                keys: valid_snap.keys.clone(),
                row_ids: valid_snap.row_ids.clone(),
                pgm: PgmIndex::build(&[], 16),
            },
        ];

        for bad in malformed_lrs {
            let payload = bincode::serialize(&bad).unwrap();
            let dir_v8 = tempdir().unwrap();
            write_raw_plaintext_v8(
                dir_v8.path(),
                1,
                schema.schema_id,
                1,
                &[(K_LEARNED, ROLE_WHOLE_INDEX, 17, 0, &payload, 0)],
            );
            assert!(
                read(dir_v8.path(), 1, &schema, None).unwrap().is_none(),
                "malformed v8 LearnedRange snapshot must be rejected cleanly"
            );
            let dir_v7 = tempdir().unwrap();
            let body = GlobalIdxBody {
                format_version: 7,
                table_id: 1,
                epoch_built: 1,
                records: vec![super::v7::Record {
                    kind: K_LEARNED,
                    column_id: 17,
                    payload,
                }],
            };
            write_v7_body(dir_v7.path(), &body);
            assert!(
                read(dir_v7.path(), 1, &schema, None).unwrap().is_none(),
                "malformed v7 LearnedRange snapshot must be rejected cleanly"
            );
        }
    }

    #[test]
    fn sparse_v8_rejects_noncanonical_empty_and_overlapping_or_gapped_ranges() {
        use super::section::{ROLE_SPARSE_POSTINGS, ROLE_SPARSE_TOKEN_DIR};

        let schema = indexed_schema();

        // 1. Noncanonical empty sparse: token_dir aux_u64 == 0 with a stray posting block.
        let mut empty_dir_raw = Vec::new();
        empty_dir_raw.extend_from_slice(&0u32.to_le_bytes()); // token_count = 0
        empty_dir_raw.extend_from_slice(&12u64.to_le_bytes()); // block_bytes
        empty_dir_raw.extend_from_slice(&0u64.to_le_bytes()); // total_stream_bytes
        let stray_block = [0u8; 12];
        let dir1 = tempdir().unwrap();
        write_raw_plaintext_v8(
            dir1.path(),
            1,
            schema.schema_id,
            1,
            &[
                (K_SPARSE, ROLE_SPARSE_TOKEN_DIR, 13, 0, &empty_dir_raw, 0),
                (K_SPARSE, ROLE_SPARSE_POSTINGS, 13, 0, &stray_block, 1),
            ],
        );
        assert!(
            read(dir1.path(), 1, &schema, None).unwrap().is_none(),
            "noncanonical empty sparse with stray posting block must be rejected"
        );

        // 2. Empty sparse (aux_u64 == 0, no blocks) with corrupt token_dir payload
        //    MUST still be verified and rejected on exhaustive check / lazy read!
        let dir2 = tempdir().unwrap();
        write_raw_plaintext_v8(
            dir2.path(),
            1,
            schema.schema_id,
            1,
            &[(K_SPARSE, ROLE_SPARSE_TOKEN_DIR, 13, 0, b"bad_empty_dir", 0)],
        );
        assert!(
            verify_exhaustive(dir2.path(), 1, &schema, None)
                .unwrap()
                .is_none(),
            "exhaustive verify must catch corrupt empty sparse token directory"
        );

        // 3. Overlapping token ranges covering total_stream_bytes = 24:
        //    token 1: offset 0, len 12; token 2: offset 0, len 12 (overlap + missing tail).
        let mut overlap_dir = Vec::new();
        overlap_dir.extend_from_slice(&2u32.to_le_bytes()); // token_count = 2
        overlap_dir.extend_from_slice(&24u64.to_le_bytes()); // block_bytes = 24
        overlap_dir.extend_from_slice(&24u64.to_le_bytes()); // total_stream_bytes = 24
        for tid in [1u32, 2u32] {
            overlap_dir.extend_from_slice(&tid.to_le_bytes());
            overlap_dir.extend_from_slice(&1u32.to_le_bytes()); // posting_count = 1
            overlap_dir.extend_from_slice(&0u64.to_le_bytes()); // overlapping offset 0!
            overlap_dir.extend_from_slice(&12u64.to_le_bytes()); // byte_length = 12
        }
        let mut postings_24 = Vec::with_capacity(24);
        postings_24.extend_from_slice(&1u64.to_le_bytes());
        postings_24.extend_from_slice(&1.0f32.to_le_bytes());
        postings_24.extend_from_slice(&2u64.to_le_bytes());
        postings_24.extend_from_slice(&1.0f32.to_le_bytes());

        let dir3 = tempdir().unwrap();
        write_raw_plaintext_v8(
            dir3.path(),
            1,
            schema.schema_id,
            1,
            &[
                (K_SPARSE, ROLE_SPARSE_TOKEN_DIR, 13, 0, &overlap_dir, 2),
                (K_SPARSE, ROLE_SPARSE_POSTINGS, 13, 0, &postings_24, 2),
            ],
        );
        assert!(
            verify_exhaustive(dir3.path(), 1, &schema, None)
                .unwrap()
                .is_none(),
            "overlapping sparse token ranges must fail exhaustive verification"
        );
        let lazy3 = read(dir3.path(), 1, &schema, None).unwrap().unwrap();
        assert!(
            lazy3.sparse[&13].try_search(&[(1, 1.0)], 5).is_err(),
            "lazy sparse query must reject overlapping token ranges"
        );

        // 4. Mismatched block posting-count metadata (aux_u64 = 99 != 24/12).
        let mut valid_dir = Vec::new();
        valid_dir.extend_from_slice(&2u32.to_le_bytes());
        valid_dir.extend_from_slice(&24u64.to_le_bytes());
        valid_dir.extend_from_slice(&24u64.to_le_bytes());
        valid_dir.extend_from_slice(&1u32.to_le_bytes());
        valid_dir.extend_from_slice(&1u32.to_le_bytes());
        valid_dir.extend_from_slice(&0u64.to_le_bytes());
        valid_dir.extend_from_slice(&12u64.to_le_bytes());
        valid_dir.extend_from_slice(&2u32.to_le_bytes());
        valid_dir.extend_from_slice(&1u32.to_le_bytes());
        valid_dir.extend_from_slice(&12u64.to_le_bytes());
        valid_dir.extend_from_slice(&12u64.to_le_bytes());

        let dir4 = tempdir().unwrap();
        write_raw_plaintext_v8(
            dir4.path(),
            1,
            schema.schema_id,
            1,
            &[
                (K_SPARSE, ROLE_SPARSE_TOKEN_DIR, 13, 0, &valid_dir, 2),
                (K_SPARSE, ROLE_SPARSE_POSTINGS, 13, 0, &postings_24, 99),
            ],
        );
        assert!(
            verify_exhaustive(dir4.path(), 1, &schema, None)
                .unwrap()
                .is_none(),
            "mismatched block posting count metadata must be rejected"
        );
    }

    #[test]
    fn write_atomic_with_schema_binds_nonzero_schema_id_and_encrypted_v8_never_falls_through_to_v7()
    {
        let dir = tempdir().unwrap();
        let mut schema = indexed_schema();
        schema.schema_id = 42;

        let hot = HotIndex::new();
        let mut sparse_map = HashMap::new();
        let mut sp = SparseIndex::new();
        sp.insert(&[(10, 2.0)], RowId(1));
        sparse_map.insert(13u16, sp);
        let mut fm_map = HashMap::new();
        let mut fm = FmIndex::new();
        fm.insert(b"schema_42_doc".to_vec(), RowId(1));
        fm.seal();
        fm_map.insert(9u16, fm);

        let snap = IndexSnapshot {
            hot: &hot,
            bitmap: &HashMap::new(),
            ann: &HashMap::new(),
            fm: &fm_map,
            sparse: &sparse_map,
            minhash: &HashMap::new(),
            learned_range: &HashMap::new(),
        };
        let dek = [0x33u8; 32];
        write_atomic_with_schema(dir.path(), 7, schema.schema_id, 5, snap, Some(&dek)).unwrap();

        // Matching schema_id + key succeeds.
        let loaded = read(dir.path(), 7, &schema, Some(&dek))
            .unwrap()
            .expect("nonzero schema_id v8 checkpoint must round-trip");
        assert_eq!(loaded.epoch_built, 5);
        assert_eq!(
            loaded.sparse[&13]
                .try_search(&[(10, 1.0)], 5)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            loaded.fm[&9].try_locate(b"schema_42").unwrap(),
            vec![RowId(1)]
        );

        // Wrong schema_id is rejected.
        let mut wrong_schema = schema.clone();
        wrong_schema.schema_id = 41;
        assert!(read(dir.path(), 7, &wrong_schema, Some(&dek))
            .unwrap()
            .is_none());

        // Wrong key on encrypted v8 must NOT fall through to legacy v7!
        let wrong_dek = [0x44u8; 32];
        let (res, prof) =
            crate::trace::OpenProfile::capture(|| read(dir.path(), 7, &schema, Some(&wrong_dek)));
        assert!(res.unwrap().is_none());
        let reason = prof
            .checkpoint_rejection_reason
            .expect("rejection reason recorded");
        assert!(
            reason.starts_with("v8_"),
            "encrypted v8 wrong-key rejection must not fall through to v7; got {reason}"
        );

        // Corrupting the v8 file's lazy sparse & FM sections must make ALL public
        // try_* APIs return Err, and legacy infallible wrappers panic loudly
        // instead of silently returning empty results.
        let plain_dir = tempdir().unwrap();
        let snap2 = IndexSnapshot {
            hot: &hot,
            bitmap: &HashMap::new(),
            ann: &HashMap::new(),
            fm: &fm_map,
            sparse: &sparse_map,
            minhash: &HashMap::new(),
            learned_range: &HashMap::new(),
        };
        write_atomic_with_schema(plain_dir.path(), 7, schema.schema_id, 5, snap2, None).unwrap();
        let loaded_plain = read(plain_dir.path(), 7, &schema, None).unwrap().unwrap();
        // Flip every section payload byte (between header and footer) so BOTH
        // lazy sparse and lazy FM sections fail SHA-256 authentication on demand.
        let p = path(plain_dir.path());
        let mut bytes = std::fs::read(&p).unwrap();
        let end = bytes.len() - super::section::V8_FOOTER_LEN;
        for b in &mut bytes[super::section::V8_HEADER_LEN..end] {
            *b ^= 0xFF;
        }
        std::fs::write(&p, &bytes).unwrap();

        let sp_corrupt = &loaded_plain.sparse[&13];
        assert!(sp_corrupt.try_search(&[(10, 1.0)], 5).is_err());
        assert!(sp_corrupt
            .try_search_filtered(&[(10, 1.0)], 5, |_| true)
            .is_err());
        assert!(sp_corrupt.try_candidate_row_ids(&[(10, 1.0)]).is_err());
        assert!(sp_corrupt.try_entries().is_err());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = sp_corrupt.search(&[(10, 1.0)], 5);
            }))
            .is_err(),
            "infallible SparseIndex::search must not silently swallow corruption"
        );

        let fm_corrupt = &loaded_plain.fm[&9];
        assert!(fm_corrupt.try_locate(b"schema_42").is_err());
        assert!(fm_corrupt.try_count(b"schema_42").is_err());
        assert!(fm_corrupt.try_docs().is_err());
        assert!(fm_corrupt.try_snapshot().is_err());
        assert!(
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = fm_corrupt.locate(b"schema_42");
            }))
            .is_err(),
            "infallible FmIndex::locate must not silently swallow corruption"
        );
    }
}
