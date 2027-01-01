//! Global Index v8 — section-addressable, independently authenticated, lazy-loadable checkpoint.

use super::section::{
    directory_aad, directory_nonce, encode_section_payload, read_exact_at, section_aad,
    section_nonce, try_alloc_zeroed, zstd_max_allowed, SectionDesc, SectionFile,
    V8CheckpointCrypto, CODEC_ZSTD, HARD_ZSTD_CAP_BYTES, MAX_SECTION_STORED_BYTES,
    ROLE_FM_MANIFEST, ROLE_FM_SEGMENT_DATA, ROLE_SPARSE_POSTINGS, ROLE_SPARSE_TOKEN_DIR,
    ROLE_WHOLE_INDEX, V8_DIR_ENTRY_LEN, V8_FLAG_BITMAP_CURRENT_ONLY,
    V8_FLAG_CLEAN_SECONDARY_INDEXES, V8_FLAG_ENCRYPTED, V8_FLAG_HAS_BM25, V8_FOOTER_LEN,
    V8_HEADER_LEN, V8_KNOWN_FLAGS, V8_MAGIC,
};
use super::{
    decode_bounded, expected_bm25_options, expected_learned_range_epsilon,
    expected_minhash_options, record_matches_schema_kind, validate_ann_schema, IndexRecordSize,
    IndexSnapshot, LoadedIndexes, IDX_FILENAME, IDX_VERSION, K_ANN, K_BITMAP, K_BM25, K_FM, K_HOT,
    K_LEARNED, K_MINHASH, K_SPARSE, MAX_INDEX_RECORDS,
};
use crate::index::fm_index::{FmSegmentMeta, PersistedFmSegment};
use crate::index::sparse::{
    PersistedSparse, SPARSE_DEFAULT_BLOCK_BYTES, SPARSE_POSTING_WIDTH, SPARSE_TOKEN_DIR_ENTRY_LEN,
    SPARSE_TOKEN_DIR_HEADER_LEN,
};
use crate::index::{ColumnLearnedRange, ColumnLearnedRangeSnapshot, FmIndex, SparseIndex};
use crate::rowid::RowId;
use crate::schema::Schema;
use crate::{MongrelError, Result};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;
use subtle::ConstantTimeEq;

#[derive(Debug, Clone, Copy)]
struct V8Header {
    flags: u16,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    checkpoint_id: [u8; 16],
    directory_offset: u64,
    directory_length: u64,
    section_count: u32,
    file_length: u64,
}

impl V8Header {
    fn encode(&self) -> [u8; V8_HEADER_LEN] {
        let mut out = [0u8; V8_HEADER_LEN];
        out[0..8].copy_from_slice(&V8_MAGIC);
        out[8..10].copy_from_slice(&IDX_VERSION.to_le_bytes());
        out[10..12].copy_from_slice(&self.flags.to_le_bytes());
        // [12..16] reserved = 0
        out[16..24].copy_from_slice(&self.table_id.to_le_bytes());
        out[24..32].copy_from_slice(&self.schema_id.to_le_bytes());
        out[32..40].copy_from_slice(&self.epoch_built.to_le_bytes());
        out[40..56].copy_from_slice(&self.checkpoint_id);
        out[56..64].copy_from_slice(&self.directory_offset.to_le_bytes());
        out[64..72].copy_from_slice(&self.directory_length.to_le_bytes());
        out[72..76].copy_from_slice(&self.section_count.to_le_bytes());
        // [76..80] reserved = 0
        out[80..88].copy_from_slice(&self.file_length.to_le_bytes());
        out
    }

    fn decode(bytes: &[u8; V8_HEADER_LEN]) -> Option<Self> {
        if bytes[0..8] != V8_MAGIC {
            return None;
        }
        let version = u16::from_le_bytes(bytes[8..10].try_into().ok()?);
        if version != IDX_VERSION {
            return None;
        }
        let flags = u16::from_le_bytes(bytes[10..12].try_into().ok()?);
        if (flags & !V8_KNOWN_FLAGS) != 0 {
            return None;
        }
        if bytes[12..16] != [0u8; 4] || bytes[76..80] != [0u8; 4] {
            return None;
        }
        let mut checkpoint_id = [0u8; 16];
        checkpoint_id.copy_from_slice(&bytes[40..56]);
        Some(Self {
            flags,
            table_id: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
            schema_id: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
            epoch_built: u64::from_le_bytes(bytes[32..40].try_into().ok()?),
            checkpoint_id,
            directory_offset: u64::from_le_bytes(bytes[56..64].try_into().ok()?),
            directory_length: u64::from_le_bytes(bytes[64..72].try_into().ok()?),
            section_count: u32::from_le_bytes(bytes[72..76].try_into().ok()?),
            file_length: u64::from_le_bytes(bytes[80..88].try_into().ok()?),
        })
    }

    fn is_encrypted(&self) -> bool {
        (self.flags & V8_FLAG_ENCRYPTED) != 0
    }

    fn is_bitmap_current_only(&self) -> bool {
        (self.flags & V8_FLAG_BITMAP_CURRENT_ONLY) != 0
    }

    fn has_bm25(&self) -> bool {
        (self.flags & V8_FLAG_HAS_BM25) != 0
    }

    fn has_clean_secondary_indexes(&self) -> bool {
        (self.flags & V8_FLAG_CLEAN_SECONDARY_INDEXES) != 0
    }
}

struct SectionWriter<'a> {
    file: &'a mut std::fs::File,
    cursor: u64,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    checkpoint_id: [u8; 16],
    crypto: Option<&'a V8CheckpointCrypto>,
    sections: Vec<SectionDesc>,
}

impl<'a> SectionWriter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn write_section(
        &mut self,
        index_kind: u8,
        section_role: u8,
        column_id: u16,
        segment_ordinal: u32,
        raw: &[u8],
        aux_u64: u64,
    ) -> Result<()> {
        if self.sections.len() >= MAX_INDEX_RECORDS {
            return Err(MongrelError::ResourceLimitExceeded {
                resource: "global index v8 sections",
                requested: self.sections.len() + 1,
                limit: MAX_INDEX_RECORDS,
            });
        }
        let (codec, payload) = encode_section_payload(raw)?;
        let decoded_length = raw.len() as u64;
        let offset = self.cursor;
        let (stored_bytes, digest) = if let Some(crypto) = self.crypto {
            let stored_length = (payload.len() as u64).checked_add(16).ok_or_else(|| {
                MongrelError::InvalidArgument("v8 section length overflow".into())
            })?;
            let desc = SectionDesc {
                index_kind,
                section_role,
                column_id,
                segment_ordinal,
                codec,
                offset,
                stored_length,
                decoded_length,
                digest: [0u8; 32],
                aux_u64,
            };
            let nonce = section_nonce(&desc);
            let aad = section_aad(
                self.table_id,
                self.schema_id,
                self.epoch_built,
                &self.checkpoint_id,
                &desc,
            );
            let ct = crate::encryption::encrypt_section_with_aad(
                &crypto.aead_key,
                &nonce,
                &payload,
                &aad,
            )?;
            debug_assert_eq!(ct.len() as u64, stored_length);
            (ct, [0u8; 32])
        } else {
            let digest: [u8; 32] = Sha256::digest(&payload).into();
            (payload, digest)
        };
        let stored_length = stored_bytes.len() as u64;
        self.file.write_all(&stored_bytes)?;
        self.cursor = self
            .cursor
            .checked_add(stored_length)
            .ok_or_else(|| MongrelError::InvalidArgument("v8 file offset overflow".into()))?;
        self.sections.push(SectionDesc {
            index_kind,
            section_role,
            column_id,
            segment_ordinal,
            codec,
            offset,
            stored_length,
            decoded_length,
            digest,
            aux_u64,
        });
        Ok(())
    }
}

/// Stream a v8 section-addressable checkpoint atomically to `idx_root/global.idx`.
pub(crate) fn write_atomic_root(
    idx_root: &crate::durable_file::DurableRoot,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    write_atomic_root_inner(
        idx_root,
        table_id,
        schema_id,
        epoch_built,
        snap,
        None,
        dek,
        V8_FLAG_BITMAP_CURRENT_ONLY | V8_FLAG_CLEAN_SECONDARY_INDEXES,
    )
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
    write_atomic_root_inner(
        idx_root,
        table_id,
        schema_id,
        epoch_built,
        snap,
        Some(bm25),
        dek,
        V8_FLAG_BITMAP_CURRENT_ONLY | V8_FLAG_HAS_BM25 | V8_FLAG_CLEAN_SECONDARY_INDEXES,
    )
}

pub(crate) fn write_atomic_root_with_flags(
    idx_root: &crate::durable_file::DurableRoot,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    dek: Option<&[u8; 32]>,
    extra_flags: u16,
) -> Result<()> {
    write_atomic_root_inner(
        idx_root,
        table_id,
        schema_id,
        epoch_built,
        snap,
        None,
        dek,
        extra_flags,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_atomic_root_inner(
    idx_root: &crate::durable_file::DurableRoot,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    bm25: Option<&HashMap<u16, crate::index::Bm25Index>>,
    dek: Option<&[u8; 32]>,
    extra_flags: u16,
) -> Result<()> {
    let mut checkpoint_id = [0u8; 16];
    getrandom::fill(&mut checkpoint_id)
        .map_err(|e| MongrelError::Encryption(format!("v8 checkpoint id rng: {e}")))?;
    let crypto = dek
        .map(|k| V8CheckpointCrypto::derive(k, &checkpoint_id, table_id, schema_id, epoch_built));

    idx_root.write_atomic_stream::<_, MongrelError>(IDX_FILENAME, |file| {
        // Reserve fixed 88-byte header slot; finalized after directory is written.
        file.write_all(&[0u8; V8_HEADER_LEN])?;
        let mut sw = SectionWriter {
            file,
            cursor: V8_HEADER_LEN as u64,
            table_id,
            schema_id,
            epoch_built,
            checkpoint_id,
            crypto: crypto.as_ref(),
            sections: Vec::new(),
        };

        // 1. HOT primary key index.
        let hot_entries = snap.hot.entries();
        if !hot_entries.is_empty() {
            let payload = bincode::serialize(&hot_entries)?;
            sw.write_section(
                K_HOT,
                ROLE_WHOLE_INDEX,
                0,
                0,
                &payload,
                hot_entries.len() as u64,
            )?;
        }

        // 2. Bitmap indexes (sorted by column_id for determinism).
        let mut bm_cols: Vec<u16> = snap.bitmap.keys().copied().collect();
        bm_cols.sort_unstable();
        for cid in bm_cols {
            let entries = snap.bitmap[&cid].entries();
            if !entries.is_empty() {
                let payload = bincode::serialize(&entries)?;
                sw.write_section(
                    K_BITMAP,
                    ROLE_WHOLE_INDEX,
                    cid,
                    0,
                    &payload,
                    entries.len() as u64,
                )?;
            }
        }

        // 3. ANN indexes.
        let mut ann_cols: Vec<u16> = snap.ann.keys().copied().collect();
        ann_cols.sort_unstable();
        for cid in ann_cols {
            let ann = &snap.ann[&cid];
            if !ann.is_empty() {
                let payload = ann.freeze();
                sw.write_section(K_ANN, ROLE_WHOLE_INDEX, cid, 0, &payload, ann.len() as u64)?;
            }
        }

        // 4. MinHash indexes.
        let mut mh_cols: Vec<u16> = snap.minhash.keys().copied().collect();
        mh_cols.sort_unstable();
        for cid in mh_cols {
            let mh = &snap.minhash[&cid];
            if !mh.is_empty() {
                let payload = bincode::serialize(&mh.snapshot())?;
                sw.write_section(K_MINHASH, ROLE_WHOLE_INDEX, cid, 0, &payload, 0)?;
            }
        }

        // 5. Learned-range indexes.
        let mut lr_cols: Vec<u16> = snap.learned_range.keys().copied().collect();
        lr_cols.sort_unstable();
        for cid in lr_cols {
            let payload = bincode::serialize(&snap.learned_range[&cid].snapshot())?;
            sw.write_section(K_LEARNED, ROLE_WHOLE_INDEX, cid, 0, &payload, 0)?;
        }

        // 5b. BM25 indexes (explicit section for every declared BM25 column,
        //     including empty indexes, so `V8_FLAG_HAS_BM25` attests section completeness).
        if let Some(bm25_map) = bm25 {
            let mut bm_cols: Vec<u16> = bm25_map.keys().copied().collect();
            bm_cols.sort_unstable();
            for cid in bm_cols {
                let idx = &bm25_map[&cid];
                let payload = bincode::serialize(&idx.snapshot())?;
                sw.write_section(K_BM25, ROLE_WHOLE_INDEX, cid, 0, &payload, 0)?;
            }
        }

        // 6. Sparse indexes (sorted fixed-width token dir + independently verified 32 KiB posting blocks).
        let mut sp_cols: Vec<u16> = snap.sparse.keys().copied().collect();
        sp_cols.sort_unstable();
        for cid in sp_cols {
            let sp = &snap.sparse[&cid];
            if sp.is_empty() {
                continue;
            }
            let mut entries: Vec<(u32, Vec<(RowId, f32)>)> = sp
                .try_entries()?
                .into_iter()
                .filter(|(_, list)| !list.is_empty())
                .collect();
            if entries.is_empty() {
                continue;
            }
            entries.sort_unstable_by_key(|(token_id, _)| *token_id);
            let mut total_postings = 0u64;
            for (_, list) in &entries {
                total_postings =
                    total_postings
                        .checked_add(list.len() as u64)
                        .ok_or_else(|| {
                            MongrelError::InvalidArgument("sparse total postings overflow".into())
                        })?;
            }
            let total_stream_bytes = total_postings
                .checked_mul(SPARSE_POSTING_WIDTH)
                .ok_or_else(|| {
                    MongrelError::InvalidArgument("sparse posting stream size overflow".into())
                })?;
            let mut block_bytes = SPARSE_DEFAULT_BLOCK_BYTES;
            while total_stream_bytes.div_ceil(block_bytes) > 16_384 {
                block_bytes = block_bytes.saturating_mul(2);
            }
            let block_cap = block_bytes as usize;
            let mut token_dir = Vec::with_capacity(
                SPARSE_TOKEN_DIR_HEADER_LEN + entries.len() * SPARSE_TOKEN_DIR_ENTRY_LEN,
            );
            token_dir.extend_from_slice(&block_bytes.to_le_bytes());
            token_dir.extend_from_slice(&total_postings.to_le_bytes());
            token_dir.extend_from_slice(&total_stream_bytes.to_le_bytes());
            token_dir.extend_from_slice(&(entries.len() as u64).to_le_bytes());

            let mut block_buf: Vec<u8> = Vec::with_capacity(block_cap);
            let mut block_ord = 0u32;
            let mut stream_offset = 0u64;
            for (token_id, postings) in entries {
                let posting_count = u32::try_from(postings.len()).map_err(|_| {
                    MongrelError::InvalidArgument("sparse token posting count exceeds u32".into())
                })?;
                let byte_length = u64::from(posting_count) * SPARSE_POSTING_WIDTH;
                token_dir.extend_from_slice(&token_id.to_le_bytes());
                token_dir.extend_from_slice(&posting_count.to_le_bytes());
                token_dir.extend_from_slice(&stream_offset.to_le_bytes());
                token_dir.extend_from_slice(&byte_length.to_le_bytes());
                stream_offset += byte_length;

                for (rid, weight) in postings {
                    block_buf.extend_from_slice(&rid.0.to_le_bytes());
                    block_buf.extend_from_slice(&weight.to_bits().to_le_bytes());
                    if block_buf.len() == block_cap {
                        sw.write_section(
                            K_SPARSE,
                            ROLE_SPARSE_POSTINGS,
                            cid,
                            block_ord,
                            &block_buf,
                            (block_cap as u64) / SPARSE_POSTING_WIDTH,
                        )?;
                        block_buf.clear();
                        block_ord = block_ord.checked_add(1).ok_or_else(|| {
                            MongrelError::InvalidArgument("sparse block ordinal overflow".into())
                        })?;
                    }
                }
            }
            if !block_buf.is_empty() {
                sw.write_section(
                    K_SPARSE,
                    ROLE_SPARSE_POSTINGS,
                    cid,
                    block_ord,
                    &block_buf,
                    (block_buf.len() as u64) / SPARSE_POSTING_WIDTH,
                )?;
            }
            sw.write_section(
                K_SPARSE,
                ROLE_SPARSE_TOKEN_DIR,
                cid,
                0,
                &token_dir,
                total_postings,
            )?;
        }

        // 7. FM indexes (tiny metadata manifest + per-segment data sections).
        let mut fm_cols: Vec<u16> = snap.fm.keys().copied().collect();
        fm_cols.sort_unstable();
        for cid in fm_cols {
            let fm = &snap.fm[&cid];
            if fm.doc_count() == 0 {
                continue;
            }
            let segments = fm.try_segment_snapshots()?;
            if segments.is_empty() {
                continue;
            }
            let mut manifest = Vec::with_capacity(4 + segments.len() * FmSegmentMeta::ENCODED_LEN);
            manifest.extend_from_slice(&(segments.len() as u32).to_le_bytes());
            for (seg_ord, seg_snap) in segments.into_iter().enumerate() {
                let ord = seg_ord as u32;
                let meta = seg_snap.meta(ord);
                meta.encode_into(&mut manifest);
                let payload = bincode::serialize(&seg_snap)?;
                sw.write_section(
                    K_FM,
                    ROLE_FM_SEGMENT_DATA,
                    cid,
                    ord,
                    &payload,
                    meta.doc_count,
                )?;
            }
            sw.write_section(
                K_FM,
                ROLE_FM_MANIFEST,
                cid,
                0,
                &manifest,
                fm.doc_count() as u64,
            )?;
            crate::catalog::inject_hook("global_idx.v8.after_fm_segments")?;
        }

        // Finalize directory + header + footer.
        let section_count = u32::try_from(sw.sections.len())
            .map_err(|_| MongrelError::InvalidArgument("v8 section count exceeds u32".into()))?;
        let mut dir_plain = Vec::with_capacity(sw.sections.len() * V8_DIR_ENTRY_LEN);
        for desc in &sw.sections {
            desc.encode_into(&mut dir_plain);
        }
        let directory_offset = sw.cursor;
        let directory_length = if crypto.is_some() {
            (dir_plain.len() as u64).checked_add(16).ok_or_else(|| {
                MongrelError::InvalidArgument("v8 directory length overflow".into())
            })?
        } else {
            dir_plain.len() as u64
        };
        let file_length = directory_offset
            .checked_add(directory_length)
            .and_then(|v| v.checked_add(V8_FOOTER_LEN as u64))
            .ok_or_else(|| MongrelError::InvalidArgument("v8 file length overflow".into()))?;
        let header = V8Header {
            flags: extra_flags
                | if crypto.is_some() {
                    V8_FLAG_ENCRYPTED
                } else {
                    0
                },
            table_id,
            schema_id,
            epoch_built,
            checkpoint_id,
            directory_offset,
            directory_length,
            section_count,
            file_length,
        };
        let header_bytes = header.encode();
        let (dir_stored, auth_tag) = if let Some(crypto) = &crypto {
            let ct = crate::encryption::encrypt_section_with_aad(
                &crypto.aead_key,
                &directory_nonce(),
                &dir_plain,
                &directory_aad(&header_bytes),
            )?;
            debug_assert_eq!(ct.len() as u64, directory_length);
            let mac = crate::encryption::v8_directory_mac(&crypto.mac_key, &header_bytes, &ct);
            (ct, mac)
        } else {
            let mut hasher = Sha256::new();
            hasher.update(header_bytes);
            hasher.update(&dir_plain);
            let hash: [u8; 32] = hasher.finalize().into();
            (dir_plain, hash)
        };

        let mut footer = [0u8; V8_FOOTER_LEN];
        footer[0..8].copy_from_slice(&V8_MAGIC);
        footer[8..16].copy_from_slice(&directory_offset.to_le_bytes());
        footer[16..48].copy_from_slice(&auth_tag);

        let file = sw.file;
        file.write_all(&dir_stored)?;
        file.write_all(&footer)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header_bytes)?;
        file.flush()?;
        Ok(())
    })
}

pub(crate) const GEN_IDX_PREFIX: &str = "gen-";
pub(crate) const GEN_IDX_SUFFIX: &str = ".idx";

/// Newly persisted FM + Sparse background-compacted index generation backed by
/// an immutable authenticated `_idx/gen-<id>.idx` v8 file (Wave 3 P2.2).
pub(crate) struct PersistedFmSparseGeneration {
    pub(crate) filename: String,
    pub(crate) section_file: std::sync::Weak<SectionFile>,
    pub(crate) fm: HashMap<u16, crate::index::fm_index::FrozenFmSegment>,
    pub(crate) sparse: HashMap<u16, crate::index::sparse::SparseLayer>,
}

/// Write compacted FM + Sparse base segments to a fresh authenticated v8
/// generation file `_idx/gen-<gen_id>.idx` completely outside any table lock,
/// then open it lazily as `PersistedFmSegment` / `PersistedSparse` backed by a
/// shared `Arc<SectionFile>` whose lifetime ties file reclamation to active
/// generation pins.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_persisted_fm_sparse_generation(
    idx_root: &crate::durable_file::DurableRoot,
    gen_id: u64,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    fm_segments: &HashMap<u16, Option<crate::index::fm_index::FmSegmentSnapshot>>,
    sparse_entries: &HashMap<u16, crate::index::sparse::SparseTokenEntries>,
    dek: Option<&[u8; 32]>,
    control: Option<&crate::ExecutionControl>,
) -> Result<PersistedFmSparseGeneration> {
    if let Some(ctrl) = control {
        ctrl.checkpoint()?;
    }
    let mut checkpoint_id = [0u8; 16];
    getrandom::fill(&mut checkpoint_id)
        .map_err(|e| MongrelError::Encryption(format!("v8 gen checkpoint id rng: {e}")))?;
    let nonce_u64 = u64::from_le_bytes(
        checkpoint_id[0..8]
            .try_into()
            .expect("8-byte checkpoint nonce"),
    );
    let filename = format!("{GEN_IDX_PREFIX}{gen_id}-{nonce_u64:016x}{GEN_IDX_SUFFIX}");
    let crypto = dek
        .map(|k| V8CheckpointCrypto::derive(k, &checkpoint_id, table_id, schema_id, epoch_built));

    let mut written_sections: Vec<SectionDesc> = Vec::new();
    let mut written_fm_metas: HashMap<u16, FmSegmentMeta> = HashMap::new();
    let mut file_length = 0u64;

    idx_root.write_atomic_stream::<_, MongrelError>(&filename, |file| {
        file.write_all(&[0u8; V8_HEADER_LEN])?;
        let mut sw = SectionWriter {
            file,
            cursor: V8_HEADER_LEN as u64,
            table_id,
            schema_id,
            epoch_built,
            checkpoint_id,
            crypto: crypto.as_ref(),
            sections: Vec::new(),
        };

        // 1. Compacted Sparse columns (sorted by column_id).
        let mut sp_cols: Vec<u16> = sparse_entries.keys().copied().collect();
        sp_cols.sort_unstable();
        for cid in sp_cols {
            if let Some(ctrl) = control {
                ctrl.checkpoint()?;
            }
            let entries = &sparse_entries[&cid];
            if entries.is_empty() {
                continue;
            }
            let mut total_postings = 0u64;
            for (_, list) in entries {
                total_postings =
                    total_postings
                        .checked_add(list.len() as u64)
                        .ok_or_else(|| {
                            MongrelError::InvalidArgument("sparse total postings overflow".into())
                        })?;
            }
            if total_postings == 0 {
                continue;
            }
            let total_stream_bytes = total_postings
                .checked_mul(SPARSE_POSTING_WIDTH)
                .ok_or_else(|| {
                    MongrelError::InvalidArgument("sparse posting stream size overflow".into())
                })?;
            let mut block_bytes = SPARSE_DEFAULT_BLOCK_BYTES;
            while total_stream_bytes.div_ceil(block_bytes) > 16_384 {
                block_bytes = block_bytes.saturating_mul(2);
            }
            let block_cap = block_bytes as usize;
            let mut token_dir = Vec::with_capacity(
                SPARSE_TOKEN_DIR_HEADER_LEN + entries.len() * SPARSE_TOKEN_DIR_ENTRY_LEN,
            );
            token_dir.extend_from_slice(&block_bytes.to_le_bytes());
            token_dir.extend_from_slice(&total_postings.to_le_bytes());
            token_dir.extend_from_slice(&total_stream_bytes.to_le_bytes());
            token_dir.extend_from_slice(&(entries.len() as u64).to_le_bytes());

            let mut block_buf: Vec<u8> = Vec::with_capacity(block_cap);
            let mut block_ord = 0u32;
            let mut stream_offset = 0u64;
            for (tok_idx, (token_id, postings)) in entries.iter().enumerate() {
                if tok_idx & 255 == 0 {
                    if let Some(ctrl) = control {
                        ctrl.checkpoint()?;
                    }
                }
                let posting_count = u32::try_from(postings.len()).map_err(|_| {
                    MongrelError::InvalidArgument("sparse token posting count exceeds u32".into())
                })?;
                let byte_length = u64::from(posting_count) * SPARSE_POSTING_WIDTH;
                token_dir.extend_from_slice(&token_id.to_le_bytes());
                token_dir.extend_from_slice(&posting_count.to_le_bytes());
                token_dir.extend_from_slice(&stream_offset.to_le_bytes());
                token_dir.extend_from_slice(&byte_length.to_le_bytes());
                stream_offset += byte_length;

                for &(rid, weight) in postings {
                    block_buf.extend_from_slice(&rid.0.to_le_bytes());
                    block_buf.extend_from_slice(&weight.to_bits().to_le_bytes());
                    if block_buf.len() == block_cap {
                        sw.write_section(
                            K_SPARSE,
                            ROLE_SPARSE_POSTINGS,
                            cid,
                            block_ord,
                            &block_buf,
                            (block_cap as u64) / SPARSE_POSTING_WIDTH,
                        )?;
                        block_buf.clear();
                        block_ord = block_ord.checked_add(1).ok_or_else(|| {
                            MongrelError::InvalidArgument("sparse block ordinal overflow".into())
                        })?;
                    }
                }
            }
            if !block_buf.is_empty() {
                sw.write_section(
                    K_SPARSE,
                    ROLE_SPARSE_POSTINGS,
                    cid,
                    block_ord,
                    &block_buf,
                    (block_buf.len() as u64) / SPARSE_POSTING_WIDTH,
                )?;
            }
            sw.write_section(
                K_SPARSE,
                ROLE_SPARSE_TOKEN_DIR,
                cid,
                0,
                &token_dir,
                total_postings,
            )?;
        }

        // 2. Compacted FM columns (sorted by column_id).
        let mut fm_cols: Vec<u16> = fm_segments.keys().copied().collect();
        fm_cols.sort_unstable();
        for cid in fm_cols {
            if let Some(ctrl) = control {
                ctrl.checkpoint()?;
            }
            let Some(seg_snap) = fm_segments[&cid].as_ref() else {
                continue;
            };
            let meta = seg_snap.meta(0);
            let mut manifest = Vec::with_capacity(4 + FmSegmentMeta::ENCODED_LEN);
            manifest.extend_from_slice(&1u32.to_le_bytes());
            meta.encode_into(&mut manifest);
            let payload = bincode::serialize(seg_snap)?;
            sw.write_section(K_FM, ROLE_FM_SEGMENT_DATA, cid, 0, &payload, meta.doc_count)?;
            sw.write_section(K_FM, ROLE_FM_MANIFEST, cid, 0, &manifest, meta.doc_count)?;
            written_fm_metas.insert(cid, meta);
        }

        // Finalize directory + header + footer.
        let section_count = u32::try_from(sw.sections.len())
            .map_err(|_| MongrelError::InvalidArgument("v8 section count exceeds u32".into()))?;
        let mut dir_plain = Vec::with_capacity(sw.sections.len() * V8_DIR_ENTRY_LEN);
        for desc in &sw.sections {
            desc.encode_into(&mut dir_plain);
        }
        let directory_offset = sw.cursor;
        let directory_length = if crypto.is_some() {
            (dir_plain.len() as u64).checked_add(16).ok_or_else(|| {
                MongrelError::InvalidArgument("v8 directory length overflow".into())
            })?
        } else {
            dir_plain.len() as u64
        };
        file_length = directory_offset
            .checked_add(directory_length)
            .and_then(|v| v.checked_add(V8_FOOTER_LEN as u64))
            .ok_or_else(|| MongrelError::InvalidArgument("v8 file length overflow".into()))?;
        let header = V8Header {
            flags: V8_FLAG_BITMAP_CURRENT_ONLY
                | V8_FLAG_CLEAN_SECONDARY_INDEXES
                | if crypto.is_some() {
                    V8_FLAG_ENCRYPTED
                } else {
                    0
                },
            table_id,
            schema_id,
            epoch_built,
            checkpoint_id,
            directory_offset,
            directory_length,
            section_count,
            file_length,
        };
        let header_bytes = header.encode();
        let (dir_stored, auth_tag) = if let Some(crypto) = &crypto {
            let ct = crate::encryption::encrypt_section_with_aad(
                &crypto.aead_key,
                &directory_nonce(),
                &dir_plain,
                &directory_aad(&header_bytes),
            )?;
            let mac = crate::encryption::v8_directory_mac(&crypto.mac_key, &header_bytes, &ct);
            (ct, mac)
        } else {
            let mut hasher = Sha256::new();
            hasher.update(header_bytes);
            hasher.update(&dir_plain);
            let hash: [u8; 32] = hasher.finalize().into();
            (dir_plain, hash)
        };
        let mut footer = [0u8; V8_FOOTER_LEN];
        footer[0..8].copy_from_slice(&V8_MAGIC);
        footer[8..16].copy_from_slice(&directory_offset.to_le_bytes());
        footer[16..48].copy_from_slice(&auth_tag);

        written_sections = sw.sections;
        let file = sw.file;
        file.write_all(&dir_stored)?;
        file.write_all(&footer)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header_bytes)?;
        file.flush()?;
        Ok(())
    })?;

    let opened = match idx_root.open_regular(&filename) {
        Ok(file) => file,
        Err(err) => {
            let _ = idx_root.remove_file(&filename);
            return Err(MongrelError::Io(err));
        }
    };
    let section_file = Arc::new(SectionFile::new(
        opened,
        file_length,
        table_id,
        schema_id,
        epoch_built,
        checkpoint_id,
        crypto.map(Arc::new),
    ));
    let weak = Arc::downgrade(&section_file);

    let mut sparse_dirs: HashMap<u16, SectionDesc> = HashMap::new();
    let mut sparse_blocks: HashMap<u16, std::collections::BTreeMap<u32, SectionDesc>> =
        HashMap::new();
    let mut fm_data_descs: HashMap<u16, SectionDesc> = HashMap::new();
    for desc in written_sections {
        match (desc.index_kind, desc.section_role) {
            (K_SPARSE, ROLE_SPARSE_TOKEN_DIR) => {
                sparse_dirs.insert(desc.column_id, desc);
            }
            (K_SPARSE, ROLE_SPARSE_POSTINGS) => {
                sparse_blocks
                    .entry(desc.column_id)
                    .or_default()
                    .insert(desc.segment_ordinal, desc);
            }
            (K_FM, ROLE_FM_SEGMENT_DATA) => {
                fm_data_descs.insert(desc.column_id, desc);
            }
            _ => {}
        }
    }

    let mut sparse = HashMap::new();
    for (cid, dir_desc) in sparse_dirs {
        let blocks: Vec<SectionDesc> = sparse_blocks
            .remove(&cid)
            .unwrap_or_default()
            .into_values()
            .collect();
        let persisted = Arc::new(PersistedSparse::new(
            Arc::clone(&section_file),
            dir_desc,
            blocks,
            dir_desc.aux_u64,
        ));
        sparse.insert(cid, crate::index::sparse::SparseLayer::Persisted(persisted));
    }

    let mut fm = HashMap::new();
    for (cid, data_desc) in fm_data_descs {
        if let Some(meta) = written_fm_metas.remove(&cid) {
            let persisted = Arc::new(PersistedFmSegment::new(
                Arc::clone(&section_file),
                data_desc,
                meta,
            ));
            fm.insert(
                cid,
                crate::index::fm_index::FrozenFmSegment::Persisted(persisted),
            );
        }
    }

    Ok(PersistedFmSparseGeneration {
        filename,
        section_file: weak,
        fm,
        sparse,
    })
}

/// Remove any leftover `_idx/gen-*.idx` or interrupted atomic-write
/// `_idx/.gen-*.idx.tmp-*` files from a prior process crash on writable open
/// (never touching the authoritative `_idx/global.idx`).
pub(crate) fn sweep_stale_generation_files(
    idx_root: Option<&crate::durable_file::DurableRoot>,
    table_dir: &std::path::Path,
) {
    let idx_dir = table_dir.join(super::IDX_DIR);
    let Ok(entries) = std::fs::read_dir(&idx_dir) else {
        return;
    };
    let tmp_prefix = format!(".{GEN_IDX_PREFIX}");
    let tmp_marker = format!("{GEN_IDX_SUFFIX}.tmp-");
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let is_gen_file =
            name_str.starts_with(GEN_IDX_PREFIX) && name_str.ends_with(GEN_IDX_SUFFIX);
        let is_gen_tmp = name_str.starts_with(&tmp_prefix) && name_str.contains(&tmp_marker);
        if is_gen_file || is_gen_tmp {
            if let Some(root) = idx_root {
                let _ = root.remove_file(name_str);
            } else {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

/// Outcome of attempting to decode a file as a v8 checkpoint.
///
/// Distinguishes a file that is structurally NOT a v8 envelope (e.g., an
/// encrypted legacy v7 file whose random 12-byte nonce happened to start with
/// `MONGIDX8`) from a genuine v8 file that failed authentication, binding, or
/// structural checks — preventing rejected encrypted v8 files from falling
/// through into whole-file legacy v7 reads.
pub(crate) enum V8ReadOutcome {
    Loaded(Box<LoadedIndexes>),
    /// Header + footer did not match the v8 envelope (may be encrypted v7).
    NotV8,
    /// File matched the v8 envelope and was rejected (do not fall back to v7).
    Rejected,
}

/// Read a v8 section-addressable checkpoint lazily: authenticates only the
/// header, directory, eager non-lazy indexes, and tiny FM manifests. Sparse
/// posting blocks and FM BWT/Wavelet/SA payloads are NOT read until queried
/// (unless `exhaustive_verify == true` for offline `check()`).
pub(crate) fn read_file(
    file: std::fs::File,
    expected_table_id: u64,
    schema: &Schema,
    dek: Option<&[u8; 32]>,
    exhaustive_verify: bool,
) -> Result<V8ReadOutcome> {
    let profiling = crate::trace::OpenProfile::capturing();
    let t_read = profiling.then(std::time::Instant::now);
    let file_len = file.metadata()?.len();
    if file_len < (V8_HEADER_LEN + V8_FOOTER_LEN) as u64 {
        crate::trace::OpenProfile::record(|p| p.checkpoint_rejection_reason = Some("v8_too_short"));
        return Ok(V8ReadOutcome::NotV8);
    }

    #[cfg(unix)]
    let read_at = |offset: u64, buf: &mut [u8]| read_exact_at(&file, offset, buf);
    #[cfg(not(unix))]
    let file = parking_lot::Mutex::new(file);
    #[cfg(not(unix))]
    let read_at = |offset: u64, buf: &mut [u8]| read_exact_at(&file, offset, buf);

    let mut header_bytes = [0u8; V8_HEADER_LEN];
    if read_at(0, &mut header_bytes).is_err() {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_header_read_failed")
        });
        return Ok(V8ReadOutcome::NotV8);
    }
    let footer_offset = file_len - V8_FOOTER_LEN as u64;
    let mut footer = [0u8; V8_FOOTER_LEN];
    if read_at(footer_offset, &mut footer).is_err() {
        return Ok(V8ReadOutcome::NotV8);
    }
    let is_v8_envelope = header_bytes[..8] == V8_MAGIC && footer[..8] == V8_MAGIC;
    let Some(header) = V8Header::decode(&header_bytes) else {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_header_invalid")
        });
        return Ok(if is_v8_envelope {
            V8ReadOutcome::Rejected
        } else {
            V8ReadOutcome::NotV8
        });
    };
    if !is_v8_envelope {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_footer_invalid")
        });
        return Ok(V8ReadOutcome::NotV8);
    }
    // From this point on, BOTH header and footer carry the 8-byte `MONGIDX8`
    // magic (128-bit structural match): reject without falling back to v7.
    if header.is_encrypted() != dek.is_some() {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_encryption_mode_mismatch")
        });
        return Ok(V8ReadOutcome::Rejected);
    }
    if header.file_length != file_len
        || header.table_id != expected_table_id
        || header.schema_id != schema.schema_id
        || header.section_count as usize > MAX_INDEX_RECORDS
    {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_header_binding_mismatch")
        });
        return Ok(V8ReadOutcome::Rejected);
    }
    if header.directory_offset < V8_HEADER_LEN as u64
        || header.directory_offset.checked_add(header.directory_length) != Some(footer_offset)
    {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_directory_bounds_invalid")
        });
        return Ok(V8ReadOutcome::Rejected);
    }
    let expected_plain_dir_len = (header.section_count as u64) * (V8_DIR_ENTRY_LEN as u64);
    let expected_stored_dir_len = if header.is_encrypted() {
        expected_plain_dir_len.saturating_add(16)
    } else {
        expected_plain_dir_len
    };
    if header.directory_length != expected_stored_dir_len {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_directory_length_mismatch")
        });
        return Ok(V8ReadOutcome::Rejected);
    }

    if u64::from_le_bytes(footer[8..16].try_into().unwrap()) != header.directory_offset {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v8_footer_invalid")
        });
        return Ok(V8ReadOutcome::Rejected);
    }
    let stored_tag: [u8; 32] = footer[16..48].try_into().unwrap();
    let Some(dir_stored_len) = usize::try_from(header.directory_length).ok() else {
        return Ok(V8ReadOutcome::Rejected);
    };
    let Ok(mut dir_stored) = try_alloc_zeroed(
        dir_stored_len,
        "global index v8 directory buffer",
        MAX_INDEX_RECORDS * V8_DIR_ENTRY_LEN + 16,
    ) else {
        return Ok(V8ReadOutcome::Rejected);
    };
    if read_at(header.directory_offset, &mut dir_stored).is_err() {
        return Ok(V8ReadOutcome::Rejected);
    }
    if let Some(t) = t_read {
        crate::trace::OpenProfile::record(|p| {
            p.global_idx_read_ns = p
                .global_idx_read_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }

    let (crypto, dir_plain) = if let Some(dek) = dek {
        let t_dec = profiling.then(std::time::Instant::now);
        let crypto = Arc::new(V8CheckpointCrypto::derive(
            dek,
            &header.checkpoint_id,
            header.table_id,
            header.schema_id,
            header.epoch_built,
        ));
        let expected_mac =
            crate::encryption::v8_directory_mac(&crypto.mac_key, &header_bytes, &dir_stored);
        if !bool::from(expected_mac.ct_eq(&stored_tag)) {
            crate::trace::OpenProfile::record(|p| {
                p.checkpoint_rejection_reason = Some("v8_directory_mac_mismatch")
            });
            return Ok(V8ReadOutcome::Rejected);
        }
        let Ok(plain) = crate::encryption::decrypt_section_with_aad(
            &crypto.aead_key,
            &directory_nonce(),
            &dir_stored,
            &directory_aad(&header_bytes),
        ) else {
            crate::trace::OpenProfile::record(|p| {
                p.checkpoint_rejection_reason = Some("v8_directory_decrypt_failed")
            });
            return Ok(V8ReadOutcome::Rejected);
        };
        if let Some(t) = t_dec {
            crate::trace::OpenProfile::record(|p| {
                p.global_idx_decrypt_ns = p
                    .global_idx_decrypt_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            });
        }
        (Some(crypto), plain)
    } else {
        let t_sha = profiling.then(std::time::Instant::now);
        let mut hasher = Sha256::new();
        hasher.update(header_bytes);
        hasher.update(&dir_stored);
        let computed: [u8; 32] = hasher.finalize().into();
        if let Some(t) = t_sha {
            crate::trace::OpenProfile::record(|p| {
                p.global_idx_checksum_ns = p
                    .global_idx_checksum_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            });
        }
        if computed != stored_tag {
            crate::trace::OpenProfile::record(|p| {
                p.checkpoint_rejection_reason = Some("v8_directory_checksum_mismatch")
            });
            return Ok(V8ReadOutcome::Rejected);
        }
        (None, dir_stored)
    };

    if dir_plain.len() as u64 != expected_plain_dir_len {
        return Ok(V8ReadOutcome::Rejected);
    }

    let t_body = profiling.then(std::time::Instant::now);
    let sec_cap = header.section_count as usize;
    let mut sections = Vec::new();
    let mut identities = HashSet::new();
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    if sections.try_reserve_exact(sec_cap).is_err()
        || identities.try_reserve(sec_cap).is_err()
        || ranges.try_reserve_exact(sec_cap).is_err()
    {
        return Ok(V8ReadOutcome::Rejected);
    }
    for chunk in dir_plain.as_chunks::<V8_DIR_ENTRY_LEN>().0 {
        let Some(desc) = SectionDesc::decode(chunk) else {
            return Ok(V8ReadOutcome::Rejected);
        };
        if !identities.insert((
            desc.index_kind,
            desc.section_role,
            desc.column_id,
            desc.segment_ordinal,
        )) || !record_matches_schema_kind(desc.index_kind, desc.column_id, schema)
        {
            return Ok(V8ReadOutcome::Rejected);
        }
        if desc.stored_length > MAX_SECTION_STORED_BYTES
            || desc.decoded_length > HARD_ZSTD_CAP_BYTES
        {
            return Ok(V8ReadOutcome::Rejected);
        }
        let Some(end) = desc.offset.checked_add(desc.stored_length) else {
            return Ok(V8ReadOutcome::Rejected);
        };
        if desc.offset < V8_HEADER_LEN as u64 || end > header.directory_offset {
            return Ok(V8ReadOutcome::Rejected);
        }
        if header.is_encrypted() && desc.stored_length < 16 {
            return Ok(V8ReadOutcome::Rejected);
        }
        let payload_len = if header.is_encrypted() {
            desc.stored_length - 16
        } else {
            desc.stored_length
        };
        if desc.codec == CODEC_ZSTD {
            if let Ok(plen) = usize::try_from(payload_len) {
                if desc.decoded_length > zstd_max_allowed(plen) {
                    return Ok(V8ReadOutcome::Rejected);
                }
            } else {
                return Ok(V8ReadOutcome::Rejected);
            }
        } else if payload_len != desc.decoded_length {
            return Ok(V8ReadOutcome::Rejected);
        }
        ranges.push((desc.offset, end));
        sections.push(desc);
    }
    ranges.sort_unstable_by_key(|&(start, _)| start);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            crate::trace::OpenProfile::record(|p| {
                p.checkpoint_rejection_reason = Some("v8_overlapping_sections")
            });
            return Ok(V8ReadOutcome::Rejected);
        }
    }
    if let Some(t) = t_body {
        crate::trace::OpenProfile::record(|p| {
            p.global_idx_body_decode_ns = p
                .global_idx_body_decode_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }

    #[cfg(not(unix))]
    let file = file.into_inner();
    let section_file = Arc::new(SectionFile::new(
        file,
        file_len,
        header.table_id,
        header.schema_id,
        header.epoch_built,
        header.checkpoint_id,
        crypto,
    ));

    let mut hot = crate::index::HotIndex::new();
    let mut bitmap = HashMap::new();
    let mut ann = HashMap::new();
    let mut fm = HashMap::new();
    let mut sparse = HashMap::new();
    let mut minhash = HashMap::new();
    let mut learned_range = HashMap::new();
    let mut bm25 = HashMap::new();

    // Group lazy sparse and FM sections by column_id before installing.
    let mut sparse_dirs: HashMap<u16, SectionDesc> = HashMap::new();
    let mut sparse_blocks: HashMap<u16, BTreeMap<u32, SectionDesc>> = HashMap::new();
    let mut fm_manifests: HashMap<u16, SectionDesc> = HashMap::new();
    let mut fm_segments: HashMap<u16, BTreeMap<u32, SectionDesc>> = HashMap::new();

    for desc in sections {
        match (desc.index_kind, desc.section_role) {
            (K_HOT, ROLE_WHOLE_INDEX) if desc.segment_ordinal == 0 => {
                let t = profiling.then(std::time::Instant::now);
                let Ok(raw) = section_file.read_section(&desc) else {
                    return Ok(V8ReadOutcome::Rejected);
                };
                let Some(entries) = decode_bounded::<Vec<(Vec<u8>, RowId)>>(&raw) else {
                    return Ok(V8ReadOutcome::Rejected);
                };
                hot = crate::index::HotIndex::from_entries(entries);
                if let Some(t) = t {
                    crate::trace::OpenProfile::record(|p| {
                        p.hot_decode_ns = p
                            .hot_decode_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    });
                }
            }
            (K_BITMAP, ROLE_WHOLE_INDEX) if desc.segment_ordinal == 0 => {
                let Ok(raw) = section_file.read_section(&desc) else {
                    return Ok(V8ReadOutcome::Rejected);
                };
                let Some(entries) = decode_bounded::<Vec<(Vec<u8>, Vec<u8>)>>(&raw) else {
                    return Ok(V8ReadOutcome::Rejected);
                };
                let Ok(index) = crate::index::BitmapIndex::from_entries(entries) else {
                    return Ok(V8ReadOutcome::Rejected);
                };
                bitmap.insert(desc.column_id, index);
            }
            (K_ANN, ROLE_WHOLE_INDEX) if desc.segment_ordinal == 0 => {
                let t = profiling.then(std::time::Instant::now);
                let Ok(raw) = section_file.read_section(&desc) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_ann_read_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                let Ok(idx) = crate::index::AnnIndex::thaw_bounded(&raw, raw.len() as u64) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_ann_thaw_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                if let Some(t) = t {
                    crate::trace::OpenProfile::record(|p| {
                        p.ann_decode_ns = p
                            .ann_decode_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    });
                }
                if !validate_ann_schema(&idx, desc.column_id, schema) {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_ann_schema_mismatch")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                }
                ann.insert(desc.column_id, idx);
            }
            (K_MINHASH, ROLE_WHOLE_INDEX) if desc.segment_ordinal == 0 => {
                let Ok(raw) = section_file.read_section(&desc) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_minhash_read_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                let Some(snapshot) = decode_bounded::<crate::index::minhash::MinHashSnapshot>(&raw)
                else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_minhash_decode_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                let expected = expected_minhash_options(desc.column_id, schema);
                let Ok(idx) =
                    crate::index::MinHashIndex::try_from_snapshot(snapshot, Some(&expected))
                else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_minhash_validate_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                minhash.insert(desc.column_id, idx);
            }
            (K_LEARNED, ROLE_WHOLE_INDEX) if desc.segment_ordinal == 0 => {
                let Ok(raw) = section_file.read_section(&desc) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_learned_read_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                let Some(snap) = decode_bounded::<ColumnLearnedRangeSnapshot>(&raw) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_learned_decode_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                let expected_eps = expected_learned_range_epsilon(desc.column_id, schema);
                let Ok(idx) = ColumnLearnedRange::try_from_snapshot(snap, Some(expected_eps))
                else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_learned_validate_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                learned_range.insert(desc.column_id, idx);
            }
            (K_BM25, ROLE_WHOLE_INDEX) if desc.segment_ordinal == 0 => {
                if !header.has_bm25() {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_bm25_unexpected_section")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                }
                let t = profiling.then(std::time::Instant::now);
                let Ok(raw) = section_file.read_section(&desc) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_bm25_read_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                let Some(snap) = decode_bounded::<crate::index::bm25::Bm25Snapshot>(&raw) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_bm25_decode_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                let expected = expected_bm25_options(desc.column_id, schema);
                let Ok(idx) = crate::index::Bm25Index::try_from_snapshot(snap, Some(&expected))
                else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v8_bm25_validate_failed")
                    });
                    return Ok(V8ReadOutcome::Rejected);
                };
                if let Some(t) = t {
                    crate::trace::OpenProfile::record(|p| {
                        p.bm25_decode_ns = p
                            .bm25_decode_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    });
                }
                bm25.insert(desc.column_id, idx);
            }
            (K_SPARSE, ROLE_SPARSE_TOKEN_DIR) if desc.segment_ordinal == 0 => {
                sparse_dirs.insert(desc.column_id, desc);
            }
            (K_SPARSE, ROLE_SPARSE_POSTINGS) => {
                sparse_blocks
                    .entry(desc.column_id)
                    .or_default()
                    .insert(desc.segment_ordinal, desc);
            }
            (K_FM, ROLE_FM_MANIFEST) if desc.segment_ordinal == 0 => {
                fm_manifests.insert(desc.column_id, desc);
            }
            (K_FM, ROLE_FM_SEGMENT_DATA) => {
                fm_segments
                    .entry(desc.column_id)
                    .or_default()
                    .insert(desc.segment_ordinal, desc);
            }
            _ => return Ok(V8ReadOutcome::Rejected),
        }
    }

    // Install lazy SparseIndex handles (ZERO posting payload reads on open!).
    for &cid in sparse_blocks.keys() {
        if !sparse_dirs.contains_key(&cid) {
            return Ok(V8ReadOutcome::Rejected);
        }
    }
    for (cid, dir_desc) in sparse_dirs {
        let t = profiling.then(std::time::Instant::now);
        let blocks_map = sparse_blocks.remove(&cid).unwrap_or_default();
        let mut blocks = Vec::with_capacity(blocks_map.len());
        for (expected_ord, (ord, desc)) in blocks_map.into_iter().enumerate() {
            if ord as usize != expected_ord {
                return Ok(V8ReadOutcome::Rejected);
            }
            blocks.push(desc);
        }
        // Reject noncanonical empty sparse representations: zero postings must
        // carry zero posting blocks, and nonzero postings must carry >=1 block.
        if (dir_desc.aux_u64 == 0) != blocks.is_empty() {
            return Ok(V8ReadOutcome::Rejected);
        }
        let persisted = Arc::new(PersistedSparse::new(
            Arc::clone(&section_file),
            dir_desc,
            blocks,
            dir_desc.aux_u64,
        ));
        if exhaustive_verify && persisted.verify_all().is_err() {
            return Ok(V8ReadOutcome::Rejected);
        }
        let idx = SparseIndex::from_persisted(persisted);
        sparse.insert(cid, idx);
        if let Some(t) = t {
            crate::trace::OpenProfile::record(|p| {
                p.sparse_decode_ns = p
                    .sparse_decode_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            });
        }
    }

    // Install lazy FmIndex handles (reads ONLY the tiny FM_MANIFEST on open;
    // ZERO BWT/Wavelet/SA reads and ZERO inverse-LF traversal on open!).
    for &cid in fm_segments.keys() {
        if !fm_manifests.contains_key(&cid) {
            return Ok(V8ReadOutcome::Rejected);
        }
    }
    for (cid, manifest_desc) in fm_manifests {
        let t = profiling.then(std::time::Instant::now);
        let Ok(manifest_raw) = section_file.read_section(&manifest_desc) else {
            return Ok(V8ReadOutcome::Rejected);
        };
        if manifest_raw.len() < 4 {
            return Ok(V8ReadOutcome::Rejected);
        }
        let seg_count = u32::from_le_bytes(manifest_raw[0..4].try_into().unwrap()) as usize;
        if seg_count == 0
            || seg_count > crate::MAX_READ_GENERATION_LAYERS
            || manifest_raw.len() != 4 + seg_count * FmSegmentMeta::ENCODED_LEN
        {
            return Ok(V8ReadOutcome::Rejected);
        }
        let mut seg_map = fm_segments.remove(&cid).unwrap_or_default();
        if seg_map.len() != seg_count {
            return Ok(V8ReadOutcome::Rejected);
        }
        let mut persisted_segs = Vec::with_capacity(seg_count);
        for seg_ord in 0..seg_count {
            let base = 4 + seg_ord * FmSegmentMeta::ENCODED_LEN;
            let Some(meta) =
                FmSegmentMeta::decode(&manifest_raw[base..base + FmSegmentMeta::ENCODED_LEN])
            else {
                return Ok(V8ReadOutcome::Rejected);
            };
            if meta.segment_ordinal as usize != seg_ord {
                return Ok(V8ReadOutcome::Rejected);
            }
            let Some(data_desc) = seg_map.remove(&(seg_ord as u32)) else {
                return Ok(V8ReadOutcome::Rejected);
            };
            if data_desc.aux_u64 != meta.doc_count {
                return Ok(V8ReadOutcome::Rejected);
            }
            let persisted = Arc::new(PersistedFmSegment::new(
                Arc::clone(&section_file),
                data_desc,
                meta,
            ));
            persisted_segs.push(persisted);
        }
        let fm_idx = FmIndex::from_persisted(persisted_segs);
        if exhaustive_verify && fm_idx.verify_persisted().is_err() {
            return Ok(V8ReadOutcome::Rejected);
        }
        fm.insert(cid, fm_idx);
        if let Some(t) = t {
            crate::trace::OpenProfile::record(|p| {
                p.fm_decode_ns = p.fm_decode_ns.saturating_add(t.elapsed().as_nanos() as u64);
            });
        }
    }

    // When `V8_FLAG_HAS_BM25` is advertised, every schema-declared BM25 index
    // must be explicitly present (even if empty); reject incomplete checkpoints.
    if header.has_bm25() {
        for idx in &schema.indexes {
            if idx.kind == crate::schema::IndexKind::Bm25 && !bm25.contains_key(&idx.column_id) {
                crate::trace::OpenProfile::record(|p| {
                    p.checkpoint_rejection_reason = Some("v8_bm25_missing_declared_section")
                });
                return Ok(V8ReadOutcome::Rejected);
            }
        }
    }

    Ok(V8ReadOutcome::Loaded(Box::new(LoadedIndexes {
        format_version: IDX_VERSION,
        bitmap_current_only: header.is_bitmap_current_only(),
        bm25_loaded: header.has_bm25(),
        clean_secondary_indexes: header.has_clean_secondary_indexes(),
        epoch_built: header.epoch_built,
        hot,
        bitmap,
        ann,
        fm,
        sparse,
        minhash,
        learned_range,
        bm25,
    })))
}

pub(crate) fn plaintext_record_sizes_v8(bytes: &[u8]) -> Result<Vec<IndexRecordSize>> {
    if bytes.len() < V8_HEADER_LEN + V8_FOOTER_LEN {
        return Err(MongrelError::InvalidArgument(
            "global index v8 file truncated".into(),
        ));
    }
    let header_bytes: [u8; V8_HEADER_LEN] = bytes[..V8_HEADER_LEN].try_into().unwrap();
    let header = V8Header::decode(&header_bytes).ok_or_else(|| MongrelError::MagicMismatch {
        what: "global index",
        expected: V8_MAGIC,
        got: bytes[..8].try_into().unwrap(),
    })?;
    if header.is_encrypted() {
        return Err(MongrelError::MagicMismatch {
            what: "global index",
            expected: super::IDX_MAGIC,
            got: V8_MAGIC,
        });
    }
    let dir_start = usize::try_from(header.directory_offset)
        .map_err(|_| MongrelError::InvalidArgument("v8 directory offset overflow".into()))?;
    let dir_len = usize::try_from(header.directory_length)
        .map_err(|_| MongrelError::InvalidArgument("v8 directory length overflow".into()))?;
    let dir_slice = bytes
        .get(dir_start..dir_start.saturating_add(dir_len))
        .ok_or_else(|| MongrelError::InvalidArgument("v8 directory out of bounds".into()))?;
    let mut totals: BTreeMap<(u8, u16), u64> = BTreeMap::new();
    for chunk in dir_slice.as_chunks::<V8_DIR_ENTRY_LEN>().0 {
        let desc = SectionDesc::decode(chunk)
            .ok_or_else(|| MongrelError::InvalidArgument("corrupt v8 directory entry".into()))?;
        *totals.entry((desc.index_kind, desc.column_id)).or_insert(0) += desc.decoded_length;
    }
    Ok(totals
        .into_iter()
        .map(|((kind, column_id), payload_bytes)| IndexRecordSize {
            kind: super::kind_label(kind),
            column_id,
            payload_bytes,
        })
        .collect())
}

pub(crate) fn inspect_section_offsets(
    dir: &std::path::Path,
    dek: Option<&[u8; 32]>,
) -> Result<Vec<(u8, u8, u64)>> {
    let bytes = std::fs::read(super::path(dir))?;
    if bytes.len() < V8_HEADER_LEN + V8_FOOTER_LEN {
        return Err(MongrelError::InvalidArgument(
            "global index v8 file truncated".into(),
        ));
    }
    let header_bytes: [u8; V8_HEADER_LEN] = bytes[..V8_HEADER_LEN].try_into().unwrap();
    let header = V8Header::decode(&header_bytes)
        .ok_or_else(|| MongrelError::InvalidArgument("invalid v8 global index header".into()))?;
    let dir_start = usize::try_from(header.directory_offset)
        .map_err(|_| MongrelError::InvalidArgument("v8 directory offset overflow".into()))?;
    let dir_len = usize::try_from(header.directory_length)
        .map_err(|_| MongrelError::InvalidArgument("v8 directory length overflow".into()))?;
    let dir_stored = bytes
        .get(dir_start..dir_start.saturating_add(dir_len))
        .ok_or_else(|| MongrelError::InvalidArgument("v8 directory out of bounds".into()))?;
    let dir_plain = if header.is_encrypted() {
        let dek = dek.ok_or_else(|| {
            MongrelError::InvalidArgument("missing DEK for encrypted v8 checkpoint".into())
        })?;
        let crypto = V8CheckpointCrypto::derive(
            dek,
            &header.checkpoint_id,
            header.table_id,
            header.schema_id,
            header.epoch_built,
        );
        crate::encryption::decrypt_section_with_aad(
            &crypto.aead_key,
            &directory_nonce(),
            dir_stored,
            &directory_aad(&header_bytes),
        )?
    } else {
        dir_stored.to_vec()
    };
    let mut out = Vec::new();
    for chunk in dir_plain.as_chunks::<V8_DIR_ENTRY_LEN>().0 {
        let desc = SectionDesc::decode(chunk)
            .ok_or_else(|| MongrelError::InvalidArgument("corrupt v8 directory entry".into()))?;
        out.push((desc.index_kind, desc.section_role, desc.offset));
    }
    Ok(out)
}
