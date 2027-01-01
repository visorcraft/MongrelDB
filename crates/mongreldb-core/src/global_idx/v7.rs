//! Legacy Global Index v7 compatibility reader (and test writer).
//!
//! Preserves exact byte-level compatibility with v0.68.0 (`IDX_VERSION_V7 = 7`)
//! plaintext and whole-file encrypted checkpoints so v0.69.0 opens existing
//! databases seamlessly and upgrades them to v8 on the next authorized checkpoint.

use super::section::{
    zstd_max_allowed, HARD_ZSTD_CAP_BYTES, MAX_PAYLOAD_PREALLOC_BYTES, MAX_V7_FILE_BYTES,
    MAX_ZSTD_WINDOW_LOG, ZSTD_LEVEL,
};
use super::{
    decode_bounded, expected_learned_range_epsilon, expected_minhash_options,
    record_matches_schema_kind, validate_ann_schema, IndexSnapshot, LoadedIndexes, IDX_MAGIC,
    IDX_VERSION_V7, K_ANN, K_BITMAP, K_FM, K_HOT, K_LEARNED, K_MINHASH, K_SPARSE,
    MAX_INDEX_RECORDS,
};
use crate::index::{ColumnLearnedRange, ColumnLearnedRangeSnapshot};
use crate::rowid::RowId;
use crate::schema::Schema;
use crate::{MongrelError, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::io::Read;

pub(crate) const BODY_CODEC_ZSTD: [u8; 4] = *b"ZST1";
pub(crate) const BODY_CODEC_RAW: [u8; 4] = *b"RAW1";

#[derive(Serialize, Deserialize)]
pub(crate) struct GlobalIdxBody {
    pub(crate) format_version: u16,
    pub(crate) table_id: u64,
    pub(crate) epoch_built: u64,
    #[serde(deserialize_with = "deserialize_records")]
    pub(crate) records: Vec<Record>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Record {
    pub(crate) kind: u8,
    pub(crate) column_id: u16,
    #[serde(
        serialize_with = "serialize_payload",
        deserialize_with = "deserialize_payload"
    )]
    pub(crate) payload: Vec<u8>,
}

fn deserialize_records<'de, D>(deserializer: D) -> std::result::Result<Vec<Record>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Vec<Record>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a bounded global-index record list")
        }

        fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let capacity = sequence.size_hint().unwrap_or(0);
            if capacity > MAX_INDEX_RECORDS {
                return Err(serde::de::Error::custom("too many global-index records"));
            }
            let mut records = Vec::with_capacity(capacity);
            while let Some(record) = sequence.next_element()? {
                if records.len() == MAX_INDEX_RECORDS {
                    return Err(serde::de::Error::custom("too many global-index records"));
                }
                records.push(record);
            }
            Ok(records)
        }
    }

    deserializer.deserialize_seq(Visitor)
}

fn serialize_payload<S>(payload: &[u8], serializer: S) -> std::result::Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.serialize_bytes(payload)
}

fn deserialize_payload<'de, D>(deserializer: D) -> std::result::Result<Vec<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Vec<u8>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a bounded global-index payload")
        }

        fn visit_borrowed_bytes<E>(self, v: &'de [u8]) -> std::result::Result<Self::Value, E> {
            Ok(v.to_vec())
        }

        fn visit_bytes<E>(self, v: &[u8]) -> std::result::Result<Self::Value, E> {
            Ok(v.to_vec())
        }

        fn visit_byte_buf<E>(self, v: Vec<u8>) -> std::result::Result<Self::Value, E> {
            Ok(v)
        }

        fn visit_seq<A>(self, mut sequence: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let capacity = sequence.size_hint().unwrap_or(0);
            let mut payload = Vec::with_capacity(capacity.min(MAX_PAYLOAD_PREALLOC_BYTES));
            while let Some(byte) = sequence.next_element()? {
                payload.push(byte);
            }
            Ok(payload)
        }
    }

    deserializer.deserialize_bytes(Visitor)
}

pub(crate) fn compress_body(body_bytes: &[u8]) -> Result<Vec<u8>> {
    let raw_len = body_bytes.len() as u64;
    if raw_len > HARD_ZSTD_CAP_BYTES {
        return Err(MongrelError::ResourceLimitExceeded {
            resource: "global index checkpoint bytes",
            requested: body_bytes.len(),
            limit: HARD_ZSTD_CAP_BYTES as usize,
        });
    }
    let compressed = zstd::bulk::compress(body_bytes, ZSTD_LEVEL)?;
    if compressed.len() < body_bytes.len() && raw_len <= zstd_max_allowed(compressed.len()) {
        let mut framed = Vec::with_capacity(4 + 8 + compressed.len());
        framed.extend_from_slice(&BODY_CODEC_ZSTD);
        framed.extend_from_slice(&raw_len.to_le_bytes());
        framed.extend_from_slice(&compressed);
        return Ok(framed);
    }
    let mut framed = Vec::with_capacity(4 + 8 + body_bytes.len());
    framed.extend_from_slice(&BODY_CODEC_RAW);
    framed.extend_from_slice(&raw_len.to_le_bytes());
    framed.extend_from_slice(body_bytes);
    Ok(framed)
}

pub(crate) fn decompress_body(section: &[u8]) -> Option<Vec<u8>> {
    if section.len() < 12 {
        return None;
    }
    let codec = &section[..4];
    let expected_len = u64::from_le_bytes(section[4..12].try_into().ok()?);
    let payload = &section[12..];
    if codec == BODY_CODEC_RAW {
        if expected_len > HARD_ZSTD_CAP_BYTES || payload.len() as u64 != expected_len {
            return None;
        }
        return Some(payload.to_vec());
    }
    if codec != BODY_CODEC_ZSTD {
        return None;
    }
    let max_allowed = zstd_max_allowed(payload.len());
    if expected_len > max_allowed {
        return None;
    }
    let expected_usize = usize::try_from(expected_len).ok()?;
    let mut decoder = zstd::stream::read::Decoder::new(payload).ok()?;
    decoder.window_log_max(MAX_ZSTD_WINDOW_LOG).ok()?;
    let mut out = Vec::with_capacity(expected_usize.min(MAX_PAYLOAD_PREALLOC_BYTES));
    decoder
        .take(expected_len.saturating_add(1))
        .read_to_end(&mut out)
        .ok()?;
    if out.len() as u64 != expected_len {
        return None;
    }
    Some(out)
}

pub(crate) fn encode_file(plain: Vec<u8>, dek: Option<&[u8; 32]>) -> Result<Vec<u8>> {
    if let Some(k) = dek {
        return crate::encryption::encrypt_blob(k, &plain);
    }
    Ok(plain)
}

fn decode_file(raw: Vec<u8>, dek: Option<&[u8; 32]>) -> Option<Vec<u8>> {
    if let Some(k) = dek {
        return crate::encryption::decrypt_blob(k, &raw).ok();
    }
    Some(raw)
}

pub(crate) fn write_atomic_v7(
    dir: &std::path::Path,
    table_id: u64,
    epoch_built: u64,
    snap: IndexSnapshot<'_>,
    dek: Option<&[u8; 32]>,
) -> Result<()> {
    let mut records = Vec::new();
    let hot_entries = snap.hot.entries();
    if !hot_entries.is_empty() {
        records.push(Record {
            kind: K_HOT,
            column_id: 0,
            payload: bincode::serialize(&hot_entries)?,
        });
    }
    for (&cid, bm) in snap.bitmap {
        let entries = bm.entries();
        if !entries.is_empty() {
            records.push(Record {
                kind: K_BITMAP,
                column_id: cid,
                payload: bincode::serialize(&entries)?,
            });
        }
    }
    for (&cid, ann) in snap.ann {
        if !ann.is_empty() {
            records.push(Record {
                kind: K_ANN,
                column_id: cid,
                payload: ann.freeze(),
            });
        }
    }
    for (&cid, fm) in snap.fm {
        if fm.doc_count() > 0 {
            let fm_snap = fm.try_snapshot()?;
            records.push(Record {
                kind: K_FM,
                column_id: cid,
                payload: bincode::serialize(&fm_snap)?,
            });
        }
    }
    for (&cid, sp) in snap.sparse {
        if !sp.is_empty() {
            let entries = sp.try_entries()?;
            records.push(Record {
                kind: K_SPARSE,
                column_id: cid,
                payload: bincode::serialize(&entries)?,
            });
        }
    }
    for (&cid, mh) in snap.minhash {
        if !mh.is_empty() {
            records.push(Record {
                kind: K_MINHASH,
                column_id: cid,
                payload: bincode::serialize(&mh.snapshot())?,
            });
        }
    }
    for (&cid, lr) in snap.learned_range {
        records.push(Record {
            kind: K_LEARNED,
            column_id: cid,
            payload: bincode::serialize(&lr.snapshot())?,
        });
    }
    let body = GlobalIdxBody {
        format_version: IDX_VERSION_V7,
        table_id,
        epoch_built,
        records,
    };
    let body_bytes = bincode::serialize(&body)?;
    let framed_body = compress_body(&body_bytes)?;
    let mut out = Vec::with_capacity(8 + framed_body.len() + 8 + 32);
    out.extend_from_slice(&IDX_MAGIC);
    out.extend_from_slice(&framed_body);
    out.extend_from_slice(&IDX_MAGIC);
    let hash: [u8; 32] = Sha256::digest(&out).into();
    out.extend_from_slice(&hash);
    let out = encode_file(out, dek)?;
    let table_root = crate::durable_file::DurableRoot::open(dir)?;
    let idx_root = table_root.create_directory_all_pinned(super::IDX_DIR)?;
    idx_root.write_atomic(super::IDX_FILENAME, &out)?;
    Ok(())
}

pub(crate) fn read_file(
    mut file: std::fs::File,
    expected_table_id: u64,
    schema: &Schema,
    dek: Option<&[u8; 32]>,
) -> Result<Option<LoadedIndexes>> {
    use std::io::{Seek, SeekFrom};
    let profiling = crate::trace::OpenProfile::capturing();
    let t_read = profiling.then(std::time::Instant::now);
    file.seek(SeekFrom::Start(0))?;
    let length = file.metadata()?.len();
    if length > MAX_V7_FILE_BYTES {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_exceeds_size_limit")
        });
        return Ok(None);
    }
    let Ok(len_usize) = usize::try_from(length) else {
        return Ok(None);
    };
    let mut raw = Vec::new();
    if raw.try_reserve_exact(len_usize).is_err() {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_alloc_limit")
        });
        return Ok(None);
    }
    file.take(length.saturating_add(1)).read_to_end(&mut raw)?;
    if let Some(t) = t_read {
        crate::trace::OpenProfile::record(|p| {
            p.global_idx_read_ns = p
                .global_idx_read_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }
    if raw.len() as u64 != length {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_length_mismatch")
        });
        return Ok(None);
    }
    let t_dec = profiling.then(std::time::Instant::now);
    let bytes = match decode_file(raw, dek) {
        Some(b) => b,
        None => {
            crate::trace::OpenProfile::record(|p| {
                p.checkpoint_rejection_reason = Some("v7_decrypt_failed")
            });
            return Ok(None);
        }
    };
    if let Some(t) = t_dec {
        crate::trace::OpenProfile::record(|p| {
            p.global_idx_decrypt_ns = p
                .global_idx_decrypt_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }
    if bytes.len() < 8 + 8 + 32 {
        crate::trace::OpenProfile::record(|p| p.checkpoint_rejection_reason = Some("v7_too_short"));
        return Ok(None);
    }
    if bytes[..8] != IDX_MAGIC {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_header_magic")
        });
        return Ok(None);
    }
    let footer_start = bytes.len() - 32 - 8;
    if bytes[footer_start..footer_start + 8] != IDX_MAGIC {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_footer_magic")
        });
        return Ok(None);
    }
    let t_sha = profiling.then(std::time::Instant::now);
    let stored_hash = &bytes[bytes.len() - 32..];
    let recomputed: [u8; 32] = Sha256::digest(&bytes[..bytes.len() - 32]).into();
    if let Some(t) = t_sha {
        crate::trace::OpenProfile::record(|p| {
            p.global_idx_checksum_ns = p
                .global_idx_checksum_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }
    if stored_hash != recomputed {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_checksum_mismatch")
        });
        return Ok(None);
    }

    let t_decomp = profiling.then(std::time::Instant::now);
    let Some(body_bytes) = decompress_body(&bytes[8..footer_start]) else {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_decompress_failed")
        });
        return Ok(None);
    };
    if let Some(t) = t_decomp {
        crate::trace::OpenProfile::record(|p| {
            p.global_idx_decompress_ns = p
                .global_idx_decompress_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }
    let t_body = profiling.then(std::time::Instant::now);
    let body: GlobalIdxBody = match decode_bounded(&body_bytes) {
        Some(body) => body,
        None => {
            crate::trace::OpenProfile::record(|p| {
                p.checkpoint_rejection_reason = Some("v7_body_decode_failed")
            });
            return Ok(None);
        }
    };
    if let Some(t) = t_body {
        crate::trace::OpenProfile::record(|p| {
            p.global_idx_body_decode_ns = p
                .global_idx_body_decode_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }
    if body.format_version != IDX_VERSION_V7 {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_version_mismatch")
        });
        return Ok(None);
    }
    if body.table_id != expected_table_id {
        crate::trace::OpenProfile::record(|p| {
            p.checkpoint_rejection_reason = Some("v7_table_id_mismatch")
        });
        return Ok(None);
    }

    let mut hot = crate::index::HotIndex::new();
    let mut bitmap = HashMap::new();
    let mut ann = HashMap::new();
    let mut fm = HashMap::new();
    let mut sparse = HashMap::new();
    let mut minhash = HashMap::new();
    let mut learned_range = HashMap::new();
    let mut identities = HashSet::new();

    for rec in body.records {
        if !identities.insert((rec.kind, rec.column_id))
            || !record_matches_schema_kind(rec.kind, rec.column_id, schema)
        {
            return Ok(None);
        }
        match rec.kind {
            K_HOT => {
                let t = profiling.then(std::time::Instant::now);
                let Some(entries) = decode_bounded::<Vec<(Vec<u8>, RowId)>>(&rec.payload) else {
                    return Ok(None);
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
            K_BITMAP => {
                let Some(entries) = decode_bounded::<Vec<(Vec<u8>, Vec<u8>)>>(&rec.payload) else {
                    return Ok(None);
                };
                let Ok(index) = crate::index::BitmapIndex::from_entries(entries) else {
                    return Ok(None);
                };
                bitmap.insert(rec.column_id, index);
            }
            K_FM => {
                let t = profiling.then(std::time::Instant::now);
                let Some(fm_snap) = decode_bounded::<crate::index::FmIndexSnapshot>(&rec.payload)
                else {
                    return Ok(None);
                };
                if let Some(t) = t {
                    crate::trace::OpenProfile::record(|p| {
                        p.fm_decode_ns =
                            p.fm_decode_ns.saturating_add(t.elapsed().as_nanos() as u64);
                    });
                }
                let Some(index) = crate::index::FmIndex::from_snapshot(fm_snap) else {
                    crate::trace::OpenProfile::record(|p| {
                        p.checkpoint_rejection_reason = Some("v7_fm_invalid")
                    });
                    return Ok(None);
                };
                fm.insert(rec.column_id, index);
            }
            K_ANN => {
                let t = profiling.then(std::time::Instant::now);
                let Ok(idx) =
                    crate::index::AnnIndex::thaw_bounded(&rec.payload, rec.payload.len() as u64)
                else {
                    return Ok(None);
                };
                if let Some(t) = t {
                    crate::trace::OpenProfile::record(|p| {
                        p.ann_decode_ns = p
                            .ann_decode_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    });
                }
                if !validate_ann_schema(&idx, rec.column_id, schema) {
                    return Ok(None);
                }
                ann.insert(rec.column_id, idx);
            }
            K_SPARSE => {
                let t = profiling.then(std::time::Instant::now);
                let Some(entries) = decode_bounded::<Vec<(u32, Vec<(RowId, f32)>)>>(&rec.payload)
                else {
                    return Ok(None);
                };
                sparse.insert(
                    rec.column_id,
                    crate::index::SparseIndex::from_entries(entries),
                );
                if let Some(t) = t {
                    crate::trace::OpenProfile::record(|p| {
                        p.sparse_decode_ns = p
                            .sparse_decode_ns
                            .saturating_add(t.elapsed().as_nanos() as u64);
                    });
                }
            }
            K_MINHASH => {
                let Some(snapshot) =
                    decode_bounded::<crate::index::minhash::MinHashSnapshot>(&rec.payload)
                else {
                    return Ok(None);
                };
                let expected = expected_minhash_options(rec.column_id, schema);
                let Ok(idx) =
                    crate::index::MinHashIndex::try_from_snapshot(snapshot, Some(&expected))
                else {
                    return Ok(None);
                };
                minhash.insert(rec.column_id, idx);
            }
            K_LEARNED => {
                let Some(snap) = decode_bounded::<ColumnLearnedRangeSnapshot>(&rec.payload) else {
                    return Ok(None);
                };
                let expected_eps = expected_learned_range_epsilon(rec.column_id, schema);
                let Ok(idx) = ColumnLearnedRange::try_from_snapshot(snap, Some(expected_eps))
                else {
                    return Ok(None);
                };
                learned_range.insert(rec.column_id, idx);
            }
            _ => return Ok(None),
        }
    }

    Ok(Some(LoadedIndexes {
        format_version: IDX_VERSION_V7,
        bitmap_current_only: false,
        bm25_loaded: false,
        clean_secondary_indexes: false,
        epoch_built: body.epoch_built,
        hot,
        bitmap,
        ann,
        fm,
        sparse,
        minhash,
        learned_range,
        bm25: HashMap::new(),
    }))
}

pub(crate) fn plaintext_record_sizes_v7(bytes: &[u8]) -> Result<Vec<super::IndexRecordSize>> {
    if bytes.len() < 48 || bytes[..8] != IDX_MAGIC {
        return Err(MongrelError::MagicMismatch {
            what: "global index",
            expected: IDX_MAGIC,
            got: bytes
                .get(..8)
                .and_then(|value| value.try_into().ok())
                .unwrap_or([0; 8]),
        });
    }
    let footer_start = bytes.len() - 40;
    let body_bytes = decompress_body(&bytes[8..footer_start]).ok_or_else(|| {
        MongrelError::InvalidArgument("global index body is corrupt or unsupported version".into())
    })?;
    let body: GlobalIdxBody = bincode::deserialize(&body_bytes)?;
    Ok(body
        .records
        .into_iter()
        .map(|record| super::IndexRecordSize {
            kind: super::kind_label(record.kind),
            column_id: record.column_id,
            payload_bytes: record.payload.len() as u64,
        })
        .collect())
}
