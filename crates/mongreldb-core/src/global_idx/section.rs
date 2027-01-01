//! Section-addressable storage and authenticated I/O primitives for Global Index v8.

use crate::{MongrelError, Result};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::sync::Arc;
use zeroize::Zeroizing;

pub const V8_MAGIC: [u8; 8] = *b"MONGIDX8";
pub const V8_HEADER_LEN: usize = 88;
pub const V8_FOOTER_LEN: usize = 48;
pub const V8_DIR_ENTRY_LEN: usize = 80;

pub const V8_FLAG_ENCRYPTED: u16 = 1 << 0;
/// Set on checkpoints written by engines that guarantee bitmap indexes hold
/// only current winning row membership (no stale pre-v0.70.4 keys).
pub const V8_FLAG_BITMAP_CURRENT_ONLY: u16 = 1 << 1;
/// Set on checkpoints written by engines that persist BM25 sections (`K_BM25`)
/// so clean reopens can skip `rebuild_bm25` completely.
pub const V8_FLAG_HAS_BM25: u16 = 1 << 2;
/// Set on checkpoints written by engines that prove non-clustered secondary
/// indexes hold no stale postings from reused `RowId`s (either never reused or
/// cleanly rebuilt before checkpointing).
pub const V8_FLAG_CLEAN_SECONDARY_INDEXES: u16 = 1 << 3;
pub const V8_KNOWN_FLAGS: u16 = V8_FLAG_ENCRYPTED
    | V8_FLAG_BITMAP_CURRENT_ONLY
    | V8_FLAG_HAS_BM25
    | V8_FLAG_CLEAN_SECONDARY_INDEXES;

pub const CODEC_RAW: u8 = 0;
pub const CODEC_ZSTD: u8 = 1;

pub const ROLE_WHOLE_INDEX: u8 = 0;
pub const ROLE_SPARSE_TOKEN_DIR: u8 = 1;
pub const ROLE_SPARSE_POSTINGS: u8 = 2;
pub const ROLE_FM_MANIFEST: u8 = 3;
pub const ROLE_FM_SEGMENT_DATA: u8 = 4;

pub const ZSTD_LEVEL: i32 = 1;
pub const MAX_ZSTD_WINDOW_LOG: u32 = 25;
pub const MAX_ZSTD_EXPANSION_RATIO: u64 = 64;
pub const MIN_ZSTD_BUDGET_BYTES: u64 = 16 * 1024 * 1024;
pub const HARD_ZSTD_CAP_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Maximum stored (possibly ciphertext + 16B GCM tag) length accepted for any
/// single v8 section before allocating a read buffer.
pub const MAX_SECTION_STORED_BYTES: u64 = HARD_ZSTD_CAP_BYTES + 16;
/// Maximum total bytes accepted for a legacy whole-file v7 checkpoint read.
pub const MAX_V7_FILE_BYTES: u64 = HARD_ZSTD_CAP_BYTES + 64 * 1024;
pub const MAX_PAYLOAD_PREALLOC_BYTES: usize = 16 * 1024 * 1024;

/// Fallibly allocate a zeroed buffer of `len` bytes without panicking on OOM.
pub(crate) fn try_alloc_zeroed(
    len: usize,
    resource: &'static str,
    limit: usize,
) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| MongrelError::ResourceLimitExceeded {
            resource,
            requested: len,
            limit,
        })?;
    buf.resize(len, 0);
    Ok(buf)
}

#[inline]
pub(crate) fn zstd_max_allowed(compressed_len: usize) -> u64 {
    (compressed_len as u64)
        .saturating_mul(MAX_ZSTD_EXPANSION_RATIO)
        .clamp(MIN_ZSTD_BUDGET_BYTES, HARD_ZSTD_CAP_BYTES)
}

/// Compress a section payload using bounded Zstd-1 when it shrinks and stays
/// within the shared bounded-expansion policy, else store uncompressed `CODEC_RAW`.
pub(crate) fn encode_section_payload(raw: &[u8]) -> Result<(u8, Vec<u8>)> {
    let raw_len = raw.len() as u64;
    if raw_len > HARD_ZSTD_CAP_BYTES {
        return Err(MongrelError::ResourceLimitExceeded {
            resource: "global index section bytes",
            requested: raw.len(),
            limit: HARD_ZSTD_CAP_BYTES as usize,
        });
    }
    // Tiny payloads do not benefit from Zstd framing overhead.
    if raw.len() >= 128 {
        let compressed = zstd::bulk::compress(raw, ZSTD_LEVEL)?;
        if compressed.len() < raw.len() && raw_len <= zstd_max_allowed(compressed.len()) {
            return Ok((CODEC_ZSTD, compressed));
        }
    }
    Ok((CODEC_RAW, raw.to_vec()))
}

/// Bounded decompression for a verified section payload. Takes ownership of
/// `payload` so `CODEC_RAW` transfers the fallibly-allocated buffer with zero
/// copy, and `CODEC_ZSTD` grows its output fallibly via `try_reserve`
/// (Wave 2 v5 P0-04).
pub(crate) fn decode_section_payload(
    codec: u8,
    payload: Vec<u8>,
    expected_decoded_len: u64,
) -> Result<Vec<u8>> {
    if expected_decoded_len > HARD_ZSTD_CAP_BYTES {
        return Err(MongrelError::InvalidArgument(
            "global index section exceeds hard size limit".into(),
        ));
    }
    match codec {
        CODEC_RAW => {
            if payload.len() as u64 != expected_decoded_len {
                return Err(MongrelError::InvalidArgument(format!(
                    "global index raw section length mismatch: got {}, expected {expected_decoded_len}",
                    payload.len()
                )));
            }
            Ok(payload)
        }
        CODEC_ZSTD => {
            let max_allowed = zstd_max_allowed(payload.len());
            if expected_decoded_len > max_allowed {
                return Err(MongrelError::InvalidArgument(format!(
                    "global index zstd section expansion {expected_decoded_len} exceeds budget {max_allowed}"
                )));
            }
            let expected_usize = usize::try_from(expected_decoded_len).map_err(|_| {
                MongrelError::InvalidArgument("global index section length overflow".into())
            })?;
            let t_zstd = crate::trace::OpenProfile::capturing().then(std::time::Instant::now);
            let mut decoder =
                zstd::stream::read::Decoder::new(payload.as_slice()).map_err(|e| {
                    MongrelError::InvalidArgument(format!("global index zstd init: {e}"))
                })?;
            decoder.window_log_max(MAX_ZSTD_WINDOW_LOG).map_err(|e| {
                MongrelError::InvalidArgument(format!("global index zstd window limit: {e}"))
            })?;
            let prealloc = expected_usize.min(MAX_PAYLOAD_PREALLOC_BYTES);
            let mut out = Vec::new();
            out.try_reserve_exact(prealloc)
                .map_err(|_| MongrelError::ResourceLimitExceeded {
                    resource: "global index section decode buffer",
                    requested: prealloc,
                    limit: MAX_PAYLOAD_PREALLOC_BYTES,
                })?;
            let mut limited = decoder.take(expected_decoded_len.saturating_add(1));
            let mut chunk = [0u8; 64 * 1024];
            loop {
                let n = limited.read(&mut chunk).map_err(|e| {
                    MongrelError::InvalidArgument(format!("global index zstd decode: {e}"))
                })?;
                if n == 0 {
                    break;
                }
                if out.len().saturating_add(n) as u64 > expected_decoded_len {
                    return Err(MongrelError::InvalidArgument(format!(
                        "global index zstd decoded length > expected {expected_decoded_len}"
                    )));
                }
                out.try_reserve(n)
                    .map_err(|_| MongrelError::ResourceLimitExceeded {
                        resource: "global index section decode buffer",
                        requested: out.len().saturating_add(n),
                        limit: HARD_ZSTD_CAP_BYTES as usize,
                    })?;
                out.extend_from_slice(&chunk[..n]);
            }
            if let Some(t) = t_zstd {
                crate::trace::OpenProfile::record(|p| {
                    p.global_idx_decompress_ns = p
                        .global_idx_decompress_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                });
            }
            if out.len() as u64 != expected_decoded_len {
                return Err(MongrelError::InvalidArgument(format!(
                    "global index zstd decoded length {} != expected {expected_decoded_len}",
                    out.len()
                )));
            }
            Ok(out)
        }
        other => Err(MongrelError::InvalidArgument(format!(
            "unsupported global index section codec {other}"
        ))),
    }
}

/// Fixed-width (80-byte LE) v8 section descriptor stored in the authenticated directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SectionDesc {
    pub index_kind: u8,
    pub section_role: u8,
    pub column_id: u16,
    pub segment_ordinal: u32,
    pub codec: u8,
    pub offset: u64,
    pub stored_length: u64,
    pub decoded_length: u64,
    pub digest: [u8; 32],
    pub aux_u64: u64,
}

impl SectionDesc {
    pub(crate) fn encode_into(&self, out: &mut Vec<u8>) {
        out.push(self.index_kind);
        out.push(self.section_role);
        out.extend_from_slice(&self.column_id.to_le_bytes());
        out.extend_from_slice(&self.segment_ordinal.to_le_bytes());
        out.push(self.codec);
        out.extend_from_slice(&[0u8; 7]);
        out.extend_from_slice(&self.offset.to_le_bytes());
        out.extend_from_slice(&self.stored_length.to_le_bytes());
        out.extend_from_slice(&self.decoded_length.to_le_bytes());
        out.extend_from_slice(&self.digest);
        out.extend_from_slice(&self.aux_u64.to_le_bytes());
    }

    pub(crate) fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != V8_DIR_ENTRY_LEN {
            return None;
        }
        let codec = bytes[8];
        if codec != CODEC_RAW && codec != CODEC_ZSTD {
            return None;
        }
        if bytes[9..16].iter().any(|&b| b != 0) {
            return None;
        }
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[40..72]);
        Some(Self {
            index_kind: bytes[0],
            section_role: bytes[1],
            column_id: u16::from_le_bytes(bytes[2..4].try_into().ok()?),
            segment_ordinal: u32::from_le_bytes(bytes[4..8].try_into().ok()?),
            codec,
            offset: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
            stored_length: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
            decoded_length: u64::from_le_bytes(bytes[32..40].try_into().ok()?),
            digest,
            aux_u64: u64::from_le_bytes(bytes[72..80].try_into().ok()?),
        })
    }
}

pub(crate) struct V8CheckpointCrypto {
    pub aead_key: Zeroizing<[u8; 32]>,
    pub mac_key: Zeroizing<[u8; 32]>,
}

impl V8CheckpointCrypto {
    pub(crate) fn derive(
        idx_dek: &[u8; 32],
        checkpoint_id: &[u8; 16],
        table_id: u64,
        schema_id: u64,
        epoch_built: u64,
    ) -> Self {
        let (aead_key, mac_key) = crate::encryption::derive_v8_idx_keys(
            idx_dek,
            checkpoint_id,
            table_id,
            schema_id,
            epoch_built,
        );
        Self { aead_key, mac_key }
    }
}

#[inline]
pub(crate) fn directory_nonce() -> [u8; 12] {
    let mut n = [0u8; 12];
    n[0] = 0x02;
    n
}

#[inline]
pub(crate) fn directory_aad(header: &[u8; V8_HEADER_LEN]) -> Vec<u8> {
    let mut aad = Vec::with_capacity(V8_HEADER_LEN + 3);
    aad.extend_from_slice(header);
    aad.extend_from_slice(b"DIR");
    aad
}

#[inline]
pub(crate) fn section_nonce(desc: &SectionDesc) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[0] = 0x01;
    n[1] = desc.index_kind;
    n[2] = desc.section_role;
    n[3] = 0;
    n[4..6].copy_from_slice(&desc.column_id.to_le_bytes());
    n[6..10].copy_from_slice(&desc.segment_ordinal.to_le_bytes());
    n
}

pub(crate) fn section_aad(
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    checkpoint_id: &[u8; 16],
    desc: &SectionDesc,
) -> Vec<u8> {
    let mut aad = Vec::with_capacity(96);
    aad.extend_from_slice(b"MONGIDX8-SEC");
    aad.extend_from_slice(&table_id.to_le_bytes());
    aad.extend_from_slice(&schema_id.to_le_bytes());
    aad.extend_from_slice(&epoch_built.to_le_bytes());
    aad.extend_from_slice(checkpoint_id);
    aad.push(desc.index_kind);
    aad.push(desc.section_role);
    aad.extend_from_slice(&desc.column_id.to_le_bytes());
    aad.extend_from_slice(&desc.segment_ordinal.to_le_bytes());
    aad.push(desc.codec);
    aad.extend_from_slice(&desc.offset.to_le_bytes());
    aad.extend_from_slice(&desc.stored_length.to_le_bytes());
    aad.extend_from_slice(&desc.decoded_length.to_le_bytes());
    aad.extend_from_slice(&desc.aux_u64.to_le_bytes());
    aad
}

/// Safe positioned read backed by `pread` (Unix) or mutex-synchronized
/// `seek_read` (Windows), immune to external file-truncation SIGBUS hazards.
#[cfg(unix)]
pub(crate) fn read_exact_at(
    file: &std::fs::File,
    mut offset: u64,
    mut buf: &mut [u8],
) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading global index section",
                ));
            }
            Ok(n) => {
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
pub(crate) fn read_exact_at(
    file: &parking_lot::Mutex<std::fs::File>,
    offset: u64,
    buf: &mut [u8],
) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut guard = file.lock();
    guard.seek(SeekFrom::Start(offset))?;
    guard.read_exact(buf)
}

/// Shared, pinned handle to an immutable v8 checkpoint file for safe on-demand
/// authenticated section reads across concurrent read generations.
pub(crate) struct SectionFile {
    #[cfg(unix)]
    file: std::fs::File,
    #[cfg(not(unix))]
    file: parking_lot::Mutex<std::fs::File>,
    file_len: u64,
    table_id: u64,
    schema_id: u64,
    epoch_built: u64,
    checkpoint_id: [u8; 16],
    crypto: Option<Arc<V8CheckpointCrypto>>,
}

impl SectionFile {
    pub(crate) fn new(
        file: std::fs::File,
        file_len: u64,
        table_id: u64,
        schema_id: u64,
        epoch_built: u64,
        checkpoint_id: [u8; 16],
        crypto: Option<Arc<V8CheckpointCrypto>>,
    ) -> Self {
        Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: parking_lot::Mutex::new(file),
            file_len,
            table_id,
            schema_id,
            epoch_built,
            checkpoint_id,
            crypto,
        }
    }

    /// Read, authenticate (AES-GCM+AAD when encrypted, SHA-256 when plaintext),
    /// and bounded-decompress a section described by `desc`.
    pub(crate) fn read_section(&self, desc: &SectionDesc) -> Result<Vec<u8>> {
        if desc.stored_length > MAX_SECTION_STORED_BYTES
            || desc.decoded_length > HARD_ZSTD_CAP_BYTES
        {
            return Err(MongrelError::ResourceLimitExceeded {
                resource: "global index section bytes",
                requested: usize::try_from(desc.stored_length.max(desc.decoded_length))
                    .unwrap_or(usize::MAX),
                limit: MAX_SECTION_STORED_BYTES as usize,
            });
        }
        let payload_len = if self.crypto.is_some() {
            desc.stored_length.checked_sub(16).ok_or_else(|| {
                MongrelError::InvalidArgument("encrypted section shorter than GCM tag".into())
            })?
        } else {
            desc.stored_length
        };
        let payload_usize = usize::try_from(payload_len).map_err(|_| {
            MongrelError::InvalidArgument("section payload length exceeds address space".into())
        })?;
        match desc.codec {
            CODEC_RAW if payload_len != desc.decoded_length => {
                return Err(MongrelError::InvalidArgument(format!(
                    "raw section length mismatch: stored={payload_len}, decoded={}",
                    desc.decoded_length
                )));
            }
            CODEC_ZSTD if desc.decoded_length > zstd_max_allowed(payload_usize) => {
                return Err(MongrelError::InvalidArgument(format!(
                    "zstd section decoded length {} exceeds expansion budget",
                    desc.decoded_length
                )));
            }
            CODEC_RAW | CODEC_ZSTD => {}
            other => {
                return Err(MongrelError::InvalidArgument(format!(
                    "unsupported global index section codec {other}"
                )));
            }
        }
        let end = desc
            .offset
            .checked_add(desc.stored_length)
            .ok_or_else(|| MongrelError::InvalidArgument("section offset overflow".into()))?;
        if end > self.file_len {
            return Err(MongrelError::InvalidArgument(format!(
                "section range [{}, {}) exceeds checkpoint length {}",
                desc.offset, end, self.file_len
            )));
        }
        let stored_usize = usize::try_from(desc.stored_length).map_err(|_| {
            MongrelError::InvalidArgument("section stored length exceeds address space".into())
        })?;
        let profiling = crate::trace::OpenProfile::capturing();
        let t_read = profiling.then(std::time::Instant::now);
        let mut stored = try_alloc_zeroed(
            stored_usize,
            "global index section read buffer",
            MAX_SECTION_STORED_BYTES as usize,
        )?;
        read_exact_at(&self.file, desc.offset, &mut stored)?;
        if let Some(t) = t_read {
            crate::trace::OpenProfile::record(|p| {
                p.global_idx_read_ns = p
                    .global_idx_read_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            });
        }

        if let Some(crypto) = &self.crypto {
            let t_dec = profiling.then(std::time::Instant::now);
            let nonce = section_nonce(desc);
            let aad = section_aad(
                self.table_id,
                self.schema_id,
                self.epoch_built,
                &self.checkpoint_id,
                desc,
            );
            // Wave 2 v5 P0-04: decrypt in-place inside the fallibly-allocated
            // `stored` buffer with zero second payload-sized allocation.
            crate::encryption::decrypt_section_in_place_with_aad(
                &crypto.aead_key,
                &nonce,
                &mut stored,
                &aad,
            )?;
            if let Some(t) = t_dec {
                crate::trace::OpenProfile::record(|p| {
                    p.global_idx_decrypt_ns = p
                        .global_idx_decrypt_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                });
            }
        } else {
            let t_sha = profiling.then(std::time::Instant::now);
            let computed: [u8; 32] = Sha256::digest(&stored).into();
            if let Some(t) = t_sha {
                crate::trace::OpenProfile::record(|p| {
                    p.global_idx_checksum_ns = p
                        .global_idx_checksum_ns
                        .saturating_add(t.elapsed().as_nanos() as u64);
                });
            }
            if computed != desc.digest {
                return Err(MongrelError::ChecksumMismatch {
                    expected: u64::from_be_bytes(desc.digest[..8].try_into().unwrap()),
                    actual: u64::from_be_bytes(computed[..8].try_into().unwrap()),
                    context: format!(
                        "global index v8 section kind={} role={} col={} ord={}",
                        desc.index_kind, desc.section_role, desc.column_id, desc.segment_ordinal
                    ),
                });
            }
        }

        decode_section_payload(desc.codec, stored, desc.decoded_length)
    }
}
