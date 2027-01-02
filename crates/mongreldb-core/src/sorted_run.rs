//! Sorted Run — the immutable columnar unit (`.sr`).
//!
//! On-disk layout: a 256-byte header, a columnar page region (PAX), a column
//! directory, an index trailer, and a checksummed footer. [`RunWriter`] flushes
//! drained memtable rows into encoded columns
//! (system columns `_row_id` / `_epoch` / `_deleted` plus user columns), and
//! [`RunReader`] decodes them back, answering MVCC point lookups and scans.
//!
//! # HLC stamps (P0.5-T3)
//!
//! Sorted runs may carry an optional [`SYS_COMMIT_TS`] system column (16-byte
//! little-endian HLC encoding). Writers emit it whenever any flushed row has a
//! `commit_ts`; readers restore stamps when the column is present and treat a
//! missing column as legacy (`commit_ts: None`). Epoch remains the always-on
//! system column so pre-stamp runs stay readable without a format bump.
//! Full PITR-at-HLC still depends on archive targets (P0.5-X10).

use crate::columnar;
use crate::encryption::{setup_run_encryption, Cipher, Kek, RunEncryption};
use crate::epoch::{Epoch, Snapshot, VersionStamp};
use crate::error::{MongrelError, Result};
use crate::index::pgm::PgmIndex;
use crate::memtable::{Row, Value};
use crate::page::{Encoding, PageStat};
use crate::row_id_set::RowIdSet;
use crate::rowid::RowId;
use crate::schema::{Schema, TypeId};
use mongreldb_types::hlc::HlcTimestamp;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const RUN_MAGIC: [u8; 8] = *b"MONGRRUN";
pub const RUN_FORMAT_VERSION: u16 = 1;
/// v2 appends `encrypted_stats_offset`/`encrypted_stats_len` to [`RunHeader`].
/// The fields are trailing and the header region is zero-padded, so a run
/// written before v2 deserializes with both fields = 0 ("no encrypted stats
/// section"). Pre-v2 *encrypted* runs are not readable (their MAC covers the
/// shorter v1 header serialization) — recreate them; no released data exists.
pub const RUN_HEADER_VERSION: u16 = 2;
pub const RUN_HEADER_PAD: usize = 256;
const MAX_RUN_PAGE_BYTES: u64 = 64 * 1024 * 1024 + 32;
/// Soft raw-page target used to split large runs across shared row boundaries
/// so every column stays comfortably below `MAX_RUN_PAGE_BYTES` under Plain,
/// LZ4, and Zstd compression (including algo prefix and AES-GCM tag overhead).
const TARGET_PAGE_RAW_BYTES: usize = 32 * 1024 * 1024;

/// Enforce the reader's on-disk and encoded page limits before publishing any
/// sorted run (shared across both mmap and in-memory writers).
fn validate_page_size_for_write(
    column_id: u16,
    page_seq: usize,
    encoded_len: usize,
    on_disk_length: usize,
) -> Result<()> {
    if encoded_len == 0 || on_disk_length == 0 {
        return Err(MongrelError::InvalidArgument(format!(
            "column {column_id:#x} page {page_seq} is empty"
        )));
    }
    if encoded_len as u64 > MAX_RUN_PAGE_BYTES
        || on_disk_length as u64 > MAX_RUN_PAGE_BYTES
        || u32::try_from(encoded_len).is_err()
        || u32::try_from(on_disk_length).is_err()
    {
        return Err(MongrelError::ResourceLimitExceeded {
            resource: "sorted run page bytes",
            requested: on_disk_length.max(encoded_len),
            limit: MAX_RUN_PAGE_BYTES as usize,
        });
    }
    Ok(())
}

/// Immutable filesystem + header identity for a checksum-verified sorted run.
///
/// Consulting a table's `verified_runs` cache requires the opened file to match
/// the requested `run_id`, header `content_hash`, size, modification time, and
/// (on Unix) `(dev, ino, ctime)`. Any file swap or modification forces full
/// SHA-256 reverification.
/// Filesystem identity attributes checked before reusing a cached `RunReader`
/// so any external file replacement or in-place modification immediately
/// invalidates the cached handle and forces full re-verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FileStatIdentity {
    pub(crate) len: u64,
    pub(crate) modified_secs: i64,
    pub(crate) modified_nanos: u32,
    #[cfg(unix)]
    pub(crate) dev: u64,
    #[cfg(unix)]
    pub(crate) ino: u64,
    #[cfg(unix)]
    pub(crate) ctime_secs: i64,
    #[cfg(unix)]
    pub(crate) ctime_nanos: i64,
}

impl FileStatIdentity {
    pub(crate) fn from_metadata(meta: &std::fs::Metadata) -> Self {
        let (modified_secs, modified_nanos) = match meta.modified() {
            Ok(ts) => match ts.duration_since(std::time::UNIX_EPOCH) {
                Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
                Err(e) => {
                    let d = e.duration();
                    (-(d.as_secs() as i64), d.subsec_nanos())
                }
            },
            Err(_) => (0, 0),
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                len: meta.len(),
                modified_secs,
                modified_nanos,
                dev: meta.dev(),
                ino: meta.ino(),
                ctime_secs: meta.ctime(),
                ctime_nanos: meta.ctime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                len: meta.len(),
                modified_secs,
                modified_nanos,
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct VerifiedRunIdentity {
    pub(crate) run_id: u128,
    pub(crate) content_hash: [u8; 32],
    pub(crate) len: u64,
    pub(crate) modified_secs: i64,
    pub(crate) modified_nanos: u32,
    #[cfg(unix)]
    pub(crate) dev: u64,
    #[cfg(unix)]
    pub(crate) ino: u64,
    #[cfg(unix)]
    pub(crate) ctime_secs: i64,
    #[cfg(unix)]
    pub(crate) ctime_nanos: i64,
}

impl VerifiedRunIdentity {
    pub(crate) fn matches_stat(&self, stat: &FileStatIdentity) -> bool {
        #[cfg(unix)]
        {
            self.len == stat.len
                && self.modified_secs == stat.modified_secs
                && self.modified_nanos == stat.modified_nanos
                && self.dev == stat.dev
                && self.ino == stat.ino
                && self.ctime_secs == stat.ctime_secs
                && self.ctime_nanos == stat.ctime_nanos
        }
        #[cfg(not(unix))]
        {
            self.len == stat.len
                && self.modified_secs == stat.modified_secs
                && self.modified_nanos == stat.modified_nanos
        }
    }

    pub(crate) fn from_file(header: &RunHeader, file: &File) -> Result<Self> {
        let meta = file.metadata()?;
        let (modified_secs, modified_nanos) = match meta.modified() {
            Ok(ts) => match ts.duration_since(std::time::UNIX_EPOCH) {
                Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
                Err(e) => {
                    let d = e.duration();
                    (-(d.as_secs() as i64), d.subsec_nanos())
                }
            },
            Err(_) => (0, 0),
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(Self {
                run_id: header.run_id,
                content_hash: header.content_hash,
                len: meta.len(),
                modified_secs,
                modified_nanos,
                dev: meta.dev(),
                ino: meta.ino(),
                ctime_secs: meta.ctime(),
                ctime_nanos: meta.ctime_nsec(),
            })
        }
        #[cfg(not(unix))]
        {
            Ok(Self {
                run_id: header.run_id,
                content_hash: header.content_hash,
                len: meta.len(),
                modified_secs,
                modified_nanos,
            })
        }
    }
}

/// Reserved `(column_id, page_seq)` nonce coordinates for the encrypted
/// page-stats envelope (see [`RunHeader::encrypted_stats_offset`]). Pages per
/// column are capped strictly below `u16::MAX` at encode, so no page nonce can
/// ever collide with this pair under the run's DEK.
const ENC_STATS_NONCE_COLUMN: u16 = u16::MAX;
const ENC_STATS_NONCE_SEQ: u32 = u16::MAX as u32;

/// One page's `(min, max)` bounds as stored in the encrypted stats envelope.
type PageMinMax = (Option<Vec<u8>>, Option<Vec<u8>>);

/// Per-page `(min, max)` bounds of one encrypted column, keyed by column id —
/// the plaintext shape of the encrypted stats envelope. The cleartext column
/// directory must not carry these (they would leak values to anyone holding
/// the file without the key), so they travel AES-256-GCM-encrypted under the
/// run DEK and are overlaid onto the in-memory [`PageStat`]s at open, which
/// restores zone-map page pruning for encrypted columns.
type EncryptedColumnStats = Vec<(u16, Vec<PageMinMax>)>;

/// AES-256-GCM authentication-tag length appended to every ciphertext. Used to
/// precompute on-disk page sizes so the direct-to-mmap writer can lay the whole
/// run out before encrypting (Phase 14.6). Validated against the cipher's real
/// output in [`write_run_mmap`].
const GCM_TAG_LEN: usize = 16;

/// On-disk length of a page payload: ciphertext = plaintext + GCM tag when
/// encrypted, else the plaintext length itself.
fn on_disk_len(page_len: usize, encrypted: bool) -> usize {
    if encrypted {
        page_len + GCM_TAG_LEN
    } else {
        page_len
    }
}

pub const RUN_FLAG_ENCRYPTED: u8 = 1 << 0;
pub const RUN_FLAG_TOMBSTONE_ONLY: u8 = 1 << 1;
/// Run is "clean": exactly one version per `RowId`, no tombstones, and row_ids
/// are strictly ascending. Bulk-loaded and compacted runs are clean by
/// construction. For a clean run, MVCC visibility is trivially *every* position
/// (the newest visible version of a rid is the only version, and it is not
/// deleted), so the visibility pass can skip decoding the epoch/deleted system
/// columns and the group-collapse loop — only the row_id column is needed (for
/// survivor↔position mapping). Old runs lack this bit and default to not-clean
/// (safe fallback to the full pass).
pub const RUN_FLAG_CLEAN: u8 = 1 << 2;
/// Run is "uniform-epoch": every row's commit epoch is the run's commit epoch,
/// which is **not** baked into the file (it is assigned at commit/link time and
/// recorded in the manifest `RunRef.epoch_created`). Spill runs from large
/// transactions are written before the commit epoch is known, so their stored
/// `_epoch` column is a placeholder; the reader must overlay the real epoch from
/// the `RunRef`. The engine calls [`RunReader::set_uniform_epoch`] with that
/// value after opening such a run.
pub const RUN_FLAG_UNIFORM_EPOCH: u8 = 1 << 3;
pub const SORT_KEY_ROW_ID: u16 = 0xFFFF;

/// Reserved column ids for the MVCC system columns, stored in every run.
pub const SYS_ROW_ID: u16 = 0xFFFE;
pub const SYS_EPOCH: u16 = 0xFFFD;
pub const SYS_DELETED: u16 = 0xFFFC;
/// Optional HLC commit stamp (P0.5-T3). Absent on legacy runs → `commit_ts: None`.
///
/// Encoding: 16 little-endian bytes
/// `(physical_micros:u64, logical:u32, node_tiebreaker:u32)`, or `Null` when
/// a particular row version was not stamped.
pub const SYS_COMMIT_TS: u16 = 0xFFFB;

/// Bytes length of the on-disk HLC encoding for [`SYS_COMMIT_TS`].
const COMMIT_TS_BYTES: usize = 16;

/// Encode an optional HLC stamp for the optional [`SYS_COMMIT_TS`] column.
fn encode_commit_ts_value(ts: Option<HlcTimestamp>) -> Value {
    match ts {
        None => Value::Null,
        Some(ts) => {
            let mut buf = [0u8; COMMIT_TS_BYTES];
            buf[0..8].copy_from_slice(&ts.physical_micros.to_le_bytes());
            buf[8..12].copy_from_slice(&ts.logical.to_le_bytes());
            buf[12..16].copy_from_slice(&ts.node_tiebreaker.to_le_bytes());
            Value::Bytes(buf.to_vec())
        }
    }
}

/// Decode a [`SYS_COMMIT_TS`] cell. Malformed/null/absent → `None` (legacy).
pub(crate) fn decode_commit_ts_value(value: Option<&Value>) -> Option<HlcTimestamp> {
    match value {
        Some(Value::Bytes(bytes)) if bytes.len() == COMMIT_TS_BYTES => {
            let physical_micros = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
            let logical = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
            let node_tiebreaker = u32::from_le_bytes(bytes[12..16].try_into().ok()?);
            Some(HlcTimestamp {
                physical_micros,
                logical,
                node_tiebreaker,
            })
        }
        _ => None,
    }
}

/// Metadata-preserving column projection returned by
/// [`RunReader::get_version_column_full_at`]. Keeps `commit_ts` so the engine
/// can compare candidates across runs under HLC authority (REM-001).
#[derive(Debug, Clone)]
pub(crate) struct VersionedColumnValue {
    pub stamp: VersionStamp,
    pub deleted: bool,
    pub value: Option<Value>,
}

/// Metadata-preserving visibility record returned by
/// [`RunReader::get_version_visibility_full_at`]. Same rationale as
/// [`VersionedColumnValue`]: survives the run boundary without losing
/// `commit_ts`, so cross-run folds can apply
/// [`VersionStamp::is_newer_than`].
/// Physical location and version metadata for a snapshot-visible row inside
/// one sorted run, allowing later column gathers to read directly by
/// `(page_seq, local_index)` without re-running MVCC page resolution.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResolvedRunVersion {
    pub stamp: VersionStamp,
    pub deleted: bool,
    pub page_seq: usize,
    pub local_index: usize,
}

/// Internal page-pruned probe result: `(epoch, commit_ts, page_seq,
/// local_index)`. `commit_ts` is preserved through REM-001 so metadata-
/// preserving callers can compare candidates by full version stamp without
/// re-decoding SYS_COMMIT_TS.
type FoundVersionPage = (u64, Option<HlcTimestamp>, usize, usize);

/// True when `column_id` is a reserved system column (including optional HLC).
fn is_system_column_id(column_id: u16) -> bool {
    matches!(
        column_id,
        SYS_ROW_ID | SYS_EPOCH | SYS_DELETED | SYS_COMMIT_TS
    )
}

/// Guaranteed positional error of the stored PGM model (the predicted offset is
/// within `± LEARNED_EPSILON` of the true position; a tiny final scan corrects).
const LEARNED_EPSILON: usize = 64;

/// Build the learned-index trailer as a compressed PGM-index over
/// `(row_id, array_index)`. Near-linear row-id sequences collapse to a single
/// segment, so the trailer is typically a few dozen bytes regardless of run size.
fn build_learned_trailer(row_ids: &[Value]) -> Vec<u8> {
    let points: Vec<(u64, usize)> = row_ids
        .iter()
        .enumerate()
        .filter_map(|(i, v)| match v {
            Value::Int64(r) => Some((*r as u64, i)),
            _ => None,
        })
        .collect();
    let pgm = PgmIndex::build(&points, LEARNED_EPSILON);
    bincode::serialize(&pgm).expect("pgm serialize")
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunHeader {
    pub magic: [u8; 8],
    pub format_version: u16,
    pub header_layout_version: u16,
    pub run_id: u128,
    pub content_hash: [u8; 32],
    pub schema_id: u64,
    pub epoch_created: u64,
    pub level: u8,
    pub flags: u8,
    pub sort_key_column_id: u16,
    pub row_count: u64,
    pub min_row_id: u64,
    pub max_row_id: u64,
    pub column_count: u64,
    pub column_dir_offset: u64,
    pub index_trailer_offset: u64,
    pub encryption_descriptor_offset: u64,
    pub footer_offset: u64,
    /// Offset/length of the AES-256-GCM-encrypted per-page min/max envelope
    /// for encrypted columns (0/0 = absent; always 0 for plaintext runs and
    /// pre-v2 files, whose zero header padding deserializes to 0 here).
    pub encrypted_stats_offset: u64,
    pub encrypted_stats_len: u64,
}

impl RunHeader {
    pub fn is_encrypted(&self) -> bool {
        self.flags & RUN_FLAG_ENCRYPTED != 0
    }
    pub fn is_clean(&self) -> bool {
        self.flags & RUN_FLAG_CLEAN != 0
    }
    pub fn is_uniform_epoch(&self) -> bool {
        self.flags & RUN_FLAG_UNIFORM_EPOCH != 0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColumnPageHeader {
    pub column_id: u16,
    pub type_id_tag: u16,
    pub encoding: u8,
    pub flags: u8,
    pub page_count: u32,
    pub page_region_offset: u64,
    pub page_region_len: u64,
    pub page_stats: Vec<PageStat>,
}

impl ColumnPageHeader {
    const PAGE_ENCRYPTED: u8 = 1 << 0;
}

/// Length of the run-metadata HMAC tag appended after the footer of an encrypted
/// run (HMAC-SHA256, see [`crate::encryption::run_metadata_mac`]).
const RUN_MAC_LEN: usize = 32;

/// Compute the run-metadata MAC tag for an encrypted run, or `None` for a
/// plaintext run (or when the `encryption` feature is off, where `enc` is always
/// `None`). MACs `header ‖ dir ‖ descriptor` under the run's KEK-derived key.
fn compute_run_mac(
    enc: Option<&RunEncryption>,
    header_bytes: &[u8],
    dir_bytes: &[u8],
) -> Option<[u8; RUN_MAC_LEN]> {
    {
        if let Some(e) = enc {
            if let Some(mac_key) = &e.mac_key {
                return Some(crate::encryption::run_metadata_mac(
                    mac_key,
                    header_bytes,
                    dir_bytes,
                    &e.descriptor_bytes,
                ));
            }
        }
    }
    None
}

/// A column's pages handed to the low-level writer.
pub struct ColumnPayload {
    pub column_id: u16,
    pub type_id_tag: u16,
    pub encoding: Encoding,
    pub pages: Vec<Vec<u8>>,
    /// Optional value-derived stats per page (parallel to [`Self::pages`]). When
    /// present, [`write_run_with`] fills only the offset/length slots; when a
    /// slot is missing it falls back to an empty stat.
    pub page_stats: Vec<PageStat>,
}

/// Specification handed to [`write_run`] / [`write_run_with`].
pub struct RunSpec<'a> {
    pub run_id: u128,
    pub schema_id: u64,
    pub epoch_created: u64,
    pub level: u8,
    pub flags: u8,
    pub sort_key_column_id: u16,
    pub row_count: u64,
    pub min_row_id: u64,
    pub max_row_id: u64,
    pub columns: &'a [ColumnPayload],
}

/// Write a run with no encryption and no index trailer (back-compat entry point).
pub fn write_run(path: impl AsRef<Path>, spec: &RunSpec) -> Result<RunHeader> {
    write_run_with(path, spec, None, &[], None)
}

/// Write a run, optionally encrypting page payloads with a per-file DEK
/// (wrapped by the table `kek`, see §7) and appending an `index_trailer` blob
/// (used by [`RunWriter`] for the learned index).
///
/// Tries the direct-to-mmap writer (Phase 14.6 — pages are encrypted + placed
/// straight into a memory mapping of the output file, in parallel, with no
/// intermediate whole-file `Vec<u8>`), and falls back to the in-buffer writer
/// only when the mapping itself can't be created (some filesystems/environments
/// reject `mmap`). The two writers produce a byte-identical run.
pub fn write_run_with(
    path: impl AsRef<Path>,
    spec: &RunSpec,
    kek: Option<&Kek>,
    indexable_columns: &[(u16, u8)],
    index_trailer: Option<&[u8]>,
) -> Result<RunHeader> {
    // Assemble per-run encryption material (fresh DEK + nonce prefix + wrapped
    // descriptor) when a KEK is supplied. The page cipher lives only for this
    // write; the wrapped DEK is embedded in the run below.
    let enc: Option<RunEncryption> = match kek {
        Some(k) => Some(setup_run_encryption(k, indexable_columns)?),
        None => None,
    };
    match write_run_mmap(path.as_ref(), spec, enc.as_ref(), index_trailer) {
        Ok(h) => Ok(h),
        Err(e) if is_mmap_unavailable(&e) => write_run_vec(path, spec, enc, index_trailer),
        Err(e) => Err(e),
    }
}

fn write_run_with_file(
    mut file: File,
    spec: &RunSpec,
    kek: Option<&Kek>,
    indexable_columns: &[(u16, u8)],
    index_trailer: Option<&[u8]>,
) -> Result<RunHeader> {
    let enc = match kek {
        Some(key) => Some(setup_run_encryption(key, indexable_columns)?),
        None => None,
    };
    match write_run_mmap_file(&file, spec, enc.as_ref(), index_trailer) {
        Ok(header) => Ok(header),
        Err(error) if is_mmap_unavailable(&error) => {
            file.set_len(0)?;
            file.seek(SeekFrom::Start(0))?;
            let (bytes, header) = encode_run_vec(spec, enc, index_trailer)?;
            crate::catalog::inject_hook("run.write.before")?;
            file.write_all(&bytes)?;
            crate::catalog::inject_hook("run.sync.before")?;
            file.sync_all()?;
            Ok(header)
        }
        Err(error) => Err(error),
    }
}

/// `true` when `write_run_mmap` could not create the mapping (the only case
/// where we fall back to the in-buffer writer). Any other error — encryption,
/// serialization, a genuine write failure — must surface.
fn is_mmap_unavailable(e: &MongrelError) -> bool {
    matches!(e, MongrelError::InvalidArgument(m) if m.starts_with("__mmap_unavailable__:"))
}

/// Direct-to-mmap run writer (Phases 14.5 + 14.6).
///
/// Lays the whole run out up front (computing each page's on-disk offset/length
/// without encrypting), sizes the file, memory-maps it, then encrypts + copies
/// every page **straight into the mapping** on the rayon pool. Because pages
/// land in the kernel page cache (the mapping) instead of a heap `Vec<u8>`,
/// the kernel can begin writeback of earlier pages while later ones are still
/// being encrypted — CPU encryption overlaps with disk I/O (the double-buffer
/// intent of 14.5). There is no whole-run buffer; peak extra memory is a few
/// transient ciphertext `Vec`s (one per worker thread), not the full run.
/// Direct-to-mmap run writer (Phases 14.5 + 14.6).
///
/// Lays the whole run out ([`plan_run`]), sizes the file, memory-maps it, then
/// delegates to [`place_run`] which encrypts + copies every page **straight into
/// the mapping** on the rayon pool. Because pages land in the kernel page cache
/// (the mapping) instead of a heap `Vec<u8>`, the kernel can begin writeback of
/// earlier pages while later ones are still being encrypted — CPU encryption
/// overlaps with disk I/O (the double-buffer intent of 14.5). There is no
/// whole-run buffer; peak extra memory is a few transient ciphertext `Vec`s
/// (one per worker thread), not the full run.
fn write_run_mmap(
    path: &Path,
    spec: &RunSpec,
    enc: Option<&RunEncryption>,
    index_trailer: Option<&[u8]>,
) -> Result<RunHeader> {
    let plan = plan_run(spec, enc, index_trailer)?;
    let file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let result = write_run_mmap_file_with_plan(&file, spec, enc, index_trailer, &plan);
    if result.is_err() {
        drop(file);
        let _ = std::fs::remove_file(path);
    }
    result
}

fn write_run_mmap_file(
    file: &File,
    spec: &RunSpec,
    enc: Option<&RunEncryption>,
    index_trailer: Option<&[u8]>,
) -> Result<RunHeader> {
    let plan = plan_run(spec, enc, index_trailer)?;
    write_run_mmap_file_with_plan(file, spec, enc, index_trailer, &plan)
}

fn write_run_mmap_file_with_plan(
    file: &File,
    spec: &RunSpec,
    enc: Option<&RunEncryption>,
    index_trailer: Option<&[u8]>,
    plan: &RunPlan,
) -> Result<RunHeader> {
    crate::catalog::inject_hook("run.write.before")?;
    file.set_len(plan.total as u64)?;
    let mut mmap = match unsafe { memmap2::MmapMut::map_mut(file) } {
        Ok(m) => m,
        Err(e) => {
            return Err(MongrelError::InvalidArgument(format!(
                "__mmap_unavailable__: {e}"
            )));
        }
    };
    let header = place_run(spec, enc, index_trailer, plan, &mut mmap[..])?;
    mmap.flush()?;
    crate::catalog::inject_hook("run.sync.before")?;
    file.sync_all()?;
    Ok(header)
}

/// A precomputed run layout: the page-placement jobs, the serialized column
/// directory (stats already filled), and every on-disk offset/length. The
/// layout is independent of the backing buffer, so [`place_run`] can target a
/// mmap'd file or a plain `Vec` interchangeably — which is what lets the
/// placement path be unit-tested even where file mmap is unavailable.
struct RunPlan {
    jobs: Vec<(usize, usize, u64, usize)>, // (col_idx, page_seq, offset, on_disk_len)
    dir_bytes: Vec<u8>,
    encrypted: bool,
    column_dir_offset: u64,
    index_trailer_offset: u64,
    encryption_descriptor_offset: u64,
    footer_offset: u64,
    total: usize,
    /// Serialized (plaintext) [`EncryptedColumnStats`]; encrypted into the
    /// stats section by the writer. `None` when the run is plaintext or no
    /// encrypted column carries min/max.
    encrypted_stats_plain: Option<Vec<u8>>,
    encrypted_stats_offset: u64,
    encrypted_stats_len: u64,
}

/// Compute the run layout: per-page offset + on-disk length, the filled column
/// directory (serialized), and the dir / trailer / descriptor / footer offsets.
/// Validates the encrypted-page-seq nonce-exhaustion bound.
fn plan_run(
    spec: &RunSpec,
    enc: Option<&RunEncryption>,
    index_trailer: Option<&[u8]>,
) -> Result<RunPlan> {
    let encrypted = enc.is_some();
    let columns = spec.columns;
    let mut jobs: Vec<(usize, usize, u64, usize)> = Vec::new();
    let mut dir: Vec<ColumnPageHeader> = Vec::with_capacity(columns.len());
    let mut enc_stats: EncryptedColumnStats = Vec::new();
    let mut cursor: u64 = RUN_HEADER_PAD as u64;
    for (ci, col) in columns.iter().enumerate() {
        let region_offset = cursor;
        let mut region_len = 0u64;
        let mut stats = Vec::with_capacity(col.pages.len());
        let mut col_minmax: Vec<PageMinMax> = Vec::new();
        for (ps, page) in col.pages.iter().enumerate() {
            // The per-page GCM nonce encodes page_seq in 2 bytes; refuse to
            // silently truncate at 65 535 pages/column (4.29e9 rows), which
            // would otherwise reuse a nonce under the run's DEK. Sequence
            // 0xFFFF itself is reserved for the encrypted-stats envelope.
            if encrypted && ps >= u16::MAX as usize {
                return Err(MongrelError::Full(format!(
                    "column {:#x} exceeds 65534 pages; encrypted-run page-seq nonce space exhausted",
                    col.column_id
                )));
            }
            let odl = on_disk_len(page.len(), encrypted);
            validate_page_size_for_write(col.column_id, ps, page.len(), odl)?;
            jobs.push((ci, ps, cursor, odl));
            let mut stat = col.page_stats.get(ps).cloned().unwrap_or(PageStat {
                first_row_id: 0,
                last_row_id: 0,
                null_count: 0,
                row_count: 0,
                min: None,
                max: None,
                offset: 0,
                compressed_len: 0,
                uncompressed_len: 0,
            });
            stat.offset = cursor;
            stat.compressed_len = odl as u32;
            stat.uncompressed_len = page.len() as u32;
            // The column directory is serialized in cleartext, so per-page
            // min/max would leak raw plaintext values (literal bytes for `Bytes`
            // columns) of every encrypted page to anyone reading the file
            // without the key. Move them out of the directory and into the
            // DEK-encrypted stats envelope, which the reader overlays back at
            // open — zone-map page pruning works identically to plaintext runs.
            if encrypted {
                col_minmax.push((stat.min.take(), stat.max.take()));
            }
            stats.push(stat);
            cursor += odl as u64;
            region_len += odl as u64;
        }
        if col_minmax
            .iter()
            .any(|(mn, mx)| mn.is_some() || mx.is_some())
        {
            enc_stats.push((col.column_id, col_minmax));
        }
        let page_flags = if encrypted {
            ColumnPageHeader::PAGE_ENCRYPTED
        } else {
            0
        };
        dir.push(ColumnPageHeader {
            column_id: col.column_id,
            type_id_tag: col.type_id_tag,
            encoding: col.encoding as u8,
            flags: page_flags,
            page_count: col.pages.len() as u32,
            page_region_offset: region_offset,
            page_region_len: region_len,
            page_stats: stats,
        });
    }
    let dir_bytes = bincode::serialize(&dir)?;
    let column_dir_offset = cursor;
    cursor += dir_bytes.len() as u64;
    let index_trailer_offset = match index_trailer {
        Some(t) => {
            let off = cursor;
            cursor += t.len() as u64;
            off
        }
        None => 0,
    };
    let encryption_descriptor_offset = match enc {
        Some(e) => {
            let off = cursor;
            cursor += 4 + e.descriptor_bytes.len() as u64;
            off
        }
        None => 0,
    };
    let (encrypted_stats_plain, encrypted_stats_offset, encrypted_stats_len) =
        if encrypted && !enc_stats.is_empty() {
            let plain = bincode::serialize(&enc_stats)?;
            let ct_len = on_disk_len(plain.len(), true) as u64;
            let off = cursor;
            cursor += ct_len;
            (Some(plain), off, ct_len)
        } else {
            (None, 0, 0)
        };
    let footer_offset = cursor;
    // footer = MAGIC(8) + footer_offset(8) + checksum(32); encrypted runs append
    // a 32-byte HMAC tag (RUN_MAC_LEN) authenticating header+dir+descriptor.
    let total = footer_offset as usize + 8 + 8 + 32 + if encrypted { RUN_MAC_LEN } else { 0 };
    Ok(RunPlan {
        jobs,
        dir_bytes,
        encrypted,
        column_dir_offset,
        index_trailer_offset,
        encryption_descriptor_offset,
        footer_offset,
        total,
        encrypted_stats_plain,
        encrypted_stats_offset,
        encrypted_stats_len,
    })
}

/// Place a run into `buf` (which must be exactly [`RunPlan::total`] bytes):
/// encrypt + copy every page into its precomputed slot on the rayon pool, then
/// write the column directory, index trailer, encryption descriptor, header,
/// and checksummed footer. Backed by a mmap'd file in production and by a
/// `Vec<u8>` in tests — the placement logic is identical either way, which is
/// what makes the Phase 14.6 path unit-testable.
fn place_run(
    spec: &RunSpec,
    enc: Option<&RunEncryption>,
    index_trailer: Option<&[u8]>,
    plan: &RunPlan,
    buf: &mut [u8],
) -> Result<RunHeader> {
    use rayon::prelude::*;
    use std::borrow::Cow;
    debug_assert_eq!(
        buf.len(),
        plan.total,
        "place_run: buffer must be exactly plan.total bytes"
    );

    let cipher: Option<&dyn Cipher> = enc.map(|e| e.cipher.as_ref());
    let nonce_prefix = enc.map(|e| e.nonce_prefix);
    let columns = spec.columns;

    // ---- parallel placement: encrypt + copy each page into its slot ----
    // Disjointness is by construction: every job targets [offset, offset+len)
    // and `plan_run` made those ranges non-overlapping. The `SyncPtr` newtype
    // lets the base pointer cross thread boundaries for that purpose.
    struct SyncPtr(*mut u8);
    unsafe impl Send for SyncPtr {}
    unsafe impl Sync for SyncPtr {}
    impl SyncPtr {
        fn get(&self) -> *mut u8 {
            self.0
        }
    }
    let base = SyncPtr(buf.as_mut_ptr());
    plan.jobs
        .par_iter()
        .map(
            |&(ci, ps, offset, odl): &(usize, usize, u64, usize)| -> Result<()> {
                let page = &columns[ci].pages[ps];
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(base.get().add(offset as usize), odl) };
                let bytes: Cow<[u8]> = match cipher {
                    Some(c) => {
                        let nonce =
                            page_nonce(nonce_prefix.unwrap(), columns[ci].column_id, ps as u32);
                        let ct = c.encrypt_page(&nonce, page)?;
                        // Guards the GCM_TAG_LEN assumption: a future cipher with a
                        // different tag size must change `on_disk_len` too.
                        assert_eq!(
                        ct.len(), odl,
                        "ciphertext length {} != predicted {}; GCM tag size assumption is stale",
                        ct.len(), odl
                    );
                        Cow::Owned(ct)
                    }
                    None => {
                        debug_assert_eq!(page.len(), odl);
                        Cow::Borrowed(page.as_slice())
                    }
                };
                dst.copy_from_slice(&bytes);
                Ok(())
            },
        )
        .collect::<Result<()>>()?;

    // ---- content hash over the on-disk page region (column-major, page order) ----
    let content_hash = {
        let mut h = Sha256::new();
        h.update(&buf[RUN_HEADER_PAD..plan.column_dir_offset as usize]);
        h.finalize()
    };

    // ---- dir / trailer / descriptor ----
    let doff = plan.column_dir_offset as usize;
    buf[doff..doff + plan.dir_bytes.len()].copy_from_slice(&plan.dir_bytes);
    if let Some(t) = index_trailer {
        let off = plan.index_trailer_offset as usize;
        buf[off..off + t.len()].copy_from_slice(t);
    }
    if let Some(e) = enc {
        let off = plan.encryption_descriptor_offset as usize;
        buf[off..off + 4].copy_from_slice(&(e.descriptor_bytes.len() as u32).to_le_bytes());
        buf[off + 4..off + 4 + e.descriptor_bytes.len()].copy_from_slice(&e.descriptor_bytes);
    }
    if let (Some(e), Some(plain)) = (enc, plan.encrypted_stats_plain.as_ref()) {
        let nonce = page_nonce(e.nonce_prefix, ENC_STATS_NONCE_COLUMN, ENC_STATS_NONCE_SEQ);
        let ct = e.cipher.encrypt_page(&nonce, plain)?;
        debug_assert_eq!(ct.len() as u64, plan.encrypted_stats_len);
        let off = plan.encrypted_stats_offset as usize;
        buf[off..off + ct.len()].copy_from_slice(&ct);
    }

    // ---- header + footer ----
    let header_flags = if plan.encrypted {
        spec.flags | RUN_FLAG_ENCRYPTED
    } else {
        spec.flags
    };
    let header = RunHeader {
        magic: RUN_MAGIC,
        format_version: RUN_FORMAT_VERSION,
        header_layout_version: RUN_HEADER_VERSION,
        run_id: spec.run_id,
        content_hash: content_hash.into(),
        schema_id: spec.schema_id,
        epoch_created: spec.epoch_created,
        level: spec.level,
        flags: header_flags,
        sort_key_column_id: spec.sort_key_column_id,
        row_count: spec.row_count,
        min_row_id: spec.min_row_id,
        max_row_id: spec.max_row_id,
        column_count: columns.len() as u64,
        column_dir_offset: plan.column_dir_offset,
        index_trailer_offset: plan.index_trailer_offset,
        encryption_descriptor_offset: plan.encryption_descriptor_offset,
        footer_offset: plan.footer_offset,
        encrypted_stats_offset: plan.encrypted_stats_offset,
        encrypted_stats_len: plan.encrypted_stats_len,
    };
    let header_bytes = bincode::serialize(&header)?;
    if header_bytes.len() > RUN_HEADER_PAD {
        return Err(MongrelError::InvalidArgument(format!(
            "run header too large: {} > {RUN_HEADER_PAD}",
            header_bytes.len()
        )));
    }
    buf[..header_bytes.len()].copy_from_slice(&header_bytes);

    let checksum = Sha256::digest(&buf[..plan.footer_offset as usize]);
    let foot = plan.footer_offset as usize;
    buf[foot..foot + 8].copy_from_slice(&RUN_MAGIC);
    buf[foot + 8..foot + 16].copy_from_slice(&plan.footer_offset.to_le_bytes());
    buf[foot + 16..foot + 48].copy_from_slice(&checksum);
    // Encrypted runs: append the keyed metadata MAC over header‖dir‖descriptor.
    if let Some(tag) = compute_run_mac(enc, &header_bytes, &plan.dir_bytes) {
        buf[foot + 48..foot + 48 + RUN_MAC_LEN].copy_from_slice(&tag);
    }
    Ok(header)
}

/// Fallback in-buffer writer (used when the output file can't be mmap'd).
/// Produces a byte-identical run to [`write_run_mmap`].
fn write_run_vec(
    path: impl AsRef<Path>,
    spec: &RunSpec,
    enc: Option<RunEncryption>,
    index_trailer: Option<&[u8]>,
) -> Result<RunHeader> {
    let (buf, header) = encode_run_vec(spec, enc, index_trailer)?;
    crate::catalog::inject_hook("run.write.before")?;
    let path = path.as_ref();
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    let write_res: Result<()> = (|| {
        file.write_all(&buf)?;
        crate::catalog::inject_hook("run.sync.before")?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(err);
    }
    Ok(header)
}

fn encode_run_vec(
    spec: &RunSpec,
    enc: Option<RunEncryption>,
    index_trailer: Option<&[u8]>,
) -> Result<(Vec<u8>, RunHeader)> {
    let mut buf: Vec<u8> = vec![0; RUN_HEADER_PAD]; // reserve header region
    let mut content_hasher = Sha256::new();
    let mut dir: Vec<ColumnPageHeader> = Vec::with_capacity(spec.columns.len());
    let mut enc_stats: EncryptedColumnStats = Vec::new();

    for col in spec.columns {
        let region_offset = buf.len() as u64;
        let mut region_len = 0u64;
        let mut stats = Vec::with_capacity(col.pages.len());
        let mut col_minmax: Vec<PageMinMax> = Vec::new();
        for (page_seq, page) in col.pages.iter().enumerate() {
            if enc.is_some() && page_seq >= u16::MAX as usize {
                return Err(MongrelError::Full(format!(
                    "column {:#x} exceeds 65534 pages; encrypted-run page-seq nonce space exhausted",
                    col.column_id
                )));
            }
            let on_disk: Vec<u8> = match &enc {
                Some(e) => e.cipher.encrypt_page(
                    &page_nonce(e.nonce_prefix, col.column_id, page_seq as u32),
                    page,
                )?,
                None => page.clone(),
            };
            validate_page_size_for_write(col.column_id, page_seq, page.len(), on_disk.len())?;
            let offset = buf.len() as u64;
            buf.write_all(&on_disk)?;
            content_hasher.update(&on_disk);
            region_len += on_disk.len() as u64;
            let mut stat = if let Some(s) = col.page_stats.get(page_seq) {
                s.clone()
            } else {
                PageStat {
                    first_row_id: 0,
                    last_row_id: 0,
                    null_count: 0,
                    row_count: 0,
                    min: None,
                    max: None,
                    offset: 0,
                    compressed_len: 0,
                    uncompressed_len: 0,
                }
            };
            stat.offset = offset;
            stat.compressed_len = on_disk.len() as u32;
            stat.uncompressed_len = page.len() as u32;
            // See plan_run: the cleartext directory must not carry plaintext
            // min/max for encrypted columns — they move into the encrypted
            // stats envelope. Keep this byte-identical to plan_run so both
            // writers emit the same run.
            if enc.is_some() {
                col_minmax.push((stat.min.take(), stat.max.take()));
            }
            stats.push(stat);
        }
        if col_minmax
            .iter()
            .any(|(mn, mx)| mn.is_some() || mx.is_some())
        {
            enc_stats.push((col.column_id, col_minmax));
        }
        let page_flags = if enc.is_some() {
            ColumnPageHeader::PAGE_ENCRYPTED
        } else {
            0
        };
        dir.push(ColumnPageHeader {
            column_id: col.column_id,
            type_id_tag: col.type_id_tag,
            encoding: col.encoding as u8,
            flags: page_flags,
            page_count: col.pages.len() as u32,
            page_region_offset: region_offset,
            page_region_len: region_len,
            page_stats: stats,
        });
    }

    let column_dir_offset = buf.len() as u64;
    let dir_bytes = bincode::serialize(&dir)?;
    buf.write_all(&dir_bytes)?;

    let index_trailer_offset = match index_trailer {
        Some(trailer) => {
            let off = buf.len() as u64;
            buf.write_all(trailer)?;
            off
        }
        None => 0,
    };
    let encryption_descriptor_offset = match &enc {
        Some(e) => {
            let off = buf.len() as u64;
            buf.write_all(&(e.descriptor_bytes.len() as u32).to_le_bytes())?;
            buf.write_all(&e.descriptor_bytes)?;
            off
        }
        None => 0,
    };
    let (encrypted_stats_offset, encrypted_stats_len) = match &enc {
        Some(e) if !enc_stats.is_empty() => {
            let plain = bincode::serialize(&enc_stats)?;
            let nonce = page_nonce(e.nonce_prefix, ENC_STATS_NONCE_COLUMN, ENC_STATS_NONCE_SEQ);
            let ct = e.cipher.encrypt_page(&nonce, &plain)?;
            let off = buf.len() as u64;
            let len = ct.len() as u64;
            buf.write_all(&ct)?;
            (off, len)
        }
        _ => (0, 0),
    };
    let footer_offset = buf.len() as u64;

    let header_flags = if enc.is_some() {
        spec.flags | RUN_FLAG_ENCRYPTED
    } else {
        spec.flags
    };
    let header = RunHeader {
        magic: RUN_MAGIC,
        format_version: RUN_FORMAT_VERSION,
        header_layout_version: RUN_HEADER_VERSION,
        run_id: spec.run_id,
        content_hash: content_hasher.finalize().into(),
        schema_id: spec.schema_id,
        epoch_created: spec.epoch_created,
        level: spec.level,
        flags: header_flags,
        sort_key_column_id: spec.sort_key_column_id,
        row_count: spec.row_count,
        min_row_id: spec.min_row_id,
        max_row_id: spec.max_row_id,
        column_count: spec.columns.len() as u64,
        column_dir_offset,
        index_trailer_offset,
        encryption_descriptor_offset,
        footer_offset,
        encrypted_stats_offset,
        encrypted_stats_len,
    };
    let header_bytes = bincode::serialize(&header)?;
    if header_bytes.len() > RUN_HEADER_PAD {
        return Err(MongrelError::InvalidArgument(format!(
            "run header too large: {} > {RUN_HEADER_PAD}",
            header_bytes.len()
        )));
    }
    buf[..header_bytes.len()].copy_from_slice(&header_bytes);

    let checksum = Sha256::digest(&buf[..footer_offset as usize]);
    buf.write_all(&RUN_MAGIC)?;
    buf.write_all(&footer_offset.to_le_bytes())?;
    buf.write_all(&checksum)?;
    // Encrypted runs: append the keyed metadata MAC (byte-identical to the mmap
    // writer). `dir_bytes`/`header_bytes` here are the exact serialized forms.
    if let Some(tag) = compute_run_mac(enc.as_ref(), &header_bytes, &dir_bytes) {
        buf.write_all(&tag)?;
    }

    Ok((buf, header))
}

fn page_nonce(nonce_prefix: [u8; 12], column_id: u16, page_seq: u32) -> [u8; 12] {
    let mut n = nonce_prefix;
    n[8..10].copy_from_slice(&column_id.to_le_bytes());
    n[10..12].copy_from_slice(&(page_seq as u16).to_le_bytes());
    n
}

/// Decrypt the run's per-page min/max envelope ([`EncryptedColumnStats`]) and
/// overlay the bounds onto the in-memory column directory, restoring zone-map
/// page pruning for encrypted columns. Caller must have verified the run
/// metadata MAC first (the envelope's offset/len live in the header); the
/// envelope itself is AES-256-GCM-authenticated, so tampering fails loudly —
/// the same posture as a tampered page payload.
fn overlay_encrypted_stats(
    file: &mut File,
    header: &RunHeader,
    cipher: &dyn Cipher,
    nonce_prefix: [u8; 12],
    dir: &mut [ColumnPageHeader],
) -> Result<()> {
    file.seek(SeekFrom::Start(header.encrypted_stats_offset))?;
    const MAX_ENCRYPTED_STATS_BYTES: u64 = 64 * 1024 * 1024;
    if header.encrypted_stats_len > MAX_ENCRYPTED_STATS_BYTES {
        return Err(MongrelError::InvalidArgument(format!(
            "encrypted run stats length {} exceeds {MAX_ENCRYPTED_STATS_BYTES}",
            header.encrypted_stats_len
        )));
    }
    let mut ct = vec![0u8; header.encrypted_stats_len as usize];
    file.read_exact(&mut ct)?;
    let nonce = page_nonce(nonce_prefix, ENC_STATS_NONCE_COLUMN, ENC_STATS_NONCE_SEQ);
    let plain = cipher.decrypt_page(&nonce, &ct)?;
    let stats: EncryptedColumnStats = bincode::deserialize(&plain)
        .map_err(|e| MongrelError::Encryption(format!("bad encrypted page-stats envelope: {e}")))?;
    for (cid, minmax) in stats {
        let Some(col) = dir.iter_mut().find(|c| c.column_id == cid) else {
            continue;
        };
        for (stat, (mn, mx)) in col.page_stats.iter_mut().zip(minmax) {
            stat.min = mn;
            stat.max = mx;
        }
    }
    Ok(())
}

/// Stable content-address of an immutable run page (the cache key): SHA-256 of
/// `(table_id, run_id, column_id, page_seq)`. Used for standalone unit tests;
/// live [`RunReader`] cache/single-flight keys call
/// [`page_cache_key_with_identity`] to bind the verified immutable run
/// identity as well (Wave 2 P0-02).
#[cfg(test)]
pub(crate) fn page_cache_key(
    table_id: u64,
    run_id: u128,
    column_id: u16,
    page_seq: usize,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(table_id.to_be_bytes());
    h.update(run_id.to_be_bytes());
    h.update(column_id.to_be_bytes());
    h.update((page_seq as u64).to_be_bytes());
    let out = h.finalize();
    let mut k = [0u8; 32];
    k.copy_from_slice(&out);
    k
}

/// Content-addressed page cache & single-flight key bound to the verified
/// immutable run file identity (`content_hash`, flags, encryption nonce
/// prefix, footer/descriptor offsets, and on-disk file metadata). Replacing a
/// `.sr` file with a different checksum-valid file under the same `(table_id,
/// run_id)` yields a disjoint key space so caches and in-flight single-flight
/// slots can never serve stale plaintext from a previous run identity.
pub(crate) fn page_cache_key_with_identity(
    table_id: u64,
    run_id: u128,
    run_cache_identity: &[u8; 32],
    column_id: u16,
    page_seq: usize,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(table_id.to_be_bytes());
    h.update(run_id.to_be_bytes());
    h.update(run_cache_identity);
    h.update(column_id.to_be_bytes());
    h.update((page_seq as u64).to_be_bytes());
    let out = h.finalize();
    let mut k = [0u8; 32];
    k.copy_from_slice(&out);
    k
}

/// Borrowed or owned decoded/raw page bytes returned by [`RunReader::read_page`]
/// and [`RunReader::read_page_shared`].
///
/// Unencrypted mmap-backed reads borrow directly from the run's immutable memory
/// mapping (zero allocations and zero copies). Cache hits borrow the shared
/// `bytes::Bytes` buffer (refcount bump only). Encrypted reads and non-mmap file
/// reads return owned buffers; decrypted plaintext is never written into any
/// persistent cache.
pub(crate) enum PageBytes<'a> {
    Borrowed(&'a [u8]),
    Cached(bytes::Bytes),
    Owned(Vec<u8>),
}

impl std::ops::Deref for PageBytes<'_> {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Borrowed(slice) => slice,
            Self::Cached(bytes) => bytes.as_ref(),
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

/// Decrypt a raw (on-disk) page when the column is encrypted, else borrow it
/// without copying. The shared page cache stores raw on-disk bytes (ciphertext
/// when encrypted), so this runs after every cache hit or disk read.
fn decrypt_or_passthrough<'a>(
    cipher: Option<&dyn Cipher>,
    nonce_prefix: [u8; 12],
    column_id: u16,
    page_seq: usize,
    encrypted: bool,
    buf: &'a [u8],
) -> Result<std::borrow::Cow<'a, [u8]>> {
    if encrypted {
        match cipher {
            Some(c) => Ok(std::borrow::Cow::Owned(c.decrypt_page(
                &page_nonce(nonce_prefix, column_id, page_seq as u32),
                buf,
            )?)),
            None => Err(MongrelError::Decryption(
                "encrypted page but no cipher".into(),
            )),
        }
    } else {
        Ok(std::borrow::Cow::Borrowed(buf))
    }
}

/// Read just the header and confirm the footer magic, without hashing the
/// body. Cheap: two small fixed-size reads, no allocation proportional to
/// run size. Only safe as a substitute for [`read_header`] when the caller
/// has independent evidence this exact `run_id`'s checksum already verified
/// in this process (see `open_with_cache`'s `verified_runs` cache) — `.sr`
/// runs are immutable once written, so a checksum verified once cannot
/// regress later in the same process lifetime. Still catches gross
/// corruption (truncation, garbled header) via the magic checks and the
/// bincode deserialize.
fn read_header_fast_from_file(file: &mut File) -> Result<RunHeader> {
    file.seek(SeekFrom::Start(0))?;
    let mut header_buf = [0u8; RUN_HEADER_PAD];
    file.read_exact(&mut header_buf)?;
    let header: RunHeader = bincode::deserialize(&header_buf)
        .map_err(|e| MongrelError::InvalidArgument(format!("bad run header: {e}")))?;
    validate_run_header_bytes(&header, &header_buf)?;
    validate_run_layout(&header, file.metadata()?.len())?;
    file.seek(SeekFrom::Start(header.footer_offset))?;
    let mut footer_magic = [0u8; 8];
    file.read_exact(&mut footer_magic)?;
    if footer_magic != RUN_MAGIC {
        return Err(MongrelError::MagicMismatch {
            what: "sorted run footer",
            expected: RUN_MAGIC,
            got: footer_magic,
        });
    }
    Ok(header)
}

/// Read and validate a run header (magic + footer checksum).
pub fn read_header(path: impl AsRef<Path>) -> Result<RunHeader> {
    let mut file = crate::durable_file::open_regular_nofollow(path.as_ref())?;
    read_header_from_file(&mut file)
}

fn validate_run_layout(header: &RunHeader, file_len: u64) -> Result<()> {
    let footer_len = 8u64
        + 8
        + 32
        + if header.is_encrypted() {
            RUN_MAC_LEN as u64
        } else {
            0
        };
    let expected_len = header
        .footer_offset
        .checked_add(footer_len)
        .ok_or_else(|| MongrelError::InvalidArgument("sorted run length overflow".into()))?;
    if header.footer_offset < RUN_HEADER_PAD as u64 || expected_len != file_len {
        return Err(MongrelError::InvalidArgument(format!(
            "invalid sorted run layout: footer={} file={file_len}",
            header.footer_offset
        )));
    }
    let in_body = |offset: u64| {
        offset == 0 || (offset >= RUN_HEADER_PAD as u64 && offset <= header.footer_offset)
    };
    if header.column_dir_offset < RUN_HEADER_PAD as u64
        || header.column_dir_offset > header.footer_offset
        || !in_body(header.index_trailer_offset)
        || !in_body(header.encryption_descriptor_offset)
        || !in_body(header.encrypted_stats_offset)
        || header
            .encrypted_stats_offset
            .checked_add(header.encrypted_stats_len)
            .is_none_or(|end| end > header.footer_offset)
    {
        return Err(MongrelError::InvalidArgument(
            "sorted run metadata offsets are outside the file".into(),
        ));
    }
    Ok(())
}

fn validate_run_header_bytes(header: &RunHeader, bytes: &[u8; RUN_HEADER_PAD]) -> Result<()> {
    if header.magic != RUN_MAGIC {
        return Err(MongrelError::MagicMismatch {
            what: "sorted run",
            expected: RUN_MAGIC,
            got: header.magic,
        });
    }
    const KNOWN_FLAGS: u8 =
        RUN_FLAG_ENCRYPTED | RUN_FLAG_TOMBSTONE_ONLY | RUN_FLAG_CLEAN | RUN_FLAG_UNIFORM_EPOCH;
    if header.format_version != RUN_FORMAT_VERSION
        || header.header_layout_version != RUN_HEADER_VERSION
        || header.flags & !KNOWN_FLAGS != 0
        || (header.row_count == 0 && (header.min_row_id != 0 || header.max_row_id != 0))
        || (header.row_count != 0 && header.min_row_id > header.max_row_id)
    {
        return Err(MongrelError::InvalidArgument(
            "unsupported or invalid sorted run header".into(),
        ));
    }
    let canonical = bincode::serialize(header)?;
    if canonical.len() > RUN_HEADER_PAD
        || bytes[..canonical.len()] != canonical
        || bytes[canonical.len()..].iter().any(|byte| *byte != 0)
    {
        return Err(MongrelError::InvalidArgument(
            "sorted run header has noncanonical bytes or nonzero padding".into(),
        ));
    }
    Ok(())
}

fn read_header_from_file(file: &mut File) -> Result<RunHeader> {
    file.seek(SeekFrom::Start(0))?;
    let mut header_buf = [0u8; RUN_HEADER_PAD];
    file.read_exact(&mut header_buf)?;
    let header: RunHeader = bincode::deserialize(&header_buf)
        .map_err(|e| MongrelError::InvalidArgument(format!("bad run header: {e}")))?;
    validate_run_header_bytes(&header, &header_buf)?;

    validate_run_layout(&header, file.metadata()?.len())?;
    file.seek(SeekFrom::Start(header.footer_offset))?;
    let mut footer = [0u8; 8 + 8 + 32];
    file.read_exact(&mut footer)?;
    if footer[..8] != RUN_MAGIC {
        return Err(MongrelError::MagicMismatch {
            what: "sorted run footer",
            expected: RUN_MAGIC,
            got: footer[..8].try_into().unwrap(),
        });
    }
    // Encrypted runs authenticate metadata with a MAC and each page with AEAD.
    // Re-hashing every ciphertext byte on open made cold open grow with the
    // payload. Plaintext runs still carry integrity only in this footer hash.
    if header.is_encrypted() {
        return Ok(header);
    }
    let t_sha = crate::trace::OpenProfile::capturing().then(std::time::Instant::now);
    // Single-pass dual SHA-256: compute both the full-file footer digest
    // `[0..footer_offset]` and the content digest `[RUN_HEADER_PAD..column_dir_offset]`
    // in one sequential scan without re-reading the file.
    let mut hasher = Sha256::new();
    let mut content = Sha256::new();
    file.seek(SeekFrom::Start(0))?;
    let content_start = RUN_HEADER_PAD as u64;
    let content_end = header.column_dir_offset;
    let mut pos = 0u64;
    let mut remaining = header.footer_offset;
    let mut buffer = [0u8; 64 * 1024];
    while remaining != 0 {
        let length = usize::try_from(remaining.min(buffer.len() as u64)).unwrap();
        let chunk = &mut buffer[..length];
        file.read_exact(chunk)?;
        hasher.update(&*chunk);
        let chunk_end = pos + length as u64;
        if chunk_end > content_start && pos < content_end {
            let lo = usize::try_from(content_start.saturating_sub(pos)).unwrap();
            let hi = usize::try_from(content_end.min(chunk_end) - pos).unwrap();
            content.update(&chunk[lo..hi]);
        }
        pos = chunk_end;
        remaining -= length as u64;
    }
    let computed: [u8; 32] = hasher.finalize().into();
    let content_hash: [u8; 32] = content.finalize().into();
    if let Some(t) = t_sha {
        crate::trace::OpenProfile::record(|p| {
            p.run_checksum_ns = p
                .run_checksum_ns
                .saturating_add(t.elapsed().as_nanos() as u64);
        });
    }
    let stored: [u8; 32] = footer[16..].try_into().unwrap();
    if computed != stored {
        return Err(MongrelError::ChecksumMismatch {
            expected: u64::from_be_bytes(stored[..8].try_into().unwrap()),
            actual: u64::from_be_bytes(computed[..8].try_into().unwrap()),
            context: "sorted run footer".into(),
        });
    }
    if content_hash != header.content_hash {
        return Err(MongrelError::ChecksumMismatch {
            expected: u64::from_be_bytes(header.content_hash[..8].try_into().unwrap()),
            actual: u64::from_be_bytes(content_hash[..8].try_into().unwrap()),
            context: "sorted run content hash".into(),
        });
    }
    Ok(header)
}

/// Read the column directory.
pub fn read_column_dir(
    path: impl AsRef<Path>,
    header: &RunHeader,
) -> Result<Vec<ColumnPageHeader>> {
    let mut file = crate::durable_file::open_regular_nofollow(path.as_ref())?;
    read_column_dir_from_file(&mut file, header)
}

fn read_column_dir_from_file(file: &mut File, header: &RunHeader) -> Result<Vec<ColumnPageHeader>> {
    file.seek(SeekFrom::Start(header.column_dir_offset))?;
    let end = [
        header.index_trailer_offset,
        header.encryption_descriptor_offset,
        header.encrypted_stats_offset,
        header.footer_offset,
    ]
    .into_iter()
    .filter(|offset| *offset > header.column_dir_offset)
    .min()
    .ok_or_else(|| {
        MongrelError::InvalidArgument("sorted run column directory has no end".into())
    })?;
    let len = end.checked_sub(header.column_dir_offset).ok_or_else(|| {
        MongrelError::InvalidArgument("sorted run column directory offsets are reversed".into())
    })?;
    const MAX_COLUMN_DIR_BYTES: u64 = 64 * 1024 * 1024;
    if len > MAX_COLUMN_DIR_BYTES {
        return Err(MongrelError::InvalidArgument(format!(
            "sorted run column directory length {len} exceeds {MAX_COLUMN_DIR_BYTES}"
        )));
    }
    let mut buf = vec![0u8; len as usize];
    file.read_exact(&mut buf)?;
    let dir: Vec<ColumnPageHeader> = bincode::deserialize(&buf)
        .map_err(|e| MongrelError::InvalidArgument(format!("bad column dir: {e}")))?;
    Ok(dir)
}

fn validate_column_directory_layout(header: &RunHeader, dir: &[ColumnPageHeader]) -> Result<()> {
    if header.column_count != dir.len() as u64 || dir.len() > u16::MAX as usize {
        return Err(MongrelError::InvalidArgument(
            "sorted run column count is invalid".into(),
        ));
    }
    let mut regions = Vec::with_capacity(dir.len());
    let mut ids = std::collections::HashSet::new();
    for column in dir {
        if !ids.insert(column.column_id)
            || column.flags & !ColumnPageHeader::PAGE_ENCRYPTED != 0
            || column.page_count as usize != column.page_stats.len()
        {
            return Err(MongrelError::InvalidArgument(
                "sorted run column directory identity is invalid".into(),
            ));
        }
        let region_end = column
            .page_region_offset
            .checked_add(column.page_region_len)
            .ok_or_else(|| MongrelError::InvalidArgument("run page region overflows".into()))?;
        if column.page_region_offset < RUN_HEADER_PAD as u64
            || region_end > header.column_dir_offset
        {
            return Err(MongrelError::InvalidArgument(
                "sorted run page region is outside its body".into(),
            ));
        }
        let mut cursor = column.page_region_offset;
        let mut rows = 0_u64;
        for stat in &column.page_stats {
            let length = stat.compressed_len as u64;
            let end = stat
                .offset
                .checked_add(length)
                .ok_or_else(|| MongrelError::InvalidArgument("run page offset overflows".into()))?;
            if stat.offset != cursor
                || length == 0
                || length > MAX_RUN_PAGE_BYTES
                || stat.uncompressed_len as u64 > MAX_RUN_PAGE_BYTES
                || stat.row_count as usize > PAGE_ROWS
                || end > region_end
            {
                return Err(MongrelError::InvalidArgument(
                    "sorted run page metadata is outside its region".into(),
                ));
            }
            rows = rows.checked_add(stat.row_count as u64).ok_or_else(|| {
                MongrelError::InvalidArgument("sorted run row count overflows".into())
            })?;
            cursor = end;
        }
        if cursor != region_end || rows != header.row_count {
            return Err(MongrelError::InvalidArgument(
                "sorted run page region length or row count is inconsistent".into(),
            ));
        }
        regions.push((column.page_region_offset, region_end));
    }
    regions.sort_unstable();
    if regions.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(MongrelError::InvalidArgument(
            "sorted run page regions overlap".into(),
        ));
    }
    Ok(())
}

fn read_encryption_descriptor_bytes_from_file(
    file: &mut File,
    header: &RunHeader,
) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(header.encryption_descriptor_offset))?;
    let mut len_buf = [0u8; 4];
    file.read_exact(&mut len_buf)?;
    let len = u32::from_le_bytes(len_buf) as usize;
    // The descriptor is tiny (~60 bytes + a few column entries); clamp to a
    // sane ceiling so a corrupt/malicious header can't trigger a multi-GiB
    // allocation. (The footer checksum already guards integrity; this is a
    // defense-in-depth bound on the pre-checksum read.)
    const MAX_DESCRIPTOR_BYTES: usize = 65_536;
    if len > MAX_DESCRIPTOR_BYTES {
        return Err(MongrelError::InvalidArgument(format!(
            "encryption descriptor length {len} exceeds {MAX_DESCRIPTOR_BYTES}"
        )));
    }
    let mut buf = vec![0u8; len];
    file.read_exact(&mut buf)?;
    Ok(buf)
}

/// Authenticate an encrypted run's cleartext metadata (`header ‖ dir ‖
/// descriptor`) against the keyed MAC tag stored after the footer. Run BEFORE
/// any offset/stat from the directory is trusted to drive a read. Errors if the
/// tag is missing (a run written before run-metadata MACs existed) or does not
/// match (tampering, or the wrong key). The on-disk page payloads are AEAD-
/// authenticated separately, so they are not covered here.
fn verify_run_mac(
    file: &mut File,
    header: &RunHeader,
    dir: &[ColumnPageHeader],
    kek: &Kek,
    desc_bytes: &[u8],
) -> Result<()> {
    let header_bytes = bincode::serialize(header)?;
    let dir_bytes = bincode::serialize(dir)?;
    let mac_key = kek.derive_run_mac_key();
    let expected =
        crate::encryption::run_metadata_mac(&mac_key, &header_bytes, &dir_bytes, desc_bytes);
    file.seek(SeekFrom::Start(header.footer_offset + 8 + 8 + 32))?;
    let mut tag = [0u8; RUN_MAC_LEN];
    file.read_exact(&mut tag).map_err(|_| {
        MongrelError::Decryption(
            "encrypted run is missing or truncated its metadata MAC; cannot \
             authenticate metadata"
                .into(),
        )
    })?;
    // Constant-time comparison (no early-exit timing oracle on the tag).
    let mut diff = 0u8;
    for (x, y) in tag.iter().zip(expected.iter()) {
        diff |= x ^ y;
    }
    if diff != 0 {
        return Err(MongrelError::Decryption(
            "run metadata authentication failed — tampered run or wrong key".into(),
        ));
    }
    Ok(())
}

// ============================ high-level writer ============================

/// Builds and writes a sorted run from drained memtable rows.
///
/// `rows` must be sorted ascending by `(row_id, epoch)` (the memtable's natural
/// drain order). System columns `_row_id`, `_epoch`, `_deleted` are always
/// emitted; each user column in `schema` is emitted, with `Null` for rows that
/// don't set it.
pub struct RunWriter<'a> {
    schema: &'a Schema,
    run_id: u128,
    epoch_created: Epoch,
    level: u8,
    kek: Option<&'a Kek>,
    /// `(column_id, scheme)` for each ENCRYPTED_INDEXABLE column — wrapped into
    /// the run's Encryption Descriptor (Phase 10.2).
    indexable_columns: Vec<(u16, u8)>,
    /// Per-page compression policy (Phase 14.4 / 15.3). Default `Zstd(3)`
    /// (compaction); the bulk path uses `Zstd(1)` or `Lz4` (hot, scan-heavy
    /// runs), and `Plain` skips compression entirely (`bulk_load_fast`).
    compress: columnar::Compress,
    /// Whether this run is "clean" (one version per RowId, no tombstones,
    /// ascending row_ids) — written into [`RUN_FLAG_CLEAN`] so readers can skip
    /// the MVCC visibility pass. Set true only by paths that construct clean
    /// system columns by construction (typed bulk load, compaction output).
    clean: bool,
    /// Whether this run's stored `_epoch` column is a placeholder and its real
    /// commit epoch lives in the manifest `RunRef.epoch_created` (set only by the
    /// large-transaction spill path, which writes before the epoch is assigned).
    /// Stamps [`RUN_FLAG_UNIFORM_EPOCH`] so the reader overlays the real epoch.
    uniform_epoch: bool,
    /// Write fixed-width page payloads in little-endian (Phase 15.7) so the
    /// decode path is a memcpy on real (x86/ARM) hardware instead of a
    /// per-element `swap_bytes`. Default **true** for the typed write paths
    /// (`write_native`); the legacy `write` (Value) path keeps big-endian for
    /// back-compat with pre-15.7 runs. The flag is stored per-page (bit 3 of the
    /// algo byte), so a run may freely mix LE and BE pages.
    le: bool,
}

impl<'a> RunWriter<'a> {
    pub fn new(schema: &'a Schema, run_id: u128, epoch_created: Epoch, level: u8) -> Self {
        Self {
            schema,
            run_id,
            epoch_created,
            level,
            kek: None,
            indexable_columns: Vec::new(),
            compress: columnar::Compress::Zstd(3),
            clean: false,
            uniform_epoch: false,
            le: false,
        }
    }

    /// Mark this run as uniform-epoch: its stored `_epoch` column is a
    /// placeholder and the real commit epoch is supplied at read time from the
    /// manifest `RunRef.epoch_created` (see [`RUN_FLAG_UNIFORM_EPOCH`]). Used by
    /// the large-transaction spill path, which writes the run before the commit
    /// epoch is assigned.
    pub fn uniform_epoch(mut self, uniform: bool) -> Self {
        self.uniform_epoch = uniform;
        self
    }

    /// Encrypt this run's pages with a fresh per-file DEK wrapped by `kek`.
    /// `indexable_columns` are the ENCRYPTED_INDEXABLE `(column_id, scheme)`
    /// pairs whose column keys are derived+wrapped into the descriptor.
    pub fn with_encryption(mut self, kek: &'a Kek, indexable_columns: Vec<(u16, u8)>) -> Self {
        self.kek = Some(kek);
        self.indexable_columns = indexable_columns;
        self
    }

    /// Override the zstd level for this run's pages (Phase 14.4). The bulk
    /// ingest path uses level 1; background compaction upgrades cold runs to 3.
    pub fn with_zstd_level(mut self, level: i32) -> Self {
        self.compress = columnar::Compress::Zstd(level);
        self
    }

    /// Compress hot/mutable-run pages with LZ4 (Phase 15.3): 3–5× faster decode
    /// than zstd with ~10% worse ratio. The right default for runs that get
    /// scanned (bulk-loaded analytical runs).
    pub fn with_lz4(mut self) -> Self {
        self.compress = columnar::Compress::Lz4;
        self
    }

    /// Emit raw `ALGO_PLAIN` pages with no compression (Phase 14.4
    /// `bulk_load_fast`): maximal encode throughput at the cost of ~3–4× size.
    pub fn with_plain(mut self) -> Self {
        self.compress = columnar::Compress::Plain;
        self
    }

    /// Set the explicit per-page compression policy for this run.
    pub fn with_compression(mut self, compression: columnar::Compress) -> Self {
        self.compress = compression;
        self
    }

    /// Mark this run as "clean" (one version per RowId, no tombstones, ascending
    /// row_ids). Only set when the caller constructs the system columns so by
    /// construction (typed bulk load of fresh, contiguous row_ids; compaction
    /// output that has collapsed versions and dropped tombstones). Stamps
    /// [`RUN_FLAG_CLEAN`] into the header so readers skip the MVCC pass.
    pub fn clean(mut self, clean: bool) -> Self {
        self.clean = clean;
        self
    }

    /// Write fixed-width page payloads in little-endian (Phase 15.7): the decode
    /// path becomes a memcpy on little-endian targets. Only effective on the
    /// typed `write_native` path; no-op on big-endian writers (they keep the
    /// portable BE layout, since "native" would not be LE there).
    pub fn with_native_endian(mut self) -> Self {
        if cfg!(target_endian = "little") {
            self.le = true;
        }
        self
    }

    /// Write a run straight from typed columns (no `Value`). `user_columns` are
    /// the schema's user columns as [`NativeColumn`]s; the system columns
    /// (`_row_id`/`_epoch`/`_deleted`) are built from `first_row_id..+n` /
    /// `epoch_created` / all-false. Sorted Int64 columns (always the system
    /// `_row_id`, plus any sorted user Int64) use delta encoding unless
    /// [`RunWriter::with_plain`] forces raw `ALGO_PLAIN` everywhere.
    pub fn write_native(
        self,
        path: impl AsRef<Path>,
        user_columns: &[(u16, columnar::NativeColumn)],
        n: usize,
        first_row_id: u64,
    ) -> Result<RunHeader> {
        self.write_native_target(Some(path.as_ref()), None, user_columns, n, first_row_id)
    }

    pub(crate) fn write_native_file(
        self,
        file: File,
        user_columns: &[(u16, columnar::NativeColumn)],
        n: usize,
        first_row_id: u64,
    ) -> Result<RunHeader> {
        self.write_native_target(None, Some(file), user_columns, n, first_row_id)
    }

    fn write_native_target(
        self,
        path: Option<&Path>,
        file: Option<File>,
        user_columns: &[(u16, columnar::NativeColumn)],
        n: usize,
        first_row_id: u64,
    ) -> Result<RunHeader> {
        use columnar::NativeColumn;
        let row_id_col = NativeColumn::int64_sequence(first_row_id as i64, n);
        let epoch_col = NativeColumn::int64_constant(self.epoch_created.0 as i64, n);
        let deleted_col = NativeColumn::bool_constant(false, n);

        let learned_trailer = build_learned_trailer_native(&row_id_col);

        // All columns split on the same row-position boundaries so a reader can
        // skip whole pages of any column via its [min,max] stat.
        let row_ids = match &row_id_col {
            NativeColumn::Int64 { data, .. } => data.as_slice(),
            _ => &[],
        };
        let bounds = page_bounds_for_native(row_ids, user_columns);
        let compress = self.compress;
        let le = self.le;
        let plain = matches!(compress, columnar::Compress::Plain);
        // In plain mode every column is `Encoding::Plain` (raw); otherwise keep
        // the chosen encoding (Delta for the sorted _row_id, Zstd for the rest).
        let row_id_enc = if plain {
            Encoding::Plain
        } else {
            Encoding::Delta
        };
        let sys_enc = if plain {
            Encoding::Plain
        } else {
            Encoding::Zstd
        };

        let mut columns: Vec<ColumnPayload> = Vec::with_capacity(3 + self.schema.columns.len());
        let (pages, stats) = native_column_pages(
            TypeId::Int64,
            &row_id_col,
            row_id_enc,
            compress,
            le,
            &bounds,
        )?;
        columns.push(ColumnPayload {
            column_id: SYS_ROW_ID,
            type_id_tag: type_tag(&TypeId::Int64),
            encoding: row_id_enc,
            pages,
            page_stats: stats,
        });
        let (pages, stats) =
            native_column_pages(TypeId::Int64, &epoch_col, sys_enc, compress, le, &bounds)?;
        columns.push(ColumnPayload {
            column_id: SYS_EPOCH,
            type_id_tag: type_tag(&TypeId::Int64),
            encoding: sys_enc,
            pages,
            page_stats: stats,
        });
        let (pages, stats) =
            native_column_pages(TypeId::Bool, &deleted_col, sys_enc, compress, le, &bounds)?;
        columns.push(ColumnPayload {
            column_id: SYS_DELETED,
            type_id_tag: type_tag(&TypeId::Bool),
            encoding: sys_enc,
            pages,
            page_stats: stats,
        });
        // Encode all user columns in parallel (Phase 14.3): each column's pages
        // are independent, and the page-level work is itself parallel, so a
        // wide table saturates the pool without oversubscribing (rayon
        // work-steals across the nested parallelism). Order is preserved so the
        // column directory matches `schema.columns` order.
        use rayon::prelude::*;
        let user_cols: Vec<ColumnPayload> = self
            .schema
            .columns
            .par_iter()
            .map(|cdef| -> Result<ColumnPayload> {
                let col = user_columns
                    .iter()
                    .find(|(id, _)| *id == cdef.id)
                    .map(|(_, c)| c)
                    .ok_or_else(|| {
                        MongrelError::ColumnNotFound(format!("user column {}", cdef.id))
                    })?;
                let encoding = if plain {
                    Encoding::Plain
                } else {
                    choose_encoding_native(&cdef.ty, col)
                };
                let (pages, stats) =
                    native_column_pages(cdef.ty.clone(), col, encoding, compress, le, &bounds)?;
                Ok(ColumnPayload {
                    column_id: cdef.id,
                    type_id_tag: type_tag(&cdef.ty),
                    encoding,
                    pages,
                    page_stats: stats,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        columns.extend(user_cols);

        // A uniform-epoch run's `_epoch` column is a placeholder (the real commit
        // epoch is overlaid from the RunRef at read time), so it must NOT be
        // marked clean — the clean fast path skips snapshot gating — and must
        // carry the overlay flag. write_native is not the spill path today, but
        // keep it sound if it ever is.
        let flags = if self.uniform_epoch {
            RUN_FLAG_UNIFORM_EPOCH
        } else {
            RUN_FLAG_CLEAN
        };
        let spec = RunSpec {
            run_id: self.run_id,
            schema_id: self.schema.schema_id,
            epoch_created: self.epoch_created.0,
            level: self.level,
            flags,
            sort_key_column_id: SYS_ROW_ID,
            row_count: n as u64,
            min_row_id: first_row_id,
            max_row_id: first_row_id + n as u64 - 1,
            columns: &columns,
        };
        match file {
            Some(file) => write_run_with_file(
                file,
                &spec,
                self.kek,
                &self.indexable_columns,
                Some(&learned_trailer),
            ),
            None => write_run_with(
                path.ok_or_else(|| {
                    MongrelError::InvalidArgument("sorted run output is missing".into())
                })?,
                &spec,
                self.kek,
                &self.indexable_columns,
                Some(&learned_trailer),
            ),
        }
    }

    pub fn write(self, path: impl AsRef<Path>, rows: &[Row]) -> Result<RunHeader> {
        self.write_target(Some(path.as_ref()), None, rows)
    }

    pub(crate) fn write_file(self, file: File, rows: &[Row]) -> Result<RunHeader> {
        self.write_target(None, Some(file), rows)
    }

    fn write_target(
        self,
        path: Option<&Path>,
        file: Option<File>,
        rows: &[Row],
    ) -> Result<RunHeader> {
        crate::catalog::inject_hook("run.encode.before")?;
        let n = rows.len();
        // System columns.
        let mut row_ids = Vec::with_capacity(n);
        let mut epochs = Vec::with_capacity(n);
        let mut deleted = Vec::with_capacity(n);
        let mut commit_ts_vals = Vec::with_capacity(n);
        // Emit SYS_COMMIT_TS when any version is HLC-stamped (P0.5-T3).
        let has_commit_ts = rows.iter().any(|r| r.commit_ts.is_some());
        for r in rows {
            row_ids.push(Value::Int64(r.row_id.0 as i64));
            epochs.push(Value::Int64(r.committed_epoch.0 as i64));
            deleted.push(Value::Bool(r.deleted));
            if has_commit_ts {
                commit_ts_vals.push(encode_commit_ts_value(r.commit_ts));
            }
        }
        let learned_trailer = build_learned_trailer(&row_ids);
        let (min_rid, max_rid) = row_id_bounds(rows);
        let row_id_i64: Vec<i64> = rows.iter().map(|r| r.row_id.0 as i64).collect();
        let bounds = page_bounds_for_rows(rows, &row_id_i64, self.schema, has_commit_ts);

        let compress = self.compress;
        let mut columns: Vec<ColumnPayload> =
            Vec::with_capacity(3 + usize::from(has_commit_ts) + self.schema.columns.len());
        let (pages, stats, enc) = value_column_pages(TypeId::Int64, &row_ids, &bounds, compress)?;
        columns.push(ColumnPayload {
            column_id: SYS_ROW_ID,
            type_id_tag: type_tag(&TypeId::Int64),
            encoding: enc,
            pages,
            page_stats: stats,
        });
        let (pages, stats, enc) = value_column_pages(TypeId::Int64, &epochs, &bounds, compress)?;
        columns.push(ColumnPayload {
            column_id: SYS_EPOCH,
            type_id_tag: type_tag(&TypeId::Int64),
            encoding: enc,
            pages,
            page_stats: stats,
        });
        let (pages, stats, enc) = value_column_pages(TypeId::Bool, &deleted, &bounds, compress)?;
        columns.push(ColumnPayload {
            column_id: SYS_DELETED,
            type_id_tag: type_tag(&TypeId::Bool),
            encoding: enc,
            pages,
            page_stats: stats,
        });
        if has_commit_ts {
            let (pages, stats, enc) =
                value_column_pages(TypeId::Bytes, &commit_ts_vals, &bounds, compress)?;
            columns.push(ColumnPayload {
                column_id: SYS_COMMIT_TS,
                type_id_tag: type_tag(&TypeId::Bytes),
                encoding: enc,
                pages,
                page_stats: stats,
            });
        }
        // User columns — choose an encoding per column from run-time stats.
        for cdef in &self.schema.columns {
            let vals: Vec<Value> = rows
                .iter()
                .map(|r| r.columns.get(&cdef.id).cloned().unwrap_or(Value::Null))
                .collect();
            let (pages, stats, encoding) =
                value_column_pages(cdef.ty.clone(), &vals, &bounds, compress)?;
            columns.push(ColumnPayload {
                column_id: cdef.id,
                type_id_tag: type_tag(&cdef.ty),
                encoding,
                pages,
                page_stats: stats,
            });
        }

        let auto_clean = !self.uniform_epoch
            && !rows.is_empty()
            && rows
                .iter()
                .all(|r| !r.deleted && r.committed_epoch.0 <= self.epoch_created.0)
            && rows.windows(2).all(|w| w[0].row_id.0 < w[1].row_id.0);
        let spec = RunSpec {
            run_id: self.run_id,
            schema_id: self.schema.schema_id,
            epoch_created: self.epoch_created.0,
            level: self.level,
            flags: {
                let mut f = if (self.clean || auto_clean) && !self.uniform_epoch {
                    RUN_FLAG_CLEAN
                } else {
                    0
                };
                if self.uniform_epoch {
                    f |= RUN_FLAG_UNIFORM_EPOCH;
                }
                f
            },
            sort_key_column_id: SYS_ROW_ID,
            row_count: n as u64,
            min_row_id: min_rid,
            max_row_id: max_rid,
            columns: &columns,
        };
        match file {
            Some(file) => write_run_with_file(
                file,
                &spec,
                self.kek,
                &self.indexable_columns,
                Some(&learned_trailer),
            ),
            None => write_run_with(
                path.ok_or_else(|| {
                    MongrelError::InvalidArgument("sorted run output is missing".into())
                })?,
                &spec,
                self.kek,
                &self.indexable_columns,
                Some(&learned_trailer),
            ),
        }
    }
}

fn type_tag(ty: &TypeId) -> u16 {
    // Informational only; the reader resolves the full type from the schema.
    match ty {
        TypeId::Bool => 1,
        TypeId::Int64 => 8,
        TypeId::Float64 => 9,
        TypeId::Bytes => 12,
        TypeId::Embedding { .. } => 13,
        _ => 0,
    }
}

/// Decode a big-endian i64 from a `PageStat` min/max slot (None if absent or
/// truncated — treated as "all-null page" by the caller).
pub(crate) fn be_i64(b: Option<&[u8]>) -> Option<i64> {
    let b = b?;
    (b.len() == 8).then(|| i64::from_be_bytes(b.try_into().unwrap()))
}

/// Decode a big-endian f64 (stored as `to_bits`) from a stat slot.
pub(crate) fn be_f64(b: Option<&[u8]>) -> Option<f64> {
    let b = b?;
    (b.len() == 8).then(|| f64::from_bits(u64::from_be_bytes(b.try_into().unwrap())))
}

/// Rows per columnar page. Small enough to prune effectively, large enough to
/// keep per-page overhead negligible. ~16 pages per 1M-row column.
const PAGE_ROWS: usize = 65_536;

fn estimate_value_page_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 8,
        Value::Bool(_) => 1,
        Value::Int64(_) | Value::Float64(_) => 8,
        Value::Decimal(_) | Value::Uuid(_) => 16,
        Value::Interval { .. } => 20,
        Value::Bytes(b) | Value::Json(b) => b.len().saturating_add(8),
        Value::Embedding(v) => v.len().saturating_mul(4),
        Value::GeneratedEmbedding(g) => g.vector.len().saturating_mul(4).saturating_add(256),
    }
}

/// Shared byte-aware page boundaries across all columns in `RunWriter`.
/// Splits before either `PAGE_ROWS` or `TARGET_PAGE_RAW_BYTES` is exceeded for
/// any column so Plain/LZ4/Zstd pages stay well below `MAX_RUN_PAGE_BYTES`.
fn page_bounds_for_rows(
    rows: &[Row],
    row_ids: &[i64],
    schema: &Schema,
    has_commit_ts: bool,
) -> Vec<(usize, usize, u64, u64)> {
    let n = row_ids.len();
    if n == 0 {
        return vec![(0, 0, 0, 0)];
    }
    const BASE_OVERHEAD: usize = 4 + PAGE_ROWS.div_ceil(8) + 16;
    let mut col_bytes = vec![BASE_OVERHEAD; schema.columns.len() + usize::from(has_commit_ts)];
    let mut out = Vec::new();
    let mut start = 0usize;
    for (i, row) in rows.iter().enumerate() {
        let mut would_exceed = i - start >= PAGE_ROWS;
        if !would_exceed && i > start {
            for (idx, cdef) in schema.columns.iter().enumerate() {
                let add = row
                    .columns
                    .get(&cdef.id)
                    .map_or(8, estimate_value_page_bytes);
                if col_bytes[idx].saturating_add(add) > TARGET_PAGE_RAW_BYTES {
                    would_exceed = true;
                    break;
                }
            }
            if !would_exceed && has_commit_ts {
                let ts_slot = schema.columns.len();
                if col_bytes[ts_slot].saturating_add(32) > TARGET_PAGE_RAW_BYTES {
                    would_exceed = true;
                }
            }
        }
        if would_exceed {
            out.push((start, i, row_ids[start] as u64, row_ids[i - 1] as u64));
            start = i;
            col_bytes.fill(BASE_OVERHEAD);
        }
        for (idx, cdef) in schema.columns.iter().enumerate() {
            let add = row
                .columns
                .get(&cdef.id)
                .map_or(8, estimate_value_page_bytes);
            col_bytes[idx] = col_bytes[idx].saturating_add(add);
        }
        if has_commit_ts {
            let ts_slot = schema.columns.len();
            col_bytes[ts_slot] = col_bytes[ts_slot].saturating_add(32);
        }
    }
    out.push((start, n, row_ids[start] as u64, row_ids[n - 1] as u64));
    out
}

/// Shared byte-aware page boundaries across all columns in `NativeRunWriter`.
fn page_bounds_for_native(
    row_ids: &[i64],
    user_columns: &[(u16, columnar::NativeColumn)],
) -> Vec<(usize, usize, u64, u64)> {
    let n = row_ids.len();
    if n == 0 {
        return vec![(0, 0, 0, 0)];
    }
    const BASE_OVERHEAD: usize = 4 + PAGE_ROWS.div_ceil(8) + 16;
    let mut col_bytes = vec![BASE_OVERHEAD; user_columns.len()];
    let mut out = Vec::new();
    let mut start = 0usize;
    let row_bytes = |col: &columnar::NativeColumn, i: usize| -> usize {
        match col {
            columnar::NativeColumn::Int64 { .. } | columnar::NativeColumn::Float64 { .. } => 8,
            columnar::NativeColumn::Bool { .. } => 1,
            columnar::NativeColumn::Bytes { offsets, .. } => {
                let len = offsets
                    .get(i + 1)
                    .and_then(|end| end.checked_sub(offsets[i]))
                    .unwrap_or(0) as usize;
                len.saturating_add(8)
            }
        }
    };
    for i in 0..n {
        let mut would_exceed = i - start >= PAGE_ROWS;
        if !would_exceed && i > start {
            for (idx, (_, col)) in user_columns.iter().enumerate() {
                if col_bytes[idx].saturating_add(row_bytes(col, i)) > TARGET_PAGE_RAW_BYTES {
                    would_exceed = true;
                    break;
                }
            }
        }
        if would_exceed {
            out.push((start, i, row_ids[start] as u64, row_ids[i - 1] as u64));
            start = i;
            col_bytes.fill(BASE_OVERHEAD);
        }
        for (idx, (_, col)) in user_columns.iter().enumerate() {
            col_bytes[idx] = col_bytes[idx].saturating_add(row_bytes(col, i));
        }
    }
    out.push((start, n, row_ids[start] as u64, row_ids[n - 1] as u64));
    out
}

/// Split a typed column into per-page encoded bytes + value-derived stats.
/// Pages are encoded in parallel across the rayon pool when a column spans more
/// than one page (Phase 14.3) — a 1M-row column has 16 independent encode tasks.
/// `compress` selects the page algorithm (Phase 14.4 / 15.3). Order is preserved
/// so the column directory stays sequential by page_seq.
fn native_column_pages(
    ty: TypeId,
    col: &columnar::NativeColumn,
    encoding: Encoding,
    compress: columnar::Compress,
    le: bool,
    bounds: &[(usize, usize, u64, u64)],
) -> Result<(Vec<Vec<u8>>, Vec<PageStat>)> {
    use rayon::prelude::*;
    let encode_one =
        |&(s, e, frid, lrid): &(usize, usize, u64, u64)| -> Result<(Vec<u8>, PageStat)> {
            let chunk = col.slice_range(s, e);
            let stat = columnar::page_stat_for(ty.clone(), &chunk, frid, lrid);
            let page = columnar::encode_page_native(ty.clone(), &chunk, encoding, compress, le)?;
            Ok((page, stat))
        };
    // Single-page columns skip the thread-pool handshake.
    let pairs: Vec<(Vec<u8>, PageStat)> = if bounds.len() > 1 {
        bounds
            .par_iter()
            .map(encode_one)
            .collect::<Result<Vec<_>>>()?
    } else {
        bounds.iter().map(encode_one).collect::<Result<Vec<_>>>()?
    };
    let (pages, stats) = pairs.into_iter().unzip();
    Ok((pages, stats))
}

/// Split a `Value` column into per-page encoded bytes + stats (flush/compaction path).
fn value_column_pages(
    ty: TypeId,
    vals: &[Value],
    bounds: &[(usize, usize, u64, u64)],
    compression: columnar::Compress,
) -> Result<(Vec<Vec<u8>>, Vec<PageStat>, Encoding)> {
    let encoding = if matches!(compression, columnar::Compress::Plain) {
        Encoding::Plain
    } else {
        choose_encoding(&ty, vals)
    };
    let mut pages = Vec::with_capacity(bounds.len());
    let mut stats = Vec::with_capacity(bounds.len());
    for &(s, e, frid, lrid) in bounds {
        let chunk = &vals[s..e];
        pages.push(columnar::encode_page_with_compression(
            ty.clone(),
            chunk,
            encoding,
            compression,
        )?);
        let native = columnar::values_to_native(ty.clone(), chunk);
        stats.push(columnar::page_stat_for(ty.clone(), &native, frid, lrid));
    }
    Ok((pages, stats, encoding))
}

/// Pick a page encoding from run-time stats: dictionary for low-cardinality
/// strings, zstd-plain otherwise.
fn choose_encoding(ty: &TypeId, values: &[Value]) -> Encoding {
    use std::collections::HashSet;
    if matches!(ty, TypeId::Bytes) {
        let n = values.len();
        if n > 0 {
            let distinct = values
                .iter()
                .filter(|v| !matches!(v, Value::Null))
                .map(|v| v.encode_key())
                .collect::<HashSet<_>>()
                .len();
            if (distinct as f64 / n as f64) < 0.5 {
                return Encoding::Dictionary;
            }
        }
    }
    Encoding::Zstd
}

/// Encoding choice for the typed (native) path: delta for sorted Int64,
/// dictionary for low-cardinality Bytes, zstd otherwise.
fn choose_encoding_native(ty: &TypeId, col: &columnar::NativeColumn) -> Encoding {
    use std::collections::HashSet;
    match (ty, col) {
        (TypeId::Int64 | TypeId::TimestampNanos, columnar::NativeColumn::Int64 { data, .. }) => {
            if data.windows(2).all(|w| w[0] <= w[1]) {
                Encoding::Delta
            } else {
                Encoding::Zstd
            }
        }
        (
            TypeId::Bytes,
            columnar::NativeColumn::Bytes {
                offsets, values, ..
            },
        ) => {
            let n = offsets.len().saturating_sub(1);
            if n > 0 {
                let distinct: HashSet<&[u8]> = (0..n)
                    .map(|i| &values[offsets[i] as usize..offsets[i + 1] as usize])
                    .collect();
                if (distinct.len() as f64 / n as f64) < 0.5 {
                    return Encoding::Dictionary;
                }
            }
            Encoding::Zstd
        }
        _ => Encoding::Zstd,
    }
}

/// PGM-index trailer built straight from the typed row-id column.
fn build_learned_trailer_native(col: &columnar::NativeColumn) -> Vec<u8> {
    let points: Vec<(u64, usize)> = match col {
        columnar::NativeColumn::Int64 { data, .. } => data
            .iter()
            .enumerate()
            .map(|(i, v)| (*v as u64, i))
            .collect(),
        _ => Vec::new(),
    };
    let pgm = PgmIndex::build(&points, LEARNED_EPSILON);
    bincode::serialize(&pgm).expect("pgm serialize")
}

fn row_id_bounds(rows: &[Row]) -> (u64, u64) {
    match (rows.first(), rows.last()) {
        (Some(f), Some(l)) => (f.row_id.0, l.row_id.0),
        _ => (0, 0),
    }
}

// ============================ high-level reader ============================

/// Reads a sorted run: decodes columns lazily (cached), answers MVCC point
/// lookups via page-pruned `SYS_ROW_ID` bounds, and materializes visible rows
/// for scans.
pub struct RunReader {
    file: Arc<parking_lot::Mutex<File>>,
    mmap: Option<Arc<memmap2::Mmap>>,
    header: RunHeader,
    dir: Arc<Vec<ColumnPageHeader>>,
    schema: Schema,
    /// Owning table id — namespaces the shared page cache across tables.
    table_id: u64,
    /// Per-run page cipher, built from the unwrapped DEK (None when plaintext).
    cipher: Option<Arc<dyn Cipher>>,
    /// Per-run nonce prefix (overlaid per page with column_id + page_seq).
    nonce_prefix: [u8; 12],
    /// Verified immutable file/crypto identity digest mixed into every raw,
    /// decoded, embedding, and single-flight cache key (Wave 2 P0-02).
    run_cache_identity: [u8; 32],
    col_cache: HashMap<u16, Vec<Value>>,
    /// Memory-only, shared across readers of immutable run pages.
    pub(crate) embedding_pages: Option<Arc<crate::cache::Sharded<crate::cache::PageCache>>>,
    /// Shared single-flight coalescer for cold compressed embedding pages.
    pub(crate) embedding_inflight: Option<Arc<crate::cache::SingleFlight<bytes::Bytes>>>,
    /// Shared, MVCC content-addressed page cache (Phase 9.2). Caches raw page
    /// bytes (ciphertext when encrypted) so all readers share decoded/decrypted
    /// pages. `None` only in standalone tests.
    page_cache: Option<Arc<crate::cache::Sharded<crate::cache::PageCache>>>,
    /// Shared decoded-page cache (Phase 15.4): the post-decompress/decrypt typed
    /// page, so a repeat scan skips decode. Keyed by verified run identity +
    /// `(table_id, run_id, column_id, page_seq)`; `None` in standalone tests.
    decoded_cache: Option<Arc<crate::cache::Sharded<crate::cache::DecodedPageCache>>>,
    /// Shared single-flight coalescer for cold decoded native pages.
    pub(crate) decoded_inflight:
        Option<Arc<crate::cache::SingleFlight<Arc<columnar::NativeColumn>>>>,
    /// Uniform-epoch overlay (see [`RUN_FLAG_UNIFORM_EPOCH`]). When `Some`, every
    /// row's commit epoch is taken to be this value instead of the placeholder
    /// stored in the `_epoch` column. Set by [`Self::set_uniform_epoch`].
    epoch_override: Option<Epoch>,
}

#[derive(Debug, Clone, Copy)]
pub struct RunVisibleVersion {
    pub row_id: RowId,
    pub committed_epoch: Epoch,
    pub deleted: bool,
    /// Optional HLC from SYS_COMMIT_TS when the run carries that column.
    /// Used by controlled merge for HLC-authoritative cross-tier winners
    /// without forcing full materialization first.
    pub commit_ts: Option<HlcTimestamp>,
    pub(crate) page_seq: usize,
    pub(crate) within_page: usize,
}

/// Page-bounded cursor over one run's newest snapshot-visible version per row.
/// Only the three compact system columns and one user-data page are decoded at
/// a time. Full `Vec<Row>` materialization is deliberately avoided.
///
/// Visibility is evaluated against the full [`Snapshot`], not the local epoch
/// alone, so HLC-stamped runs honor HLC authority when the snapshot is HLC-
/// pinned (see [`crate::epoch::Snapshot::observes_row`]).
pub struct RunVisibleVersionCursor {
    reader: RunReader,
    snapshot: Snapshot,
    page_row_counts: Vec<usize>,
    page_seq: usize,
    within_page: usize,
    row_ids: Vec<i64>,
    epochs: Vec<i64>,
    deleted: Vec<u8>,
    /// Per-row optional HLC stamps for the loaded system page (parallel to
    /// `row_ids`). Empty when the run has no SYS_COMMIT_TS column.
    commit_ts: Vec<Option<HlcTimestamp>>,
    has_commit_ts_col: bool,
    lookahead: Option<RunVisibleVersion>,
    materialized_page: Option<usize>,
    materialized_columns: Vec<(u16, columnar::NativeColumn)>,
}

impl RunVisibleVersionCursor {
    pub(crate) fn new(reader: RunReader, snapshot: Snapshot) -> Result<Self> {
        let page_row_counts = reader.page_row_counts(SYS_ROW_ID)?;
        let has_commit_ts_col = reader.has_column(SYS_COMMIT_TS);
        Ok(Self {
            reader,
            snapshot,
            page_row_counts,
            page_seq: 0,
            within_page: 0,
            row_ids: Vec::new(),
            epochs: Vec::new(),
            deleted: Vec::new(),
            commit_ts: Vec::new(),
            has_commit_ts_col,
            lookahead: None,
            materialized_page: None,
            materialized_columns: Vec::new(),
        })
    }

    fn load_system_page(&mut self, control: &crate::ExecutionControl) -> Result<bool> {
        while self.page_seq < self.page_row_counts.len() {
            control.checkpoint()?;
            let rows = self.page_row_counts[self.page_seq];
            if rows == 0 {
                self.page_seq += 1;
                continue;
            }
            self.row_ids = match columnar::decode_page_native(
                TypeId::Int64,
                &self.reader.read_page(SYS_ROW_ID, self.page_seq)?,
                rows,
            )? {
                columnar::NativeColumn::Int64 { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys row_id not int64".into())),
            };
            self.epochs = if let Some(epoch) = self.reader.epoch_override {
                vec![epoch.0 as i64; rows]
            } else {
                match columnar::decode_page_native(
                    TypeId::Int64,
                    &self.reader.read_page(SYS_EPOCH, self.page_seq)?,
                    rows,
                )? {
                    columnar::NativeColumn::Int64 { data, .. } => data,
                    _ => return Err(MongrelError::InvalidArgument("sys epoch not int64".into())),
                }
            };
            self.deleted = match columnar::decode_page_native(
                TypeId::Bool,
                &self.reader.read_page(SYS_DELETED, self.page_seq)?,
                rows,
            )? {
                columnar::NativeColumn::Bool { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys deleted not bool".into())),
            };
            self.commit_ts.clear();
            if self.has_commit_ts_col {
                let page = self.reader.read_page(SYS_COMMIT_TS, self.page_seq)?;
                let native = columnar::decode_page_native(TypeId::Bytes, &page, rows)?;
                self.commit_ts.reserve(rows);
                for i in 0..rows {
                    self.commit_ts
                        .push(decode_commit_ts_value(native.value_at(i).as_ref()));
                }
            }
            self.within_page = 0;
            return Ok(true);
        }
        Ok(false)
    }

    fn next_raw(
        &mut self,
        control: &crate::ExecutionControl,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Option<RunVisibleVersion>> {
        if self.within_page >= self.row_ids.len() {
            if !self.row_ids.is_empty() {
                self.page_seq += 1;
                self.row_ids.clear();
                self.epochs.clear();
                self.deleted.clear();
                self.commit_ts.clear();
            }
            if let Some(ctx) = context {
                ctx.consume(1)?;
            }
            if !self.load_system_page(control)? {
                return Ok(None);
            }
        }
        if self.within_page.is_multiple_of(256) {
            control.checkpoint()?;
        }
        if let Some(ctx) = context {
            ctx.consume(1)?;
        }
        let position = self.within_page;
        self.within_page += 1;
        let commit_ts = self.commit_ts.get(position).copied().flatten();
        Ok(Some(RunVisibleVersion {
            row_id: RowId(self.row_ids[position] as u64),
            committed_epoch: Epoch(self.epochs[position] as u64),
            deleted: self.deleted[position] != 0,
            commit_ts,
            page_seq: self.page_seq,
            within_page: position,
        }))
    }

    pub fn next_visible_version(
        &mut self,
        control: &crate::ExecutionControl,
    ) -> Result<Option<RunVisibleVersion>> {
        self.next_visible_version_with_context(control, None)
    }

    pub(crate) fn next_visible_version_with_context(
        &mut self,
        control: &crate::ExecutionControl,
        context: Option<&crate::query::AiExecutionContext>,
    ) -> Result<Option<RunVisibleVersion>> {
        loop {
            let first = match self.lookahead.take() {
                Some(version) => version,
                None => match self.next_raw(control, context)? {
                    Some(version) => version,
                    None => return Ok(None),
                },
            };
            let row_id = first.row_id;
            // Visibility under HLC authority: `Snapshot::observes_row` honors
            // HLC when the snapshot is HLC-pinned; otherwise it falls back to
            // the documented epoch/dual-model rule. Pre-filtering by epoch alone
            // would discard HLC-visible winners.
            let mut best = self
                .snapshot
                .observes_row(first.committed_epoch, first.commit_ts)
                .then_some(first);
            while let Some(candidate) = self.next_raw(control, context)? {
                if candidate.row_id != row_id {
                    self.lookahead = Some(candidate);
                    break;
                }
                if self
                    .snapshot
                    .observes_row(candidate.committed_epoch, candidate.commit_ts)
                    && best.is_none_or(|current| {
                        crate::epoch::version_supersedes(
                            candidate.committed_epoch,
                            candidate.commit_ts,
                            current.committed_epoch,
                            current.commit_ts,
                        )
                    })
                {
                    best = Some(candidate);
                }
            }
            if best.is_some() {
                return Ok(best);
            }
        }
    }

    pub fn materialize(
        &mut self,
        version: RunVisibleVersion,
        control: &crate::ExecutionControl,
    ) -> Result<Row> {
        if self.materialized_page != Some(version.page_seq) {
            let rows = self.page_row_counts[version.page_seq];
            let columns = self.reader.schema.columns.clone();
            let mut materialized = Vec::with_capacity(columns.len());
            for (index, column) in columns.into_iter().enumerate() {
                if index % 16 == 0 {
                    control.checkpoint()?;
                }
                let native = if self.reader.has_column(column.id) {
                    columnar::decode_page_native(
                        column.ty,
                        &self.reader.read_page(column.id, version.page_seq)?,
                        rows,
                    )?
                } else {
                    columnar::null_native(column.ty, rows)
                };
                materialized.push((column.id, native));
            }
            self.materialized_columns = materialized;
            self.materialized_page = Some(version.page_seq);
        }
        let columns = self
            .materialized_columns
            .iter()
            .map(|(column_id, column)| {
                (
                    *column_id,
                    column.value_at(version.within_page).unwrap_or(Value::Null),
                )
            })
            .collect();
        // Prefer the stamp already loaded on the candidate; fall back to a
        // page read for legacy cursors that predate per-candidate stamps.
        let commit_ts = version.commit_ts.or_else(|| {
            if self.reader.has_column(SYS_COMMIT_TS) {
                let page = self
                    .reader
                    .read_page(SYS_COMMIT_TS, version.page_seq)
                    .ok()?;
                let native = columnar::decode_page_native(
                    TypeId::Bytes,
                    &page,
                    self.page_row_counts[version.page_seq],
                )
                .ok()?;
                decode_commit_ts_value(native.value_at(version.within_page).as_ref())
            } else {
                None
            }
        });
        Ok(Row {
            row_id: version.row_id,
            committed_epoch: version.committed_epoch,
            columns,
            deleted: version.deleted,
            commit_ts,
        })
    }
}

impl RunReader {
    pub fn open(path: impl AsRef<Path>, schema: Schema, kek: Option<Arc<Kek>>) -> Result<Self> {
        Self::open_with_cache(path, schema, kek, None, None, 0, None, None)
    }

    pub(crate) fn open_file(file: File, schema: Schema, kek: Option<Arc<Kek>>) -> Result<Self> {
        Self::open_file_with_cache(file, schema, kek, None, None, 0, None, None, None)
    }

    /// Capture the immutable filesystem + header identity for this already-
    /// verified run reader so subsequent opens in the same process can skip
    /// re-hashing only when the exact underlying file is unchanged.
    pub(crate) fn verified_identity(&self) -> Result<VerifiedRunIdentity> {
        let file = self.file.lock();
        VerifiedRunIdentity::from_file(&self.header, &file)
    }

    /// Cheaply clone an open reader sharing its immutable file handle, mmap,
    /// column directory, cipher, and caches without reopening or remapping the
    /// underlying `.sr` file, binding the caller's current table `schema`.
    pub(crate) fn clone_light(&self, schema: Schema) -> Self {
        Self {
            file: Arc::clone(&self.file),
            mmap: self.mmap.as_ref().map(Arc::clone),
            header: self.header.clone(),
            dir: Arc::clone(&self.dir),
            schema,
            table_id: self.table_id,
            cipher: self.cipher.as_ref().map(Arc::clone),
            nonce_prefix: self.nonce_prefix,
            run_cache_identity: self.run_cache_identity,
            col_cache: HashMap::new(),
            embedding_pages: self.embedding_pages.as_ref().map(Arc::clone),
            embedding_inflight: self.embedding_inflight.as_ref().map(Arc::clone),
            page_cache: self.page_cache.as_ref().map(Arc::clone),
            decoded_cache: self.decoded_cache.as_ref().map(Arc::clone),
            decoded_inflight: self.decoded_inflight.as_ref().map(Arc::clone),
            epoch_override: self.epoch_override,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_with_cache(
        path: impl AsRef<Path>,
        schema: Schema,
        kek: Option<Arc<Kek>>,
        page_cache: Option<Arc<crate::cache::Sharded<crate::cache::PageCache>>>,
        decoded_cache: Option<Arc<crate::cache::Sharded<crate::cache::DecodedPageCache>>>,
        table_id: u64,
        verified_runs: Option<
            &parking_lot::Mutex<std::collections::HashMap<u128, VerifiedRunIdentity>>,
        >,
        expected_run_id: Option<u128>,
    ) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = crate::durable_file::open_regular_nofollow(&path)?;
        Self::open_file_with_cache(
            file,
            schema,
            kek,
            page_cache,
            decoded_cache,
            table_id,
            verified_runs,
            expected_run_id,
            Some(path),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_file_with_cache(
        mut file: File,
        schema: Schema,
        kek: Option<Arc<Kek>>,
        page_cache: Option<Arc<crate::cache::Sharded<crate::cache::PageCache>>>,
        decoded_cache: Option<Arc<crate::cache::Sharded<crate::cache::DecodedPageCache>>>,
        table_id: u64,
        verified_runs: Option<
            &parking_lot::Mutex<std::collections::HashMap<u128, VerifiedRunIdentity>>,
        >,
        expected_run_id: Option<u128>,
        path: Option<PathBuf>,
    ) -> Result<Self> {
        let header = match verified_runs {
            Some(cache) => {
                let fast_header = read_header_fast_from_file(&mut file)?;
                if let Some(expected) = expected_run_id {
                    if fast_header.run_id != expected {
                        return Err(MongrelError::InvalidArgument(format!(
                            "sorted run header run_id {} does not match expected {expected}",
                            fast_header.run_id
                        )));
                    }
                }
                let current_id = VerifiedRunIdentity::from_file(&fast_header, &file)?;
                let cache_hit = cache.lock().get(&fast_header.run_id).copied() == Some(current_id);
                if cache_hit {
                    fast_header
                } else {
                    let verified = read_header_from_file(&mut file)?;
                    if let Some(expected) = expected_run_id {
                        if verified.run_id != expected {
                            return Err(MongrelError::InvalidArgument(format!(
                                "sorted run header run_id {} does not match expected {expected}",
                                verified.run_id
                            )));
                        }
                    }
                    let verified_id = VerifiedRunIdentity::from_file(&verified, &file)?;
                    cache.lock().insert(verified.run_id, verified_id);
                    verified
                }
            }
            None => {
                let verified = read_header_from_file(&mut file)?;
                if let Some(expected) = expected_run_id {
                    if verified.run_id != expected {
                        return Err(MongrelError::InvalidArgument(format!(
                            "sorted run header run_id {} does not match expected {expected}",
                            verified.run_id
                        )));
                    }
                }
                verified
            }
        };
        let mut dir = read_column_dir_from_file(&mut file, &header)?;
        validate_column_directory_layout(&header, &dir)?;
        if header.is_encrypted() != kek.is_some() {
            return Err(MongrelError::Encryption(
                "sorted-run encryption mode differs from the database".into(),
            ));
        }
        // Unwrap this run's per-file DEK (stored wrapped in its Encryption
        // Descriptor) using the table KEK, then build the page cipher.
        let (cipher, nonce_prefix): (Option<Box<dyn Cipher>>, [u8; 12]) = if header.is_encrypted() {
            let kek = kek.as_ref().ok_or_else(|| {
                MongrelError::Encryption(
                    "run is encrypted but no key-encryption key was provided".into(),
                )
            })?;
            if header.encryption_descriptor_offset == 0 {
                return Err(MongrelError::Encryption(
                    "encrypted run has no encryption descriptor".into(),
                ));
            }
            let desc_bytes = read_encryption_descriptor_bytes_from_file(&mut file, &header)?;
            // Authenticate the cleartext metadata (header‖dir‖descriptor) under
            // the KEK-derived MAC key BEFORE trusting any offset/stat to drive a
            // read. Required for every encrypted run (no downgrade path: an
            // attacker can neither strip the encryption — pages stay ciphertext —
            // nor forge the tag without the key).
            verify_run_mac(&mut file, &header, &dir, kek, &desc_bytes)?;
            let enc = crate::encryption::build_run_cipher(kek, &desc_bytes)?;
            // With the metadata authenticated, decrypt the per-page min/max
            // envelope (v2 runs) and overlay it so zone-map pruning works on
            // encrypted columns exactly as it does on plaintext ones.
            if header.encrypted_stats_offset != 0 {
                overlay_encrypted_stats(
                    &mut file,
                    &header,
                    enc.cipher.as_ref(),
                    enc.nonce_prefix,
                    &mut dir,
                )?;
            }
            (Some(enc.cipher), enc.nonce_prefix)
        } else {
            (None, [0u8; 12])
        };
        // Best-effort memory map: lets the OS page cache manage I/O and removes
        // per-page seek+read syscalls. Falls back to read() on empty/unmappable
        // files. The `file` handle is kept for the lifetime of the mapping.
        // (Per-column `MADV_WILLNEED` read-ahead is issued from
        // `column_native_shared` — see Phase 15.2 — so a global advice policy is
        // not set here; that would degrade concurrent point lookups.)
        let run_cache_identity = {
            let mut h = Sha256::new();
            h.update(header.content_hash);
            h.update([header.flags]);
            h.update(header.footer_offset.to_be_bytes());
            h.update(header.encryption_descriptor_offset.to_be_bytes());
            h.update(nonce_prefix);
            if let Ok(vid) = VerifiedRunIdentity::from_file(&header, &file) {
                h.update(vid.len.to_be_bytes());
                h.update(vid.modified_secs.to_be_bytes());
                h.update(vid.modified_nanos.to_be_bytes());
                #[cfg(unix)]
                {
                    h.update(vid.dev.to_be_bytes());
                    h.update(vid.ino.to_be_bytes());
                    h.update(vid.ctime_secs.to_be_bytes());
                    h.update(vid.ctime_nanos.to_be_bytes());
                }
            }
            let out = h.finalize();
            let mut id = [0u8; 32];
            id.copy_from_slice(&out);
            id
        };
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file) }
            .ok()
            .map(Arc::new);
        let _ = path;
        let decoded_inflight = decoded_cache
            .as_ref()
            .map(|_| Arc::new(crate::cache::SingleFlight::new(crate::cache::CACHE_SHARDS)));
        Ok(Self {
            file: Arc::new(parking_lot::Mutex::new(file)),
            mmap,
            header,
            dir: Arc::new(dir),
            schema,
            table_id,
            cipher: cipher.map(Arc::<dyn Cipher>::from),
            nonce_prefix,
            run_cache_identity,
            col_cache: HashMap::new(),
            embedding_pages: None,
            embedding_inflight: None,
            epoch_override: None,
            page_cache,
            decoded_cache,
            decoded_inflight,
        })
    }

    /// Cache and single-flight key bound to this reader's verified immutable
    /// run identity (Wave 2 P0-02).
    #[inline]
    pub(crate) fn page_cache_key_for_run(&self, column_id: u16, page_seq: usize) -> [u8; 32] {
        page_cache_key_with_identity(
            self.table_id,
            self.header.run_id,
            &self.run_cache_identity,
            column_id,
            page_seq,
        )
    }

    pub fn header(&self) -> &RunHeader {
        &self.header
    }

    /// Return `(column_id, page_seq, algo_prefix_byte)` for every page in this
    /// run after decrypting (when encrypted). Used by tests and diagnostics to
    /// verify the emitted on-disk compression prefix bytes.
    #[doc(hidden)]
    pub fn page_algo_prefixes(&mut self) -> Result<Vec<(u16, usize, u8)>> {
        let specs: Vec<(u16, usize)> = self
            .dir
            .iter()
            .map(|ch| (ch.column_id, ch.page_count as usize))
            .collect();
        let mut out = Vec::new();
        for (column_id, page_count) in specs {
            for seq in 0..page_count {
                let page = self.read_page(column_id, seq)?;
                let prefix = *page
                    .first()
                    .ok_or_else(|| MongrelError::InvalidArgument("empty page".into()))?;
                out.push((column_id, seq, prefix));
            }
        }
        Ok(out)
    }

    pub(crate) fn validate_all_pages(&mut self) -> Result<()> {
        let t = crate::trace::OpenProfile::capturing().then(std::time::Instant::now);
        let result = self.validate_all_pages_inner();
        if let Some(t) = t {
            crate::trace::OpenProfile::record(|p| {
                p.run_page_validation_ns = p
                    .run_page_validation_ns
                    .saturating_add(t.elapsed().as_nanos() as u64);
            });
        }
        result
    }

    fn validate_all_pages_inner(&mut self) -> Result<()> {
        let mut columns = std::collections::HashSet::with_capacity(self.dir.len());
        let row_header = self.find_header(SYS_ROW_ID)?.clone();
        let expected_rows = row_header
            .page_stats
            .iter()
            .map(|stat| stat.row_count)
            .collect::<Vec<_>>();
        let mut row_bounds = Vec::with_capacity(row_header.page_stats.len());
        let mut previous = None::<u64>;
        let mut first = None::<u64>;
        let mut last = None::<u64>;
        let mut counted = 0_u64;

        // 1. Validate SYS_ROW_ID pages once (ordering, bounds, length, stats).
        for (page, stat) in row_header.page_stats.iter().enumerate() {
            let bytes = self.read_page(SYS_ROW_ID, page)?;
            if bytes.len() != stat.uncompressed_len as usize {
                return Err(MongrelError::InvalidArgument(
                    "sorted run page length differs from its metadata".into(),
                ));
            }
            let native =
                columnar::decode_page_native(TypeId::Int64, &bytes, stat.row_count as usize)?;
            let computed = columnar::page_stat_for(TypeId::Int64, &native, 0, 0);
            if computed.null_count != 0 {
                return Err(MongrelError::InvalidArgument(
                    "sorted run row-id page contains nulls".into(),
                ));
            }
            let columnar::NativeColumn::Int64 { data, .. } = native else {
                return Err(MongrelError::InvalidArgument(
                    "sorted run row-id page has the wrong type".into(),
                ));
            };
            if data.is_empty() {
                if self.header.row_count != 0 || stat.row_count != 0 {
                    return Err(MongrelError::InvalidArgument(
                        "sorted run row-id page is unexpectedly empty".into(),
                    ));
                }
                if stat.first_row_id != 0
                    || stat.last_row_id != 0
                    || stat.null_count != computed.null_count
                    || stat.min != computed.min
                    || stat.max != computed.max
                {
                    return Err(MongrelError::InvalidArgument(
                        "sorted run page statistics differ from decoded values".into(),
                    ));
                }
                row_bounds.push((0, 0));
                continue;
            }
            if data.iter().any(|value| *value < 0) {
                return Err(MongrelError::InvalidArgument(
                    "sorted run contains a negative row id".into(),
                ));
            }
            let page_first = data[0] as u64;
            let page_last = data[data.len() - 1] as u64;
            for value in data {
                let value = value as u64;
                if previous.is_some_and(|prior| {
                    value < prior || (self.header.is_clean() && value == prior)
                }) {
                    return Err(MongrelError::InvalidArgument(
                        "sorted run row ids are not ordered".into(),
                    ));
                }
                first.get_or_insert(value);
                previous = Some(value);
                last = Some(value);
                counted += 1;
            }
            if stat.first_row_id != page_first || stat.last_row_id != page_last {
                return Err(MongrelError::InvalidArgument(
                    "sorted run row-id page bounds are stale".into(),
                ));
            }
            if stat.null_count != computed.null_count
                || stat.min != computed.min
                || stat.max != computed.max
            {
                return Err(MongrelError::InvalidArgument(
                    "sorted run page statistics differ from decoded values".into(),
                ));
            }
            row_bounds.push((page_first, page_last));
        }
        if counted != self.header.row_count
            || first.unwrap_or(0) != self.header.min_row_id
            || last.unwrap_or(0) != self.header.max_row_id
        {
            return Err(MongrelError::InvalidArgument(
                "sorted run header row bounds differ from its pages".into(),
            ));
        }

        // 2. Validate column directory metadata up front before decoding pages.
        let dir_snapshot = self.dir.clone();
        for column in dir_snapshot.iter() {
            if !columns.insert(column.column_id) {
                return Err(MongrelError::InvalidArgument(format!(
                    "sorted run contains duplicate column {}",
                    column.column_id
                )));
            }
            if column.page_stats.len() != expected_rows.len()
                || column
                    .page_stats
                    .iter()
                    .zip(&expected_rows)
                    .any(|(stat, &expected)| stat.row_count != expected)
            {
                return Err(MongrelError::InvalidArgument(
                    "sorted run columns have inconsistent page row counts".into(),
                ));
            }
            let ty = self.resolve_type(column.column_id);
            if column.type_id_tag != type_tag(&ty)
                || column.encoding > Encoding::Zstd as u8
                || (!is_system_column_id(column.column_id)
                    && self
                        .schema
                        .columns
                        .iter()
                        .all(|item| item.id != column.column_id))
            {
                return Err(MongrelError::InvalidArgument(
                    "sorted run column type or encoding is invalid".into(),
                ));
            }
        }
        if !columns.contains(&SYS_ROW_ID)
            || !columns.contains(&SYS_EPOCH)
            || !columns.contains(&SYS_DELETED)
            || expected_rows.iter().map(|&r| u64::from(r)).sum::<u64>() != self.header.row_count
        {
            return Err(MongrelError::InvalidArgument(
                "sorted run system columns or row count are invalid".into(),
            ));
        }
        if self.header.schema_id == self.schema.schema_id
            && self
                .schema
                .columns
                .iter()
                .any(|column| !columns.contains(&column.id))
        {
            return Err(MongrelError::InvalidArgument(
                "sorted run is missing a column from its declared schema".into(),
            ));
        }
        let _ = usize::try_from(self.header.row_count).map_err(|_| {
            MongrelError::InvalidArgument("sorted run row count exceeds this platform".into())
        })?;

        // 3. Single-pass decode & validation of SYS_DELETED so user columns can
        //    skip tombstoned rows directly during their own single decode pass.
        let deleted_header = self.find_header(SYS_DELETED)?.clone();
        let mut deleted_pages: Vec<Vec<u8>> = Vec::with_capacity(deleted_header.page_stats.len());
        let mut has_live_rows = false;
        for (page, stat) in deleted_header.page_stats.iter().enumerate() {
            let bytes = self.read_page(SYS_DELETED, page)?;
            if bytes.len() != stat.uncompressed_len as usize {
                return Err(MongrelError::InvalidArgument(
                    "sorted run page length differs from its metadata".into(),
                ));
            }
            let native =
                columnar::decode_page_native(TypeId::Bool, &bytes, stat.row_count as usize)?;
            let (first_row_id, last_row_id) = row_bounds.get(page).copied().ok_or_else(|| {
                MongrelError::InvalidArgument(
                    "sorted run column has more pages than its row-id column".into(),
                )
            })?;
            let expected =
                columnar::page_stat_for(TypeId::Bool, &native, first_row_id, last_row_id);
            if stat.first_row_id != expected.first_row_id
                || stat.last_row_id != expected.last_row_id
                || stat.null_count != expected.null_count
                || stat.min != expected.min
                || stat.max != expected.max
            {
                return Err(MongrelError::InvalidArgument(
                    "sorted run page statistics differ from decoded values".into(),
                ));
            }
            if expected.null_count != 0 {
                return Err(MongrelError::InvalidArgument(
                    "sorted run contains an invalid tombstone marker".into(),
                ));
            }
            let columnar::NativeColumn::Bool { data, .. } = native else {
                return Err(MongrelError::InvalidArgument(
                    "sorted run contains an invalid tombstone marker".into(),
                ));
            };
            if data.contains(&0) {
                has_live_rows = true;
            }
            deleted_pages.push(data);
        }

        // 4. Single-pass decode & validation of SYS_EPOCH.
        let epoch_header = self.find_header(SYS_EPOCH)?.clone();
        for (page, stat) in epoch_header.page_stats.iter().enumerate() {
            let bytes = self.read_page(SYS_EPOCH, page)?;
            if bytes.len() != stat.uncompressed_len as usize {
                return Err(MongrelError::InvalidArgument(
                    "sorted run page length differs from its metadata".into(),
                ));
            }
            let native =
                columnar::decode_page_native(TypeId::Int64, &bytes, stat.row_count as usize)?;
            let (first_row_id, last_row_id) = row_bounds.get(page).copied().ok_or_else(|| {
                MongrelError::InvalidArgument(
                    "sorted run column has more pages than its row-id column".into(),
                )
            })?;
            let expected =
                columnar::page_stat_for(TypeId::Int64, &native, first_row_id, last_row_id);
            if stat.first_row_id != expected.first_row_id
                || stat.last_row_id != expected.last_row_id
                || stat.null_count != expected.null_count
                || stat.min != expected.min
                || stat.max != expected.max
            {
                return Err(MongrelError::InvalidArgument(
                    "sorted run page statistics differ from decoded values".into(),
                ));
            }
            if expected.null_count != 0 {
                return Err(MongrelError::InvalidArgument(
                    "sorted run contains an invalid commit epoch".into(),
                ));
            }
            let columnar::NativeColumn::Int64 { data, .. } = native else {
                return Err(MongrelError::InvalidArgument(
                    "sorted run contains an invalid commit epoch".into(),
                ));
            };
            let is_uniform = self.header.is_uniform_epoch();
            let epoch_created = self.header.epoch_created;
            for &value in &data {
                if value < 0 {
                    return Err(MongrelError::InvalidArgument(
                        "sorted run contains an invalid commit epoch".into(),
                    ));
                }
                let epoch = value as u64;
                if epoch > epoch_created || (is_uniform && epoch != 0) {
                    return Err(MongrelError::InvalidArgument(
                        "sorted run commit epoch exceeds its creation epoch".into(),
                    ));
                }
            }
        }

        // 5. Single-pass page decode, stat verification, and column-level
        //    semantic validation for every remaining column (zero duplicate
        //    page decodes, zero per-row schema cloning, zero Value cloning).
        let schema = self.schema.clone();
        for column in dir_snapshot.iter() {
            if matches!(column.column_id, SYS_ROW_ID | SYS_DELETED | SYS_EPOCH) {
                continue;
            }
            let ty = self.resolve_type(column.column_id);
            let col_def = schema
                .columns
                .iter()
                .find(|item| item.id == column.column_id);
            let representation = col_def.and_then(|c| schema.representation_index_kind(c.id));
            let mut default_validated = false;
            // Footer and content hashes already authenticate these pages.
            // Re-decoding every byte or JSON value on open is what made a
            // cold open grow with payload size. Sparse, MinHash, and FM
            // columns still need the value scan below.
            //
            // A NOT NULL column that actually stores nulls cannot be judged
            // from the page null count. Tombstones leave every user column
            // NULL, and that is not a violation. Fall through to the live-row
            // check, which skips deleted rows. Payload pages with no nulls
            // stay on the fast path.
            let nulls_need_live_check = col_def.is_some_and(|cdef| {
                let nullable = cdef.flags.contains(crate::schema::ColumnFlags::NULLABLE);
                let auto_inc = cdef
                    .flags
                    .contains(crate::schema::ColumnFlags::AUTO_INCREMENT);
                !nullable && !auto_inc && column.page_stats.iter().any(|stat| stat.null_count > 0)
            });
            if matches!(ty, TypeId::Bytes | TypeId::Json)
                && representation.is_none()
                && !nulls_need_live_check
            {
                if self.header.is_encrypted() {
                    // Encrypted runs skip whole-file SHA-256 and rely on
                    // per-page AES-256-GCM AEAD authentication. Stream-verify
                    // every page (AEAD tag, decompression, and uncompressed
                    // length) in bounded per-page memory without materializing
                    // full rows.
                    for (page, stat) in column.page_stats.iter().enumerate() {
                        let bytes = self.read_page(column.column_id, page)?;
                        if bytes.len() != stat.uncompressed_len as usize {
                            return Err(MongrelError::InvalidArgument(
                                "sorted run page length differs from its metadata".into(),
                            ));
                        }
                    }
                }
                continue;
            }
            for (page, stat) in column.page_stats.iter().enumerate() {
                let bytes = self.read_page(column.column_id, page)?;
                if bytes.len() != stat.uncompressed_len as usize {
                    return Err(MongrelError::InvalidArgument(
                        "sorted run page length differs from its metadata".into(),
                    ));
                }
                let (first_row_id, last_row_id) =
                    row_bounds.get(page).copied().ok_or_else(|| {
                        MongrelError::InvalidArgument(
                            "sorted run column has more pages than its row-id column".into(),
                        )
                    })?;
                let deleted = &deleted_pages[page];
                let is_native_ty = matches!(
                    ty,
                    TypeId::Int64
                        | TypeId::TimestampNanos
                        | TypeId::Date64
                        | TypeId::Time64
                        | TypeId::Float64
                        | TypeId::Bool
                        | TypeId::Bytes
                        | TypeId::Json
                        | TypeId::Enum { .. }
                );
                if is_native_ty {
                    let native =
                        columnar::decode_page_native(ty.clone(), &bytes, stat.row_count as usize)?;
                    let expected =
                        columnar::page_stat_for(ty.clone(), &native, first_row_id, last_row_id);
                    if stat.first_row_id != expected.first_row_id
                        || stat.last_row_id != expected.last_row_id
                        || stat.null_count != expected.null_count
                        || stat.min != expected.min
                        || stat.max != expected.max
                    {
                        return Err(MongrelError::InvalidArgument(
                            "sorted run page statistics differ from decoded values".into(),
                        ));
                    }
                    if let Some(cdef) = col_def {
                        Self::validate_native_column_page(
                            &schema,
                            cdef,
                            representation,
                            &native,
                            expected.null_count,
                            deleted,
                            &mut default_validated,
                        )?;
                    }
                } else {
                    let values =
                        columnar::decode_page(ty.clone(), &bytes, stat.row_count as usize)?;
                    let native = columnar::values_to_native(ty.clone(), &values);
                    let expected =
                        columnar::page_stat_for(ty.clone(), &native, first_row_id, last_row_id);
                    if stat.first_row_id != expected.first_row_id
                        || stat.last_row_id != expected.last_row_id
                        || stat.null_count != expected.null_count
                        || stat.min != expected.min
                        || stat.max != expected.max
                    {
                        return Err(MongrelError::InvalidArgument(
                            "sorted run page statistics differ from decoded values".into(),
                        ));
                    }
                    if let Some(cdef) = col_def {
                        for (row_idx, value) in values.iter().enumerate() {
                            if deleted.get(row_idx).copied().unwrap_or(1) != 0 {
                                continue;
                            }
                            schema
                                .validate_single_cell(cdef, representation, value)
                                .map_err(|error| {
                                    MongrelError::InvalidArgument(format!(
                                        "sorted run row violates its schema: {error}"
                                    ))
                                })?;
                        }
                    }
                }
            }
        }

        // 6. Schema-evolved columns absent from older runs: validate once if
        //    the run contains any live (non-deleted) rows.
        if has_live_rows {
            for cdef in &schema.columns {
                if !columns.contains(&cdef.id) {
                    schema
                        .validate_persisted_default_for(cdef)
                        .map_err(|error| {
                            MongrelError::InvalidArgument(format!(
                                "sorted run row violates its schema: {error}"
                            ))
                        })?;
                }
            }
        }
        Ok(())
    }

    fn validate_native_column_page(
        schema: &Schema,
        column: &crate::schema::ColumnDef,
        representation: Option<crate::schema::IndexKind>,
        native: &columnar::NativeColumn,
        page_null_count: u64,
        deleted: &[u8],
        default_validated: &mut bool,
    ) -> Result<()> {
        let nullable = column.flags.contains(crate::schema::ColumnFlags::NULLABLE);
        let auto_inc = column
            .flags
            .contains(crate::schema::ColumnFlags::AUTO_INCREMENT);
        let validity = native.validity();
        let row_count = native.len();

        // 1. NOT NULL / persisted default check on live rows.
        //    Fast path: when page_null_count == 0, every row on the page is non-null.
        if page_null_count > 0 && !nullable && !auto_inc {
            for (row_idx, &is_deleted) in deleted.iter().enumerate().take(row_count) {
                if is_deleted == 0 && !columnar::validity_bit(validity, row_idx) {
                    if !*default_validated {
                        schema
                            .validate_persisted_default_for(column)
                            .map_err(|error| {
                                MongrelError::InvalidArgument(format!(
                                    "sorted run row violates its schema: {error}"
                                ))
                            })?;
                        *default_validated = true;
                    }
                    break;
                }
            }
        }

        // 2. Column-level representation & Enum checks on live non-null values.
        match native {
            columnar::NativeColumn::Bytes {
                offsets,
                values,
                validity,
            } => {
                let check_enum = match &column.ty {
                    TypeId::Enum { variants } => Some(variants),
                    _ => None,
                };
                let check_sparse = matches!(representation, Some(crate::schema::IndexKind::Sparse));
                let check_minhash =
                    matches!(representation, Some(crate::schema::IndexKind::MinHash));
                if check_enum.is_some() || check_sparse || check_minhash {
                    for (row_idx, &is_deleted) in deleted.iter().enumerate().take(row_count) {
                        if is_deleted != 0 || !columnar::validity_bit(validity, row_idx) {
                            continue;
                        }
                        let lo = offsets[row_idx] as usize;
                        let hi = offsets[row_idx + 1] as usize;
                        let slice = &values[lo..hi];
                        if let Some(variants) = check_enum {
                            if !variants.iter().any(|v| v.as_bytes() == slice) {
                                return Err(MongrelError::InvalidArgument(format!(
                                    "sorted run row violates its schema: column '{}' ({}) enum value {:?} is not one of {:?}",
                                    column.name,
                                    column.id,
                                    String::from_utf8_lossy(slice),
                                    variants
                                )));
                            }
                        }
                        if check_sparse {
                            Schema::validate_sparse_bytes_slice(column, slice).map_err(
                                |error| {
                                    MongrelError::InvalidArgument(format!(
                                        "sorted run row violates its schema: {error}"
                                    ))
                                },
                            )?;
                        }
                        if check_minhash {
                            Schema::validate_minhash_bytes_slice(column, slice).map_err(
                                |error| {
                                    MongrelError::InvalidArgument(format!(
                                        "sorted run row violates its schema: {error}"
                                    ))
                                },
                            )?;
                        }
                    }
                }
            }
            _ if matches!(
                representation,
                Some(
                    crate::schema::IndexKind::Sparse
                        | crate::schema::IndexKind::MinHash
                        | crate::schema::IndexKind::FmIndex
                )
            ) =>
            {
                for (row_idx, &is_deleted) in deleted.iter().enumerate().take(row_count) {
                    if is_deleted == 0 && columnar::validity_bit(validity, row_idx) {
                        return Err(MongrelError::InvalidArgument(format!(
                            "sorted run row violates its schema: column '{}' requires bytes or NULL",
                            column.name
                        )));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Overlay the real commit epoch for a uniform-epoch run (see
    /// [`RUN_FLAG_UNIFORM_EPOCH`]). No-op unless the run carries that flag, so it
    /// is always safe for the engine to call with the `RunRef.epoch_created`.
    pub(crate) fn set_uniform_epoch(&mut self, epoch: Epoch) {
        if self.header.is_uniform_epoch() {
            self.epoch_override = Some(epoch);
            // Drop any cached placeholder epoch column so the overlay takes hold.
            self.col_cache.remove(&SYS_EPOCH);
        }
    }

    #[allow(dead_code)] // Epoch-only compatibility wrapper; new callers prefer
                        // `into_visible_version_cursor_at`.
    pub(crate) fn into_visible_version_cursor(
        self,
        snapshot: Epoch,
    ) -> Result<RunVisibleVersionCursor> {
        // Epoch-only compatibility wrapper; new callers should prefer
        // [`Self::into_visible_version_cursor_at`] so HLC authority is honored.
        RunVisibleVersionCursor::new(self, Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::into_visible_version_cursor`]: visibility
    /// is evaluated under [`Snapshot::observes_row`], so an HLC-pinned snapshot
    /// can surface a high-epoch / low-HLC row that an epoch-only pin would hide.
    pub fn into_visible_version_cursor_at(
        self,
        snapshot: Snapshot,
    ) -> Result<RunVisibleVersionCursor> {
        RunVisibleVersionCursor::new(self, snapshot)
    }

    /// Whether this run is "clean" (one version per RowId, no tombstones,
    /// ascending row_ids) — stamped at write time via [`RUN_FLAG_CLEAN`].
    pub fn is_clean(&self) -> bool {
        self.header.is_clean()
    }

    pub fn row_count(&self) -> usize {
        self.header.row_count as usize
    }

    pub(crate) fn clean_contiguous_row_ids(&self) -> bool {
        let n = self.row_count();
        n > 0
            && self.is_clean()
            && self.epoch_override.is_none()
            && self.header.max_row_id >= self.header.min_row_id
            && self
                .header
                .max_row_id
                .checked_sub(self.header.min_row_id)
                .and_then(|span| span.checked_add(1))
                == Some(n as u64)
    }

    pub(crate) fn position_for_row_id_fast(&self, row_id: u64) -> Option<usize> {
        if !self.clean_contiguous_row_ids()
            || row_id < self.header.min_row_id
            || row_id > self.header.max_row_id
        {
            return None;
        }
        Some((row_id - self.header.min_row_id) as usize)
    }

    pub(crate) fn positions_for_row_ids_fast(&self, row_ids: &[u64]) -> Option<Vec<usize>> {
        if !self.clean_contiguous_row_ids() {
            return None;
        }
        let mut positions = Vec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            if let Some(pos) = self.position_for_row_id_fast(row_id) {
                positions.push(pos);
            }
        }
        positions.sort_unstable();
        Some(positions)
    }

    fn resolve_type(&self, column_id: u16) -> TypeId {
        match column_id {
            SYS_ROW_ID | SYS_EPOCH => TypeId::Int64,
            SYS_DELETED => TypeId::Bool,
            SYS_COMMIT_TS => TypeId::Bytes,
            _ => self
                .schema
                .columns
                .iter()
                .find(|c| c.id == column_id)
                .map(|c| c.ty.clone())
                .unwrap_or(TypeId::Bytes),
        }
    }

    /// Optional HLC stamp at row `index` (P0.5-T3). Missing column → `None`.
    fn commit_ts_at(&mut self, index: usize) -> Result<Option<HlcTimestamp>> {
        if !self.has_column(SYS_COMMIT_TS) {
            return Ok(None);
        }
        Ok(decode_commit_ts_value(
            self.column(SYS_COMMIT_TS)?.get(index),
        ))
    }

    fn find_header(&self, column_id: u16) -> Result<&ColumnPageHeader> {
        self.dir
            .iter()
            .find(|h| h.column_id == column_id)
            .ok_or_else(|| MongrelError::ColumnNotFound(format!("column {column_id}")))
    }

    /// Whether `column_id`'s pages are encrypted. Encrypted runs carry no
    /// cleartext per-page min/max (they would leak plaintext values), so the
    /// range resolvers must NOT prune by stats for such columns — a missing
    /// stat there means "hidden", not "all-null". They fall back to decrypting
    /// and scanning every page.
    fn col_encrypted(&self, column_id: u16) -> bool {
        self.dir
            .iter()
            .find(|h| h.column_id == column_id)
            .map(|h| h.flags & ColumnPageHeader::PAGE_ENCRYPTED != 0)
            .unwrap_or(false)
    }

    pub(crate) fn read_page(&self, column_id: u16, page_seq: usize) -> Result<PageBytes<'_>> {
        let (offset, compressed_len, encrypted) = {
            let ch = self.find_header(column_id)?;
            let stat = ch
                .page_stats
                .get(page_seq)
                .ok_or_else(|| MongrelError::InvalidArgument("page seq out of range".into()))?;
            (
                stat.offset,
                stat.compressed_len,
                ch.flags & ColumnPageHeader::PAGE_ENCRYPTED != 0,
            )
        };
        let end = offset
            .checked_add(compressed_len as u64)
            .ok_or_else(|| MongrelError::InvalidArgument("run page offset overflows".into()))?;
        let start = usize::try_from(offset)
            .map_err(|_| MongrelError::InvalidArgument("run page offset is too large".into()))?;
        let end = usize::try_from(end)
            .map_err(|_| MongrelError::InvalidArgument("run page end is too large".into()))?;
        // Shared cache: serve raw on-disk (ciphertext when encrypted) bytes if
        // present. Unencrypted hits return the shared `Bytes` handle directly
        // without copying.
        let key = self.page_cache_key_for_run(column_id, page_seq);
        if let Some(cache) = &self.page_cache {
            if let Some(bytes) = cache.lock(&key).get(
                &key,
                crate::epoch::Snapshot::at(crate::epoch::Epoch(u64::MAX)),
            ) {
                return if encrypted {
                    let plain = decrypt_or_passthrough(
                        self.cipher.as_deref(),
                        self.nonce_prefix,
                        column_id,
                        page_seq,
                        true,
                        &bytes,
                    )?;
                    Ok(PageBytes::Owned(plain.into_owned()))
                } else {
                    Ok(PageBytes::Cached(bytes))
                };
            }
        }
        crate::trace::QueryTrace::record(|trace| {
            trace
                .first_page_miss
                .get_or_insert((self.header.run_id, column_id, page_seq));
        });
        let _ = mongreldb_fault::inject("sorted_run.page_miss");
        if let Some(m) = &self.mmap {
            // Borrow directly from the immutable mapping: zero allocations and
            // zero copies for unencrypted pages, and one fewer copy for
            // encrypted pages (decrypt directly from mapped ciphertext).
            let slice = m.get(start..end).ok_or_else(|| {
                MongrelError::InvalidArgument("run page is outside the mapped file".into())
            })?;
            // Spill raw on-disk bytes (ciphertext when encrypted) into the
            // shared cache only when the entry fits within the shard's budget,
            // avoiding wasted `Bytes` copies and hot-entry eviction storms.
            if let Some(cache) = &self.page_cache {
                let mut guard = cache.lock(&key);
                if (slice.len() as u64) <= guard.capacity_bytes() {
                    guard.insert(crate::page::CachedPage {
                        committed_epoch: crate::epoch::Epoch(self.header.epoch_created),
                        content_hash: key,
                        bytes: bytes::Bytes::copy_from_slice(slice),
                    });
                }
            }
            return match decrypt_or_passthrough(
                self.cipher.as_deref(),
                self.nonce_prefix,
                column_id,
                page_seq,
                encrypted,
                slice,
            )? {
                std::borrow::Cow::Borrowed(s) => Ok(PageBytes::Borrowed(s)),
                std::borrow::Cow::Owned(v) => Ok(PageBytes::Owned(v)),
            };
        }
        let buf = {
            let mut file = self.file.lock();
            file.seek(SeekFrom::Start(offset))?;
            let mut buf = vec![0u8; compressed_len as usize];
            file.read_exact(&mut buf)?;
            buf
        };
        if encrypted {
            if let Some(cache) = &self.page_cache {
                let mut guard = cache.lock(&key);
                if (buf.len() as u64) <= guard.capacity_bytes() {
                    guard.insert(crate::page::CachedPage {
                        committed_epoch: crate::epoch::Epoch(self.header.epoch_created),
                        content_hash: key,
                        bytes: bytes::Bytes::copy_from_slice(&buf),
                    });
                }
            }
            let plain = decrypt_or_passthrough(
                self.cipher.as_deref(),
                self.nonce_prefix,
                column_id,
                page_seq,
                true,
                &buf,
            )?;
            return Ok(PageBytes::Owned(plain.into_owned()));
        }
        if let Some(cache) = &self.page_cache {
            let mut guard = cache.lock(&key);
            if (buf.len() as u64) <= guard.capacity_bytes() {
                // Transfer ownership into `Bytes` without copying.
                let shared = bytes::Bytes::from(buf);
                guard.insert(crate::page::CachedPage {
                    committed_epoch: crate::epoch::Epoch(self.header.epoch_created),
                    content_hash: key,
                    bytes: shared.clone(),
                });
                return Ok(PageBytes::Cached(shared));
            }
        }
        Ok(PageBytes::Owned(buf))
    }

    /// `&self` version of [`Self::read_page`] restricted to the mmap-backed
    /// path, so page bytes can be read concurrently (rayon) without blocking
    /// on contended cache shard locks. Decryption (when enabled) uses the
    /// `Sync` cipher and a deterministic per-page nonce, so it is also
    /// parallel-safe.
    fn read_page_shared(&self, column_id: u16, page_seq: usize) -> Result<PageBytes<'_>> {
        let ch = self.find_header(column_id)?;
        let stat = ch
            .page_stats
            .get(page_seq)
            .ok_or_else(|| MongrelError::InvalidArgument("page seq out of range".into()))?;
        let encrypted = ch.flags & ColumnPageHeader::PAGE_ENCRYPTED != 0;
        // Non-blocking probe of the shared cache: never block the rayon pool on
        // a contended lock. On a hit, avoid the mmap slice + copy entirely.
        let key = self.page_cache_key_for_run(column_id, page_seq);
        if let Some(cache) = &self.page_cache {
            if let Some(guard) = cache.try_lock(&key) {
                if let Some(bytes) = guard.try_get(
                    &key,
                    crate::epoch::Snapshot::at(crate::epoch::Epoch(u64::MAX)),
                ) {
                    return if encrypted {
                        let plain = decrypt_or_passthrough(
                            self.cipher.as_deref(),
                            self.nonce_prefix,
                            column_id,
                            page_seq,
                            true,
                            &bytes,
                        )?;
                        Ok(PageBytes::Owned(plain.into_owned()))
                    } else {
                        Ok(PageBytes::Cached(bytes))
                    };
                }
            }
        }
        let mmap = self.mmap.as_ref().ok_or_else(|| {
            MongrelError::InvalidArgument("parallel page decode requires an mmap-backed run".into())
        })?;
        crate::trace::QueryTrace::record(|trace| {
            trace
                .first_page_miss
                .get_or_insert((self.header.run_id, column_id, page_seq));
        });
        let end = stat
            .offset
            .checked_add(stat.compressed_len as u64)
            .ok_or_else(|| MongrelError::InvalidArgument("run page offset overflows".into()))?;
        let start = usize::try_from(stat.offset)
            .map_err(|_| MongrelError::InvalidArgument("run page offset is too large".into()))?;
        let end = usize::try_from(end)
            .map_err(|_| MongrelError::InvalidArgument("run page end is too large".into()))?;
        let slice = mmap.get(start..end).ok_or_else(|| {
            MongrelError::InvalidArgument("run page is outside the mapped file".into())
        })?;
        // Opportunistic, non-blocking insert: populate the shared cache only
        // when the raw page fits within the shard's budget. Never block the
        // rayon pool and never allocate `Bytes` for oversized pages.
        if let Some(cache) = &self.page_cache {
            if let Some(mut guard) = cache.try_lock(&key) {
                if (slice.len() as u64) <= guard.capacity_bytes() {
                    guard.insert(crate::page::CachedPage {
                        committed_epoch: crate::epoch::Epoch(self.header.epoch_created),
                        content_hash: key,
                        bytes: bytes::Bytes::copy_from_slice(slice),
                    });
                }
            }
        }
        match decrypt_or_passthrough(
            self.cipher.as_deref(),
            self.nonce_prefix,
            column_id,
            page_seq,
            encrypted,
            slice,
        )? {
            std::borrow::Cow::Borrowed(s) => Ok(PageBytes::Borrowed(s)),
            std::borrow::Cow::Owned(v) => Ok(PageBytes::Owned(v)),
        }
    }

    /// Decode (and cache) a full column, concatenating all pages.
    fn column(&mut self, column_id: u16) -> Result<&[Value]> {
        // Uniform-epoch overlay: serve the `_epoch` column as a constant of the
        // real commit epoch instead of the placeholder stored on disk.
        if column_id == SYS_EPOCH {
            if let Some(ov) = self.epoch_override {
                if !self.col_cache.contains_key(&column_id) {
                    let n = self.row_count();
                    self.col_cache
                        .insert(column_id, vec![Value::Int64(ov.0 as i64); n]);
                }
                return Ok(self.col_cache.get(&column_id).unwrap().as_slice());
            }
        }
        if !self.col_cache.contains_key(&column_id) {
            let ty = self.resolve_type(column_id);
            let page_rows: Vec<usize> = {
                let ch = self.find_header(column_id)?;
                ch.page_stats.iter().map(|s| s.row_count as usize).collect()
            };
            let mut decoded: Vec<Value> = Vec::with_capacity(self.row_count());
            for (seq, &pr) in page_rows.iter().enumerate() {
                let page = self.read_page(column_id, seq)?;
                decoded.extend(columnar::decode_page(ty.clone(), &page, pr)?);
            }
            self.col_cache.insert(column_id, decoded);
        }
        Ok(self.col_cache.get(&column_id).unwrap().as_slice())
    }

    /// Owned copy of one decoded column. Callers that only need a single
    /// column (a primary-key probe) use this instead of materializing every
    /// payload column in the run.
    pub(crate) fn column_values(&mut self, column_id: u16) -> Result<Vec<Value>> {
        Ok(self.column(column_id)?.to_vec())
    }

    /// Newest version of `row_id` with `epoch <= snapshot`, including tombstones
    /// (returned as a `Row` with `deleted=true`). `None` if no such version.
    ///
    /// Page-pruned: `SYS_ROW_ID` pages carry exact `first_row_id`/`last_row_id`
    /// bounds (rows are written in ascending `(RowId, Epoch)` order), so this
    /// decodes only the page(s) that can contain `row_id` instead of the whole
    /// column — the old implementation decoded every row's `SYS_ROW_ID` (and
    /// `SYS_EPOCH`) up front, making every single-row point lookup (the common
    /// case for a PK/unique check feeding insert/update/delete) pay a
    /// full-column decode. A row's version group can span at most two adjacent
    /// pages (split at a page boundary mid-group); `candidate_pages` below
    /// collects every page whose bounds include `row_id`, which is normally
    /// one page and two only in that split case.
    pub fn get_version(&mut self, row_id: RowId, snapshot: Epoch) -> Result<Option<(Epoch, Row)>> {
        self.get_version_at(row_id, Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::get_version`]: visibility is resolved
    /// under [`Snapshot::observes_row`], so an HLC-pinned snapshot can return
    /// an HLC-visible winner whose local epoch exceeds the snapshot's. The
    /// winning candidate is selected via [`Snapshot::version_is_newer`].
    ///
    /// Callers must own a real [`Snapshot`] (constructed via
    /// [`Snapshot::at_hlc`], [`Snapshot::unbounded`], or [`Snapshot::at`]).
    /// The legacy [`Self::get_version`] wrapper exists for code paths that
    /// already have an [`Epoch`] only; do not flatten `Snapshot` to its epoch
    /// here — that throws away HLC authority and can hide HLC-visible
    /// winners from product reads.
    pub fn get_version_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
    ) -> Result<Option<(Epoch, Row)>> {
        match self.find_version_page_at(row_id, snapshot)? {
            None => Ok(None),
            Some((epoch, _commit_ts, seq, local_index)) => Ok(Some((
                Epoch(epoch),
                self.materialize_in_page(seq, local_index)?,
            ))),
        }
    }

    /// Projection-aware counterpart of [`Self::get_version_at`] that decodes
    /// only the requested user `columns` (or all schema columns when `None`).
    pub(crate) fn get_version_columns_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
        columns: Option<&[u16]>,
    ) -> Result<Option<(Epoch, Row)>> {
        match self.find_version_page_at(row_id, snapshot)? {
            None => Ok(None),
            Some((epoch, _commit_ts, seq, local_index)) => Ok(Some((
                Epoch(epoch),
                self.materialize_columns_in_page(seq, local_index, columns)?,
            ))),
        }
    }

    /// Projection-aware counterpart of [`Self::get_version_stamp_at`].
    pub(crate) fn get_version_stamp_columns_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
        columns: Option<&[u16]>,
    ) -> Result<Option<(VersionStamp, Row)>> {
        match self.find_version_page_at(row_id, snapshot)? {
            None => Ok(None),
            Some((epoch, commit_ts, seq, local_index)) => Ok(Some((
                VersionStamp {
                    epoch: Epoch(epoch),
                    commit_ts,
                },
                self.materialize_columns_in_page(seq, local_index, columns)?,
            ))),
        }
    }

    /// Full-Snapshot variant of [`Self::get_version_at`] that preserves
    /// `commit_ts` in the return so cross-run folds can compare candidates
    /// under HLC authority (REM-001). Visibility has already been applied by
    /// [`Snapshot::observes_row`] during the page-pruned search; the returned
    /// `stamp` is only meant for recency selection.
    /// Visit every stored version of `row_id`, including tombstones.
    pub(crate) fn visit_versions(
        &mut self,
        row_id: RowId,
        mut visit: impl FnMut(Row) -> Result<()>,
    ) -> Result<()> {
        let n = self.row_count();
        if n == 0 {
            return Ok(());
        }
        let target = row_id.0 as i64;
        let ch = self.find_header(SYS_ROW_ID)?;
        let candidate_pages: Vec<usize> = ch
            .page_stats
            .iter()
            .enumerate()
            .filter_map(|(seq, s)| {
                (s.first_row_id <= row_id.0 && row_id.0 <= s.last_row_id).then_some(seq)
            })
            .collect();
        let ty = self.resolve_type(SYS_ROW_ID);
        for seq in candidate_pages {
            let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[seq].row_count as usize;
            let row_id_col =
                self.decode_page_native_cached(ty.clone(), SYS_ROW_ID, seq, page_rows)?;
            let row_ids = match row_id_col.as_ref() {
                columnar::NativeColumn::Int64 { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys row_id not int64".into())),
            };
            for (local, &rid) in row_ids.iter().enumerate() {
                if rid == target {
                    visit(self.materialize_in_page(seq, local)?)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn get_version_stamp_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
    ) -> Result<Option<(VersionStamp, Row)>> {
        match self.find_version_page_at(row_id, snapshot)? {
            None => Ok(None),
            Some((epoch, commit_ts, seq, local_index)) => Ok(Some((
                VersionStamp {
                    epoch: Epoch(epoch),
                    commit_ts,
                },
                self.materialize_in_page(seq, local_index)?,
            ))),
        }
    }

    /// Page-pruned search for the newest version of `row_id` with `epoch <=
    /// snapshot`: `(epoch, page_seq, local_index)`, or `None` if no such
    /// version exists in this run. Factored out of [`Self::get_version`] so
    /// [`Self::get_version_column`] can reuse the exact same page-finding
    /// logic without re-deriving it.
    #[allow(dead_code)] // Epoch-only wrapper kept for compatibility.
    fn find_version_page(
        &mut self,
        row_id: RowId,
        snapshot: Epoch,
    ) -> Result<Option<FoundVersionPage>> {
        self.find_version_page_at(row_id, Snapshot::at(snapshot))
    }

    /// Full-Snapshot counterpart of [`Self::find_version_page`]: pre-loads the
    /// per-row HLC stamps (when present) so version selection can use
    /// [`Snapshot::observes_row`] and [`Snapshot::version_is_newer`]. HLC
    /// authority is only consulted when the snapshot has a non-ZERO
    /// `commit_ts`; otherwise the legacy epoch rule applies.
    ///
    /// Returns `(epoch, commit_ts, page_seq, local_index)` — REM-001 keeps the
    /// `commit_ts` in the return so metadata-preserving callers (e.g. the
    /// columnar visibility gather) can compare candidates by full version
    /// stamp without re-decoding SYS_COMMIT_TS.
    pub(crate) fn find_version_page_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
    ) -> Result<Option<FoundVersionPage>> {
        let n = self.row_count();
        if n == 0 {
            return Ok(None);
        }
        let target = row_id.0 as i64;
        let ch = self.find_header(SYS_ROW_ID)?;
        // `page_stats` are ordered by ascending `(RowId, Epoch)` so `last_row_id`
        // is monotonically non-decreasing across pages. Binary-search the first
        // page whose `last_row_id >= row_id` and collect every overlapping page
        // (multiple versions of one RowId can span adjacent page boundaries).
        let first_seq = ch.page_stats.partition_point(|s| s.last_row_id < row_id.0);
        let mut candidate_pages: Vec<usize> = Vec::new();
        for (seq, s) in ch.page_stats.iter().enumerate().skip(first_seq) {
            if s.first_row_id > row_id.0 {
                break;
            }
            if s.first_row_id <= row_id.0 && row_id.0 <= s.last_row_id {
                candidate_pages.push(seq);
            }
        }
        if candidate_pages.is_empty() {
            return Ok(None);
        }
        let ty = self.resolve_type(SYS_ROW_ID);
        let has_commit_ts_col = self.has_column(SYS_COMMIT_TS);
        // Best version chosen with (epoch, hlc) snapshot-aware semantics.
        // We track the candidate's epoch + (optional) HLC so the
        // `version_is_newer` comparator can use both; exact-stamp ties are
        // resolved to the later physical write (`epoch::version_supersedes`)
        // because the page holds versions in write order.
        let mut best: Option<(u64, Option<HlcTimestamp>, usize, usize)> = None; // (epoch, commit_ts, page_seq, local index)
        for seq in candidate_pages {
            let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[seq].row_count as usize;
            let row_id_col =
                self.decode_page_native_cached(ty.clone(), SYS_ROW_ID, seq, page_rows)?;
            let row_ids = match row_id_col.as_ref() {
                columnar::NativeColumn::Int64 { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys row_id not int64".into())),
            };
            let local = match row_ids.binary_search(&target) {
                Ok(i) => i,
                Err(_) => continue,
            };
            let epoch_ty = self.resolve_type(SYS_EPOCH);
            let epoch_col = self.decode_page_native_cached(epoch_ty, SYS_EPOCH, seq, page_rows)?;
            let epochs = match epoch_col.as_ref() {
                columnar::NativeColumn::Int64 { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys epoch not int64".into())),
            };
            // `local` is one match; the row-id's full version group is the
            // contiguous run of equal row-ids around it within this page.
            let mut lo = local;
            while lo > 0 && row_ids[lo - 1] == target {
                lo -= 1;
            }
            let mut hi = local;
            while hi + 1 < row_ids.len() && row_ids[hi + 1] == target {
                hi += 1;
            }
            // Optionally decode SYS_COMMIT_TS for this page (P0.5-T3). The
            // decode is amortized across the whole group loop, and skipped
            // entirely for runs that don't carry the column.
            let commit_ts_native = if has_commit_ts_col {
                Some(self.decode_page_native_cached(
                    TypeId::Bytes,
                    SYS_COMMIT_TS,
                    seq,
                    page_rows,
                )?)
            } else {
                None
            };
            for (i, &epoch_val) in epochs[lo..=hi].iter().enumerate() {
                let epoch = self
                    .epoch_override
                    .map(|epoch| epoch.0)
                    .unwrap_or(epoch_val as u64);
                let commit_ts = commit_ts_native
                    .as_ref()
                    .and_then(|col| decode_commit_ts_value(col.value_at(lo + i).as_ref()));
                // `observes_row` is the HLC-aware predicate: when the snapshot
                // is HLC-pinned, an HLC-stamped candidate whose HLC is within
                // the snapshot wins regardless of its local epoch.
                if !snapshot.observes_row(Epoch(epoch), commit_ts) {
                    continue;
                }
                // The group is in physical write order, so on an exact stamp
                // tie the later entry — the tombstone of a same-span
                // create+delete — supersedes (`epoch::version_supersedes`).
                let candidate = (epoch, commit_ts, seq, lo + i);
                let is_newer = best.as_ref().is_none_or(|cur| {
                    crate::epoch::version_supersedes(
                        Epoch(candidate.0),
                        candidate.1,
                        Epoch(cur.0),
                        cur.1,
                    )
                });
                if is_newer {
                    best = Some(candidate);
                }
            }
        }
        Ok(best)
    }

    /// Like [`Self::get_version`], but decodes only `column_id` (plus the
    /// `SYS_DELETED` flag) instead of materializing every schema column via
    /// [`Self::materialize_in_page`]. For a wide schema this avoids paying to
    /// decode every other column's page just to read one value and throw the
    /// rest away — e.g. `Table::remove_hot_for_row`'s PK-only lookup, which
    /// used to pull the whole row (every column, every page) just for the
    /// primary key.
    pub fn get_version_column(
        &mut self,
        row_id: RowId,
        snapshot: Epoch,
        column_id: u16,
    ) -> Result<Option<(Epoch, bool, Option<Value>)>> {
        self.get_version_column_at(row_id, Snapshot::at(snapshot), column_id)
    }

    /// Full-Snapshot variant of [`Self::get_version_column`].
    pub fn get_version_column_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
        column_id: u16,
    ) -> Result<Option<(Epoch, bool, Option<Value>)>> {
        let Some((epoch, _commit_ts, seq, local_index)) =
            self.find_version_page_at(row_id, snapshot)?
        else {
            return Ok(None);
        };
        let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[seq].row_count as usize;
        let native_at = |slf: &mut Self, cid: u16| -> Result<Option<Value>> {
            if !slf.dir.iter().any(|h| h.column_id == cid) {
                return Ok(None);
            }
            let ty = slf.resolve_type(cid);
            if !matches!(
                ty,
                TypeId::Bool
                    | TypeId::Int64
                    | TypeId::TimestampNanos
                    | TypeId::Date64
                    | TypeId::Time64
                    | TypeId::Float64
                    | TypeId::Bytes
            ) {
                return slf.decode_non_native_in_page(ty, cid, seq, page_rows, local_index);
            }
            Ok(slf
                .decode_page_native_cached(ty, cid, seq, page_rows)?
                .value_at(local_index))
        };
        let deleted = matches!(native_at(self, SYS_DELETED)?, Some(Value::Bool(true)));
        let value = native_at(self, column_id)?;
        Ok(Some((Epoch(epoch), deleted, value)))
    }

    /// Metadata-preserving counterpart of [`Self::get_version_column_at`]
    /// (REM-001). Returns `commit_ts` so the caller can compare candidates
    /// across runs with [`VersionStamp::is_newer_than`] instead of falling
    /// back to epoch-only ordering.
    pub(crate) fn get_version_column_full_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
        column_id: u16,
    ) -> Result<Option<VersionedColumnValue>> {
        let Some((epoch, commit_ts, seq, local_index)) =
            self.find_version_page_at(row_id, snapshot)?
        else {
            return Ok(None);
        };
        let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[seq].row_count as usize;
        let native_at = |slf: &mut Self, cid: u16| -> Result<Option<Value>> {
            if !slf.dir.iter().any(|h| h.column_id == cid) {
                return Ok(None);
            }
            let ty = slf.resolve_type(cid);
            if !matches!(
                ty,
                TypeId::Bool
                    | TypeId::Int64
                    | TypeId::TimestampNanos
                    | TypeId::Date64
                    | TypeId::Time64
                    | TypeId::Float64
                    | TypeId::Bytes
            ) {
                return slf.decode_non_native_in_page(ty, cid, seq, page_rows, local_index);
            }
            Ok(slf
                .decode_page_native_cached(ty, cid, seq, page_rows)?
                .value_at(local_index))
        };
        let deleted = matches!(native_at(self, SYS_DELETED)?, Some(Value::Bool(true)));
        let value = native_at(self, column_id)?;
        Ok(Some(VersionedColumnValue {
            stamp: VersionStamp {
                epoch: Epoch(epoch),
                commit_ts,
            },
            deleted,
            value,
        }))
    }

    /// Newest version epoch and tombstone flag without decoding a user column.
    pub fn get_version_visibility(
        &mut self,
        row_id: RowId,
        snapshot: Epoch,
    ) -> Result<Option<(Epoch, bool)>> {
        self.get_version_visibility_at(row_id, Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::get_version_visibility`].
    pub fn get_version_visibility_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
    ) -> Result<Option<(Epoch, bool)>> {
        let Some((epoch, _commit_ts, seq, local_index)) =
            self.find_version_page_at(row_id, snapshot)?
        else {
            return Ok(None);
        };
        let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[seq].row_count as usize;
        let deleted_col = self.decode_page_native_cached(
            self.resolve_type(SYS_DELETED),
            SYS_DELETED,
            seq,
            page_rows,
        )?;
        let deleted = match deleted_col.as_ref() {
            columnar::NativeColumn::Bool { data, .. } => data[local_index] != 0,
            _ => return Err(MongrelError::InvalidArgument("sys deleted not bool".into())),
        };
        Ok(Some((Epoch(epoch), deleted)))
    }

    /// Resolve a row's snapshot-visible version stamp, tombstone flag, and
    /// physical `(page_seq, local_index)` inside this run so subsequent column
    /// gathers (TTL, RLS, rerank, projection) read directly without re-finding
    /// the version page.
    pub(crate) fn resolve_visible_position_at(
        &mut self,
        row_id: RowId,
        snapshot: Snapshot,
    ) -> Result<Option<ResolvedRunVersion>> {
        let Some((epoch, commit_ts, page_seq, local_index)) =
            self.find_version_page_at(row_id, snapshot)?
        else {
            return Ok(None);
        };
        let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[page_seq].row_count as usize;
        let deleted_col = self.decode_page_native_cached(
            self.resolve_type(SYS_DELETED),
            SYS_DELETED,
            page_seq,
            page_rows,
        )?;
        let deleted = match deleted_col.as_ref() {
            columnar::NativeColumn::Bool { data, .. } => data[local_index] != 0,
            _ => return Err(MongrelError::InvalidArgument("sys deleted not bool".into())),
        };
        Ok(Some(ResolvedRunVersion {
            stamp: VersionStamp {
                epoch: Epoch(epoch),
                commit_ts,
            },
            deleted,
            page_seq,
            local_index,
        }))
    }

    /// Read a single column value at an already-resolved `(page_seq, local_index)`.
    /// Returns `Ok(None)` if `column_id` is absent from this run (schema evolution).
    pub(crate) fn value_at_page_position(
        &mut self,
        column_id: u16,
        page_seq: usize,
        local_index: usize,
    ) -> Result<Option<Value>> {
        if !self.dir.iter().any(|h| h.column_id == column_id) {
            return Ok(None);
        }
        let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[page_seq].row_count as usize;
        let ty = self.resolve_type(column_id);
        if !matches!(
            ty,
            TypeId::Bool
                | TypeId::Int64
                | TypeId::TimestampNanos
                | TypeId::Date64
                | TypeId::Time64
                | TypeId::Float64
                | TypeId::Bytes
        ) {
            return self.decode_non_native_in_page(ty, column_id, page_seq, page_rows, local_index);
        }
        Ok(self
            .decode_page_native_cached(ty, column_id, page_seq, page_rows)?
            .value_at(local_index))
    }

    /// Gather values for `local_indices` within a single `(column_id, page_seq)`
    /// decoding the page at most once. Returns `None` entries when `column_id` is
    /// absent from this run (schema evolution).
    pub(crate) fn gather_page_positions(
        &mut self,
        column_id: u16,
        page_seq: usize,
        local_indices: &[usize],
    ) -> Result<Vec<Option<Value>>> {
        if local_indices.is_empty() {
            return Ok(Vec::new());
        }
        if !self.dir.iter().any(|h| h.column_id == column_id) {
            return Ok(vec![None; local_indices.len()]);
        }
        let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[page_seq].row_count as usize;
        let ty = self.resolve_type(column_id);
        if matches!(
            ty,
            TypeId::Bool
                | TypeId::Int64
                | TypeId::TimestampNanos
                | TypeId::Date64
                | TypeId::Time64
                | TypeId::Float64
                | TypeId::Bytes
        ) {
            let native = self.decode_page_native_cached(ty, column_id, page_seq, page_rows)?;
            let mut out = Vec::with_capacity(local_indices.len());
            for &idx in local_indices {
                out.push(native.value_at(idx));
            }
            return Ok(out);
        }
        if let TypeId::Embedding { dim } = ty {
            // Zero-copy direct mmap path for unencrypted ALGO_PLAIN embedding
            // pages: reads only the requested row vectors directly from the
            // mapped file without copying, decompressing, or polluting caches.
            if let Some(mmap) = &self.mmap {
                let ch = self.find_header(column_id)?;
                if ch.flags & ColumnPageHeader::PAGE_ENCRYPTED == 0 {
                    if let Some(stat) = ch.page_stats.get(page_seq) {
                        if let Some(end_u64) = stat.offset.checked_add(stat.compressed_len as u64) {
                            if let (Ok(start), Ok(end)) =
                                (usize::try_from(stat.offset), usize::try_from(end_u64))
                            {
                                if let Some(page_slice) = mmap.get(start..end) {
                                    if page_slice.first().copied() == Some(columnar::ALGO_PLAIN) {
                                        let raw = &page_slice[1..];
                                        if columnar::validate_plain_embedding_raw(
                                            dim, raw, page_rows,
                                        )? {
                                            return Ok(local_indices
                                                .iter()
                                                .map(|&idx| {
                                                    columnar::decode_embedding_from_raw(
                                                        raw, page_rows, dim, idx,
                                                    )
                                                })
                                                .collect());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let key = self.page_cache_key_for_run(column_id, page_seq);
            let raw_opt = if let (Some(cache), Some(inflight)) = (
                self.embedding_pages.clone(),
                self.embedding_inflight.clone(),
            ) {
                let (val, coalesced) = inflight.get_or_try_init::<MongrelError>(
                    key,
                    None,
                    || cache.lock(&key).get(&key, Snapshot::unbounded()),
                    || cache.lock(&key).peek(&key, Snapshot::unbounded()),
                    || {
                        crate::catalog::inject_hook("page.singleflight.leader_entered")?;
                        let page = self.read_page(column_id, page_seq)?;
                        let Some(raw) =
                            columnar::decompress_plain_embedding_page(dim, &page, page_rows)?
                        else {
                            return Ok(None);
                        };
                        let raw = bytes::Bytes::from(raw);
                        cache.lock(&key).insert(crate::page::CachedPage {
                            content_hash: key,
                            committed_epoch: Epoch(0),
                            bytes: raw.clone(),
                        });
                        Ok(Some(raw))
                    },
                )?;
                if coalesced {
                    crate::trace::QueryTrace::record(|trace| {
                        trace.singleflight_coalesced_decodes =
                            trace.singleflight_coalesced_decodes.saturating_add(1);
                    });
                }
                val
            } else if let Some(cache) = self.embedding_pages.clone() {
                if let Some(hit) = cache.lock(&key).get(&key, Snapshot::unbounded()) {
                    Some(hit)
                } else {
                    let page = self.read_page(column_id, page_seq)?;
                    let raw = columnar::decompress_plain_embedding_page(dim, &page, page_rows)?
                        .map(bytes::Bytes::from);
                    if let Some(ref b) = raw {
                        cache.lock(&key).insert(crate::page::CachedPage {
                            content_hash: key,
                            committed_epoch: Epoch(0),
                            bytes: b.clone(),
                        });
                    }
                    raw
                }
            } else {
                let page = self.read_page(column_id, page_seq)?;
                columnar::decompress_plain_embedding_page(dim, &page, page_rows)?
                    .map(bytes::Bytes::from)
            };
            let Some(raw) = raw_opt else {
                let page = self.read_page(column_id, page_seq)?;
                let decoded = columnar::decode_page(ty, &page, page_rows)?;
                return Ok(local_indices
                    .iter()
                    .map(|&idx| decoded.get(idx).cloned())
                    .collect());
            };
            return Ok(local_indices
                .iter()
                .map(|&idx| columnar::decode_embedding_from_raw(&raw, page_rows, dim, idx))
                .collect());
        }
        let page = self.read_page(column_id, page_seq)?;
        let decoded = columnar::decode_page(ty, &page, page_rows)?;
        Ok(local_indices
            .iter()
            .map(|&idx| decoded.get(idx).cloned())
            .collect())
    }

    fn decode_non_native_in_page(
        &mut self,
        ty: TypeId,
        column_id: u16,
        seq: usize,
        page_rows: usize,
        local_index: usize,
    ) -> Result<Option<Value>> {
        if matches!(ty, TypeId::Embedding { .. }) {
            return Ok(self
                .gather_page_positions(column_id, seq, &[local_index])?
                .pop()
                .flatten());
        }
        let page = self.read_page(column_id, seq)?;
        Ok(columnar::decode_page(ty, &page, page_rows)?
            .into_iter()
            .nth(local_index))
    }

    /// Build a `Row` from page `seq`'s data at `local_index`, decoding only
    /// that one page per column instead of [`Self::materialize`]'s whole-column
    /// `Vec<Value>` decode — used by [`Self::get_version`], which already knows
    /// the exact page from its page-pruned search. Only for scalar types with a
    /// [`columnar::NativeColumn`] representation; any other column (e.g. a
    /// fixed-size `Embedding`, which `NativeColumn` has no variant for) falls
    /// back to the whole-column path for that column specifically, so this is
    /// never wrong, only sometimes not faster.
    fn materialize_in_page(&mut self, seq: usize, local_index: usize) -> Result<Row> {
        self.materialize_columns_in_page(seq, local_index, None)
    }

    fn materialize_columns_in_page(
        &mut self,
        seq: usize,
        local_index: usize,
        selected_columns: Option<&[u16]>,
    ) -> Result<Row> {
        let page_rows = self.find_header(SYS_ROW_ID)?.page_stats[seq].row_count as usize;
        let native_at = |slf: &mut Self, column_id: u16| -> Result<Option<Value>> {
            // Absent column (schema evolution: added after this run was
            // written) reads as null, matching `materialize`'s own guard.
            if !slf.dir.iter().any(|h| h.column_id == column_id) {
                return Ok(None);
            }
            let ty = slf.resolve_type(column_id);
            if !matches!(
                ty,
                TypeId::Bool
                    | TypeId::Int64
                    | TypeId::TimestampNanos
                    | TypeId::Date64
                    | TypeId::Time64
                    | TypeId::Float64
                    | TypeId::Bytes
            ) {
                // Not a 1:1 NativeColumn scalar (e.g. Embedding, Decimal128,
                // Uuid, Json, Enum) — decode only page `seq` (and only row
                // `local_index` for plain Embedding pages).
                return slf.decode_non_native_in_page(ty, column_id, seq, page_rows, local_index);
            }
            Ok(slf
                .decode_page_native_cached(ty, column_id, seq, page_rows)?
                .value_at(local_index))
        };
        let row_id = RowId(match native_at(self, SYS_ROW_ID)? {
            Some(Value::Int64(x)) => x as u64,
            _ => 0,
        });
        let committed_epoch = if let Some(epoch) = self.epoch_override {
            epoch
        } else {
            Epoch(match native_at(self, SYS_EPOCH)? {
                Some(Value::Int64(x)) => x as u64,
                _ => 0,
            })
        };
        let deleted = matches!(native_at(self, SYS_DELETED)?, Some(Value::Bool(true)));
        let commit_ts = if self.has_column(SYS_COMMIT_TS) {
            decode_commit_ts_value(native_at(self, SYS_COMMIT_TS)?.as_ref())
        } else {
            None
        };
        let col_ids: Vec<u16> = match selected_columns {
            Some(cols) => cols
                .iter()
                .copied()
                .filter(|id| self.schema.columns.iter().any(|c| c.id == *id))
                .collect(),
            None => self.schema.columns.iter().map(|c| c.id).collect(),
        };
        let mut columns = HashMap::with_capacity(col_ids.len());
        for id in col_ids {
            columns.insert(id, native_at(self, id)?.unwrap_or(Value::Null));
        }
        Ok(Row {
            row_id,
            committed_epoch,
            columns,
            deleted,
            commit_ts,
        })
    }

    /// Every row in the run (all versions), in `(RowId, Epoch)` order. Used by
    /// compaction, which must see every version to apply snapshot retention.
    pub fn all_rows(&mut self) -> Result<Vec<Row>> {
        crate::trace::QueryTrace::record(|trace| trace.row_materialized = true);
        let n = self.row_count();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(self.materialize(i)?);
        }
        Ok(out)
    }

    /// Visit every version in the run, exposing only the system columns
    /// (`SYS_ROW_ID`, `SYS_EPOCH`, `SYS_DELETED`, `SYS_COMMIT_TS`) without
    /// materializing any user column. Used by the run-lookup directory
    /// rebuild path so a checkpoint rebuild never pays to decode user data
    /// pages (spec §8.4 step 4). The visitor returns `Ok(())` to continue or
    /// any other `Result` to short-circuit.
    pub fn for_each_system<F>(&mut self, mut visit: F) -> Result<()>
    where
        F: FnMut(RowId, Epoch, Option<HlcTimestamp>, bool) -> Result<()>,
    {
        // Cache the system columns once so the visitor can fire without
        // re-decoding every page. A run with 256M rows still pays the
        // page-decoding cost, but no user-column decode is ever performed.
        let row_ids = self.column(SYS_ROW_ID)?.to_vec();
        let epochs = self.column(SYS_EPOCH)?.to_vec();
        let deleted = self.column(SYS_DELETED)?.to_vec();
        let has_commit_ts = self.has_column(SYS_COMMIT_TS);
        let commit_ts: Vec<Option<HlcTimestamp>> = if has_commit_ts {
            let col = self.column(SYS_COMMIT_TS)?;
            let mut out = Vec::with_capacity(col.len());
            for v in col {
                out.push(decode_commit_ts_value(Some(v)));
            }
            out
        } else {
            Vec::new()
        };
        debug_assert_eq!(row_ids.len(), epochs.len());
        debug_assert_eq!(row_ids.len(), deleted.len());
        for (i, rid_val) in row_ids.iter().enumerate() {
            let rid = match rid_val {
                Value::Int64(n) => RowId(*n as u64),
                _ => continue,
            };
            let epoch = match epochs[i] {
                Value::Int64(n) => Epoch(n as u64),
                _ => Epoch(0),
            };
            let ts = commit_ts.get(i).copied().flatten();
            let del = match deleted[i] {
                Value::Bool(b) => b,
                _ => false,
            };
            visit(rid, epoch, ts, del)?;
        }
        Ok(())
    }

    /// Stream every stored version's system metadata (`global_row_idx`, `row_id`,
    /// `epoch`, `commit_ts`, `deleted`) page-by-page without populating or
    /// cloning full-column `Vec<Value>` caches. Returning `Ok(false)` from
    /// `visit` stops early immediately.
    pub(crate) fn for_each_system_streaming<F>(&mut self, mut visit: F) -> Result<()>
    where
        F: FnMut(usize, RowId, Epoch, Option<HlcTimestamp>, bool) -> Result<bool>,
    {
        let page_row_counts = self.page_row_counts(SYS_ROW_ID)?;
        let has_commit_ts = self.has_column(SYS_COMMIT_TS);
        let mut global_idx = 0usize;
        for (page_seq, rows) in page_row_counts.into_iter().enumerate() {
            if rows == 0 {
                continue;
            }
            let row_ids = match columnar::decode_page_native(
                TypeId::Int64,
                &self.read_page(SYS_ROW_ID, page_seq)?,
                rows,
            )? {
                columnar::NativeColumn::Int64 { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys row_id not int64".into())),
            };
            let epochs = if let Some(ov) = self.epoch_override {
                vec![ov.0 as i64; rows]
            } else {
                match columnar::decode_page_native(
                    TypeId::Int64,
                    &self.read_page(SYS_EPOCH, page_seq)?,
                    rows,
                )? {
                    columnar::NativeColumn::Int64 { data, .. } => data,
                    _ => return Err(MongrelError::InvalidArgument("sys epoch not int64".into())),
                }
            };
            let deleted = match columnar::decode_page_native(
                TypeId::Bool,
                &self.read_page(SYS_DELETED, page_seq)?,
                rows,
            )? {
                columnar::NativeColumn::Bool { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys deleted not bool".into())),
            };
            let commit_ts_col = if has_commit_ts {
                Some(columnar::decode_page_native(
                    TypeId::Bytes,
                    &self.read_page(SYS_COMMIT_TS, page_seq)?,
                    rows,
                )?)
            } else {
                None
            };
            for local in 0..rows {
                let rid = RowId(row_ids[local] as u64);
                let epoch = Epoch(epochs[local] as u64);
                let del = deleted[local] != 0;
                let ts = commit_ts_col
                    .as_ref()
                    .and_then(|col| decode_commit_ts_value(col.value_at(local).as_ref()));
                let keep_going = visit(global_idx, rid, epoch, ts, del)?;
                global_idx += 1;
                if !keep_going {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Every version with cooperative cancellation and a hard row bound.
    pub fn all_rows_controlled(
        &mut self,
        control: &crate::ExecutionControl,
        max_rows: usize,
    ) -> Result<Vec<Row>> {
        let n = self.row_count();
        if n > max_rows {
            return Err(MongrelError::ResourceLimitExceeded {
                resource: "controlled run row materialization",
                requested: n,
                limit: max_rows,
            });
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i % 256 == 0 {
                control.checkpoint()?;
            }
            out.push(self.materialize(i)?);
        }
        control.checkpoint()?;
        Ok(out)
    }

    /// Indices of the newest non-deleted version per `RowId` visible at
    /// `snapshot`, ascending. This is the columnar scan primitive: compute the
    /// visible set once (one pass over the row-id/epoch/deleted columns), then
    /// [`Self::gather_column`] each user column at these indices — no per-row
    /// `HashMap`/`Row` materialization.
    pub fn visible_indices(&mut self, snapshot: Epoch) -> Result<Vec<usize>> {
        self.visible_indices_at(Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::visible_indices`]: visibility uses
    /// [`Snapshot::observes_row`] and `version_is_newer` so an HLC-pinned
    /// snapshot returns the HLC-visible winner.
    pub fn visible_indices_at(&mut self, snapshot: Snapshot) -> Result<Vec<usize>> {
        let n = self.row_count();
        if n == 0 {
            return Ok(Vec::new());
        }
        let row_ids = self.column(SYS_ROW_ID)?.to_vec();
        let epochs = self.column(SYS_EPOCH)?.to_vec();
        let deleted = self.column(SYS_DELETED)?.to_vec();
        let commit_ts_native = if self.has_column(SYS_COMMIT_TS) {
            Some(self.column(SYS_COMMIT_TS)?.to_vec())
        } else {
            None
        };
        let mut best: HashMap<u64, (u64, Option<HlcTimestamp>, usize)> = HashMap::new();
        for i in 0..n {
            let rid = int_at(&row_ids, i);
            let e = int_at(&epochs, i);
            let commit_ts = commit_ts_native
                .as_ref()
                .and_then(|vals| decode_commit_ts_value(vals.get(i)));
            if !snapshot.observes_row(Epoch(e), commit_ts) {
                continue;
            }
            best.entry(rid)
                .and_modify(|(be, bts, bi)| {
                    if crate::epoch::version_supersedes(Epoch(e), commit_ts, Epoch(*be), *bts) {
                        *be = e;
                        *bts = commit_ts;
                        *bi = i;
                    }
                })
                .or_insert((e, commit_ts, i));
        }
        let mut idxs: Vec<usize> = best.into_values().map(|(_, _, i)| i).collect();
        idxs.retain(|&i| !bool_at(&deleted, i));
        idxs.sort_unstable();
        Ok(idxs)
    }

    /// Gather `column_id`'s values at the given indices (column cached). Used
    /// with [`Self::visible_indices`] for vectorized scans. A column absent from
    /// this run (e.g. added via schema evolution after the run was written)
    /// yields all-nulls.
    pub fn gather_column(&mut self, column_id: u16, indices: &[usize]) -> Result<Vec<Value>> {
        if !self.dir.iter().any(|h| h.column_id == column_id) {
            return Ok(vec![Value::Null; indices.len()]);
        }
        let col = self.column(column_id)?;
        Ok(indices
            .iter()
            .map(|&i| col.get(i).cloned().unwrap_or(Value::Null))
            .collect())
    }

    /// Decode a column straight to a typed [`NativeColumn`] (no `Value`),
    /// concatenating all pages. A column absent from this run (schema evolution)
    /// yields an all-null column. Pages are decoded in parallel (rayon) when the
    /// run is mmap-backed and has more than one page; otherwise sequentially.
    pub fn column_native(&mut self, column_id: u16) -> Result<columnar::NativeColumn> {
        use rayon::prelude::*;
        if column_id == SYS_EPOCH {
            if let Some(ov) = self.epoch_override {
                return Ok(columnar::NativeColumn::int64_constant(
                    ov.0 as i64,
                    self.row_count(),
                ));
            }
        }
        let ty = self.resolve_type(column_id);
        let n = self.row_count();
        let Some(ch) = self.dir.iter().find(|h| h.column_id == column_id) else {
            return Ok(columnar::null_native(ty, n));
        };
        let page_count = ch.page_count as usize;
        let page_rows: Vec<usize> = ch.page_stats.iter().map(|s| s.row_count as usize).collect();
        if page_count == 0 {
            return Ok(columnar::null_native(ty, n));
        }
        let parts: Vec<columnar::NativeColumn> = if self.mmap.is_some() && page_count > 1 {
            // Parallel decode: each page is an independent region of the shared
            // mmap; the cipher (if any) is Sync. Spread the (CPU-bound) decode
            // across the rayon thread pool.
            let reader: &RunReader = self;
            (0..page_count)
                .into_par_iter()
                .map(|seq| {
                    let raw = reader.read_page_shared(column_id, seq)?;
                    columnar::decode_page_native(ty.clone(), &raw, page_rows[seq])
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let mut out = Vec::with_capacity(page_count);
            for (seq, &pr) in page_rows.iter().enumerate() {
                let page = self.read_page(column_id, seq)?;
                out.push(columnar::decode_page_native(ty.clone(), &page, pr)?);
            }
            out
        };
        Ok(columnar::NativeColumn::concat(&parts))
    }

    /// Whether this reader is backed by a memory map (the prerequisite for the
    /// `&self` parallel decode paths). Readers on filesystems that reject mmap
    /// fall back to per-page `read()` and `has_mmap()` is false.
    pub fn has_mmap(&self) -> bool {
        self.mmap.is_some()
    }

    /// `&self` variant of [`column_native`] for cross-column parallel scans
    /// (Phase 15.1). Requires the mmap backing (uses [`read_page_shared`], which
    /// is rayon-safe); callers without mmap use the `&mut` [`column_native`].
    /// Pages within the column decode in parallel when there is more than one,
    /// and `MADV_WILLNEED` is hinted up front so the kernel pre-faults the whole
    /// column's byte range (Phase 15.2) before the decode workers touch it.
    pub fn column_native_shared(&self, column_id: u16) -> Result<columnar::NativeColumn> {
        use rayon::prelude::*;
        if column_id == SYS_EPOCH {
            if let Some(ov) = self.epoch_override {
                return Ok(columnar::NativeColumn::int64_constant(
                    ov.0 as i64,
                    self.row_count(),
                ));
            }
        }
        let ty = self.resolve_type(column_id);
        let n = self.row_count();
        let Some(ch) = self.dir.iter().find(|h| h.column_id == column_id) else {
            return Ok(columnar::null_native(ty, n));
        };
        let page_count = ch.page_count as usize;
        let page_rows: Vec<usize> = ch.page_stats.iter().map(|s| s.row_count as usize).collect();
        if page_count == 0 {
            return Ok(columnar::null_native(ty, n));
        }
        // Phase 15.2: best-effort read-ahead. Tell the kernel to page-in the
        // column's full byte range before the workers fan out, overlapping the
        // disk I/O with the upcoming decode CPU.
        #[cfg(unix)]
        {
            if let (Some(m), Some(first)) = (&self.mmap, ch.page_stats.first()) {
                let start = first.offset as usize;
                let end = (ch.page_region_offset as usize) + (ch.page_region_len as usize);
                if end > start {
                    let _ = m.advise_range(memmap2::Advice::WillNeed, start, end - start);
                }
            }
        }
        let run_id = self.header.run_id;
        // Decode in parallel (cache probes use `try_lock` → no worker blocking).
        // Each item is the decoded page plus its key when it was a cache miss
        // (hits return `None` for the key so we don't re-insert/clone them).
        let mut parts_keys: Vec<(columnar::NativeColumn, Option<[u8; 32]>)> = if page_count > 1 {
            (0..page_count)
                .into_par_iter()
                .map(|seq| {
                    self.decode_page_cached(ty.clone(), column_id, seq, page_rows[seq], run_id)
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![self.decode_page_cached(ty, column_id, 0, page_rows[0], run_id)?]
        };
        // Sequentially cache the freshly-decoded pages — no parallel contention
        // on the insert, so every miss is reliably stored for the next scan.
        if let Some(cache) = &self.decoded_cache {
            let protected = is_system_column_id(column_id);
            for (col, key) in parts_keys.iter_mut() {
                if let Some(k) = key.take() {
                    cache
                        .lock(&k)
                        .insert_with_priority(k, Arc::new(col.clone()), protected);
                }
            }
        }
        let parts: Vec<columnar::NativeColumn> = parts_keys.into_iter().map(|(c, _)| c).collect();
        Ok(columnar::NativeColumn::concat(&parts))
    }

    /// Decode one page for the shared scan path, consulting the decoded-page
    /// cache first (Phase 15.4). Returns the decoded page plus `Some(key)` on a
    /// cache miss (so the caller can insert it) or `None` on a hit (already
    /// cached). Cache probes use `try_lock` so rayon workers never block.
    fn decode_page_cached(
        &self,
        ty: TypeId,
        column_id: u16,
        seq: usize,
        nrows: usize,
        run_id: u128,
    ) -> Result<(columnar::NativeColumn, Option<[u8; 32]>)> {
        let key = self.page_cache_key_for_run(column_id, seq);
        let _ = run_id;
        if let Some(cache) = &self.decoded_cache {
            if let Some(g) = cache.try_lock(&key) {
                if let Some(hit) = g.try_get(&key) {
                    return Ok(((*hit).clone(), None));
                }
            }
        }
        let raw = self.read_page_shared(column_id, seq)?;
        let col = columnar::decode_page_native(ty, &raw, nrows)?;
        Ok((col, Some(key)))
    }

    /// [`Self::decode_page_cached`], but for the sequential point-lookup paths
    /// (`find_version_page`, `materialize_in_page`, `get_version_column`) via
    /// [`Self::read_page`] (handles the non-mmap-backed fallback) instead of
    /// [`Self::read_page_shared`] (mmap-only, for the parallel rayon scan
    /// path). No rayon pool to avoid blocking here, so a plain `.lock()` is
    /// fine — unlike the scan path's `try_lock`, this always consults the
    /// cache rather than skipping it under contention. Without this, every
    /// point lookup re-decompressed its page from scratch even when a prior
    /// lookup had just decoded the exact same page (the dominant remaining
    /// cost measured for `remove_hot_for_row`'s on-disk path).
    fn decode_page_native_cached(
        &mut self,
        ty: TypeId,
        column_id: u16,
        seq: usize,
        nrows: usize,
    ) -> Result<std::sync::Arc<columnar::NativeColumn>> {
        let key = self.page_cache_key_for_run(column_id, seq);
        if let (Some(cache), Some(inflight)) =
            (self.decoded_cache.clone(), self.decoded_inflight.clone())
        {
            let protected = is_system_column_id(column_id);
            let (col_opt, coalesced) = inflight.get_or_try_init::<MongrelError>(
                key,
                None,
                || cache.lock(&key).try_get(&key),
                || cache.lock(&key).peek(&key),
                || {
                    crate::catalog::inject_hook("page.singleflight.leader_entered")?;
                    let raw = self.read_page(column_id, seq)?;
                    let col =
                        std::sync::Arc::new(columnar::decode_page_native(ty.clone(), &raw, nrows)?);
                    cache
                        .lock(&key)
                        .insert_with_priority(key, col.clone(), protected);
                    Ok(Some(col))
                },
            )?;
            if coalesced {
                crate::trace::QueryTrace::record(|trace| {
                    trace.singleflight_coalesced_decodes =
                        trace.singleflight_coalesced_decodes.saturating_add(1);
                });
            }
            if let Some(col) = col_opt {
                return Ok(col);
            }
        } else if let Some(cache) = self.decoded_cache.clone() {
            if let Some(hit) = cache.lock(&key).try_get(&key) {
                return Ok(hit);
            }
            let raw = self.read_page(column_id, seq)?;
            let col = std::sync::Arc::new(columnar::decode_page_native(ty, &raw, nrows)?);
            cache
                .lock(&key)
                .insert_with_priority(key, col.clone(), is_system_column_id(column_id));
            return Ok(col);
        }
        let raw = self.read_page(column_id, seq)?;
        Ok(std::sync::Arc::new(columnar::decode_page_native(
            ty, &raw, nrows,
        )?))
    }

    /// Row ids whose Int64 value is in `[lo, hi]`, **skipping pages whose
    /// `[min,max]` stat excludes the range** (Parquet-style page-index pruning).
    /// Nulls are excluded. Used by `Table::query_columns_native` to serve
    /// `Condition::Range` without decoding every page.
    pub fn range_row_ids_i64(
        &mut self,
        column_id: u16,
        lo: i64,
        hi: i64,
    ) -> Result<std::collections::HashSet<u64>> {
        Ok(self
            .range_row_id_set_i64(column_id, lo, hi)?
            .into_sorted_vec()
            .into_iter()
            .collect())
    }

    pub(crate) fn range_row_id_set_i64(
        &mut self,
        column_id: u16,
        lo: i64,
        hi: i64,
    ) -> Result<RowIdSet> {
        let info: Vec<(Option<i64>, Option<i64>, usize)> =
            match self.dir.iter().find(|h| h.column_id == column_id) {
                Some(ch) => ch
                    .page_stats
                    .iter()
                    .map(|s| {
                        (
                            be_i64(s.min.as_deref()),
                            be_i64(s.max.as_deref()),
                            s.row_count as usize,
                        )
                    })
                    .collect(),
                None => return Ok(RowIdSet::empty()),
            };
        // Encrypted columns are pruneable only when this run carries the
        // decrypted stats envelope (overlaid at open). Without one (a run
        // whose writer recorded no stats at all), a missing min/max means
        // "unknown" — never prune — whereas with the envelope (and always for
        // plaintext runs) a missing min/max means an all-null page.
        let stats_pruneable =
            !self.col_encrypted(column_id) || self.header.encrypted_stats_offset != 0;
        let clean_contiguous = self.clean_contiguous_row_ids();
        let mut out = Vec::new();
        let mut page_start = 0usize;
        for (seq, (mn, mx, nrows)) in info.into_iter().enumerate() {
            let current_page_start = page_start;
            page_start += nrows;
            // Skip pages that cannot contain a match (or are all-null).
            let skip = stats_pruneable
                && match (mn, mx) {
                    (Some(mn), Some(mx)) => mx < lo || mn > hi,
                    _ => true,
                };
            if skip {
                continue;
            }
            let val_page = self.read_page(column_id, seq)?;
            let vals =
                columnar::decode_page_native(self.resolve_type(column_id), &val_page, nrows)?;
            if let columnar::NativeColumn::Int64 { data: v, validity } = vals {
                if clean_contiguous {
                    for (i, val) in v.iter().enumerate() {
                        if columnar::validity_bit(&validity, i) && *val >= lo && *val <= hi {
                            out.push(self.header.min_row_id + current_page_start as u64 + i as u64);
                        }
                    }
                } else {
                    let rid_page = self.read_page(SYS_ROW_ID, seq)?;
                    let rids = columnar::decode_page_native(TypeId::Int64, &rid_page, nrows)?;
                    if let columnar::NativeColumn::Int64 { data: r, .. } = rids {
                        for (i, val) in v.iter().enumerate() {
                            if columnar::validity_bit(&validity, i) && *val >= lo && *val <= hi {
                                out.push(r[i] as u64);
                            }
                        }
                    }
                }
            }
        }
        Ok(RowIdSet::from_unsorted(out))
    }

    /// Float64 analogue of [`Self::range_row_ids_i64`] with per-bound
    /// inclusivity, for `Condition::RangeF64`.
    pub fn range_row_ids_f64(
        &mut self,
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
    ) -> Result<std::collections::HashSet<u64>> {
        Ok(self
            .range_row_id_set_f64(column_id, lo, lo_inclusive, hi, hi_inclusive)?
            .into_sorted_vec()
            .into_iter()
            .collect())
    }

    pub(crate) fn range_row_id_set_f64(
        &mut self,
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
    ) -> Result<RowIdSet> {
        let info: Vec<(Option<f64>, Option<f64>, usize)> =
            match self.dir.iter().find(|h| h.column_id == column_id) {
                Some(ch) => ch
                    .page_stats
                    .iter()
                    .map(|s| {
                        (
                            be_f64(s.min.as_deref()),
                            be_f64(s.max.as_deref()),
                            s.row_count as usize,
                        )
                    })
                    .collect(),
                None => return Ok(RowIdSet::empty()),
            };
        // Encrypted columns are pruneable only when this run carries the
        // decrypted stats envelope (overlaid at open). Without one (a run
        // whose writer recorded no stats at all), a missing min/max means
        // "unknown" — never prune — whereas with the envelope (and always for
        // plaintext runs) a missing min/max means an all-null page.
        let stats_pruneable =
            !self.col_encrypted(column_id) || self.header.encrypted_stats_offset != 0;
        let clean_contiguous = self.clean_contiguous_row_ids();
        let mut out = Vec::new();
        let mut page_start = 0usize;
        for (seq, (mn, mx, nrows)) in info.into_iter().enumerate() {
            let current_page_start = page_start;
            page_start += nrows;
            // A page can be dropped iff every value fails the predicate, i.e. the
            // largest fails the lo-test or the smallest fails the hi-test.
            let skip = stats_pruneable
                && match (mn, mx) {
                    (Some(mn), Some(mx)) => {
                        let skip_lo = mx < lo || (!lo_inclusive && mx == lo);
                        let skip_hi = mn > hi || (!hi_inclusive && mn == hi);
                        skip_lo || skip_hi
                    }
                    _ => true,
                };
            if skip {
                continue;
            }
            let val_page = self.read_page(column_id, seq)?;
            let vals = columnar::decode_page_native(TypeId::Float64, &val_page, nrows)?;
            if let columnar::NativeColumn::Float64 { data: v, validity } = vals {
                if clean_contiguous {
                    for (i, val) in v.iter().enumerate() {
                        if !columnar::validity_bit(&validity, i) || val.is_nan() {
                            continue;
                        }
                        let ok_lo = if lo_inclusive { *val >= lo } else { *val > lo };
                        let ok_hi = if hi_inclusive { *val <= hi } else { *val < hi };
                        if ok_lo && ok_hi {
                            out.push(self.header.min_row_id + current_page_start as u64 + i as u64);
                        }
                    }
                } else {
                    let rid_page = self.read_page(SYS_ROW_ID, seq)?;
                    let rids = columnar::decode_page_native(TypeId::Int64, &rid_page, nrows)?;
                    if let columnar::NativeColumn::Int64 { data: r, .. } = rids {
                        for (i, val) in v.iter().enumerate() {
                            if !columnar::validity_bit(&validity, i) || val.is_nan() {
                                continue;
                            }
                            let ok_lo = if lo_inclusive { *val >= lo } else { *val > lo };
                            let ok_hi = if hi_inclusive { *val <= hi } else { *val < hi };
                            if ok_lo && ok_hi {
                                out.push(r[i] as u64);
                            }
                        }
                    }
                }
            }
        }
        Ok(RowIdSet::from_unsorted(out))
    }

    /// Page-pruned row-id set for `IS NULL` / `IS NOT NULL` on `column_id`.
    /// Skips pages whose `null_count` makes a match impossible (no nulls for
    /// `IS NULL`, all-nulls for `IS NOT NULL`), then decodes the validity bitmap
    /// of surviving pages to pinpoint matching rows.
    pub(crate) fn null_row_id_set(&mut self, column_id: u16, want_nulls: bool) -> Result<RowIdSet> {
        let stats: Vec<(usize, usize)> = match self.dir.iter().find(|h| h.column_id == column_id) {
            Some(ch) => ch
                .page_stats
                .iter()
                .map(|s| (s.null_count as usize, s.row_count as usize))
                .collect(),
            None => {
                // Schema-evolved runs omit later columns; those values are NULL.
                if !want_nulls {
                    return Ok(RowIdSet::empty());
                }
                let row_ids = self.column(SYS_ROW_ID)?.to_vec();
                return Ok(RowIdSet::from_unsorted(
                    (0..row_ids.len()).map(|i| int_at(&row_ids, i)).collect(),
                ));
            }
        };
        let ty = self.resolve_type(column_id);
        let clean_contiguous = self.clean_contiguous_row_ids();
        let mut out = Vec::new();
        let mut page_start = 0usize;
        for (seq, (null_count, nrows)) in stats.into_iter().enumerate() {
            let current_page_start = page_start;
            page_start += nrows;
            // Skip pages that cannot match.
            if want_nulls && null_count == 0 {
                continue;
            }
            if !want_nulls && null_count == nrows {
                continue;
            }
            let val_page = self.read_page(column_id, seq)?;
            let col = columnar::decode_page_native(ty.clone(), &val_page, nrows)?;
            let validity = col.validity();
            if clean_contiguous {
                for i in 0..nrows {
                    let is_null = !columnar::validity_bit(validity, i);
                    if is_null == want_nulls {
                        out.push(self.header.min_row_id + current_page_start as u64 + i as u64);
                    }
                }
            } else {
                let rid_page = self.read_page(SYS_ROW_ID, seq)?;
                let rids = columnar::decode_page_native(TypeId::Int64, &rid_page, nrows)?;
                if let columnar::NativeColumn::Int64 { data: r, .. } = rids {
                    for (i, &rid) in r.iter().enumerate().take(nrows) {
                        let is_null = !columnar::validity_bit(validity, i);
                        if is_null == want_nulls {
                            out.push(rid as u64);
                        }
                    }
                }
            }
        }
        Ok(RowIdSet::from_unsorted(out))
    }

    pub fn visible_indices_native(&mut self, snapshot: Epoch) -> Result<Vec<usize>> {
        self.visible_indices_native_at(Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::visible_indices_native`].
    pub fn visible_indices_native_at(&mut self, snapshot: Snapshot) -> Result<Vec<usize>> {
        let n = self.row_count();
        if n == 0 {
            return Ok(Vec::new());
        }
        let (row_ids, epochs, deleted) = self.system_columns_native()?;
        let commit_ts_native = if self.has_column(SYS_COMMIT_TS) {
            Some(self.column_native_shared(SYS_COMMIT_TS)?)
        } else {
            None
        };
        let mut best: HashMap<u64, (u64, Option<HlcTimestamp>, usize)> = HashMap::new();
        for i in 0..n {
            let rid = row_ids[i] as u64;
            let e = epochs[i] as u64;
            let commit_ts = commit_ts_native
                .as_ref()
                .and_then(|col| decode_commit_ts_value(col.value_at(i).as_ref()));
            if !snapshot.observes_row(Epoch(e), commit_ts) {
                continue;
            }
            best.entry(rid)
                .and_modify(|(be, bts, bi)| {
                    if crate::epoch::version_supersedes(Epoch(e), commit_ts, Epoch(*be), *bts) {
                        *be = e;
                        *bts = commit_ts;
                        *bi = i;
                    }
                })
                .or_insert((e, commit_ts, i));
        }
        let mut idxs: Vec<usize> = best.into_values().map(|(_, _, i)| i).collect();
        idxs.retain(|&i| deleted[i] == 0);
        idxs.sort_unstable();
        Ok(idxs)
    }

    /// Page-pruned, **MVCC-visible** Int64 range resolution (Phase 16.3).
    ///
    /// Like [`Self::range_row_ids_i64`] (skips pages whose `[min,max]` excludes
    /// `[lo, hi]`) but restricts the output to the newest non-deleted version per
    /// `RowId` visible at `snapshot`. This is the layout-independent range
    /// primitive: correct under any memtable / multi-run / deletion-vector state,
    /// so the engine no longer has to fall back to a full-column decode when the
    /// "single clean run" invariant doesn't hold. Nulls are excluded.
    pub fn range_row_ids_visible_i64(
        &mut self,
        column_id: u16,
        lo: i64,
        hi: i64,
        snapshot: Epoch,
    ) -> Result<Vec<u64>> {
        self.range_row_ids_visible_i64_at(column_id, lo, hi, Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::range_row_ids_visible_i64`].
    pub fn range_row_ids_visible_i64_at(
        &mut self,
        column_id: u16,
        lo: i64,
        hi: i64,
        snapshot: Snapshot,
    ) -> Result<Vec<u64>> {
        let stats: Vec<(Option<i64>, Option<i64>, usize)> = match self.column_page_stats(column_id)
        {
            Some(s) => s
                .iter()
                .map(|st| {
                    (
                        be_i64(st.min.as_deref()),
                        be_i64(st.max.as_deref()),
                        st.row_count as usize,
                    )
                })
                .collect(),
            None => return Ok(Vec::new()),
        };
        // Encrypted columns are pruneable only when this run carries the
        // decrypted stats envelope (overlaid at open). Without one (a run
        // whose writer recorded no stats at all), a missing min/max means
        // "unknown" — never prune — whereas with the envelope (and always for
        // plaintext runs) a missing min/max means an all-null page.
        let stats_pruneable =
            !self.col_encrypted(column_id) || self.header.encrypted_stats_offset != 0;
        let (positions, rids) = self.visible_positions_with_rids_at(snapshot)?;
        let mut out: Vec<u64> = Vec::new();
        let mut vis = 0usize;
        let mut page_start = 0usize;
        for (seq, &(mn, mx, nrows)) in stats.iter().enumerate() {
            let page_end = page_start + nrows;
            // A page can be dropped iff every value fails the predicate.
            let skip = stats_pruneable
                && match (mn, mx) {
                    (Some(mn), Some(mx)) => mx < lo || mn > hi,
                    _ => true, // all-null / no stats → nulls never match
                };
            if !skip {
                let vals = self.decode_page_native_cached(TypeId::Int64, column_id, seq, nrows)?;
                if let columnar::NativeColumn::Int64 { data: v, validity } = vals.as_ref() {
                    while vis < positions.len() && positions[vis] < page_end {
                        let local = positions[vis] - page_start;
                        if columnar::validity_bit(validity, local)
                            && v[local] >= lo
                            && v[local] <= hi
                        {
                            out.push(rids[vis] as u64);
                        }
                        vis += 1;
                    }
                }
            } else {
                while vis < positions.len() && positions[vis] < page_end {
                    vis += 1;
                }
            }
            page_start = page_end;
        }
        Ok(out)
    }

    /// Float64 analogue of [`Self::range_row_ids_visible_i64`] with per-bound
    /// inclusivity (Phase 16.3).
    pub fn range_row_ids_visible_f64(
        &mut self,
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
        snapshot: Epoch,
    ) -> Result<Vec<u64>> {
        self.range_row_ids_visible_f64_at(
            column_id,
            lo,
            lo_inclusive,
            hi,
            hi_inclusive,
            Snapshot::at(snapshot),
        )
    }

    /// Full-Snapshot variant of [`Self::range_row_ids_visible_f64`].
    pub fn range_row_ids_visible_f64_at(
        &mut self,
        column_id: u16,
        lo: f64,
        lo_inclusive: bool,
        hi: f64,
        hi_inclusive: bool,
        snapshot: Snapshot,
    ) -> Result<Vec<u64>> {
        let stats: Vec<(Option<f64>, Option<f64>, usize)> = match self.column_page_stats(column_id)
        {
            Some(s) => s
                .iter()
                .map(|st| {
                    (
                        be_f64(st.min.as_deref()),
                        be_f64(st.max.as_deref()),
                        st.row_count as usize,
                    )
                })
                .collect(),
            None => return Ok(Vec::new()),
        };
        // Encrypted columns are pruneable only when this run carries the
        // decrypted stats envelope (overlaid at open). Without one (a run
        // whose writer recorded no stats at all), a missing min/max means
        // "unknown" — never prune — whereas with the envelope (and always for
        // plaintext runs) a missing min/max means an all-null page.
        let stats_pruneable =
            !self.col_encrypted(column_id) || self.header.encrypted_stats_offset != 0;
        let (positions, rids) = self.visible_positions_with_rids_at(snapshot)?;
        let mut out: Vec<u64> = Vec::new();
        let mut vis = 0usize;
        let mut page_start = 0usize;
        for (seq, &(mn, mx, nrows)) in stats.iter().enumerate() {
            let page_end = page_start + nrows;
            let skip = stats_pruneable
                && match (mn, mx) {
                    (Some(mn), Some(mx)) => {
                        let skip_lo = mx < lo || (!lo_inclusive && mx == lo);
                        let skip_hi = mn > hi || (!hi_inclusive && mn == hi);
                        skip_lo || skip_hi
                    }
                    _ => true,
                };
            if !skip {
                let vals =
                    self.decode_page_native_cached(TypeId::Float64, column_id, seq, nrows)?;
                if let columnar::NativeColumn::Float64 { data: v, validity } = vals.as_ref() {
                    while vis < positions.len() && positions[vis] < page_end {
                        let local = positions[vis] - page_start;
                        if columnar::validity_bit(validity, local) && !v[local].is_nan() {
                            let val = v[local];
                            let ok_lo = if lo_inclusive { val >= lo } else { val > lo };
                            let ok_hi = if hi_inclusive { val <= hi } else { val < hi };
                            if ok_lo && ok_hi {
                                out.push(rids[vis] as u64);
                            }
                        }
                        vis += 1;
                    }
                }
            } else {
                while vis < positions.len() && positions[vis] < page_end {
                    vis += 1;
                }
            }
            page_start = page_end;
        }
        Ok(out)
    }

    /// MVCC-visible `IS NULL` / `IS NOT NULL` resolution. Follows the same
    /// page-stat-pruned + visible-positions pattern as
    /// [`Self::range_row_ids_visible_i64`], but checks the validity bitmap
    /// instead of a value range. Pages with no nulls (for IS NULL) or all-nulls
    /// (for IS NOT NULL) are skipped.
    pub fn null_row_ids_visible(
        &mut self,
        column_id: u16,
        want_nulls: bool,
        snapshot: Epoch,
    ) -> Result<Vec<u64>> {
        self.null_row_ids_visible_at(column_id, want_nulls, Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::null_row_ids_visible`].
    pub fn null_row_ids_visible_at(
        &mut self,
        column_id: u16,
        want_nulls: bool,
        snapshot: Snapshot,
    ) -> Result<Vec<u64>> {
        let stats: Vec<(usize, usize)> = match self.column_page_stats(column_id) {
            Some(s) => s
                .iter()
                .map(|st| (st.null_count as usize, st.row_count as usize))
                .collect(),
            None => {
                // Schema-evolved runs omit later columns; those values are NULL.
                let (_positions, rids) = self.visible_positions_with_rids_at(snapshot)?;
                return Ok(if want_nulls {
                    rids.into_iter().map(|rid| rid as u64).collect()
                } else {
                    Vec::new()
                });
            }
        };
        let ty = self.resolve_type(column_id);
        let (positions, rids) = self.visible_positions_with_rids_at(snapshot)?;
        let mut out: Vec<u64> = Vec::new();
        let mut vis = 0usize;
        let mut page_start = 0usize;
        for (seq, &(null_count, nrows)) in stats.iter().enumerate() {
            let page_end = page_start + nrows;
            let skip = (want_nulls && null_count == 0) || (!want_nulls && null_count == nrows);
            if !skip {
                let val_page = self.read_page(column_id, seq)?;
                let col = columnar::decode_page_native(ty.clone(), &val_page, nrows)?;
                let validity = col.validity();
                while vis < positions.len() && positions[vis] < page_end {
                    let local = positions[vis] - page_start;
                    let is_null = !columnar::validity_bit(validity, local);
                    if is_null == want_nulls {
                        out.push(rids[vis] as u64);
                    }
                    vis += 1;
                }
            } else {
                while vis < positions.len() && positions[vis] < page_end {
                    vis += 1;
                }
            }
            page_start = page_end;
        }
        Ok(out)
    }

    /// Row ids whose newest visible version in this run at `snapshot` is a
    /// tombstone (`deleted=true`). These rids must be subtracted from a
    /// multi-run range survivor set, otherwise a tombstone landing in a
    /// newer run can't strip its alive preimage from an older run that the
    /// learned index (built only from run 0) or `range_row_ids_visible_i64`
    /// happily returned.
    pub fn tombstoned_row_ids(&mut self, snapshot: Epoch) -> Result<Vec<u64>> {
        self.tombstoned_row_ids_at(Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::tombstoned_row_ids`].
    pub fn tombstoned_row_ids_at(&mut self, snapshot: Snapshot) -> Result<Vec<u64>> {
        let n = self.row_count();
        if n == 0 {
            return Ok(Vec::new());
        }
        // Clean runs have no tombstones.
        if self.is_clean()
            && self.epoch_override.is_none()
            && self.header.epoch_created <= snapshot.epoch.0
            && (!snapshot.uses_hlc_authority() || !self.has_column(SYS_COMMIT_TS))
        {
            return Ok(Vec::new());
        }
        let (row_ids, epochs, deleted) = self.system_columns_native()?;
        let commit_ts_native = if self.has_column(SYS_COMMIT_TS) {
            Some(self.column_native_shared(SYS_COMMIT_TS)?)
        } else {
            None
        };
        let mut out = Vec::new();
        let mut i = 0;
        while i < n {
            let rid = row_ids[i] as u64;
            let mut best: Option<usize> = None;
            let mut j = i;
            while j < n && row_ids[j] as u64 == rid {
                let e = epochs[j] as u64;
                let commit_ts = commit_ts_native
                    .as_ref()
                    .and_then(|col| decode_commit_ts_value(col.value_at(j).as_ref()));
                if snapshot.observes_row(Epoch(e), commit_ts)
                    && (best.is_none_or(|cur| {
                        crate::epoch::version_supersedes(
                            Epoch(e),
                            commit_ts,
                            Epoch(epochs[cur] as u64),
                            commit_ts_native
                                .as_ref()
                                .and_then(|col| decode_commit_ts_value(col.value_at(cur).as_ref())),
                        )
                    }))
                {
                    best = Some(j);
                }
                j += 1;
            }
            if let Some(b) = best {
                if deleted[b] != 0 {
                    out.push(rid);
                }
            }
            i = j;
        }
        Ok(out)
    }

    /// tombstones excluded) paired with each position's `RowId`, in one pass.
    /// Used by [`crate::cursor::NativePageCursor`] to map survivors to pages
    /// without re-decoding the system columns.
    pub fn visible_positions_with_rids(
        &mut self,
        snapshot: Epoch,
    ) -> Result<(Vec<usize>, Vec<i64>)> {
        self.visible_positions_with_rids_at(Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::visible_positions_with_rids`]: visibility
    /// uses [`Snapshot::observes_row`] and `version_is_newer` so an HLC-pinned
    /// snapshot returns the HLC-visible winner per row.
    pub fn visible_positions_with_rids_at(
        &mut self,
        snapshot: Snapshot,
    ) -> Result<(Vec<usize>, Vec<i64>)> {
        let n = self.row_count();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        // Clean-run fast path (Phase 16.3c): one version per RowId, no
        // tombstones, ascending row_ids ⟹ every position is the newest (and
        // only) visible version. Skip decoding epoch/deleted and the group-
        // collapse loop; just decode row_ids (needed for survivor↔position
        // mapping) and return identity positions [0..n).
        // A uniform-epoch overlay must still gate by snapshot, so skip the clean
        // fast path when an override is active (defensive: spill runs are never
        // written clean). HLC authority requires honouring stamps, so when the
        // snapshot is HLC-pinned the fast path is safe: clean + uniform → at
        // most one stamped version per rid, and the row is observed iff
        // `observes_row` admits it (epoch-gated by `header.epoch_created`,
        // HLC-gated only when the run itself carries the stamp).
        if self.is_clean()
            && self.epoch_override.is_none()
            && self.header.epoch_created <= snapshot.epoch.0
        {
            let row_ids = match self.column_native_shared(SYS_ROW_ID)? {
                columnar::NativeColumn::Int64 { data, .. } => data,
                _ => return Err(MongrelError::InvalidArgument("sys row_id not int64".into())),
            };
            // HLC authority still applies when stamps are present.
            if !snapshot.uses_hlc_authority() || !self.has_column(SYS_COMMIT_TS) {
                let positions: Vec<usize> = (0..n).collect();
                return Ok((positions, row_ids));
            }
            // Drop positions whose HLC stamp (when present) is beyond the snapshot.
            let commit_ts_native = self.column_native_shared(SYS_COMMIT_TS)?;
            let mut idxs = Vec::with_capacity(n);
            let mut rids = Vec::with_capacity(n);
            for (i, &rid) in row_ids.iter().enumerate().take(n) {
                let ts = decode_commit_ts_value(commit_ts_native.value_at(i).as_ref());
                // Clean: at most one stamped or unstamped version per rid.
                if snapshot.observes_row(Epoch(self.header.epoch_created), ts) {
                    idxs.push(i);
                    rids.push(rid);
                }
            }
            return Ok((idxs, rids));
        }
        let (row_ids, epochs, deleted) = self.system_columns_native()?;
        let commit_ts_native = if self.has_column(SYS_COMMIT_TS) {
            Some(self.column_native_shared(SYS_COMMIT_TS)?)
        } else {
            None
        };
        // Runs are written in `(RowId, Epoch)` ascending order (Bε-tree
        // composite key), so same-rid positions are consecutive with the
        // newest (highest epoch) last. One linear pass keeps the newest
        // visible position per rid under [`Snapshot::observes_row`] and
        // [`Snapshot::version_is_newer`], dropping tombstones — no HashMap,
        // no per-row hashing, sequential memory access.
        let mut idxs: Vec<usize> = Vec::new();
        let mut i = 0;
        while i < n {
            let rid = row_ids[i] as u64;
            let mut best: Option<usize> = None;
            let mut j = i;
            while j < n && row_ids[j] as u64 == rid {
                let e = epochs[j] as u64;
                let commit_ts = commit_ts_native
                    .as_ref()
                    .and_then(|col| decode_commit_ts_value(col.value_at(j).as_ref()));
                if snapshot.observes_row(Epoch(e), commit_ts) {
                    let candidate = j;
                    let is_newer = best.is_none_or(|cur| {
                        crate::epoch::version_supersedes(
                            Epoch(e),
                            commit_ts,
                            Epoch(epochs[cur] as u64),
                            commit_ts_native
                                .as_ref()
                                .and_then(|col| decode_commit_ts_value(col.value_at(cur).as_ref())),
                        )
                    });
                    if best.is_none() || is_newer {
                        best = Some(candidate);
                    }
                }
                j += 1;
            }
            if let Some(b) = best {
                if deleted[b] == 0 {
                    idxs.push(b);
                }
            }
            i = j;
        }
        let rids: Vec<i64> = idxs.iter().map(|&k| row_ids[k]).collect();
        Ok((idxs, rids))
    }

    /// Row count of each PAX page of `column_id`, in page order. Every column
    /// in a run shares the same PAX row partition, so this yields the table's
    /// page layout (cumulative sums give page start offsets).
    pub fn page_row_counts(&self, column_id: u16) -> Result<Vec<usize>> {
        Ok(self
            .find_header(column_id)?
            .page_stats
            .iter()
            .map(|s| s.row_count as usize)
            .collect())
    }

    /// Highest stored HLC stamp in this run, or `None` when the run has no
    /// `SYS_COMMIT_TS` column or no non-null stamps.
    pub(crate) fn max_commit_ts(&mut self) -> Result<Option<mongreldb_types::hlc::HlcTimestamp>> {
        if !self.has_column(SYS_COMMIT_TS) {
            return Ok(None);
        }
        let mut max_ts: Option<mongreldb_types::hlc::HlcTimestamp> = None;
        for value in self.column(SYS_COMMIT_TS)? {
            if let Some(stamp) = decode_commit_ts_value(Some(value)) {
                max_ts = Some(max_ts.map_or(stamp, |cur| cur.max(stamp)));
            }
        }
        Ok(max_ts)
    }

    /// Whether this run stores `column_id` (false for a column added via
    /// `add_column` after the run was written — those read as all-null).
    pub fn has_column(&self, column_id: u16) -> bool {
        self.dir.iter().any(|h| h.column_id == column_id)
    }

    /// The per-page [`PageStat`]s for `column_id`, or `None` if the column is
    /// absent from this run (schema evolution). Used to compute exact column
    /// min/max/null_count for the analytical aggregate fast path.
    pub fn column_page_stats(&self, column_id: u16) -> Option<&[crate::page::PageStat]> {
        self.dir
            .iter()
            .find(|h| h.column_id == column_id)
            .map(|ch| ch.page_stats.as_slice())
    }

    /// Decode the system columns once, as typed buffers. Uses the shared
    /// parallel + decoded-page-cached path (`column_native_shared`) so the
    /// row-id/epoch/deleted pages decode concurrently and stay cached across
    /// queries — MVCC visibility resolution is on every scan's hot path.
    pub(crate) fn system_columns_native(&mut self) -> Result<(Vec<i64>, Vec<i64>, Vec<u8>)> {
        let row_ids = match self.column_native_shared(SYS_ROW_ID)? {
            columnar::NativeColumn::Int64 { data, .. } => data,
            _ => return Err(MongrelError::InvalidArgument("sys row_id not int64".into())),
        };
        let epochs = match self.column_native_shared(SYS_EPOCH)? {
            columnar::NativeColumn::Int64 { data, .. } => data,
            _ => return Err(MongrelError::InvalidArgument("sys epoch not int64".into())),
        };
        let deleted = match self.column_native_shared(SYS_DELETED)? {
            columnar::NativeColumn::Bool { data, .. } => data,
            _ => return Err(MongrelError::InvalidArgument("sys deleted not bool".into())),
        };
        Ok((row_ids, epochs, deleted))
    }

    /// Newest visible version per `RowId` at `snapshot`, **including
    /// tombstones** (as `Row`s with `deleted=true`). Ascending `RowId`. Used by
    /// the engine to merge versions across runs and the memtable.
    ///
    /// HLC stamps are restored when [`SYS_COMMIT_TS`] is present (P0.5-T3);
    /// legacy runs without the column materialise `commit_ts: None`. Callers
    /// that hold a full [`crate::epoch::Snapshot`] still apply
    /// [`crate::epoch::Snapshot::observes_row`].
    pub fn visible_versions(&mut self, snapshot: Epoch) -> Result<Vec<Row>> {
        self.visible_versions_at(Snapshot::at(snapshot))
    }

    /// Full-Snapshot variant of [`Self::visible_versions`]: visibility uses
    /// [`Snapshot::observes_row`] and `version_is_newer` so the HLC-visible
    /// candidate wins under an HLC-pinned snapshot.
    pub fn visible_versions_at(&mut self, snapshot: Snapshot) -> Result<Vec<Row>> {
        let n = self.row_count();
        if n == 0 {
            return Ok(Vec::new());
        }
        let row_ids = self.column(SYS_ROW_ID)?.to_vec();
        let epochs = self.column(SYS_EPOCH)?.to_vec();
        let commit_ts_native = if self.has_column(SYS_COMMIT_TS) {
            Some(self.column(SYS_COMMIT_TS)?.to_vec())
        } else {
            None
        };
        let mut best: HashMap<u64, (u64, Option<HlcTimestamp>, usize)> = HashMap::new();
        for i in 0..n {
            let rid = int_at(&row_ids, i);
            let e = int_at(&epochs, i);
            let commit_ts = commit_ts_native
                .as_ref()
                .and_then(|vals| decode_commit_ts_value(vals.get(i)));
            if !snapshot.observes_row(Epoch(e), commit_ts) {
                continue;
            }
            // Rows arrive in physical write order, so an exact stamp tie
            // (same-span live+tombstone pair) goes to the later write
            // (`epoch::version_supersedes`).
            best.entry(rid)
                .and_modify(|cur| {
                    if crate::epoch::version_supersedes(Epoch(e), commit_ts, Epoch(cur.0), cur.1) {
                        *cur = (e, commit_ts, i);
                    }
                })
                .or_insert((e, commit_ts, i));
        }
        let mut picks: Vec<usize> = best.into_values().map(|(_, _, i)| i).collect();
        picks.sort();
        let mut out = Vec::with_capacity(picks.len());
        for i in picks {
            out.push(self.materialize(i)?);
        }
        Ok(out)
    }

    /// Projection-aware variant of [`Self::visible_versions_at`] so targeted
    /// repairs (e.g. legacy bitmap membership upgrade) decode only needed columns.
    pub(crate) fn visible_versions_columns_at(
        &mut self,
        snapshot: Snapshot,
        selected_columns: Option<&[u16]>,
    ) -> Result<Vec<Row>> {
        let n = self.row_count();
        if n == 0 {
            return Ok(Vec::new());
        }
        let row_ids = self.column(SYS_ROW_ID)?.to_vec();
        let epochs = self.column(SYS_EPOCH)?.to_vec();
        let commit_ts_native = if self.has_column(SYS_COMMIT_TS) {
            Some(self.column(SYS_COMMIT_TS)?.to_vec())
        } else {
            None
        };
        let mut best: HashMap<u64, (u64, Option<HlcTimestamp>, usize)> = HashMap::new();
        for i in 0..n {
            let rid = int_at(&row_ids, i);
            let e = int_at(&epochs, i);
            let commit_ts = commit_ts_native
                .as_ref()
                .and_then(|vals| decode_commit_ts_value(vals.get(i)));
            if !snapshot.observes_row(Epoch(e), commit_ts) {
                continue;
            }
            best.entry(rid)
                .and_modify(|cur| {
                    if crate::epoch::version_supersedes(Epoch(e), commit_ts, Epoch(cur.0), cur.1) {
                        *cur = (e, commit_ts, i);
                    }
                })
                .or_insert((e, commit_ts, i));
        }
        let mut picks: Vec<usize> = best.into_values().map(|(_, _, i)| i).collect();
        picks.sort_unstable();
        self.materialize_batch_columns(&picks, selected_columns)
    }

    /// All non-deleted rows visible at `snapshot`. Ascending `RowId`.
    pub fn visible_rows(&mut self, snapshot: Epoch) -> Result<Vec<Row>> {
        Ok(self
            .visible_versions_at(Snapshot::at(snapshot))?
            .into_iter()
            .filter(|r| !r.deleted)
            .collect())
    }

    pub(crate) fn materialize(&mut self, index: usize) -> Result<Row> {
        let row_id = RowId(int_at(self.column(SYS_ROW_ID)?, index));
        let epoch = Epoch(int_at(self.column(SYS_EPOCH)?, index));
        let deleted = bool_at(self.column(SYS_DELETED)?, index);
        let commit_ts = self.commit_ts_at(index)?;
        let col_ids: Vec<u16> = self.schema.columns.iter().map(|c| c.id).collect();
        let mut columns = HashMap::new();
        for id in col_ids {
            let val = if self.dir.iter().any(|h| h.column_id == id) {
                self.column(id)?.get(index).cloned().unwrap_or(Value::Null)
            } else {
                // Column added via schema evolution after this run was written.
                Value::Null
            };
            columns.insert(id, val);
        }
        Ok(Row {
            row_id,
            committed_epoch: epoch,
            columns,
            deleted,
            commit_ts,
        })
    }

    /// Batched row materialization (Phase 16.3b finish): decode each system +
    /// user column **once** via the typed, page-cached `column_native` path and
    /// gather only the requested `indices` straight into `Row`s. This replaces
    /// N independent `materialize` calls, each of which rebuilt a full-column
    /// `Vec<Value>` (heap-allocating one `Value` per row) and then `.cloned()`
    /// a single slot. Exact semantics retained: schema-evolved columns absent
    /// from this run read `Value::Null`; deleted rows are still returned (the
    /// caller filters them).
    pub(crate) fn materialize_batch_columns(
        &mut self,
        indices: &[usize],
        selected_columns: Option<&[u16]>,
    ) -> Result<Vec<Row>> {
        if indices.is_empty() {
            return Ok(Vec::new());
        }
        use std::collections::HashMap;
        // Sparse batch path: when fetching a small fraction of rows from a
        // multi-page run, decode only the touched pages via the decoded-page
        // cache rather than decompressing and concatenating every page of the
        // entire run (avoids O(total_rows) decompression and cache thrashing on
        // point/small-batch lookups over large Bytes columns).
        let sys_page_rows: Vec<usize> = self
            .find_header(SYS_ROW_ID)?
            .page_stats
            .iter()
            .map(|s| s.row_count as usize)
            .collect();
        if !sys_page_rows.is_empty() && indices.len().saturating_mul(4) < self.row_count() {
            let mut page_starts = Vec::with_capacity(sys_page_rows.len());
            let mut offset = 0usize;
            for &pr in &sys_page_rows {
                page_starts.push(offset);
                offset += pr;
            }
            let target_cols: Vec<(u16, TypeId)> = self
                .schema
                .columns
                .iter()
                .filter(|c| selected_columns.is_none_or(|cols| cols.contains(&c.id)))
                .map(|c| (c.id, c.ty.clone()))
                .collect();
            let present: Vec<(u16, TypeId)> = target_cols
                .iter()
                .filter(|(id, _)| self.dir.iter().any(|h| h.column_id == *id))
                .cloned()
                .collect();
            let has_commit_ts = self.has_column(SYS_COMMIT_TS);
            let mut sys_page_cache: HashMap<(u16, usize), Arc<columnar::NativeColumn>> =
                HashMap::new();
            let mut resolve_page_col = |slf: &mut Self,
                                        cid: u16,
                                        ty: TypeId,
                                        seq: usize|
             -> Result<Arc<columnar::NativeColumn>> {
                if let Some(hit) = sys_page_cache.get(&(cid, seq)) {
                    return Ok(Arc::clone(hit));
                }
                let pr = slf
                    .find_header(cid)?
                    .page_stats
                    .get(seq)
                    .map(|s| s.row_count as usize)
                    .unwrap_or(0);
                let decoded = slf.decode_page_native_cached(ty, cid, seq, pr)?;
                sys_page_cache.insert((cid, seq), Arc::clone(&decoded));
                Ok(decoded)
            };
            let mut rows = Vec::with_capacity(indices.len());
            let mut positions: Vec<(usize, usize)> = Vec::with_capacity(indices.len());
            for &idx in indices {
                let seq = page_starts.partition_point(|&s| s <= idx).saturating_sub(1);
                let local = idx - page_starts[seq];
                positions.push((seq, local));
                let rid_col = resolve_page_col(self, SYS_ROW_ID, TypeId::Int64, seq)?;
                let del_col = resolve_page_col(self, SYS_DELETED, TypeId::Bool, seq)?;
                let row_id = RowId(match rid_col.as_ref() {
                    columnar::NativeColumn::Int64 { data, .. } => {
                        data.get(local).copied().unwrap_or(0) as u64
                    }
                    _ => 0,
                });
                let epoch = if let Some(ov) = self.epoch_override {
                    ov
                } else {
                    let epoch_col = resolve_page_col(self, SYS_EPOCH, TypeId::Int64, seq)?;
                    Epoch(match epoch_col.as_ref() {
                        columnar::NativeColumn::Int64 { data, .. } => {
                            data.get(local).copied().unwrap_or(0) as u64
                        }
                        _ => 0,
                    })
                };
                let deleted = match del_col.as_ref() {
                    columnar::NativeColumn::Bool { data, .. } => {
                        data.get(local).copied().map(|b| b != 0).unwrap_or(false)
                    }
                    _ => false,
                };
                let commit_ts = if has_commit_ts {
                    let ts_col = resolve_page_col(self, SYS_COMMIT_TS, TypeId::Bytes, seq)?;
                    decode_commit_ts_value(ts_col.value_at(local).as_ref())
                } else {
                    None
                };
                let mut columns = HashMap::with_capacity(target_cols.len());
                for (cid, _) in &target_cols {
                    columns.insert(*cid, Value::Null);
                }
                rows.push(Row {
                    row_id,
                    committed_epoch: epoch,
                    columns,
                    deleted,
                    commit_ts,
                });
            }
            for (cid, ty) in present {
                let col_page_rows: Vec<usize> = self
                    .find_header(cid)?
                    .page_stats
                    .iter()
                    .map(|s| s.row_count as usize)
                    .collect();
                let same_bounds = col_page_rows == sys_page_rows;
                let col_page_starts: Vec<usize> = if same_bounds {
                    Vec::new()
                } else {
                    let mut starts = Vec::with_capacity(col_page_rows.len());
                    let mut off = 0usize;
                    for &pr in &col_page_rows {
                        starts.push(off);
                        off += pr;
                    }
                    starts
                };
                let is_native = matches!(
                    ty,
                    TypeId::Bool
                        | TypeId::Int64
                        | TypeId::TimestampNanos
                        | TypeId::Date64
                        | TypeId::Time64
                        | TypeId::Float64
                        | TypeId::Bytes
                );
                let mut native_pages: HashMap<usize, Arc<columnar::NativeColumn>> = HashMap::new();
                let mut decoded_pages: HashMap<usize, Vec<Value>> = HashMap::new();
                for (pos, &idx) in indices.iter().enumerate() {
                    let (seq, local) = if same_bounds {
                        positions[pos]
                    } else {
                        let s = col_page_starts
                            .partition_point(|&st| st <= idx)
                            .saturating_sub(1);
                        (s, idx - col_page_starts[s])
                    };
                    let Some(&pr) = col_page_rows.get(seq) else {
                        continue;
                    };
                    let val = if is_native {
                        let page = match native_pages.entry(seq) {
                            std::collections::hash_map::Entry::Occupied(e) => Arc::clone(e.get()),
                            std::collections::hash_map::Entry::Vacant(e) => {
                                let p = self.decode_page_native_cached(ty.clone(), cid, seq, pr)?;
                                e.insert(Arc::clone(&p));
                                p
                            }
                        };
                        page.value_at(local).unwrap_or(Value::Null)
                    } else if let TypeId::Embedding { .. } = ty {
                        self.decode_non_native_in_page(ty.clone(), cid, seq, pr, local)?
                            .unwrap_or(Value::Null)
                    } else {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            decoded_pages.entry(seq)
                        {
                            let page = self.read_page(cid, seq)?;
                            let vals = columnar::decode_page(ty.clone(), &page, pr)?;
                            e.insert(vals);
                        }
                        decoded_pages
                            .get(&seq)
                            .and_then(|vals| vals.get(local))
                            .cloned()
                            .unwrap_or(Value::Null)
                    };
                    rows[pos].columns.insert(cid, val);
                }
            }
            return Ok(rows);
        }
        let load_sys = |this: &mut Self, col_id: u16| -> Result<columnar::NativeColumn> {
            if this.mmap.is_some() {
                this.column_native_shared(col_id)
            } else {
                this.column_native(col_id)
            }
        };
        let rid_col = load_sys(self, SYS_ROW_ID)?;
        let epoch_col = load_sys(self, SYS_EPOCH)?;
        let del_col = load_sys(self, SYS_DELETED)?;
        let commit_ts_col = if self.has_column(SYS_COMMIT_TS) {
            Some(load_sys(self, SYS_COMMIT_TS)?)
        } else {
            None
        };
        enum BatchColumn {
            Native(columnar::NativeColumn),
            Gathered(Vec<Value>),
        }
        let target_cols: Vec<(u16, TypeId)> = self
            .schema
            .columns
            .iter()
            .filter(|c| selected_columns.is_none_or(|cols| cols.contains(&c.id)))
            .map(|c| (c.id, c.ty.clone()))
            .collect();
        let mut user: HashMap<u16, BatchColumn> = HashMap::with_capacity(target_cols.len());
        let present: Vec<(u16, TypeId)> = target_cols
            .iter()
            .filter(|(id, _)| self.dir.iter().any(|h| h.column_id == *id))
            .cloned()
            .collect();
        for (id, ty) in present {
            if matches!(
                ty,
                TypeId::Bool | TypeId::Int64 | TypeId::Float64 | TypeId::Bytes
            ) {
                user.insert(id, BatchColumn::Native(self.column_native(id)?));
            } else {
                // Decode only the pages touched by `indices` for non-native
                // columns (e.g. Embedding, Decimal128, Uuid, Json, Enum).
                let page_rows: Vec<usize> = self
                    .find_header(id)?
                    .page_stats
                    .iter()
                    .map(|s| s.row_count as usize)
                    .collect();
                let mut page_starts = Vec::with_capacity(page_rows.len());
                let mut offset = 0usize;
                for &pr in &page_rows {
                    page_starts.push(offset);
                    offset += pr;
                }
                let mut decoded_pages: HashMap<usize, Vec<Value>> = HashMap::new();
                let mut gathered = Vec::with_capacity(indices.len());
                for &idx in indices {
                    let seq = page_starts.partition_point(|&s| s <= idx).saturating_sub(1);
                    if let Some(&pr) = page_rows.get(seq) {
                        let local = idx - page_starts[seq];
                        if let TypeId::Embedding { .. } = ty {
                            let val = self
                                .decode_non_native_in_page(ty.clone(), id, seq, pr, local)?
                                .unwrap_or(Value::Null);
                            gathered.push(val);
                            continue;
                        }
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            decoded_pages.entry(seq)
                        {
                            let page = self.read_page(id, seq)?;
                            let vals = columnar::decode_page(ty.clone(), &page, pr)?;
                            e.insert(vals);
                        }
                        let val = decoded_pages
                            .get(&seq)
                            .and_then(|vals| vals.get(local))
                            .cloned()
                            .unwrap_or(Value::Null);
                        gathered.push(val);
                    } else {
                        gathered.push(Value::Null);
                    }
                }
                user.insert(id, BatchColumn::Gathered(gathered));
            }
        }
        let i64_at = |col: &columnar::NativeColumn, i: usize| -> i64 {
            match col {
                columnar::NativeColumn::Int64 { data, .. } => data.get(i).copied().unwrap_or(0),
                _ => 0,
            }
        };
        let bool_at_native = |col: &columnar::NativeColumn, i: usize| -> bool {
            match col {
                columnar::NativeColumn::Bool { data, .. } => {
                    data.get(i).copied().map(|b| b != 0).unwrap_or(false)
                }
                _ => false,
            }
        };
        let mut rows = Vec::with_capacity(indices.len());
        for (pos, &idx) in indices.iter().enumerate() {
            let row_id = RowId(i64_at(&rid_col, idx) as u64);
            let epoch = Epoch(i64_at(&epoch_col, idx) as u64);
            let deleted = bool_at_native(&del_col, idx);
            let commit_ts = commit_ts_col
                .as_ref()
                .and_then(|col| decode_commit_ts_value(col.value_at(idx).as_ref()));
            let mut columns = HashMap::with_capacity(target_cols.len());
            for (cid, _) in &target_cols {
                let val = match user.get_mut(cid) {
                    Some(BatchColumn::Native(col)) => col.value_at(idx).unwrap_or(Value::Null),
                    Some(BatchColumn::Gathered(vals)) => {
                        std::mem::replace(&mut vals[pos], Value::Null)
                    }
                    None => Value::Null,
                };
                columns.insert(*cid, val);
            }
            rows.push(Row {
                row_id,
                committed_epoch: epoch,
                columns,
                deleted,
                commit_ts,
            });
        }
        Ok(rows)
    }
}

fn int_at(vals: &[Value], i: usize) -> u64 {
    match vals.get(i) {
        Some(Value::Int64(x)) => *x as u64,
        _ => 0,
    }
}

fn bool_at(vals: &[Value], i: usize) -> bool {
    matches!(vals.get(i), Some(Value::Bool(true)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columnar::NativeColumn;
    use crate::memtable::Value;
    use crate::rowid::RowId;
    use crate::schema::{ColumnDef, ColumnFlags};
    use tempfile::tempdir;

    fn schema() -> Schema {
        Schema {
            schema_id: 1,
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
                    name: "name".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: Vec::new(),
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    fn rows() -> Vec<Row> {
        vec![
            Row::new(RowId(1), Epoch(10))
                .with_column(1, Value::Int64(1))
                .with_column(2, Value::Bytes(b"alice".to_vec())),
            Row::new(RowId(2), Epoch(10))
                .with_column(1, Value::Int64(2))
                .with_column(2, Value::Bytes(b"bob".to_vec())),
            Row::new(RowId(3), Epoch(10))
                .with_column(1, Value::Int64(3))
                .with_column(2, Value::Bytes(b"carol".to_vec())),
        ]
    }

    #[test]
    fn flush_then_read_mvcc() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("r-1.sr");
        let header = RunWriter::new(&schema(), 1, Epoch(10), 0)
            .write(&path, &rows())
            .unwrap();
        assert_eq!(header.row_count, 3);

        let mut r = RunReader::open(&path, schema(), None).unwrap();
        // Point lookup.
        let (e, row) = r.get_version(RowId(2), Epoch(20)).unwrap().unwrap();
        assert_eq!(e, Epoch(10));
        assert_eq!(row.row_id, RowId(2));
        assert!(matches!(row.columns.get(&2), Some(Value::Bytes(_))));
        // Missing.
        assert!(r.get_version(RowId(99), Epoch(20)).unwrap().is_none());
        // Scan.
        let all = r.visible_rows(Epoch(20)).unwrap();
        assert_eq!(all.len(), 3);
        // Unstamped flush omits SYS_COMMIT_TS (legacy path).
        assert!(!r.has_column(SYS_COMMIT_TS));
        assert!(all.iter().all(|row| row.commit_ts.is_none()));
    }

    /// ID: P0.5-T3 — flush preserves HLC stamps via optional SYS_COMMIT_TS;
    /// legacy runs without the column materialise commit_ts as None.
    #[test]
    fn p05_t3_sys_commit_ts_preserved_on_flush_and_legacy_is_none() {
        let dir = tempdir().unwrap();
        let stamped_path = dir.path().join("r-hlc.sr");
        let stamp = HlcTimestamp {
            physical_micros: 42_000_000,
            logical: 7,
            node_tiebreaker: 3,
        };
        let stamped = vec![
            Row::new_with_hlc(RowId(1), Epoch(10), stamp)
                .with_column(1, Value::Int64(1))
                .with_column(2, Value::Bytes(b"alice".to_vec())),
            Row::new(RowId(2), Epoch(11)) // mixed: unstamped sibling
                .with_column(1, Value::Int64(2))
                .with_column(2, Value::Bytes(b"bob".to_vec())),
        ];
        RunWriter::new(&schema(), 9, Epoch(11), 0)
            .write(&stamped_path, &stamped)
            .unwrap();
        let mut reader = RunReader::open(&stamped_path, schema(), None).unwrap();
        assert!(
            reader.has_column(SYS_COMMIT_TS),
            "stamped flush must emit optional SYS_COMMIT_TS"
        );
        let (_, row1) = reader
            .get_version(RowId(1), Epoch(20))
            .unwrap()
            .expect("row 1");
        assert_eq!(row1.commit_ts, Some(stamp));
        let (_, row2) = reader
            .get_version(RowId(2), Epoch(20))
            .unwrap()
            .expect("row 2");
        assert_eq!(row2.commit_ts, None, "Null stamp cell stays None");
        let versions = reader.visible_versions(Epoch(20)).unwrap();
        assert_eq!(versions.len(), 2);
        assert_eq!(
            versions
                .iter()
                .find(|r| r.row_id == RowId(1))
                .and_then(|r| r.commit_ts),
            Some(stamp)
        );

        // Legacy run (no stamps on write) lacks the column → always None.
        let legacy_path = dir.path().join("r-legacy.sr");
        RunWriter::new(&schema(), 10, Epoch(10), 0)
            .write(&legacy_path, &rows())
            .unwrap();
        let mut legacy = RunReader::open(&legacy_path, schema(), None).unwrap();
        assert!(!legacy.has_column(SYS_COMMIT_TS));
        let all = legacy.visible_versions(Epoch(20)).unwrap();
        assert!(all.iter().all(|r| r.commit_ts.is_none()));
    }

    #[test]
    fn visible_version_cursor_preserves_order_snapshot_and_tombstones() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("r-cursor.sr");
        let mut tombstone = Row::new(RowId(2), Epoch(2));
        tombstone.deleted = true;
        let versions = vec![
            Row::new(RowId(1), Epoch(4)).with_column(1, Value::Int64(10)),
            Row::new(RowId(2), Epoch(1)).with_column(1, Value::Int64(2)),
            tombstone,
            Row::new(RowId(3), Epoch(1)).with_column(1, Value::Int64(20)),
            Row::new(RowId(3), Epoch(3)).with_column(1, Value::Int64(23)),
            Row::new(RowId(4), Epoch(4)).with_column(1, Value::Int64(30)),
        ];
        RunWriter::new(&schema(), 7, Epoch(4), 0)
            .write(&path, &versions)
            .unwrap();

        let control = crate::ExecutionControl::new(None);
        let mut cursor = RunReader::open(&path, schema(), None)
            .unwrap()
            .into_visible_version_cursor(Epoch(2))
            .unwrap();
        let first = cursor.next_visible_version(&control).unwrap().unwrap();
        assert_eq!(first.row_id, RowId(2));
        assert!(first.deleted);
        assert_eq!(first.committed_epoch, Epoch(2));
        let second = cursor.next_visible_version(&control).unwrap().unwrap();
        assert_eq!(second.row_id, RowId(3));
        assert_eq!(second.committed_epoch, Epoch(1));
        let row = cursor.materialize(second, &control).unwrap();
        assert_eq!(row.columns.get(&1), Some(&Value::Int64(20)));
        assert!(cursor.next_visible_version(&control).unwrap().is_none());
    }

    #[test]
    fn learned_index_was_stored() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("r-2.sr");
        RunWriter::new(&schema(), 2, Epoch(1), 0)
            .write(&path, &rows())
            .unwrap();
        let header = read_header(&path).unwrap();
        assert!(
            header.index_trailer_offset != 0,
            "trailer should be present"
        );
    }

    #[test]
    fn low_level_container_still_round_trips() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("r-3.sr");
        let cols = vec![ColumnPayload {
            column_id: 1,
            type_id_tag: 8,
            encoding: Encoding::Plain,
            pages: vec![vec![1, 2, 3, 4]],
            page_stats: Vec::new(),
        }];
        let header = write_run(
            &path,
            &RunSpec {
                run_id: 1,
                schema_id: 1,
                epoch_created: 1,
                level: 0,
                flags: 0,
                sort_key_column_id: SORT_KEY_ROW_ID,
                row_count: 1,
                min_row_id: 0,
                max_row_id: 0,
                columns: &cols,
            },
        )
        .unwrap();
        let back = read_header(&path).unwrap();
        assert_eq!(back.content_hash, header.content_hash);
        assert_eq!(read_column_dir(&path, &back).unwrap().len(), 1);
    }

    fn sequence_name_schema() -> Schema {
        Schema {
            schema_id: 1,
            columns: vec![ColumnDef {
                id: 1,
                name: "sequence_name".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY),
                default_value: None,
                embedding_source: None,
            }],
            indexes: Vec::new(),
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        }
    }

    #[test]
    fn not_null_bytes_tombstone_null_is_allowed_and_live_null_is_not() {
        let schema = sequence_name_schema();
        let dir = tempdir().unwrap();

        let tombstone_path = dir.path().join("r-tombstone.sr");
        let mut tombstone = Row::new(RowId(2), Epoch(2));
        tombstone.deleted = true;
        RunWriter::new(&schema, 1, Epoch(2), 0)
            .write(
                &tombstone_path,
                &[
                    Row::new(RowId(1), Epoch(1)).with_column(1, Value::Bytes(b"accounts".to_vec())),
                    tombstone,
                ],
            )
            .unwrap();
        let mut reader = RunReader::open(&tombstone_path, schema.clone(), None).unwrap();
        reader.validate_all_pages().unwrap();

        let violation_path = dir.path().join("r-violation.sr");
        RunWriter::new(&schema, 2, Epoch(1), 0)
            .write(&violation_path, &[Row::new(RowId(1), Epoch(1))])
            .unwrap();
        let mut reader = RunReader::open(&violation_path, schema, None).unwrap();
        let err = reader.validate_all_pages().unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("sequence_name") && message.contains("NOT NULL"),
            "live NULL in a NOT NULL bytes column must still fail, got {message}"
        );
    }

    #[test]
    fn detects_corruption() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("r-4.sr");
        write_run(
            &path,
            &RunSpec {
                run_id: 1,
                schema_id: 1,
                epoch_created: 1,
                level: 0,
                flags: 0,
                sort_key_column_id: SORT_KEY_ROW_ID,
                row_count: 1,
                min_row_id: 0,
                max_row_id: 0,
                columns: &[ColumnPayload {
                    column_id: 1,
                    type_id_tag: 8,
                    encoding: Encoding::Plain,
                    pages: vec![vec![1, 2, 3]],
                    page_stats: Vec::new(),
                }],
            },
        )
        .unwrap();
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[300] ^= 0xFF;
        std::fs::write(&path, bytes).unwrap();
        let err = read_header(&path).unwrap_err();
        assert!(
            matches!(err, MongrelError::ChecksumMismatch { .. }),
            "got {err:?}"
        );
    }

    /// Phase 14.6: the direct-to-mmap placement logic must produce a byte-
    /// identical run to the in-buffer fallback. We drive `plan_run` + `place_run`
    /// into a plain `Vec<u8>` (so it's testable even where file mmap is denied —
    /// e.g. this sandbox), compare against `write_run_vec`, and additionally
    /// check that `write_run_mmap` agrees wherever a mapping can be created.
    #[test]
    fn mmap_and_vec_writers_are_byte_identical() {
        let dir = tempdir().unwrap();
        let stats = vec![PageStat {
            first_row_id: 0,
            last_row_id: 1,
            null_count: 0,
            row_count: 2,
            min: Some(vec![0]),
            max: Some(vec![9]),
            offset: 0,
            compressed_len: 0,
            uncompressed_len: 0,
        }];
        let spec = RunSpec {
            run_id: 7,
            schema_id: 1,
            epoch_created: 10,
            level: 0,
            flags: 0,
            sort_key_column_id: SORT_KEY_ROW_ID,
            row_count: 2,
            min_row_id: 0,
            max_row_id: 1,
            columns: &[
                ColumnPayload {
                    column_id: 1,
                    type_id_tag: 8,
                    encoding: Encoding::Plain,
                    pages: vec![vec![1, 2, 3, 4], vec![5, 6, 7, 8]],
                    page_stats: stats.clone(),
                },
                ColumnPayload {
                    column_id: 2,
                    type_id_tag: 8,
                    encoding: Encoding::Plain,
                    pages: vec![vec![10, 20], vec![30, 40]],
                    page_stats: stats.clone(),
                },
            ],
        };
        let trailer = b"learned-trailer-bytes";

        // (1) placement path into a Vec-backed buffer.
        let plan = plan_run(&spec, None, Some(trailer)).expect("plan");
        let mut buf = vec![0u8; plan.total];
        let h_place = place_run(&spec, None, Some(trailer), &plan, &mut buf)
            .expect("place_run into Vec succeeds");

        // (2) in-buffer fallback writer to a real file.
        let path_vec = dir.path().join("vec.sr");
        let h_vec = write_run_vec(&path_vec, &spec, None, Some(trailer)).unwrap();
        let bv = std::fs::read(&path_vec).unwrap();

        assert_eq!(h_place.content_hash, h_vec.content_hash);
        assert_eq!(h_place.footer_offset, h_vec.footer_offset);
        assert_eq!(
            buf, bv,
            "place_run and write_run_vec must be byte-identical"
        );
        assert!(read_header(&path_vec).is_ok());

        // (3) the mmap writer, when the FS supports it, must also agree. Where
        // file mmap is denied (some sandboxes), it reports the fallback sentinel
        // and `write_run_with` transparently uses the vec path instead.
        let path_mmap = dir.path().join("mmap.sr");
        match write_run_mmap(&path_mmap, &spec, None, Some(trailer)) {
            Ok(h_mmap) => {
                let bm = std::fs::read(&path_mmap).unwrap();
                assert_eq!(bm, bv, "mmap run must be byte-identical to vec run");
                assert_eq!(h_mmap.content_hash, h_vec.content_hash);
            }
            Err(e) if is_mmap_unavailable(&e) => {
                eprintln!("note: file mmap unavailable here; vec path covered (1)/(2)");
            }
            Err(e) => panic!("unexpected mmap error: {e:?}"),
        }
    }

    /// Phase 15.1: the `&self` parallel-decode path (`column_native_shared`)
    /// must yield the same `NativeColumn` as the `&mut` `column_native` path,
    /// column for column, on a multi-page run. This guards the cross-column
    /// parallel scan used by `visible_columns_native`.
    #[test]
    fn column_native_shared_matches_column_native() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("r.sr");
        // Enough rows to span >1 page (PAGE_ROWS = 65 536) so the parallel page
        // branch runs, plus a partial tail page.
        let n = 65_536 * 2 + 9;
        let id_col = NativeColumn::int64_sequence(1, n);
        let mut offsets = vec![0u32];
        let mut values = Vec::new();
        for i in 0..n {
            values.extend_from_slice(format!("v{}", i % 17).as_bytes());
            offsets.push(values.len() as u32);
        }
        let name_col = NativeColumn::Bytes {
            offsets,
            values,
            validity: vec![0xFF; n.div_ceil(8)],
        };
        let header = RunWriter::new(&schema(), 9, Epoch(5), 0)
            .write_native(&path, &[(1, id_col), (2, name_col)], n, 1)
            .unwrap();

        let mut reader =
            RunReader::open_with_cache(&path, schema(), None, None, None, 0, None, None)
                .expect("open reader");
        assert!(reader.has_mmap(), "test env must support read-only mmap");
        assert_eq!(reader.row_count(), header.row_count as usize);

        for cid in [1u16, 2] {
            let a = reader.column_native(cid).expect("column_native");
            let b = reader
                .column_native_shared(cid)
                .expect("column_native_shared");
            assert_eq!(a.len(), b.len(), "len mismatch col {cid}");
            // Byte-level equality of the typed buffers.
            match (&a, &b) {
                (
                    NativeColumn::Int64 {
                        data: da,
                        validity: va,
                    },
                    NativeColumn::Int64 {
                        data: db,
                        validity: vb,
                    },
                ) => {
                    assert_eq!(da, db, "Int64 data col {cid}");
                    assert_eq!(va, vb, "Int64 validity col {cid}");
                }
                (
                    NativeColumn::Bytes {
                        offsets: oa,
                        values: ua,
                        validity: va,
                    },
                    NativeColumn::Bytes {
                        offsets: ob,
                        values: ub,
                        validity: vb,
                    },
                ) => {
                    assert_eq!(oa, ob, "Bytes offsets col {cid}");
                    assert_eq!(ua, ub, "Bytes values col {cid}");
                    assert_eq!(va, vb, "Bytes validity col {cid}");
                }
                _ => panic!("type mismatch col {cid}: {a:?} vs {b:?}"),
            }
        }
    }

    #[test]
    fn page_cache_key_distinguishes_tables() {
        let a = page_cache_key(1, 5, 2, 3);
        let b = page_cache_key(2, 5, 2, 3);
        assert_ne!(a, b, "same run/col/page, different table must differ");
        // same table different run/col/page also differ (sanity)
        assert_ne!(page_cache_key(1, 5, 2, 3), page_cache_key(1, 6, 2, 3));
        assert_ne!(page_cache_key(1, 5, 2, 3), page_cache_key(1, 5, 2, 4));
    }

    #[test]
    fn row_writer_propagates_compression_to_system_and_user_columns() {
        use crate::columnar::{
            Compress, ALGO_LZ4_DICT, ALGO_LZ4_PLAIN, ALGO_PLAIN, ALGO_ZSTD_DICT, ALGO_ZSTD_PLAIN,
        };
        use crate::encryption::Kek;
        use mongreldb_types::hlc::HlcTimestamp;

        let dir = tempdir().unwrap();
        let sc = Schema {
            schema_id: 1,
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
                    name: "tag".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 3,
                    name: "payload".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        };
        // Mix low-cardinality ("tag" -> dictionary) and unique ("payload" -> plain) bytes,
        // plus HLC commit_ts to exercise SYS_COMMIT_TS propagation as well.
        let rows: Vec<Row> = (0..16u64)
            .map(|i| {
                let mut cols = std::collections::HashMap::new();
                cols.insert(1, Value::Int64(i as i64));
                cols.insert(
                    2,
                    if i % 5 == 0 {
                        Value::Null
                    } else {
                        Value::Bytes(if i % 2 == 0 {
                            b"even".to_vec()
                        } else {
                            b"odd".to_vec()
                        })
                    },
                );
                cols.insert(
                    3,
                    Value::Bytes(format!("unique_payload_{i:04}").into_bytes()),
                );
                Row {
                    row_id: RowId(i + 1),
                    committed_epoch: Epoch(3),
                    columns: cols,
                    deleted: false,
                    commit_ts: Some(HlcTimestamp {
                        physical_micros: 1000 + i,
                        logical: 0,
                        node_tiebreaker: 1,
                    }),
                }
            })
            .collect();

        let kek = std::sync::Arc::new(Kek::derive("test-pass", &[7u8; 16]).unwrap());

        for encrypted in [false, true] {
            for (idx, comp) in [
                Compress::Plain,
                Compress::Lz4,
                Compress::Zstd(1),
                Compress::Zstd(3),
            ]
            .into_iter()
            .enumerate()
            {
                let path = dir.path().join(format!("run_enc{encrypted}_{idx}.sr"));
                let mut writer =
                    RunWriter::new(&sc, (idx + 1) as u128, Epoch(3), 0).with_compression(comp);
                if encrypted {
                    writer = writer.with_encryption(kek.as_ref(), vec![]);
                }
                writer.write(&path, &rows).unwrap();

                // Verify encrypted runs never expose plaintext payload bytes on disk,
                // even when compression is Compress::Plain!
                if encrypted {
                    let raw_disk = std::fs::read(&path).unwrap();
                    assert!(
                        !raw_disk
                            .windows(b"unique_payload_0007".len())
                            .any(|w| w == b"unique_payload_0007"),
                        "encrypted Plain run leaked plaintext payload bytes"
                    );
                }

                let mut reader = RunReader::open(
                    &path,
                    sc.clone(),
                    if encrypted { Some(kek.clone()) } else { None },
                )
                .unwrap();
                reader.validate_all_pages().unwrap();
                let prefixes = reader.page_algo_prefixes().unwrap();
                assert!(prefixes.len() >= 7); // 4 sys cols (incl SYS_COMMIT_TS) + 3 user cols
                for (cid, _seq, prefix) in &prefixes {
                    match comp {
                        Compress::Plain => assert_eq!(
                            *prefix, ALGO_PLAIN,
                            "Plain must emit prefix 0 for col {cid}"
                        ),
                        Compress::Lz4 => assert!(
                            matches!(*prefix, ALGO_LZ4_PLAIN | ALGO_LZ4_DICT),
                            "Lz4 must emit prefix 4/5 for col {cid}, got {prefix}"
                        ),
                        Compress::Zstd(_) => assert!(
                            matches!(*prefix, ALGO_ZSTD_PLAIN | ALGO_ZSTD_DICT),
                            "Zstd must emit prefix 1/2 for col {cid}, got {prefix}"
                        ),
                    }
                }
                // Specifically verify low-cardinality Bytes col 2 uses dict under LZ4/Zstd and plain under Plain.
                let col2_prefix = prefixes.iter().find(|(cid, _, _)| *cid == 2).unwrap().2;
                match comp {
                    Compress::Plain => assert_eq!(col2_prefix, ALGO_PLAIN),
                    Compress::Lz4 => assert_eq!(col2_prefix, ALGO_LZ4_DICT),
                    Compress::Zstd(_) => assert_eq!(col2_prefix, ALGO_ZSTD_DICT),
                }
                assert_eq!(reader.all_rows().unwrap().len(), rows.len());
            }
        }
    }

    #[test]
    fn oversized_page_rejected_by_both_mmap_and_vec_writers_encrypted_and_plaintext() {
        let dir = tempdir().unwrap();
        let kek = Kek::derive("oversize-test-pass", &[9u8; 16]).unwrap();

        // Exactly at MAX_RUN_PAGE_BYTES: plaintext fits, encrypted (+16 GCM tag) exceeds!
        let boundary_page = vec![0u8; MAX_RUN_PAGE_BYTES as usize];
        let cols_boundary = vec![ColumnPayload {
            column_id: SYS_ROW_ID,
            type_id_tag: type_tag(&TypeId::Int64),
            encoding: Encoding::Plain,
            pages: vec![boundary_page],
            page_stats: Vec::new(),
        }];
        let spec_boundary = RunSpec {
            run_id: 101,
            schema_id: 0,
            epoch_created: 1,
            level: 0,
            flags: 0,
            sort_key_column_id: SYS_ROW_ID,
            row_count: 1,
            min_row_id: 1,
            max_row_id: 1,
            columns: &cols_boundary,
        };
        let enc_path = dir.path().join("enc_boundary.sr");
        let enc = crate::encryption::setup_run_encryption(&kek, &[]).unwrap();
        let err_mmap = write_run_mmap(&enc_path, &spec_boundary, Some(&enc), None).expect_err(
            "encrypted boundary page exceeding MAX_RUN_PAGE_BYTES must fail in mmap writer",
        );
        assert!(matches!(
            err_mmap,
            MongrelError::ResourceLimitExceeded { .. }
        ));
        assert!(
            !enc_path.exists(),
            "rejected mmap run must not leave a file on disk"
        );
        let err_vec = encode_run_vec(&spec_boundary, Some(enc), None).expect_err(
            "encrypted boundary page exceeding MAX_RUN_PAGE_BYTES must fail in vec writer",
        );
        assert!(matches!(
            err_vec,
            MongrelError::ResourceLimitExceeded { .. }
        ));

        // 1 byte over MAX_RUN_PAGE_BYTES fails in BOTH plaintext mmap and vec writers.
        let over_page = vec![0u8; MAX_RUN_PAGE_BYTES as usize + 1];
        let cols_over = vec![ColumnPayload {
            column_id: SYS_ROW_ID,
            type_id_tag: type_tag(&TypeId::Int64),
            encoding: Encoding::Plain,
            pages: vec![over_page],
            page_stats: Vec::new(),
        }];
        let spec_over = RunSpec {
            run_id: 102,
            schema_id: 0,
            epoch_created: 1,
            level: 0,
            flags: 0,
            sort_key_column_id: SYS_ROW_ID,
            row_count: 1,
            min_row_id: 1,
            max_row_id: 1,
            columns: &cols_over,
        };
        let plain_path = dir.path().join("plain_over.sr");
        let err_plain_mmap = write_run_mmap(&plain_path, &spec_over, None, None)
            .expect_err("plaintext oversized page must fail in mmap writer");
        assert!(matches!(
            err_plain_mmap,
            MongrelError::ResourceLimitExceeded { .. }
        ));
        assert!(!plain_path.exists());
        let err_plain_vec = encode_run_vec(&spec_over, None, None)
            .expect_err("plaintext oversized page must fail in vec writer");
        assert!(matches!(
            err_plain_vec,
            MongrelError::ResourceLimitExceeded { .. }
        ));
    }

    #[test]
    fn verified_run_cache_rejects_swapped_file_and_forged_run_id() {
        let dir = tempdir().unwrap();
        let sc = schema();
        let path_a = dir.path().join("r-1.sr");
        let path_b = dir.path().join("r-2.sr");

        let rows_a = vec![Row::new(RowId(1), Epoch(1))
            .with_column(1, Value::Int64(10))
            .with_column(2, Value::Bytes(b"alpha".to_vec()))];
        let rows_b = vec![Row::new(RowId(1), Epoch(1))
            .with_column(1, Value::Int64(20))
            .with_column(2, Value::Bytes(b"beta".to_vec()))];
        RunWriter::new(&sc, 1, Epoch(1), 0)
            .write(&path_a, &rows_a)
            .unwrap();
        RunWriter::new(&sc, 2, Epoch(1), 0)
            .write(&path_b, &rows_b)
            .unwrap();

        let verified = parking_lot::Mutex::new(HashMap::new());
        // 1. Open run 1 cleanly -> populates VerifiedRunIdentity cache.
        let r1 = RunReader::open_with_cache(
            &path_a,
            sc.clone(),
            None,
            None,
            None,
            0,
            Some(&verified),
            Some(1),
        )
        .unwrap();
        let id1 = r1.verified_identity().unwrap();
        assert_eq!(id1.run_id, 1);
        assert_eq!(verified.lock().get(&1), Some(&id1));
        drop(r1);

        // 2. Opening file with run_id=2 when expected_run_id=Some(1) must fail.
        let forged_err = RunReader::open_with_cache(
            &path_b,
            sc.clone(),
            None,
            None,
            None,
            0,
            Some(&verified),
            Some(1),
        )
        .err()
        .expect("forged run_id header must be rejected");
        assert!(
            forged_err.to_string().contains("run_id")
                && forged_err.to_string().contains("does not match expected"),
            "unexpected error: {forged_err}"
        );

        // 3. Corrupt a payload byte in place on r-1.sr WITHOUT changing run_id:
        //    even though run_id 1 is in `verified`, the file metadata/inode/mtime
        //    changed so the cache MUST NOT trust it and must catch the bad SHA-256!
        let mut raw = std::fs::read(&path_a).unwrap();
        let mid = RUN_HEADER_PAD + 2;
        raw[mid] ^= 0xFF;
        let swapped = dir.path().join("r-1.swapped");
        std::fs::write(&swapped, &raw).unwrap();
        std::fs::rename(&swapped, &path_a).unwrap();

        let corrupt_err = RunReader::open_with_cache(
            &path_a,
            sc.clone(),
            None,
            None,
            None,
            0,
            Some(&verified),
            Some(1),
        )
        .err()
        .expect("swapped/corrupted run file must force full SHA-256 reverification");
        assert!(
            matches!(corrupt_err, MongrelError::ChecksumMismatch { .. }),
            "expected ChecksumMismatch on swapped run file, got {corrupt_err:?}"
        );
    }

    #[test]
    fn run_writer_auto_stamps_clean_flag_only_when_strictly_live_and_unique() {
        let dir = tempdir().unwrap();
        let sc = schema();

        // 1. Strictly ascending unique live rows at epoch <= epoch_created -> RUN_FLAG_CLEAN.
        let clean_path = dir.path().join("clean.sr");
        let clean_rows = vec![
            Row::new(RowId(1), Epoch(1)).with_column(1, Value::Int64(10)),
            Row::new(RowId(2), Epoch(2)).with_column(1, Value::Int64(20)),
        ];
        RunWriter::new(&sc, 10, Epoch(2), 0)
            .write(&clean_path, &clean_rows)
            .unwrap();
        let r_clean = RunReader::open(&clean_path, sc.clone(), None).unwrap();
        assert!(r_clean.is_clean(), "unique live rows must auto-stamp CLEAN");

        // 2. Any tombstone disables RUN_FLAG_CLEAN.
        let tomb_path = dir.path().join("tomb.sr");
        let mut tomb = Row::new(RowId(2), Epoch(2)).with_column(1, Value::Int64(20));
        tomb.deleted = true;
        RunWriter::new(&sc, 11, Epoch(2), 0)
            .write(&tomb_path, &[clean_rows[0].clone(), tomb])
            .unwrap();
        let r_tomb = RunReader::open(&tomb_path, sc.clone(), None).unwrap();
        assert!(!r_tomb.is_clean(), "run with tombstone must not be CLEAN");

        // 3. Duplicate RowId (multi-version) disables RUN_FLAG_CLEAN.
        let dup_path = dir.path().join("dup.sr");
        let dup_rows = vec![
            Row::new(RowId(1), Epoch(1)).with_column(1, Value::Int64(10)),
            Row::new(RowId(1), Epoch(2)).with_column(1, Value::Int64(11)),
        ];
        RunWriter::new(&sc, 12, Epoch(2), 0)
            .write(&dup_path, &dup_rows)
            .unwrap();
        let r_dup = RunReader::open(&dup_path, sc, None).unwrap();
        assert!(
            !r_dup.is_clean(),
            "run with duplicate RowIds must not be CLEAN"
        );
    }

    #[test]
    fn sparse_materialize_and_zero_copy_plain_embedding_gather_match_dense() {
        let dir = tempdir().unwrap();
        let dim = 256u32;
        let sc = Schema {
            schema_id: 77,
            columns: vec![
                ColumnDef {
                    id: 1,
                    name: "id".into(),
                    ty: TypeId::Int64,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 2,
                    name: "ts".into(),
                    ty: TypeId::TimestampNanos,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 3,
                    name: "body".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
                ColumnDef {
                    id: 4,
                    name: "vec".into(),
                    ty: TypeId::Embedding { dim },
                    flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: vec![],
            colocation: vec![],
            constraints: Default::default(),
            clustered: false,
        };
        let n = 80usize;
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f32 = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((state >> 32) as u32 & 0x007F_FFFF) | 0x3F80_0000;
            f32::from_bits(bits) - 1.5
        };
        let mut rows = Vec::with_capacity(n);
        for i in 0..n {
            let emb = if i % 19 == 0 {
                Value::Null
            } else {
                Value::Embedding((0..dim).map(|_| next_f32()).collect())
            };
            rows.push(
                Row::new(RowId((i + 1) as u64), Epoch(1))
                    .with_column(1, Value::Int64(i as i64))
                    .with_column(2, Value::Int64(1_700_000_000_000_000_000 + i as i64))
                    .with_column(3, Value::Bytes(format!("row-{i}-payload").into_bytes()))
                    .with_column(4, emb),
            );
        }
        let path = dir.path().join("emb_sparse.sr");
        RunWriter::new(&sc, 77, Epoch(1), 0)
            .write(&path, &rows)
            .unwrap();
        let mut reader = RunReader::open(&path, sc.clone(), None).unwrap();
        assert!(reader.is_clean());
        let sample = vec![0usize, 5, 19, 42, 79];
        // Direct zero-copy mmap embedding gather + TimestampNanos native cached gather.
        let emb_vals = reader.gather_page_positions(4, 0, &sample).unwrap();
        let ts_vals = reader.gather_page_positions(2, 0, &sample).unwrap();
        for (k, &idx) in sample.iter().enumerate() {
            assert_eq!(emb_vals[k].as_ref(), rows[idx].columns.get(&4));
            assert_eq!(ts_vals[k].as_ref(), rows[idx].columns.get(&2));
        }
        // Sparse materialize_batch_columns matches ground truth on projection subset AND full schema.
        let sparse_proj = reader
            .materialize_batch_columns(&sample, Some(&[1, 2, 3]))
            .unwrap();
        let sparse_full = reader.materialize_batch_columns(&sample, None).unwrap();
        for (k, &idx) in sample.iter().enumerate() {
            assert_eq!(sparse_proj[k].row_id, rows[idx].row_id);
            assert_eq!(sparse_proj[k].columns.get(&1), rows[idx].columns.get(&1));
            assert_eq!(sparse_proj[k].columns.get(&2), rows[idx].columns.get(&2));
            assert_eq!(sparse_proj[k].columns.get(&3), rows[idx].columns.get(&3));
            assert!(!sparse_proj[k].columns.contains_key(&4));
            assert_eq!(sparse_full[k].columns.get(&4), rows[idx].columns.get(&4));
        }

        // Uniform-epoch override (spilled transaction run) MUST produce identical
        // `committed_epoch` in BOTH sparse and dense materialize_batch_columns.
        let mut uniform_rows = Vec::with_capacity(n);
        for i in 0..n {
            uniform_rows.push(
                Row::new(RowId((i + 1) as u64), Epoch(0))
                    .with_column(1, Value::Int64(i as i64))
                    .with_column(2, Value::Int64(1_700_000_000_000_000_000 + i as i64))
                    .with_column(3, Value::Bytes(format!("u-{i}").into_bytes())),
            );
        }
        let u_path = dir.path().join("uniform_epoch.sr");
        let mut uw = RunWriter::new(&sc, 78, Epoch(0), 0);
        uw.uniform_epoch = true;
        uw.write(&u_path, &uniform_rows).unwrap();
        let mut u_reader = RunReader::open(&u_path, sc, None).unwrap();
        u_reader.epoch_override = Some(Epoch(42));
        let all_idx: Vec<usize> = (0..n).collect();
        let dense_u = u_reader
            .materialize_batch_columns(&all_idx, Some(&[1, 3]))
            .unwrap();
        let sparse_u = u_reader
            .materialize_batch_columns(&sample, Some(&[1, 3]))
            .unwrap();
        for (k, &idx) in sample.iter().enumerate() {
            assert_eq!(dense_u[idx].committed_epoch, Epoch(42));
            assert_eq!(sparse_u[k].committed_epoch, Epoch(42));
            assert_eq!(sparse_u[k].columns.get(&1), dense_u[idx].columns.get(&1));
        }
    }

    #[test]
    fn zero_copy_mmap_and_file_fallback_respect_oversized_cache_and_encryption() {
        let dir = tempdir().unwrap();
        let plain_schema = Schema {
            schema_id: 1,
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
                    name: "blob".into(),
                    ty: TypeId::Bytes,
                    flags: ColumnFlags::empty(),
                    default_value: None,
                    embedding_source: None,
                },
            ],
            indexes: Vec::new(),
            colocation: Vec::new(),
            constraints: Default::default(),
            clustered: false,
        };
        let rows: Vec<Row> = (1..=32u64)
            .map(|i| {
                // Incompressible-ish bytes so compressed page exceeds tiny 128B shard cap.
                let blob: Vec<u8> = (0..256)
                    .map(|j| ((i.wrapping_mul(31) ^ (j as u64).wrapping_mul(17)) & 0xFF) as u8)
                    .collect();
                Row::new(RowId(i), Epoch(1))
                    .with_column(1, Value::Int64(i as i64))
                    .with_column(2, Value::Bytes(blob))
            })
            .collect();

        // 1. Plaintext run: mmap borrowed zero-copy + oversized page does NOT evict hot shard entry.
        let plain_path = dir.path().join("plain.sr");
        RunWriter::new(&plain_schema, 101, Epoch(1), 0)
            .with_plain()
            .write(&plain_path, &rows)
            .unwrap();
        // Single-shard 128-byte raw cache so the ~8 KiB blob page is oversized while
        // a 32-byte hot metadata entry fits.
        let raw_cache = Arc::new(crate::cache::Sharded::new(1, || {
            crate::cache::PageCache::new(128)
        }));
        let hot_key = [0xABu8; 32];
        raw_cache.lock(&hot_key).insert(crate::page::CachedPage {
            committed_epoch: Epoch(1),
            content_hash: hot_key,
            bytes: bytes::Bytes::from_static(&[0x55; 32]),
        });
        let mut reader = RunReader::open_with_cache(
            &plain_path,
            plain_schema.clone(),
            None,
            Some(Arc::clone(&raw_cache)),
            None,
            1,
            None,
            None,
        )
        .unwrap();
        assert!(reader.has_mmap());
        let expected_bytes = {
            let mmap_page = reader.read_page(2, 0).unwrap();
            assert!(
                matches!(mmap_page, PageBytes::Borrowed(_)),
                "unencrypted mmap miss must borrow directly without copying"
            );
            let shared_page = reader.read_page_shared(2, 0).unwrap();
            assert!(matches!(shared_page, PageBytes::Borrowed(_)));
            assert_eq!(&*mmap_page, &*shared_page);
            mmap_page.to_vec()
        };
        // Hot metadata entry must remain intact (oversized page rejected pre-copy).
        assert_eq!(raw_cache.len(), 1);
        assert!(raw_cache
            .lock(&hot_key)
            .get(&hot_key, Snapshot::unbounded())
            .is_some());

        // File-read fallback (no mmap) must return identical bytes and preserve hot entry.
        reader.mmap = None;
        let file_page = reader.read_page(2, 0).unwrap();
        assert!(matches!(file_page, PageBytes::Owned(_)));
        assert_eq!(&*file_page, expected_bytes.as_slice());
        assert_eq!(raw_cache.len(), 1);

        // 2. Encrypted run: decrypts cleanly on both mmap and file fallback, caches
        //    ONLY ciphertext, and fails closed if ciphertext is tampered.
        let mut enc_schema = plain_schema.clone();
        enc_schema.columns[1].flags = enc_schema.columns[1].flags.with(ColumnFlags::ENCRYPTED);
        let kek =
            Arc::new(crate::encryption::Kek::from_raw_key(&[0x33u8; 32], &[0x44u8; 16]).unwrap());
        let enc_path = dir.path().join("enc.sr");
        RunWriter::new(&enc_schema, 102, Epoch(1), 0)
            .with_plain()
            .with_encryption(kek.as_ref(), Vec::new())
            .write(&enc_path, &rows)
            .unwrap();
        let big_cache = Arc::new(crate::cache::Sharded::new(1, || {
            crate::cache::PageCache::new(1 << 20)
        }));
        let enc_reader = RunReader::open_with_cache(
            &enc_path,
            enc_schema.clone(),
            Some(Arc::clone(&kek)),
            Some(Arc::clone(&big_cache)),
            None,
            1,
            None,
            None,
        )
        .unwrap();
        let dec1 = enc_reader.read_page(2, 0).unwrap();
        assert!(matches!(dec1, PageBytes::Owned(_)));
        // Cached entry must be ciphertext (different from decrypted plaintext!).
        let key = enc_reader.page_cache_key_for_run(2, 0);
        let cached_raw = big_cache
            .lock(&key)
            .get(&key, Snapshot::unbounded())
            .expect("ciphertext must be cached");
        assert_ne!(cached_raw.as_ref(), &*dec1);
        // Cache hit must still decrypt to identical plaintext.
        let dec2 = enc_reader.read_page(2, 0).unwrap();
        assert_eq!(&*dec1, &*dec2);
        // File-read fallback on encrypted run (with cold cache).
        let mut enc_file_reader =
            RunReader::open(&enc_path, enc_schema.clone(), Some(Arc::clone(&kek))).unwrap();
        enc_file_reader.mmap = None;
        let dec3 = enc_file_reader.read_page(2, 0).unwrap();
        assert_eq!(&*dec1, &*dec3);
        // Tampered cached ciphertext must fail AEAD authentication closed.
        let mut bad = cached_raw.to_vec();
        bad[0] ^= 0xFF;
        big_cache.lock(&key).insert(crate::page::CachedPage {
            committed_epoch: Epoch(1),
            content_hash: key,
            bytes: bytes::Bytes::from(bad),
        });
        assert!(
            enc_reader.read_page(2, 0).is_err(),
            "tampered encrypted page must fail closed"
        );
    }

    #[test]
    fn replaced_run_file_under_same_run_id_uses_disjoint_cache_keys() {
        // Wave 2 P0-02: replacing an immutable `.sr` file with a different
        // checksum-valid run carrying the EXACT same `(table_id, run_id)` must
        // derive a disjoint cache/single-flight key so shared decoded/embedding/
        // raw caches never serve stale data from the replaced file identity.
        let dir = tempdir().unwrap();
        let kek = Arc::new(crate::encryption::Kek::from_raw_key(&[0x5A; 32], &[0x44; 16]).unwrap());
        let shared_raw = Arc::new(crate::cache::Sharded::new(1, || {
            crate::cache::PageCache::new(1 << 20)
        }));
        let shared_decoded = Arc::new(crate::cache::Sharded::new(1, || {
            crate::cache::DecodedPageCache::new(1 << 20)
        }));
        let shared_decoded_sf =
            Arc::new(crate::cache::SingleFlight::new(crate::cache::CACHE_SHARDS));

        for encrypted in [false, true] {
            let mut schema = Schema {
                schema_id: 1,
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
                        name: "body".into(),
                        ty: TypeId::Bytes,
                        flags: if encrypted {
                            ColumnFlags::empty().with(ColumnFlags::ENCRYPTED)
                        } else {
                            ColumnFlags::empty()
                        },
                        default_value: None,
                        embedding_source: None,
                    },
                ],
                ..Schema::default()
            };
            if encrypted {
                schema.columns[0].flags = schema.columns[0].flags.with(ColumnFlags::ENCRYPTED);
            }
            let path = dir.path().join(format!("same_id_{encrypted}.sr"));
            let row_v1 = vec![Row::new(RowId(1), Epoch(1))
                .with_column(1, Value::Int64(1))
                .with_column(2, Value::Bytes(b"first-run-secret-v1".to_vec()))];
            let row_v2 = vec![Row::new(RowId(1), Epoch(1))
                .with_column(1, Value::Int64(1))
                .with_column(2, Value::Bytes(b"second-run-fresh-v2".to_vec()))];

            let kek_opt = encrypted.then(|| Arc::clone(&kek));
            let write_run = |rows: &[Row]| {
                let mut w = RunWriter::new(&schema, 777, Epoch(1), 0).with_plain();
                if let Some(ref k) = kek_opt {
                    w = w.with_encryption(k.as_ref(), Vec::new());
                }
                w.write(&path, rows).unwrap();
            };
            write_run(&row_v1);
            let mut r1 = RunReader::open_with_cache(
                &path,
                schema.clone(),
                kek_opt.clone(),
                Some(Arc::clone(&shared_raw)),
                Some(Arc::clone(&shared_decoded)),
                42,
                None,
                Some(777),
            )
            .unwrap();
            r1.decoded_inflight = Some(Arc::clone(&shared_decoded_sf));
            let k1 = r1.page_cache_key_for_run(2, 0);
            let got1 = r1.get_version(RowId(1), Epoch(1)).unwrap().unwrap().1;
            assert_eq!(
                got1.columns.get(&2),
                Some(&Value::Bytes(b"first-run-secret-v1".to_vec()))
            );

            // Replace the file in place with a different valid run using the
            // exact same `(table_id = 42, run_id = 777)`.
            std::fs::remove_file(&path).unwrap();
            write_run(&row_v2);
            let mut r2 = RunReader::open_with_cache(
                &path,
                schema,
                kek_opt,
                Some(Arc::clone(&shared_raw)),
                Some(Arc::clone(&shared_decoded)),
                42,
                None,
                Some(777),
            )
            .unwrap();
            r2.decoded_inflight = Some(Arc::clone(&shared_decoded_sf));
            let k2 = r2.page_cache_key_for_run(2, 0);
            assert_ne!(
                k1, k2,
                "encrypted={encrypted}: replaced run under same run_id must produce disjoint cache key"
            );
            let got2 = r2.get_version(RowId(1), Epoch(1)).unwrap().unwrap().1;
            assert_eq!(
                got2.columns.get(&2),
                Some(&Value::Bytes(b"second-run-fresh-v2".to_vec()))
            );
        }
    }
}
