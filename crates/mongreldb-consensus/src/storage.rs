//! Durable per-group consensus storage (spec section 11.2, S2B-002).
//!
//! Layout under the group directory (`<group dir>/raft/`):
//!
//! ```text
//! raft/hard-state            vote + last committed log id (atomic frame)
//! raft/log/seg-<first>.seg   append-only log segments, checksummed frames
//! raft/log/PURGED            last purged log id (atomic frame)
//! raft/membership            last applied membership (written by state_machine)
//! raft/state/applied         apply checkpoint (written by state_machine)
//! raft/snapshot/             snapshot data + metadata (written by state_machine)
//! ```
//!
//! # Framing (mirrors `mongreldb-core`'s catalog idiom)
//!
//! Atomic files are `MAGIC(8) | sha256(body) | body`, written to a temporary
//! file, fsynced, renamed into place, and sealed with a parent-directory
//! fsync. Log segments are sequences of frames `len u32 LE | body |
//! sha256(body)`; the first frame of a segment is its header. Every body
//! starts with a little-endian `u32` format version; unknown versions fail
//! closed (spec section 4.10).
//!
//! # fsync contract (S2B-002, openraft storage contract)
//!
//! - `save_vote` fsyncs `hard-state` **before returning**.
//! - Log appends honor [`FsyncPolicy`]: the durable default
//!   ([`FsyncPolicy::PerAppend`]) fsyncs before the flush callback fires;
//!   [`FsyncPolicy::Deferred`] batches fsyncs on an interval and fires
//!   callbacks only after the batch fsync, so acknowledged entries are always
//!   durable.
//! - Recovery tolerates a torn tail (crash mid-append) by truncating the
//!   segment to the last good frame; a checksum failure anywhere else fails
//!   closed with [`StoreError::Corrupt`].
//!
//! # LeaderDisk completion registry (Stage 2C, spec section 11.3)
//!
//! A `LeaderDisk` proposal registers a waiter keyed by its command id. The
//! waiter is bound when the leader appends the entry carrying that command
//! (blank and membership entries never bind) and is signaled **only after
//! the segment fsync covering the entry completes** — [`FsyncPolicy::PerAppend`]
//! signals immediately after the append's fsync, [`FsyncPolicy::Deferred`]
//! signals from the background flusher after the batch fsync, riding the
//! same durability boundary as the flush callbacks. A crash before the
//! fsync therefore never produces an acknowledgment. Waiters whose entries
//! are truncated before their fsync (leadership lost; the entry was only
//! leader-local) are failed with [`LeaderDiskDrop::Truncated`]: they can
//! never become durable under that command.
//!
//! # Fault hooks (FND-006)
//!
//! `raft.hard_state.write.before` / `raft.hard_state.write.after`,
//! `raft.log.append.before` / `raft.log.append.after`,
//! `raft.log.fsync.before` / `raft.log.fsync.after`.

use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::RangeBounds;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use mongreldb_types::hlc::HlcTimestamp;
use openraft::storage::{IOFlushed, LogState, RaftLogReader, RaftLogStorage};
use openraft::type_config::TypeConfigExt;
use openraft::{EntryPayload, ErrorSubject, ErrorVerb};
use sha2::{Digest, Sha256};
use tokio::sync::oneshot;

use crate::identity::{MongrelRaftConfig, RaftLogEntry, RaftLogId, RaftStorageError, RaftVote};
use openraft::type_config::alias::CommittedLeaderIdOf;

/// Current durable format version written by this module.
const FORMAT_VERSION: u32 = 1;

const HARD_STATE_MAGIC: &[u8; 8] = b"MRFT-HS1";
const PURGED_MAGIC: &[u8; 8] = b"MRFT-PG1";
const SEGMENT_MAGIC: &[u8; 8] = b"MRFTSEG1";

/// Errors produced by consensus storage.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
    /// Filesystem failure while reading, writing, syncing, or renaming.
    #[error("storage io error on {path} during {verb}: {source}")]
    Io {
        /// The file or directory operated on.
        path: PathBuf,
        /// What was being done (`read`, `write`, `fsync`, `rename`, ...).
        verb: &'static str,
        /// The underlying error.
        source: io::Error,
    },
    /// A checksummed file or frame failed verification, or an unknown format
    /// version was found. Always fails closed.
    #[error("corrupt storage file {path}: {reason}")]
    Corrupt {
        /// The offending file.
        path: PathBuf,
        /// Why it is considered corrupt.
        reason: String,
    },
}

impl StoreError {
    pub(crate) fn io<'a>(
        path: &'a Path,
        verb: &'static str,
    ) -> impl FnOnce(io::Error) -> Self + 'a {
        move |source| StoreError::Io {
            path: path.to_path_buf(),
            verb,
            source,
        }
    }

    pub(crate) fn corrupt(path: &Path, reason: impl Into<String>) -> Self {
        StoreError::Corrupt {
            path: path.to_path_buf(),
            reason: reason.into(),
        }
    }

    fn fault(path: &Path, verb: &'static str, fault: mongreldb_fault::Fault) -> Self {
        StoreError::Io {
            path: path.to_path_buf(),
            verb,
            source: io::Error::other(fault),
        }
    }
}

/// Converts a [`StoreError`] into openraft's storage error type.
pub(crate) fn raft_storage_error(
    subject: ErrorSubject<MongrelRaftConfig>,
    verb: ErrorVerb,
    err: StoreError,
) -> RaftStorageError {
    RaftStorageError::new(subject, verb, MongrelRaftConfig::err_from_error(&err))
}

/// Log-append fsync policy (S2B-002). The default is durable.
#[derive(Debug, Clone, Default)]
pub enum FsyncPolicy {
    /// Fsync the active segment before the append's flush callback fires.
    #[default]
    PerAppend,
    /// Batch fsyncs on a fixed interval; flush callbacks fire only after the
    /// batch fsync completes, so acknowledged entries are always durable.
    /// A crash may delay acknowledgment, never acknowledge a lost entry.
    Deferred {
        /// How often the background flusher fsyncs and releases callbacks.
        interval: Duration,
    },
}

/// Configuration for consensus storage.
#[derive(Debug, Clone)]
pub struct StorageConfig {
    /// Log append fsync policy; durable default.
    pub fsync_policy: FsyncPolicy,
    /// Roll the active log segment once it exceeds this many bytes.
    pub segment_roll_bytes: u64,
}

impl Default for StorageConfig {
    fn default() -> Self {
        StorageConfig {
            fsync_policy: FsyncPolicy::PerAppend,
            segment_roll_bytes: 8 * 1024 * 1024,
        }
    }
}

// ---------------------------------------------------------------------------
// Checksummed frame helpers (shared with state_machine).
// ---------------------------------------------------------------------------

/// Serializes `value` with a leading format version.
pub(crate) fn encode_versioned<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, StoreError> {
    let payload = bincode::serialize(value)
        .map_err(|e| StoreError::corrupt(Path::new("<encode>"), e.to_string()))?;
    let mut body = Vec::with_capacity(4 + payload.len());
    body.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    body.extend_from_slice(&payload);
    Ok(body)
}

/// Parses a versioned body, failing closed on unknown versions.
pub(crate) fn decode_versioned<T: for<'de> serde::Deserialize<'de>>(
    path: &Path,
    body: &[u8],
) -> Result<T, StoreError> {
    if body.len() < 4 {
        return Err(StoreError::corrupt(
            path,
            "body shorter than format version",
        ));
    }
    let version = u32::from_le_bytes(body[..4].try_into().expect("slice len"));
    if version != FORMAT_VERSION {
        return Err(StoreError::corrupt(
            path,
            format!("unsupported format version {version} (supported {FORMAT_VERSION})"),
        ));
    }
    bincode::deserialize(&body[4..]).map_err(|e| StoreError::corrupt(path, e.to_string()))
}

/// Writes `MAGIC | sha256(body) | body` atomically (tmp + rename + dir fsync).
/// The temporary file is fsynced before the rename and the parent directory
/// after it, so the file is durable when this returns.
pub(crate) fn write_frame_file(
    dir: &Path,
    name: &str,
    magic: &[u8; 8],
    body: &[u8],
) -> Result<(), StoreError> {
    let final_path = dir.join(name);
    let tmp_path = dir.join(format!("{name}.tmp"));
    let hash = Sha256::digest(body);
    {
        let mut file = File::create(&tmp_path).map_err(StoreError::io(&tmp_path, "create"))?;
        file.write_all(magic)
            .and_then(|()| file.write_all(&hash))
            .and_then(|()| file.write_all(body))
            .map_err(StoreError::io(&tmp_path, "write"))?;
        file.sync_all()
            .map_err(StoreError::io(&tmp_path, "fsync"))?;
    }
    std::fs::rename(&tmp_path, &final_path).map_err(StoreError::io(&final_path, "rename"))?;
    fsync_dir(dir)?;
    Ok(())
}

/// Reads an atomic frame file; `Ok(None)` when it does not exist.
pub(crate) fn read_frame_file(path: &Path, magic: &[u8; 8]) -> Result<Option<Vec<u8>>, StoreError> {
    let mut bytes = Vec::new();
    match File::open(path) {
        Ok(mut file) => {
            file.read_to_end(&mut bytes)
                .map_err(StoreError::io(path, "read"))?;
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(StoreError::io(path, "open")(e)),
    }
    if bytes.len() < 8 + 32 || &bytes[..8] != magic {
        return Err(StoreError::corrupt(path, "bad magic or truncated header"));
    }
    let (tag, body) = bytes[8..].split_at(32);
    let calc = Sha256::digest(body);
    if tag != calc.as_slice() {
        return Err(StoreError::corrupt(path, "checksum mismatch"));
    }
    Ok(Some(body.to_vec()))
}

/// Fsyncs a directory so a rename/create inside it is durable.
pub(crate) fn fsync_dir(dir: &Path) -> Result<(), StoreError> {
    mongreldb_types::durability::sync_directory(dir).map_err(StoreError::io(dir, "dir fsync"))
}

/// Resolves the directory path that holds `path`'s entry, mapping an empty
/// parent (single-component relative path such as `"node"`) to `"."`.
pub(crate) fn parent_dir_or_dot(path: &Path) -> Option<&Path> {
    path.parent().map(|parent| {
        if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        }
    })
}

/// Computes `(missing_dirs_leaf_to_root, existing_anchor_dir)` for
/// [`create_dir_all_durable`], resolving empty parents on fresh relative paths
/// (such as `"node/raft/log"`) to `"."`.
fn collect_missing_and_anchor(path: &Path) -> Result<(Vec<PathBuf>, PathBuf), StoreError> {
    let mut missing = Vec::new();
    let mut cursor = path;
    let anchor = loop {
        if cursor
            .try_exists()
            .map_err(StoreError::io(cursor, "stat"))?
        {
            break cursor.to_path_buf();
        }
        missing.push(cursor.to_path_buf());
        match parent_dir_or_dot(cursor) {
            Some(parent) if parent != cursor => cursor = parent,
            _ => break PathBuf::from("."),
        }
    };
    Ok((missing, anchor))
}

/// Creates `path` and any missing ancestor directories, then invokes `sync_dir`
/// on `path` and every ancestor up to `"."` (for relative paths) or the
/// filesystem root (for absolute paths) so fresh creations, partial retries,
/// and full retries after a prior `fsync_dir` failure are all power-loss
/// durable regardless of directory depth.
fn create_dir_all_durable_with(
    path: &Path,
    sync_dir: &mut impl FnMut(&Path) -> Result<(), StoreError>,
) -> Result<(), StoreError> {
    let (missing, _existing_anchor) = collect_missing_and_anchor(path)?;
    for dir in missing.iter().rev() {
        match std::fs::create_dir(dir) {
            Ok(()) => {}
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
            Err(err) => return Err(StoreError::io(dir, "create dir")(err)),
        }
    }
    // Walk and synchronize the complete ancestor chain from `path` up to `"."`
    // or filesystem root so arbitrary depths and retries after interrupted
    // creation/fsync never leave newly created ancestors unsynced.
    let mut cursor: Option<&Path> = Some(path);
    while let Some(dir) = cursor {
        sync_dir(dir)?;
        cursor = parent_dir_or_dot(dir).filter(|next| *next != dir);
    }
    Ok(())
}

/// Creates `path` and any missing ancestor directories, then fsyncs every
/// directory along the path chain up to `"."` or filesystem root so the entire
/// hierarchy is power-loss durable across fresh creation and retries.
pub(crate) fn create_dir_all_durable(path: &Path) -> Result<(), StoreError> {
    create_dir_all_durable_with(path, &mut fsync_dir)
}

// ---------------------------------------------------------------------------
// Hard state (vote + committed)
// ---------------------------------------------------------------------------

/// Persisted hard state: the vote (term/voted-for) and the last committed
/// log id openraft asked us to remember.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
struct HardState {
    vote: Option<RaftVote>,
    committed: Option<RaftLogId>,
}

struct HardStateStore {
    dir: PathBuf,
}

impl HardStateStore {
    fn path(&self) -> PathBuf {
        self.dir.join("hard-state")
    }

    fn load(&self) -> Result<HardState, StoreError> {
        match read_frame_file(&self.path(), HARD_STATE_MAGIC)? {
            None => Ok(HardState::default()),
            Some(body) => decode_versioned(&self.path(), &body),
        }
    }

    /// Persists hard state and fsyncs **before returning** (openraft's vote
    /// contract; S2B-002).
    fn save(&self, state: &HardState) -> Result<(), StoreError> {
        let path = self.path();
        mongreldb_fault::inject("raft.hard_state.write.before")
            .map_err(|f| StoreError::fault(&path, "write", f))?;
        let body = encode_versioned(state)?;
        write_frame_file(&self.dir, "hard-state", HARD_STATE_MAGIC, &body)?;
        mongreldb_fault::inject("raft.hard_state.write.after")
            .map_err(|f| StoreError::fault(&path, "write", f))?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Log segments
// ---------------------------------------------------------------------------

struct SegmentMeta {
    /// First log index stored in the segment (from its header frame).
    first_index: u64,
    path: PathBuf,
}

/// Location of one entry frame inside a segment file.
#[derive(Debug, Clone, Copy)]
struct FrameLoc {
    /// Index into `LogInner::segments`.
    segment: usize,
    /// Byte offset of the frame start.
    offset: u64,
}

/// In-memory index metadata for one retained raft log entry.
#[derive(Debug, Clone, Copy)]
struct IndexedEntry {
    log_id: RaftLogId,
    loc: FrameLoc,
    commit_ts: Option<HlcTimestamp>,
}

/// Leaf metadata snapshot for O(1) non-blocking commit-timestamp floor reads.
/// Kept behind its own tiny mutex so proposal stamping NEVER waits behind
/// segment rollover, truncation, purge, or fsync disk I/O.
#[derive(Debug, Clone, Copy, Default)]
struct CommitTsFloorMeta {
    last_purged_index: Option<u64>,
    max_purged_commit_ts: Option<HlcTimestamp>,
    max_retained_commit_ts: Option<HlcTimestamp>,
}

/// Dedicated leaf registry for LeaderDisk waiters; kept behind its own tiny
/// mutex so proposal sequencing NEVER blocks on segment rollover, truncation,
/// purge, or fsync disk I/O held under `LogInner`.
#[derive(Default)]
struct LeaderDiskRegistry {
    closed: bool,
    next_waiter_generation: u64,
    waiters: HashMap<[u8; 16], LeaderDiskWaiter>,
}

/// Structured cached outcome of [`SharedLog::close`] so repeated or recovered
/// close calls preserve the original `StoreError::Io` path, verb, and
/// `io::ErrorKind`.
#[derive(Clone)]
struct CachedCloseError {
    path: PathBuf,
    verb: &'static str,
    kind: io::ErrorKind,
    message: String,
}

struct LogInner {
    /// `raft/log/` directory.
    dir: PathBuf,
    segments: Vec<SegmentMeta>,
    /// index -> entry metadata; entries `<= last_purged` absent.
    index: BTreeMap<u64, IndexedEntry>,
    last_purged: Option<RaftLogId>,
    /// Whether durable Raft hard state (`vote` or `committed`) exists on disk;
    /// updated under `fsync_lock -> inner` so [`SharedLog::seal_if_empty`]
    /// atomically excludes concurrent pre-detach `save_vote` / `save_committed`
    /// RPCs.
    has_hard_state: bool,
    /// Highest commit timestamp observed among entries currently retained in
    /// `index` (mirrored to `commit_ts_meta` for non-blocking O(1) reads).
    max_retained_commit_ts: Option<HlcTimestamp>,
    /// Highest commit timestamp observed among entries purged during this open
    /// generation (mirrored to `commit_ts_meta`).
    max_purged_commit_ts: Option<HlcTimestamp>,
    /// Highest log index known fsynced to disk in this open generation;
    /// initialized conservatively to `None` on reopen so even an index-0
    /// initial membership frame in the recovered active segment is fsynced
    /// before any subsequent hard-state write.
    flushed_watermark: Option<u64>,
    /// Set to `true` atomically under `inner` when [`SharedLog::close`] or
    /// [`SharedLog::seal_if_empty`] seals the log; rejects all subsequent
    /// appends, hard-state writes, truncations, purges, deferred callbacks,
    /// and waiter registrations.
    closed: bool,
    /// Recorded outcome of the first [`SharedLog::close`] call (or
    /// `Some(Ok(()))` when sealed empty for local restore) so repeated calls
    /// preserve the exact structured error category and `io::ErrorKind`.
    close_outcome: Option<Result<(), CachedCloseError>>,
    /// Append handle for the last segment.
    active: Option<File>,
    /// Byte length of the active segment.
    active_len: u64,
    /// Entries stored in the active segment (drives rolling).
    active_entry_count: u64,
    /// Flush callbacks waiting for the next Deferred fsync.
    pending: Vec<IOFlushed<MongrelRaftConfig>>,
    flusher_spawned: bool,
    stop: Arc<AtomicBool>,
    config: StorageConfig,
}

impl LogInner {
    fn active_segment_ordinal(&self) -> usize {
        self.segments.len() - 1
    }

    fn last_indexed(&self) -> Option<RaftLogId> {
        self.index
            .values()
            .next_back()
            .map(|entry| entry.log_id)
            .or(self.last_purged)
    }

    /// Recounts entries located in the active segment (after truncate/purge).
    fn recount_active_entries(&mut self) {
        if self.segments.is_empty() {
            self.active_entry_count = 0;
            return;
        }
        let ordinal = self.active_segment_ordinal();
        self.active_entry_count = self
            .index
            .values()
            .filter(|entry| entry.loc.segment == ordinal)
            .count() as u64;
    }

    /// Recomputes [`Self::max_retained_commit_ts`] after truncation, purge, or
    /// a defensive conflicting overwrite.
    fn recompute_max_retained_commit_ts(&mut self) {
        let mut max_ts: Option<HlcTimestamp> = None;
        for entry in self.index.values() {
            if let Some(ts) = entry.commit_ts {
                max_ts = Some(max_ts.map_or(ts, |known| known.max(ts)));
            }
        }
        self.max_retained_commit_ts = max_ts;
    }
}

/// Reads the frame starting at `offset`; returns `(body, next_offset)`.
fn read_frame_at(path: &Path, offset: u64) -> Result<(Vec<u8>, u64), StoreError> {
    let mut file = File::open(path).map_err(StoreError::io(path, "open"))?;
    file.seek(SeekFrom::Start(offset))
        .map_err(StoreError::io(path, "seek"))?;
    let mut len_buf = [0u8; 4];
    file.read_exact(&mut len_buf)
        .map_err(StoreError::io(path, "read"))?;
    let body_len = u32::from_le_bytes(len_buf) as usize;
    let mut body = vec![0u8; body_len];
    file.read_exact(&mut body)
        .map_err(StoreError::io(path, "read"))?;
    let mut hash = [0u8; 32];
    file.read_exact(&mut hash)
        .map_err(StoreError::io(path, "read"))?;
    let calc = Sha256::digest(&body);
    if hash != calc.as_slice() {
        return Err(StoreError::corrupt(path, "frame checksum mismatch"));
    }
    Ok((body, offset + 4 + body_len as u64 + 32))
}

fn encode_frame(body: &[u8]) -> Vec<u8> {
    let hash = Sha256::digest(body);
    let mut out = Vec::with_capacity(4 + body.len() + 32);
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    out.extend_from_slice(&hash);
    out
}

fn segment_name(first_index: u64) -> String {
    format!("seg-{first_index:020}.seg")
}

// ---------------------------------------------------------------------------
// LeaderDisk completion registry (S2C)
// ---------------------------------------------------------------------------

/// Why a LeaderDisk waiter resolved without a durability signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeaderDiskDrop {
    /// The entry was truncated (leadership lost) before the fsync covering
    /// it completed, so the command can never become leader-local durable
    /// here. Only ever sent for entries proposed in the node's current
    /// term; conflicting old-term entries are exactly what raft truncates.
    Truncated,
    /// The log store was closed before the fsync covering the entry.
    Closed,
}

/// One in-flight LeaderDisk waiter (command id → post-fsync signal).
struct LeaderDiskWaiter {
    /// Unique registration generation (prevents ABA deregistration of a newer
    /// waiter sharing the same command id).
    generation: u64,
    /// Expected committed leader id (`None` only in low-level unit tests).
    expected_leader: Option<CommittedLeaderIdOf<MongrelRaftConfig>>,
    /// Expected leader-stamped commit timestamp (`None` only in low-level unit
    /// tests). Pairing `(command_id, expected_leader, expected_commit_ts)`
    /// prevents a Quorum proposal or replicated follower entry with the same
    /// command id from binding a different LeaderDisk proposal's waiter.
    expected_commit_ts: Option<HlcTimestamp>,
    /// The appended entry's log id; `None` until the exact matching entry is
    /// appended.
    log_id: Option<RaftLogId>,
    /// Signaled strictly after the segment fsync covering `log_id`.
    signal: oneshot::Sender<Result<RaftLogId, LeaderDiskDrop>>,
}

/// Generation-scoped RAII guard that removes a LeaderDisk waiter registration
/// on drop if and only if the same generation is still registered. Ensures
/// external task abortion / future drop cleans up immediately without ever
/// disturbing a newer waiter sharing the same command id.
pub(crate) struct LeaderDiskWaiterGuard {
    shared: SharedLog,
    command_id: [u8; 16],
    generation: u64,
    active: bool,
}

impl LeaderDiskWaiterGuard {
    /// Disarms automatic cleanup after the waiter has already been consumed by
    /// durability completion.
    pub(crate) fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for LeaderDiskWaiterGuard {
    fn drop(&mut self) {
        if self.active {
            self.shared
                .deregister_leader_disk_waiter_gen(self.command_id, self.generation);
        }
    }
}

/// Removes from `registry` every waiter whose bound entry index is at or below
/// `watermark` (the highest appended index when an fsync began). Must only
/// be called after that fsync completed successfully.
fn covered_signals(registry: &mut LeaderDiskRegistry, watermark: u64) -> Vec<LeaderDiskWaiter> {
    let covered: Vec<[u8; 16]> = registry
        .waiters
        .iter()
        .filter_map(|(command_id, waiter)| {
            waiter
                .log_id
                .filter(|log_id| log_id.index <= watermark)
                .map(|_| *command_id)
        })
        .collect();
    covered
        .into_iter()
        .filter_map(|command_id| registry.waiters.remove(&command_id))
        .collect()
}

/// Result of reading a log range together with an atomic purge-gap check.
pub(crate) enum CheckedEntries {
    /// Requested entries read in log order.
    Entries(Vec<RaftLogEntry>),
    /// A purge crossed the requested lower boundary (`purged_index`).
    PurgedGap { purged_index: u64 },
}

/// Shared read access to the log, used by the log reader and by
/// `RaftCommitLog::read_committed` (same-crate only).
#[derive(Clone)]
pub(crate) struct SharedLog {
    inner: Arc<Mutex<LogInner>>,
    /// Serializes segment fsync / truncation / close / hard-state ordering
    /// without blocking metadata readers.
    /// Lock ordering: ALWAYS `fsync_lock` -> `inner` -> (`commit_ts_meta` | `waiters`).
    fsync_lock: Arc<Mutex<()>>,
    /// Dedicated leaf mutex for O(1) commit-timestamp floor reads; never held
    /// across any disk I/O (including rollover, truncation, purge, or fsync).
    commit_ts_meta: Arc<Mutex<CommitTsFloorMeta>>,
    /// Dedicated leaf mutex for LeaderDisk waiter registrations; never held
    /// across any disk I/O so LeaderDisk proposal sequencing cannot stall
    /// behind segment rollover, purge, or truncate.
    waiters: Arc<Mutex<LeaderDiskRegistry>>,
}

impl SharedLog {
    fn lock(&self) -> Result<MutexGuard<'_, LogInner>, StoreError> {
        self.inner
            .lock()
            .map_err(|_| StoreError::corrupt(Path::new("<lock>"), "log lock poisoned"))
    }

    fn fsync_guard(&self) -> Result<MutexGuard<'_, ()>, StoreError> {
        self.fsync_lock
            .lock()
            .map_err(|_| StoreError::corrupt(Path::new("<lock>"), "log fsync lock poisoned"))
    }

    fn waiters_lock(&self) -> Result<MutexGuard<'_, LeaderDiskRegistry>, StoreError> {
        self.waiters
            .lock()
            .map_err(|_| StoreError::corrupt(Path::new("<lock>"), "leader-disk lock poisoned"))
    }

    fn publish_commit_ts_meta(&self, inner: &LogInner) {
        if let Ok(mut meta) = self.commit_ts_meta.lock() {
            meta.last_purged_index = inner.last_purged.map(|id| id.index);
            meta.max_purged_commit_ts = inner.max_purged_commit_ts;
            meta.max_retained_commit_ts = inner.max_retained_commit_ts;
        }
    }

    /// The last log id openraft should know about (last entry or purged point).
    #[allow(dead_code)] // exercised by unit tests and get_log_state's callers
    pub(crate) fn last_log_id(&self) -> Result<Option<RaftLogId>, StoreError> {
        Ok(self.lock()?.last_indexed())
    }

    /// The last purged log id, if any.
    #[allow(dead_code)] // exercised through RaftLogStorage::get_log_state
    pub(crate) fn last_purged_log_id(&self) -> Result<Option<RaftLogId>, StoreError> {
        Ok(self.lock()?.last_purged)
    }

    /// Registers a LeaderDisk completion waiter bound to one exact proposal
    /// (`command_id`, `expected_leader`, `expected_commit_ts`). Returns both a
    /// generation-scoped RAII guard (deregistering on drop/abort) and the
    /// post-fsync receiver. Uses only the leaf `waiters` lock (zero disk I/O
    /// contention).
    pub(crate) fn register_leader_disk_waiter_for_proposal(
        &self,
        command_id: [u8; 16],
        expected_leader: CommittedLeaderIdOf<MongrelRaftConfig>,
        expected_commit_ts: HlcTimestamp,
    ) -> Result<
        (
            LeaderDiskWaiterGuard,
            oneshot::Receiver<Result<RaftLogId, LeaderDiskDrop>>,
        ),
        StoreError,
    > {
        self.register_leader_disk_waiter_inner(
            command_id,
            Some(expected_leader),
            Some(expected_commit_ts),
        )
    }

    /// Low-level registration helper for storage unit tests.
    #[cfg(test)]
    pub(crate) fn register_leader_disk_waiter(
        &self,
        command_id: [u8; 16],
    ) -> Result<oneshot::Receiver<Result<RaftLogId, LeaderDiskDrop>>, StoreError> {
        let (mut guard, rx) = self.register_leader_disk_waiter_inner(command_id, None, None)?;
        guard.disarm();
        Ok(rx)
    }

    fn register_leader_disk_waiter_inner(
        &self,
        command_id: [u8; 16],
        expected_leader: Option<CommittedLeaderIdOf<MongrelRaftConfig>>,
        expected_commit_ts: Option<HlcTimestamp>,
    ) -> Result<
        (
            LeaderDiskWaiterGuard,
            oneshot::Receiver<Result<RaftLogId, LeaderDiskDrop>>,
        ),
        StoreError,
    > {
        let mut reg = self.waiters_lock()?;
        if reg.closed {
            return Err(StoreError::Io {
                path: PathBuf::from("<leader-disk>"),
                verb: "register",
                source: io::Error::new(io::ErrorKind::BrokenPipe, "log store is closed"),
            });
        }
        // Reap waiters whose proposer already went away without an explicit
        // deregister.
        reg.waiters.retain(|_, waiter| !waiter.signal.is_closed());
        if reg.waiters.contains_key(&command_id) {
            return Err(StoreError::corrupt(
                Path::new("<leader-disk>"),
                "a LeaderDisk waiter for this command id is already in flight",
            ));
        }
        reg.next_waiter_generation = reg.next_waiter_generation.wrapping_add(1);
        let generation = reg.next_waiter_generation;
        let (signal, receiver) = oneshot::channel();
        reg.waiters.insert(
            command_id,
            LeaderDiskWaiter {
                generation,
                expected_leader,
                expected_commit_ts,
                log_id: None,
                signal,
            },
        );
        Ok((
            LeaderDiskWaiterGuard {
                shared: self.clone(),
                command_id,
                generation,
                active: true,
            },
            receiver,
        ))
    }

    /// Removes a LeaderDisk waiter only if its registered generation matches
    /// `generation`, preventing an old proposal from removing a newer retry's
    /// waiter (ABA race).
    pub(crate) fn deregister_leader_disk_waiter_gen(&self, command_id: [u8; 16], generation: u64) {
        if let Ok(mut reg) = self.waiters_lock() {
            if reg
                .waiters
                .get(&command_id)
                .is_some_and(|waiter| waiter.generation == generation)
            {
                reg.waiters.remove(&command_id);
            }
        }
    }

    /// Drains every LeaderDisk waiter whose bound entry is covered by an
    /// fsync taken at `watermark` (the highest appended index when the
    /// fsync began). Callers invoke this strictly AFTER a successful fsync
    /// and send the returned signals; sending consumes the waiter.
    fn take_durable_signals(&self, watermark: u64) -> Vec<LeaderDiskWaiter> {
        match self.waiters_lock() {
            Ok(mut reg) => covered_signals(&mut reg, watermark),
            Err(_) => Vec::new(),
        }
    }

    /// Signals every waiter covered by a completed fsync at `watermark`.
    /// Sends happen outside the lock; a closed receiver is simply dropped.
    fn signal_durable(&self, watermark: u64) {
        for waiter in self.take_durable_signals(watermark) {
            if let Some(log_id) = waiter.log_id {
                let _ = waiter.signal.send(Ok(log_id));
            }
        }
    }

    /// Returns `(last_purged_index, max_commit_ts)` across all purged entries
    /// (in this open generation) and all currently retained log entries in
    /// O(1) time from the dedicated leaf metadata lock — never blocking on
    /// segment rollover, truncation, purge, or disk fsync.
    pub(crate) fn max_commit_ts_info(
        &self,
    ) -> Result<(Option<u64>, Option<HlcTimestamp>), StoreError> {
        let meta = self.commit_ts_meta.lock().map_err(|_| {
            StoreError::corrupt(Path::new("<lock>"), "commit_ts_meta lock poisoned")
        })?;
        let max_ts = match (meta.max_purged_commit_ts, meta.max_retained_commit_ts) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        };
        Ok((meta.last_purged_index, max_ts))
    }

    /// Computes the maximum commit timestamp among retained entries at or below
    /// `max_index` (`..=max_index`). Used once during startup to durably repair
    /// legacy pre-patch `AppliedRecord` checkpoints whose `last_applied_commit_ts`
    /// lagged behind a trailing already-applied duplicate entry.
    pub(crate) fn max_commit_ts_up_to(
        &self,
        max_index: u64,
    ) -> Result<Option<HlcTimestamp>, StoreError> {
        let inner = self.lock()?;
        let mut max_ts: Option<HlcTimestamp> = None;
        for (_, entry) in inner.index.range(..=max_index) {
            if let Some(ts) = entry.commit_ts {
                max_ts = Some(max_ts.map_or(ts, |known| known.max(ts)));
            }
        }
        Ok(max_ts)
    }

    /// Atomically verifies that `min_unpurged` (the first unread index, `>= 1`)
    /// has not been purged (`last_purged.index < min_unpurged`) and reads
    /// entries in `[start, end)`, at most `limit`, in log order. If a
    /// concurrent purge removes unread frames before or during the read,
    /// reports [`CheckedEntries::PurgedGap`] instead of silently skipping
    /// entries.
    pub(crate) fn read_entries_checked(
        &self,
        min_unpurged: u64,
        start: u64,
        end: u64,
        limit: usize,
    ) -> Result<CheckedEntries, StoreError> {
        let locs: Vec<(PathBuf, FrameLoc)> = {
            let inner = self.lock()?;
            if let Some(purged) = inner.last_purged {
                if purged.index >= min_unpurged {
                    return Ok(CheckedEntries::PurgedGap {
                        purged_index: purged.index,
                    });
                }
            }
            let mut out = Vec::new();
            for (_, entry) in inner.index.range(start..end).take(limit) {
                let seg = inner.segments.get(entry.loc.segment).ok_or_else(|| {
                    StoreError::corrupt(
                        &inner.dir,
                        format!(
                            "segment ordinal {} out of bounds (len {})",
                            entry.loc.segment,
                            inner.segments.len()
                        ),
                    )
                })?;
                out.push((seg.path.clone(), entry.loc));
            }
            out
        };
        let mut entries = Vec::with_capacity(locs.len());
        for (path, loc) in locs {
            match read_frame_at(&path, loc.offset) {
                Ok((body, _)) => {
                    let entry: RaftLogEntry = decode_versioned(&path, &body)?;
                    entries.push(entry);
                }
                Err(StoreError::Io { ref source, .. })
                    if source.kind() == io::ErrorKind::NotFound =>
                {
                    if let Some(purged) = self.last_purged_log_id()? {
                        let gap_threshold = min_unpurged.min(start);
                        if purged.index >= gap_threshold {
                            return Ok(CheckedEntries::PurgedGap {
                                purged_index: purged.index,
                            });
                        }
                    }
                    return Err(StoreError::Io {
                        path,
                        verb: "open",
                        source: io::Error::new(io::ErrorKind::NotFound, "log segment disappeared"),
                    });
                }
                Err(err) => return Err(err),
            }
        }
        Ok(CheckedEntries::Entries(entries))
    }

    /// Reads entries in `[start, end)`, at most `limit`, in log order.
    /// Indices at or below the purge point are absent.
    pub(crate) fn read_entries(
        &self,
        start: u64,
        end: u64,
        limit: usize,
    ) -> Result<Vec<RaftLogEntry>, StoreError> {
        let locs: Vec<(PathBuf, FrameLoc)> = {
            let inner = self.lock()?;
            let mut out = Vec::new();
            for (_, entry) in inner.index.range(start..end).take(limit) {
                let seg = inner.segments.get(entry.loc.segment).ok_or_else(|| {
                    StoreError::corrupt(
                        &inner.dir,
                        format!(
                            "segment ordinal {} out of bounds (len {})",
                            entry.loc.segment,
                            inner.segments.len()
                        ),
                    )
                })?;
                out.push((seg.path.clone(), entry.loc));
            }
            out
        };
        let mut entries = Vec::with_capacity(locs.len());
        for (path, loc) in locs {
            let (body, _) = read_frame_at(&path, loc.offset)?;
            let entry: RaftLogEntry = decode_versioned(&path, &body)?;
            entries.push(entry);
        }
        Ok(entries)
    }

    /// Atomically verifies under `fsync_lock -> inner -> waiters` that the log
    /// and hard state are completely empty (no entries, no purge point, no
    /// persisted vote/committed hard state, not closed) and permanently seals
    /// the log against all subsequent Raft writes (`append`, `save_vote`,
    /// `save_committed`, `truncate`, `purge`) so an out-of-band local snapshot
    /// restoration cannot race already-dispatched Raft RPCs holding a cloned
    /// handle. Returns `Ok(true)` if sealed, `Ok(false)` if any state exists.
    pub(crate) fn seal_if_empty(&self) -> Result<bool, StoreError> {
        let _fsync = self.fsync_guard()?;
        let mut inner = self.lock()?;
        if inner.closed
            || inner.has_hard_state
            || inner.last_indexed().is_some()
            || inner.last_purged.is_some()
        {
            return Ok(false);
        }
        inner.closed = true;
        inner.stop.store(true, Ordering::Release);
        inner.close_outcome = Some(Ok(()));
        {
            let mut reg = self.waiters_lock()?;
            reg.closed = true;
        }
        Ok(true)
    }

    /// Stops the background flusher (if any), seals the log against further
    /// appends/callbacks, fsyncs pending appends covered by the pre-sync
    /// watermark, and releases ONLY those captured callbacks and waiters
    /// honestly with the true fsync outcome. Subsequent calls replay the
    /// recorded first close outcome preserving its exact `StoreError::Io`
    /// path, verb, and `io::ErrorKind`.
    pub(crate) fn close(&self) -> Result<(), StoreError> {
        let _fsync = self.fsync_guard()?;
        // Atomically mark closed and capture BOTH the exact pending callbacks
        // and the active file/watermark BEFORE releasing `inner`. Any append
        // or callback arriving after this point is rejected immediately and
        // can never piggyback on this fsync or hang unresolved.
        let (pending, active_clone, active_path, watermark) = {
            let mut inner = self.lock()?;
            if let Some(outcome) = &inner.close_outcome {
                return match outcome {
                    Ok(()) => Ok(()),
                    Err(cached) => Err(StoreError::Io {
                        path: cached.path.clone(),
                        verb: cached.verb,
                        source: io::Error::new(cached.kind, cached.message.clone()),
                    }),
                };
            }
            inner.closed = true;
            inner.stop.store(true, Ordering::Release);
            {
                let mut reg = self.waiters_lock()?;
                reg.closed = true;
            }
            let watermark = inner.last_indexed().map(|log_id| log_id.index);
            let active_path = inner.segments.last().map(|s| s.path.clone());
            let active_clone = inner.active.as_ref().map(File::try_clone);
            let pending = std::mem::take(&mut inner.pending);
            (pending, active_clone, active_path, watermark)
        };
        let sync_result: io::Result<()> = (|| {
            mongreldb_fault::inject("raft.log.close.fsync.before").map_err(io::Error::other)?;
            match active_clone {
                Some(Ok(file)) => file.sync_data(),
                Some(Err(err)) => Err(err),
                None => Ok(()),
            }
        })();
        let err_path = active_path.unwrap_or_else(|| PathBuf::from("<active-segment>"));
        let (signaled, dropped) = {
            let mut inner = self.lock()?;
            if sync_result.is_ok() {
                if let Some(wm) = watermark {
                    inner.flushed_watermark =
                        Some(inner.flushed_watermark.map_or(wm, |f| f.max(wm)));
                }
            }
            inner.close_outcome = Some(match &sync_result {
                Ok(()) => Ok(()),
                Err(err) => Err(CachedCloseError {
                    path: err_path.clone(),
                    verb: "fsync",
                    kind: err.kind(),
                    message: err.to_string(),
                }),
            });
            let mut reg = self.waiters_lock()?;
            let signaled = if sync_result.is_ok() {
                watermark.map_or_else(Vec::new, |wm| covered_signals(&mut reg, wm))
            } else {
                Vec::new()
            };
            let dropped: Vec<LeaderDiskWaiter> = reg.waiters.drain().map(|(_, w)| w).collect();
            (signaled, dropped)
        };
        match sync_result {
            Ok(()) => {
                for callback in pending {
                    callback.io_completed(Ok(()));
                }
                for waiter in signaled {
                    if let Some(log_id) = waiter.log_id {
                        let _ = waiter.signal.send(Ok(log_id));
                    }
                }
                for waiter in dropped {
                    let _ = waiter.signal.send(Err(LeaderDiskDrop::Closed));
                }
                Ok(())
            }
            Err(err) => {
                let kind = err.kind();
                let msg = format!("close fsync: {err}");
                for callback in pending {
                    callback.io_completed(Err(io::Error::new(kind, msg.clone())));
                }
                for waiter in dropped {
                    let _ = waiter.signal.send(Err(LeaderDiskDrop::Closed));
                }
                Err(StoreError::Io {
                    path: err_path,
                    verb: "fsync",
                    source: err,
                })
            }
        }
    }
}

/// The openraft log reader (replication tasks read entries through it).
pub struct MongrelLogReader {
    shared: SharedLog,
    hard_dir: PathBuf,
}

/// Shared range-read used by both log-reader implementations.
#[allow(clippy::result_large_err)] // openraft's trait fixes this error type
fn read_entries_range<RB: RangeBounds<u64> + Clone + std::fmt::Debug + Send>(
    shared: &SharedLog,
    range: RB,
) -> Result<Vec<RaftLogEntry>, io::Error> {
    let start = match range.start_bound() {
        std::ops::Bound::Included(i) => *i,
        std::ops::Bound::Excluded(i) => *i + 1,
        std::ops::Bound::Unbounded => 0,
    };
    let end = match range.end_bound() {
        std::ops::Bound::Included(i) => *i + 1,
        std::ops::Bound::Excluded(i) => *i,
        std::ops::Bound::Unbounded => u64::MAX,
    };
    shared
        .read_entries(start, end, usize::MAX)
        .map_err(|e| io::Error::other(e.to_string()))
}

impl RaftLogReader<MongrelRaftConfig> for MongrelLogReader {
    async fn try_get_log_entries<RB: RangeBounds<u64> + Clone + std::fmt::Debug + Send>(
        &mut self,
        range: RB,
    ) -> Result<Vec<RaftLogEntry>, io::Error> {
        read_entries_range(&self.shared, range)
    }

    async fn read_vote(&mut self) -> Result<Option<RaftVote>, io::Error> {
        HardStateStore {
            dir: self.hard_dir.clone(),
        }
        .load()
        .map(|state| state.vote)
        .map_err(|error| io::Error::other(error.to_string()))
    }
}

// ---------------------------------------------------------------------------
// MongrelLogStore
// ---------------------------------------------------------------------------

/// Durable raft log + hard-state storage (S2B-002).
///
/// All write IO is serialized on one internal mutex, satisfying openraft's
/// "write-IO must be serialized" contract for vote and log.
pub struct MongrelLogStore {
    shared: SharedLog,
    hard: HardStateStore,
}

impl MongrelLogStore {
    /// Opens (creating if needed) the log storage under `<group_dir>/raft/`.
    /// Recovers from a torn tail by truncating to the last good frame.
    pub fn open(group_dir: &Path, config: StorageConfig) -> Result<Self, StoreError> {
        let raft_dir = group_dir.join("raft");
        let log_dir = raft_dir.join("log");
        create_dir_all_durable(&log_dir)?;

        let last_purged: Option<RaftLogId> =
            match read_frame_file(&log_dir.join("PURGED"), PURGED_MAGIC)? {
                None => None,
                Some(body) => Some(decode_versioned(&log_dir.join("PURGED"), &body)?),
            };

        let mut segment_files: Vec<(u64, PathBuf)> = Vec::new();
        for entry in std::fs::read_dir(&log_dir).map_err(StoreError::io(&log_dir, "read dir"))? {
            let entry = entry.map_err(StoreError::io(&log_dir, "read dir"))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name
                .strip_prefix("seg-")
                .and_then(|n| n.strip_suffix(".seg"))
            {
                if let Ok(first_index) = rest.parse::<u64>() {
                    segment_files.push((first_index, entry.path()));
                }
            }
        }
        segment_files.sort_by_key(|(first_index, _)| *first_index);

        let hard = HardStateStore { dir: raft_dir };
        let initial_hard = hard.load()?;
        let has_hard_state = initial_hard.vote.is_some() || initial_hard.committed.is_some();

        let mut inner = LogInner {
            dir: log_dir.clone(),
            segments: Vec::new(),
            index: BTreeMap::new(),
            last_purged,
            has_hard_state,
            max_retained_commit_ts: None,
            max_purged_commit_ts: None,
            // Conservative on open: recovered active-segment frames (including
            // OpenRaft's index-0 initial membership entry) may have survived
            // only in OS page cache across an unclean crash, so leave
            // `flushed_watermark = None` until an explicit fsync covers them.
            flushed_watermark: None,
            closed: false,
            close_outcome: None,
            active: None,
            active_len: 0,
            active_entry_count: 0,
            pending: Vec::new(),
            flusher_spawned: false,
            stop: Arc::new(AtomicBool::new(false)),
            config,
        };

        for (first_index, path) in segment_files {
            let end = Self::scan_segment(&path, first_index, &last_purged, &mut inner)?;
            inner.segments.push(SegmentMeta { first_index, path });
            inner.active_len = end;
        }

        if let Some(last) = inner.segments.last() {
            let file = OpenOptions::new()
                .append(true)
                .open(&last.path)
                .map_err(StoreError::io(&last.path, "open append"))?;
            inner.active = Some(file);
            inner.recount_active_entries();
        }

        let initial_meta = CommitTsFloorMeta {
            last_purged_index: inner.last_purged.map(|id| id.index),
            max_purged_commit_ts: inner.max_purged_commit_ts,
            max_retained_commit_ts: inner.max_retained_commit_ts,
        };

        Ok(MongrelLogStore {
            shared: SharedLog {
                inner: Arc::new(Mutex::new(inner)),
                fsync_lock: Arc::new(Mutex::new(())),
                commit_ts_meta: Arc::new(Mutex::new(initial_meta)),
                waiters: Arc::new(Mutex::new(LeaderDiskRegistry::default())),
            },
            hard,
        })
    }

    /// Scans one segment, indexing frames past the purge point. Returns the
    /// byte offset just past the last good frame; a torn tail is truncated
    /// back to that offset.
    fn scan_segment(
        path: &Path,
        expected_first_index: u64,
        last_purged: &Option<RaftLogId>,
        inner: &mut LogInner,
    ) -> Result<u64, StoreError> {
        let ordinal = inner.segments.len();
        let mut offset = 0u64;
        let mut frame_no = 0u64;
        let file_len = std::fs::metadata(path)
            .map_err(StoreError::io(path, "metadata"))?
            .len();

        loop {
            if offset == file_len {
                return Ok(offset);
            }
            let remaining = file_len - offset;
            if remaining < 4 + 32 {
                return Self::truncate_torn_tail(path, offset);
            }
            let mut len_bytes = [0u8; 4];
            {
                let mut file = File::open(path).map_err(StoreError::io(path, "open"))?;
                file.seek(SeekFrom::Start(offset))
                    .map_err(StoreError::io(path, "seek"))?;
                file.read_exact(&mut len_bytes)
                    .map_err(StoreError::io(path, "read"))?;
            }
            let body_len = u32::from_le_bytes(len_bytes) as u64;
            let frame_len = 4 + body_len + 32;
            if remaining < frame_len {
                return Self::truncate_torn_tail(path, offset);
            }
            let (body, next_offset) = match read_frame_at(path, offset) {
                Ok(ok) => ok,
                // A checksum failure at the very last frame of the file is a
                // torn write (crash before fsync); truncate it. Any earlier
                // failure is genuine corruption and fails closed.
                Err(e) if offset + frame_len == file_len => {
                    let _ = e;
                    return Self::truncate_torn_tail(path, offset);
                }
                Err(e) => return Err(e),
            };

            if frame_no == 0 {
                // Segment header frame.
                if body.len() < 8 + 8 + 4 || &body[..8] != SEGMENT_MAGIC {
                    return Err(StoreError::corrupt(path, "bad segment header"));
                }
                let first_index = u64::from_le_bytes(body[8..16].try_into().expect("slice len"));
                if first_index != expected_first_index {
                    return Err(StoreError::corrupt(
                        path,
                        format!(
                            "segment header first index {first_index} != name {expected_first_index}"
                        ),
                    ));
                }
            } else {
                let entry: RaftLogEntry = decode_versioned(path, &body)?;
                let index = entry.log_id.index;
                let purged = last_purged.as_ref().is_some_and(|p| index <= p.index);
                if !purged {
                    let commit_ts = match &entry.payload {
                        EntryPayload::Normal(command) => command.commit_ts(),
                        _ => None,
                    };
                    if let Some(ts) = commit_ts {
                        inner.max_retained_commit_ts = Some(
                            inner
                                .max_retained_commit_ts
                                .map_or(ts, |known| known.max(ts)),
                        );
                    }
                    inner.index.insert(
                        index,
                        IndexedEntry {
                            log_id: entry.log_id,
                            loc: FrameLoc {
                                segment: ordinal,
                                offset,
                            },
                            commit_ts,
                        },
                    );
                }
            }
            frame_no += 1;
            offset = next_offset;
        }
    }

    fn truncate_torn_tail(path: &Path, good_len: u64) -> Result<u64, StoreError> {
        let file = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(StoreError::io(path, "open truncate"))?;
        file.set_len(good_len)
            .map_err(StoreError::io(path, "truncate"))?;
        file.sync_data().map_err(StoreError::io(path, "fsync"))?;
        Ok(good_len)
    }

    /// A cloneable read handle for `RaftCommitLog::read_committed` and
    /// observability.
    pub(crate) fn shared_log(&self) -> SharedLog {
        self.shared.clone()
    }

    /// Whether durable Raft hard state (a persisted vote or committed id)
    /// already exists on disk.
    pub(crate) fn has_hard_state(&self) -> Result<bool, StoreError> {
        let state = self.hard.load()?;
        Ok(state.vote.is_some() || state.committed.is_some())
    }

    /// Flushes any pending Deferred or unsynced recovered log frames under
    /// `fsync_lock` before persisting hard state (`save_vote` /
    /// `save_committed`), enforcing OpenRaft's serialized log-then-vote write
    /// I/O ordering contract.
    fn flush_pending_before_hard_state(
        &self,
        _fsync: &MutexGuard<'_, ()>,
    ) -> Result<(), StoreError> {
        let (pending, active_clone, active_path, watermark, needs_sync) = {
            let mut inner = self.shared.lock()?;
            if inner.closed {
                return Err(StoreError::Io {
                    path: inner.dir.clone(),
                    verb: "write",
                    source: io::Error::new(io::ErrorKind::BrokenPipe, "log store is closed"),
                });
            }
            let watermark = inner.last_indexed().map(|log_id| log_id.index);
            let pending = std::mem::take(&mut inner.pending);
            let needs_sync = !pending.is_empty()
                || watermark
                    .is_some_and(|wm| inner.flushed_watermark.is_none_or(|flushed| wm > flushed));
            let active_path = inner.segments.last().map(|s| s.path.clone());
            let active_clone = if needs_sync {
                inner.active.as_ref().map(File::try_clone)
            } else {
                None
            };
            (pending, active_clone, active_path, watermark, needs_sync)
        };
        if !needs_sync {
            return Ok(());
        }
        let err_path = active_path.unwrap_or_else(|| PathBuf::from("<active-segment>"));
        mongreldb_fault::inject("raft.log.hard_state_sync.before")
            .map_err(|f| StoreError::fault(&err_path, "fsync", f))?;
        let sync_result: io::Result<()> = match active_clone {
            Some(Ok(file)) => file.sync_data(),
            Some(Err(err)) => Err(err),
            None => Ok(()),
        };
        match sync_result {
            Ok(()) => {
                if let Some(wm) = watermark {
                    if let Ok(mut inner) = self.shared.lock() {
                        inner.flushed_watermark =
                            Some(inner.flushed_watermark.map_or(wm, |f| f.max(wm)));
                    }
                }
                let signaled =
                    watermark.map_or_else(Vec::new, |wm| self.shared.take_durable_signals(wm));
                for callback in pending {
                    callback.io_completed(Ok(()));
                }
                for waiter in signaled {
                    if let Some(log_id) = waiter.log_id {
                        let _ = waiter.signal.send(Ok(log_id));
                    }
                }
                Ok(())
            }
            Err(err) => {
                let kind = err.kind();
                let msg = format!("hard-state ordering log fsync: {err}");
                for callback in pending {
                    callback.io_completed(Err(io::Error::new(kind, msg.clone())));
                }
                Err(StoreError::Io {
                    path: err_path,
                    verb: "fsync",
                    source: err,
                })
            }
        }
    }

    #[allow(clippy::result_large_err)] // openraft's trait fixes this error type
    fn save_hard_state(
        &self,
        vote: Option<RaftVote>,
        committed: Option<RaftLogId>,
    ) -> Result<(), RaftStorageError> {
        let fsync = self
            .shared
            .fsync_guard()
            .map_err(|e| raft_storage_error(ErrorSubject::Vote, ErrorVerb::Write, e))?;
        self.flush_pending_before_hard_state(&fsync)
            .map_err(|e| raft_storage_error(ErrorSubject::Logs, ErrorVerb::Write, e))?;
        let mut state = self
            .hard
            .load()
            .map_err(|e| raft_storage_error(ErrorSubject::Vote, ErrorVerb::Read, e))?;
        if vote.is_some() {
            state.vote = vote;
        }
        if committed.is_some() {
            state.committed = committed;
        }
        self.hard
            .save(&state)
            .map_err(|e| raft_storage_error(ErrorSubject::Vote, ErrorVerb::Write, e))?;
        if state.vote.is_some() || state.committed.is_some() {
            if let Ok(mut inner) = self.shared.lock() {
                inner.has_hard_state = true;
            }
        }
        Ok(())
    }

    /// Creates a new active segment whose first entry is `first_index`.
    /// Syncs any outgoing active segment before replacing its handle so no
    /// rolled-out frames can ever be acknowledged without a covering fsync.
    fn roll_segment(inner: &mut LogInner, first_index: u64) -> Result<(), StoreError> {
        if let Some(prev) = inner.active.as_ref() {
            if let Some(prev_meta) = inner.segments.last() {
                mongreldb_fault::inject("raft.log.rollover.fsync.before")
                    .map_err(|f| StoreError::fault(&prev_meta.path, "fsync", f))?;
                prev.sync_data()
                    .map_err(StoreError::io(&prev_meta.path, "fsync"))?;
            }
        }
        let path = inner.dir.join(segment_name(first_index));
        let mut file = File::create(&path).map_err(StoreError::io(&path, "create"))?;
        let mut header = Vec::with_capacity(20);
        header.extend_from_slice(SEGMENT_MAGIC);
        header.extend_from_slice(&first_index.to_le_bytes());
        header.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        let frame = encode_frame(&header);
        file.write_all(&frame)
            .map_err(StoreError::io(&path, "write"))?;
        file.sync_data().map_err(StoreError::io(&path, "fsync"))?;
        inner.segments.push(SegmentMeta {
            first_index,
            path: path.clone(),
        });
        inner.active = Some(file);
        inner.active_len = frame.len() as u64;
        inner.active_entry_count = 0;
        fsync_dir(&inner.dir)?;
        Ok(())
    }

    /// Writes entry frames to the active segment (rolling as needed) and
    /// updates the in-memory index. Does **not** fsync; see
    /// [`MongrelLogStore::fsync_active`]. Returns `true` if anything was
    /// written. Entries are readable as soon as this returns.
    fn write_frames(&self, entries: Vec<RaftLogEntry>) -> Result<bool, StoreError> {
        let mut voided_waiters: Vec<LeaderDiskWaiter> = Vec::new();
        let wrote = {
            let mut inner = self.shared.lock()?;
            if inner.closed {
                let _ = mongreldb_fault::inject("raft.log.write_frames.closed");
                return Err(StoreError::Io {
                    path: inner.dir.clone(),
                    verb: "write",
                    source: io::Error::new(io::ErrorKind::BrokenPipe, "log store is closed"),
                });
            }
            let mut wrote = false;
            for entry in entries {
                let index = entry.log_id.index;
                if let Some((last_index, _)) = inner.index.iter().next_back() {
                    debug_assert!(
                        index == last_index + 1 || inner.index.contains_key(&index),
                        "raft log append must not leave holes: last {}, appending {}",
                        last_index,
                        index
                    );
                }
                // Review m5: a 0-length (or sub-header) active segment left by a
                // crash between create and header write must not receive entry
                // frames at offset 0 — roll a fresh segment whenever the active
                // file is empty so the next reopen always sees a valid header.
                let need_segment = inner.active.is_none()
                    || inner.active_len == 0
                    || (inner.active_entry_count > 0
                        && inner.active_len >= inner.config.segment_roll_bytes);
                if need_segment {
                    // Drop a headerless empty file before rolling so it cannot
                    // be re-adopted as active on the next open.
                    if inner.active_len == 0 {
                        if let Some(last) = inner.segments.last().map(|s| s.path.clone()) {
                            let _ = std::fs::remove_file(&last);
                            inner.segments.pop();
                            inner.active = None;
                        }
                    }
                    Self::roll_segment(&mut inner, index)?;
                }
                let body = encode_versioned(&entry)?;
                let frame = encode_frame(&body);
                let active = inner.active.as_mut().expect("segment rolled above");
                active.write_all(&frame).map_err(StoreError::io(
                    &inner.segments[inner.active_segment_ordinal()].path,
                    "write",
                ))?;
                let loc = FrameLoc {
                    segment: inner.active_segment_ordinal(),
                    offset: inner.active_len,
                };
                inner.active_len += frame.len() as u64;
                inner.active_entry_count += 1;
                // A conflicting overwrite (same index, different log id) voids
                // the old entry: its waiter can never become durable here. The
                // real path always truncates first, so this is defensive.
                let mut replaced_existing = false;
                if let Some(old_entry) = inner.index.get(&index) {
                    replaced_existing = true;
                    let old_log_id = old_entry.log_id;
                    if old_log_id != entry.log_id {
                        let mut reg = self.shared.waiters_lock()?;
                        let voided: Vec<[u8; 16]> = reg
                            .waiters
                            .iter()
                            .filter_map(|(command_id, waiter)| {
                                (waiter.log_id == Some(old_log_id)).then_some(*command_id)
                            })
                            .collect();
                        for command_id in voided {
                            if let Some(waiter) = reg.waiters.remove(&command_id) {
                                voided_waiters.push(waiter);
                            }
                        }
                    }
                }
                let commit_ts = match &entry.payload {
                    EntryPayload::Normal(command) => command.commit_ts(),
                    _ => None,
                };
                inner.index.insert(
                    index,
                    IndexedEntry {
                        log_id: entry.log_id,
                        loc,
                        commit_ts,
                    },
                );
                if replaced_existing {
                    inner.recompute_max_retained_commit_ts();
                } else if let Some(ts) = commit_ts {
                    inner.max_retained_commit_ts = Some(
                        inner
                            .max_retained_commit_ts
                            .map_or(ts, |known| known.max(ts)),
                    );
                }
                // Bind a LeaderDisk waiter only when the appended entry matches
                // its exact proposal identity (command id, expected leader, and
                // leader-stamped commit timestamp). Blank and membership payloads
                // carry no command and never bind.
                if let EntryPayload::Normal(command) = &entry.payload {
                    if let Some(command_id) = command.command_id() {
                        let mut reg = self.shared.waiters_lock()?;
                        if let Some(waiter) = reg.waiters.get_mut(&command_id) {
                            let leader_matches = waiter
                                .expected_leader
                                .is_none_or(|expected| entry.log_id.leader_id == expected);
                            let ts_matches = waiter
                                .expected_commit_ts
                                .is_none_or(|expected_ts| command.commit_ts() == Some(expected_ts));
                            if waiter.log_id.is_none() && leader_matches && ts_matches {
                                waiter.log_id = Some(entry.log_id);
                            }
                        }
                    }
                }
                wrote = true;
            }
            if wrote {
                self.shared.publish_commit_ts_meta(&inner);
            }
            wrote
        };
        for waiter in voided_waiters {
            let _ = waiter.signal.send(Err(LeaderDiskDrop::Truncated));
        }
        Ok(wrote)
    }

    /// Fsyncs the active segment (with fault hooks at the boundary) without
    /// holding the metadata lock across disk I/O, and returns the durability
    /// watermark: the highest appended log index when the fsync began. Every
    /// frame at or below it (including any segments synced during rollover) is
    /// durable once this returns `Ok`.
    fn fsync_active(&self) -> Result<u64, StoreError> {
        let _fsync = self.shared.fsync_guard()?;
        let (active_clone, watermark, path) = {
            let inner = self.shared.lock()?;
            let Some(active) = inner.active.as_ref() else {
                return Ok(0);
            };
            let watermark = inner.last_indexed().map(|log_id| log_id.index);
            let path = inner.segments[inner.active_segment_ordinal()].path.clone();
            let cloned = active.try_clone().map_err(StoreError::io(&path, "clone"))?;
            (cloned, watermark, path)
        };
        mongreldb_fault::inject("raft.log.fsync.before")
            .map_err(|f| StoreError::fault(&path, "fsync", f))?;
        active_clone
            .sync_data()
            .map_err(StoreError::io(&path, "fsync"))?;
        if let Some(wm) = watermark {
            if let Ok(mut inner) = self.shared.lock() {
                inner.flushed_watermark = Some(inner.flushed_watermark.map_or(wm, |f| f.max(wm)));
            }
        }
        mongreldb_fault::inject("raft.log.fsync.after")
            .map_err(|f| StoreError::fault(&path, "fsync", f))?;
        Ok(watermark.unwrap_or(0))
    }

    /// Queues a flush callback for the Deferred policy, spawning the
    /// background flusher on first use. Rejects immediately once storage has
    /// entered shutdown so late callbacks never hang unresolved.
    fn defer_callback(&self, callback: IOFlushed<MongrelRaftConfig>, interval: Duration) {
        let spawn = {
            let mut inner = match self.shared.lock() {
                Ok(inner) => inner,
                Err(_) => {
                    callback.io_completed(Err(io::Error::other("log lock poisoned")));
                    return;
                }
            };
            if inner.closed {
                drop(inner);
                callback.io_completed(Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "log store is closed",
                )));
                return;
            }
            inner.pending.push(callback);
            if inner.flusher_spawned {
                None
            } else {
                inner.flusher_spawned = true;
                Some((
                    self.shared.inner.clone(),
                    self.shared.fsync_lock.clone(),
                    self.shared.waiters.clone(),
                    inner.stop.clone(),
                ))
            }
        };
        if let Some((inner, fsync_lock, waiters, stop)) = spawn {
            tokio::spawn(async move {
                deferred_flush_loop(inner, fsync_lock, waiters, stop, interval).await
            });
        }
    }

    fn truncate_log(&self, log_id: RaftLogId) -> Result<(), StoreError> {
        let voided_waiters = {
            let _fsync = self.shared.fsync_guard()?;
            let mut inner = self.shared.lock()?;
            if inner.closed {
                return Err(StoreError::Io {
                    path: inner.dir.clone(),
                    verb: "truncate",
                    source: io::Error::new(io::ErrorKind::BrokenPipe, "log store is closed"),
                });
            }
            let first_victim = inner
                .index
                .range(log_id.index..)
                .next()
                .map(|(_, entry)| entry.loc);
            if let Some(victim) = first_victim {
                // Review N1: victim segments are deleted *before* the directory
                // fsync. A crash in between can resurrect truncated *uncommitted*
                // entries on reopen. That is benign under raft (uncommitted
                // entries may reappear; they are re-truncated by the next leader
                // append and can never be committed under their old term). Do not
                // "fix" this by fsyncing the directory first — that would make
                // a crash leave an empty hole the open path cannot recover.
                // Delete every segment after the victim's segment.
                for meta in inner.segments.drain(victim.segment + 1..) {
                    std::fs::remove_file(&meta.path)
                        .map_err(StoreError::io(&meta.path, "delete"))?;
                }
                // Truncate the victim's segment at its frame start (possibly
                // leaving a header-only active segment, which is fine).
                let path = inner.segments[victim.segment].path.clone();
                let file = OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .map_err(StoreError::io(&path, "open truncate"))?;
                file.set_len(victim.offset)
                    .map_err(StoreError::io(&path, "truncate"))?;
                file.sync_data().map_err(StoreError::io(&path, "fsync"))?;
                inner.active = Some(
                    OpenOptions::new()
                        .append(true)
                        .open(&path)
                        .map_err(StoreError::io(&path, "open append"))?,
                );
                inner.active_len = victim.offset;
                fsync_dir(&inner.dir)?;
            }
            inner.index.retain(|index, _| *index < log_id.index);
            inner.flushed_watermark = inner.flushed_watermark.and_then(|flushed| {
                if log_id.index == 0 {
                    None
                } else {
                    Some(flushed.min(log_id.index - 1))
                }
            });
            inner.recompute_max_retained_commit_ts();
            // LeaderDisk waiters bound to truncated entries can never become
            // leader-local durable here (the entry is gone): fail them honestly.
            // These are exactly the old-term conflicting entries raft removes on
            // leadership change, which scopes waiters to their proposal's term.
            let mut reg = self.shared.waiters_lock()?;
            let voided_keys: Vec<[u8; 16]> = reg
                .waiters
                .iter()
                .filter_map(|(command_id, waiter)| {
                    waiter
                        .log_id
                        .filter(|bound| bound.index >= log_id.index)
                        .map(|_| *command_id)
                })
                .collect();
            let voided_waiters: Vec<LeaderDiskWaiter> = voided_keys
                .into_iter()
                .filter_map(|command_id| reg.waiters.remove(&command_id))
                .collect();
            drop(reg);
            inner.recount_active_entries();
            self.shared.publish_commit_ts_meta(&inner);
            voided_waiters
        };
        for waiter in voided_waiters {
            let _ = waiter.signal.send(Err(LeaderDiskDrop::Truncated));
        }
        Ok(())
    }

    fn purge_log(&self, log_id: RaftLogId) -> Result<(), StoreError> {
        let mut inner = self.shared.lock()?;
        if inner.closed {
            return Err(StoreError::Io {
                path: inner.dir.clone(),
                verb: "purge",
                source: io::Error::new(io::ErrorKind::BrokenPipe, "log store is closed"),
            });
        }
        let mut purged_max = inner.max_purged_commit_ts;
        for (&index, entry) in &inner.index {
            if index <= log_id.index {
                if let Some(ts) = entry.commit_ts {
                    purged_max = Some(purged_max.map_or(ts, |known| known.max(ts)));
                }
            } else {
                break;
            }
        }
        inner.max_purged_commit_ts = purged_max;
        inner.index.retain(|index, _| *index > log_id.index);
        inner.recompute_max_retained_commit_ts();
        inner.last_purged = Some(log_id);
        self.shared.publish_commit_ts_meta(&inner);

        // Persist the purge point atomically before deleting anything.
        let body = encode_versioned(&log_id)?;
        write_frame_file(&inner.dir, "PURGED", PURGED_MAGIC, &body)?;

        // Delete segments fully covered by the purge point one at a time so
        // an error mid-deletion never desynchronizes `inner.segments` from
        // remaining `entry.loc.segment` ordinals.
        let mut covered = 0usize;
        for i in 0..inner.segments.len() {
            let range_end = inner
                .segments
                .get(i + 1)
                .map_or(u64::MAX, |next| next.first_index.saturating_sub(1));
            if range_end <= log_id.index {
                covered += 1;
            } else {
                break;
            }
        }
        let mut removed = 0usize;
        let mut delete_err: Option<StoreError> = None;
        for _ in 0..covered {
            let path = inner.segments[0].path.clone();
            match std::fs::remove_file(&path) {
                Ok(()) => {
                    inner.segments.remove(0);
                    removed += 1;
                }
                Err(source) => {
                    delete_err = Some(StoreError::Io {
                        path,
                        verb: "delete",
                        source,
                    });
                    break;
                }
            }
        }
        if removed > 0 {
            for entry in inner.index.values_mut() {
                // Remaining locations referenced segments at or past `removed`.
                entry.loc.segment -= removed;
            }
            if delete_err.is_none() {
                fsync_dir(&inner.dir)?;
            } else {
                let _ = fsync_dir(&inner.dir);
            }
        }
        if inner.segments.is_empty() {
            // Every segment was purged: the next append rolls a fresh one.
            inner.active = None;
            inner.active_len = 0;
        }
        inner.recount_active_entries();
        if let Some(err) = delete_err {
            return Err(err);
        }
        Ok(())
    }
}

/// Background flusher for [`FsyncPolicy::Deferred`]: fsyncs the active
/// segment on `interval` (without holding the metadata mutex across disk I/O)
/// and releases the queued flush callbacks only after the fsync, preserving
/// the "durable when acknowledged" contract. LeaderDisk waiters ride the same
/// boundary: they are signaled from the drained batch, strictly after the
/// batch fsync (never on the error path).
async fn deferred_flush_loop(
    inner: Arc<Mutex<LogInner>>,
    fsync_lock: Arc<Mutex<()>>,
    waiters: Arc<Mutex<LeaderDiskRegistry>>,
    stop: Arc<AtomicBool>,
    interval: Duration,
) {
    loop {
        tokio::time::sleep(interval).await;
        if stop.load(Ordering::Acquire) {
            return;
        }
        let Ok(_fsync) = fsync_lock.lock() else {
            return;
        };
        let (pending, active_clone, watermark) = {
            let mut guard = match inner.lock() {
                Ok(guard) => guard,
                Err(_) => return,
            };
            if guard.pending.is_empty() {
                continue;
            }
            let watermark = guard.last_indexed().map(|log_id| log_id.index);
            let active_clone = guard.active.as_ref().map(File::try_clone);
            let pending = std::mem::take(&mut guard.pending);
            (pending, active_clone, watermark)
        };
        let result: io::Result<()> = match active_clone {
            Some(Ok(file)) => file.sync_data(),
            Some(Err(err)) => Err(err),
            None => Ok(()),
        };
        let signaled = match result {
            Ok(()) => {
                if let Some(wm) = watermark {
                    if let Ok(mut guard) = inner.lock() {
                        guard.flushed_watermark =
                            Some(guard.flushed_watermark.map_or(wm, |f| f.max(wm)));
                    }
                }
                let mut reg = match waiters.lock() {
                    Ok(reg) => reg,
                    Err(_) => return,
                };
                watermark.map_or_else(Vec::new, |wm| covered_signals(&mut reg, wm))
            }
            Err(error) => {
                for callback in pending {
                    callback.io_completed(Err(io::Error::new(
                        error.kind(),
                        format!("deferred fsync: {error}"),
                    )));
                }
                drop(_fsync);
                continue;
            }
        };
        // Keep `_fsync` held across non-blocking callback/waiter delivery so
        // `save_hard_state` cannot persist and publish hard state before
        // earlier covered callbacks and waiters have been notified.
        let _ = mongreldb_fault::inject("raft.log.deferred_flush.before_notify");
        for callback in pending {
            callback.io_completed(Ok(()));
        }
        for waiter in signaled {
            if let Some(log_id) = waiter.log_id {
                let _ = waiter.signal.send(Ok(log_id));
            }
        }
        drop(_fsync);
    }
}

impl RaftLogReader<MongrelRaftConfig> for MongrelLogStore {
    async fn try_get_log_entries<RB: RangeBounds<u64> + Clone + std::fmt::Debug + Send>(
        &mut self,
        range: RB,
    ) -> Result<Vec<RaftLogEntry>, io::Error> {
        read_entries_range(&self.shared, range)
    }

    async fn read_vote(&mut self) -> Result<Option<RaftVote>, io::Error> {
        self.hard
            .load()
            .map(|state| state.vote)
            .map_err(|error| io::Error::other(error.to_string()))
    }
}

impl RaftLogStorage<MongrelRaftConfig> for MongrelLogStore {
    type LogReader = MongrelLogReader;

    async fn get_log_state(&mut self) -> Result<LogState<MongrelRaftConfig>, io::Error> {
        let (last_purged, last) = {
            let inner = self
                .shared
                .lock()
                .map_err(|e| io::Error::other(e.to_string()))?;
            (inner.last_purged, inner.last_indexed())
        };
        Ok(LogState {
            last_purged_log_id: last_purged,
            last_log_id: last,
        })
    }

    async fn get_log_reader(&mut self) -> Self::LogReader {
        MongrelLogReader {
            shared: self.shared.clone(),
            hard_dir: self.hard.dir.clone(),
        }
    }

    /// Persists the vote and fsyncs **before returning** (S2B-002).
    async fn save_vote(&mut self, vote: &RaftVote) -> Result<(), io::Error> {
        self.save_hard_state(Some(*vote), None)
            .map_err(|error| io::Error::other(error.to_string()))
    }

    async fn save_committed(&mut self, committed: Option<RaftLogId>) -> Result<(), io::Error> {
        self.save_hard_state(None, committed)
            .map_err(|error| io::Error::other(error.to_string()))
    }

    async fn read_committed(&mut self) -> Result<Option<RaftLogId>, io::Error> {
        self.hard
            .load()
            .map(|state| state.committed)
            .map_err(|error| io::Error::other(error.to_string()))
    }

    async fn append<I>(
        &mut self,
        entries: I,
        callback: IOFlushed<MongrelRaftConfig>,
    ) -> Result<(), io::Error>
    where
        I: IntoIterator<Item = RaftLogEntry> + Send,
        I::IntoIter: Send,
    {
        let path = self
            .shared
            .lock()
            .map(|i| i.dir.clone())
            .unwrap_or_default();
        self.append_inner(entries.into_iter().collect(), callback, &path)
            .map_err(|error| io::Error::other(error.to_string()))
    }

    async fn truncate_after(&mut self, last_log_id: Option<RaftLogId>) -> Result<(), io::Error> {
        // `truncate_log` drops entries at and after an index. openraft 0.10
        // asks to drop entries strictly after `last_log_id`.
        let cutoff = match last_log_id {
            Some(mut log_id) => {
                log_id.index = log_id.index.saturating_add(1);
                log_id
            }
            None => crate::identity::test_log_id(0, 0, 0),
        };
        self.truncate_log(cutoff)
            .map_err(|error| io::Error::other(error.to_string()))
    }

    async fn purge(&mut self, log_id: RaftLogId) -> Result<(), io::Error> {
        self.purge_log(log_id)
            .map_err(|error| io::Error::other(error.to_string()))
    }
}

impl MongrelLogStore {
    #[allow(clippy::result_large_err)] // openraft's trait fixes this error type
    fn append_inner(
        &self,
        entries: Vec<RaftLogEntry>,
        callback: IOFlushed<MongrelRaftConfig>,
        path: &Path,
    ) -> Result<(), RaftStorageError> {
        let result: Result<Option<Duration>, StoreError> = (|| {
            mongreldb_fault::inject("raft.log.append.before")
                .map_err(|f| StoreError::fault(path, "write", f))?;
            let wrote = self.write_frames(entries)?;
            let mut deferred_interval = None;
            if wrote {
                // Clone the policy out of the guard: holding the mutex guard
                // across the fsync call below would self-deadlock.
                let policy = self.shared.lock()?.config.fsync_policy.clone();
                match &policy {
                    FsyncPolicy::PerAppend => {
                        // The fsync covers every frame appended so far:
                        // signal the LeaderDisk waiters it made durable.
                        let watermark = self.fsync_active()?;
                        self.shared.signal_durable(watermark);
                    }
                    FsyncPolicy::Deferred { interval } => deferred_interval = Some(*interval),
                }
            }
            mongreldb_fault::inject("raft.log.append.after")
                .map_err(|f| StoreError::fault(path, "write", f))?;
            Ok(deferred_interval)
        })();
        match result {
            Ok(Some(interval)) => self.defer_callback(callback, interval),
            Ok(None) => callback.io_completed(Ok(())),
            Err(err) => {
                let io_err = io::Error::other(err.to_string());
                callback.io_completed(Err(io_err));
                return Err(raft_storage_error(
                    ErrorSubject::Logs,
                    ErrorVerb::Write,
                    err,
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::{CommandKind, ReplicatedCommand};
    use mongreldb_log::envelope::CommandEnvelope;
    use mongreldb_types::hlc::HlcTimestamp;
    use openraft::entry::EntryPayload;
    use openraft::Vote;

    fn entry(term: u64, index: u64, id_byte: u8) -> RaftLogEntry {
        let envelope = CommandEnvelope::new(1, [id_byte; 16], vec![id_byte; 4]);
        RaftLogEntry {
            log_id: crate::identity::test_log_id(term, 1, index),
            payload: EntryPayload::Normal(ReplicatedCommand::new(
                CommandKind::Transaction,
                envelope,
                HlcTimestamp::ZERO,
            )),
        }
    }

    fn blank_entry(term: u64, index: u64) -> RaftLogEntry {
        RaftLogEntry {
            log_id: crate::identity::test_log_id(term, 1, index),
            payload: EntryPayload::Blank,
        }
    }

    fn append_and_sync(store: &MongrelLogStore, entries: Vec<RaftLogEntry>) {
        store.write_frames(entries).unwrap();
        store.fsync_active().unwrap();
    }

    #[test]
    fn frame_file_round_trip_and_corruption() {
        let tmp = tempfile::tempdir().unwrap();
        write_frame_file(tmp.path(), "hard-state", HARD_STATE_MAGIC, b"hello").unwrap();
        assert_eq!(
            read_frame_file(&tmp.path().join("hard-state"), HARD_STATE_MAGIC).unwrap(),
            Some(b"hello".to_vec())
        );
        // Corrupt one body byte -> checksum failure fails closed.
        let path = tmp.path().join("hard-state");
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            read_frame_file(&path, HARD_STATE_MAGIC),
            Err(StoreError::Corrupt { .. })
        ));
        // Wrong magic fails closed too.
        assert!(matches!(
            read_frame_file(&path, PURGED_MAGIC),
            Err(StoreError::Corrupt { .. })
        ));
    }

    #[test]
    fn hard_state_persists_across_reopen() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        store
            .save_hard_state(
                Some(Vote::new(3, 2)),
                Some(crate::identity::test_log_id(3, 2, 9)),
            )
            .unwrap();
        drop(store);
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let state = store.hard.load().unwrap();
        assert_eq!(state.vote, Some(Vote::new(3, 2)));
        assert_eq!(state.committed, Some(crate::identity::test_log_id(3, 2, 9)));
    }

    #[test]
    fn append_read_and_log_state() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let entries = vec![entry(1, 1, 10), entry(1, 2, 11), blank_entry(1, 3)];
        append_and_sync(&store, entries.clone());
        let shared = store.shared_log();
        assert_eq!(
            shared.last_log_id().unwrap(),
            Some(crate::identity::test_log_id(1, 1, 3))
        );
        let read = shared.read_entries(1, 4, 10).unwrap();
        assert_eq!(read, entries);
        let tail = shared.read_entries(3, 100, 10).unwrap();
        assert_eq!(tail, vec![blank_entry(1, 3)]);
    }

    #[test]
    fn append_survives_reopen() {
        let tmp = tempfile::tempdir().unwrap();
        {
            let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
            append_and_sync(&store, vec![entry(1, 1, 1), entry(1, 2, 2), entry(2, 3, 3)]);
        }
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        assert_eq!(
            shared.read_entries(1, 10, 10).unwrap(),
            vec![entry(1, 1, 1), entry(1, 2, 2), entry(2, 3, 3)]
        );
        // Appends continue after reopen without index reuse.
        append_and_sync(&store, vec![entry(2, 4, 4)]);
        assert_eq!(
            shared.last_log_id().unwrap(),
            Some(crate::identity::test_log_id(2, 1, 4))
        );
        assert_eq!(shared.read_entries(1, 10, 10).unwrap().len(), 4);
    }

    #[test]
    fn torn_tail_is_truncated_on_recovery() {
        let tmp = tempfile::tempdir().unwrap();
        {
            let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
            append_and_sync(&store, vec![entry(1, 1, 1), entry(1, 2, 2)]);
        }
        // Simulate a crash mid-append: garbage bytes after the last good frame.
        let segment = tmp.path().join("raft/log/seg-00000000000000000001.seg");
        let mut bytes = std::fs::read(&segment).unwrap();
        bytes.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        std::fs::write(&segment, bytes).unwrap();

        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        assert_eq!(shared.read_entries(1, 10, 10).unwrap().len(), 2);
        // New appends land right after the truncated point.
        append_and_sync(&store, vec![entry(1, 3, 3)]);
        drop(store);
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        assert_eq!(store.shared_log().read_entries(1, 10, 10).unwrap().len(), 3);
    }

    #[test]
    fn mid_segment_corruption_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        {
            let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
            append_and_sync(&store, vec![entry(1, 1, 1), entry(1, 2, 2), entry(1, 3, 3)]);
        }
        // Flip a byte inside the FIRST entry frame (not the tail).
        let segment = tmp.path().join("raft/log/seg-00000000000000000001.seg");
        let mut bytes = std::fs::read(&segment).unwrap();
        let header_frame_len = 4 + 20 + 32;
        bytes[header_frame_len + 6] ^= 0x10;
        std::fs::write(&segment, bytes).unwrap();
        assert!(matches!(
            MongrelLogStore::open(tmp.path(), StorageConfig::default()),
            Err(StoreError::Corrupt { .. })
        ));
    }

    #[test]
    fn segment_rolling_and_purge() {
        let tmp = tempfile::tempdir().unwrap();
        let config = StorageConfig {
            segment_roll_bytes: 128, // force rolls after a couple of entries
            ..StorageConfig::default()
        };
        let store = MongrelLogStore::open(tmp.path(), config).unwrap();
        let entries: Vec<_> = (1..=10u64).map(|i| entry(1, i, i as u8)).collect();
        append_and_sync(&store, entries);
        let segment_count = std::fs::read_dir(tmp.path().join("raft/log"))
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with("seg-")
            })
            .count();
        assert!(segment_count > 1, "expected rolled segments");

        // Purge through index 6: earlier entries disappear, later stay.
        store
            .purge_log(crate::identity::test_log_id(1, 1, 6))
            .unwrap();
        let shared = store.shared_log();
        assert_eq!(
            shared.last_purged_log_id().unwrap(),
            Some(crate::identity::test_log_id(1, 1, 6))
        );
        assert_eq!(shared.read_entries(1, 7, 10).unwrap().len(), 0);
        assert_eq!(shared.read_entries(7, 11, 10).unwrap().len(), 4);

        // Purge point survives reopen; entries do not resurrect.
        drop(store);
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        assert_eq!(shared.read_entries(1, 7, 10).unwrap().len(), 0);
        assert_eq!(shared.read_entries(7, 11, 10).unwrap().len(), 4);
        // Log state reports the purge point when asked.
        assert_eq!(
            shared.last_log_id().unwrap(),
            Some(crate::identity::test_log_id(1, 1, 10))
        );
    }

    #[test]
    fn truncate_removes_suffix_and_allows_rewrite() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        append_and_sync(&store, (1..=5u64).map(|i| entry(1, i, i as u8)).collect());
        store
            .truncate_log(crate::identity::test_log_id(1, 1, 3))
            .unwrap();
        let shared = store.shared_log();
        assert_eq!(shared.read_entries(1, 10, 10).unwrap().len(), 2);
        // Conflicting entries replace the truncated suffix (term changed).
        append_and_sync(&store, vec![entry(2, 3, 30), entry(2, 4, 31)]);
        assert_eq!(
            shared.read_entries(1, 10, 10).unwrap(),
            vec![
                entry(1, 1, 1),
                entry(1, 2, 2),
                entry(2, 3, 30),
                entry(2, 4, 31)
            ]
        );
        // Physical state matches after reopen (no resurrected frames).
        drop(store);
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        assert_eq!(
            store.shared_log().read_entries(1, 10, 10).unwrap(),
            vec![
                entry(1, 1, 1),
                entry(1, 2, 2),
                entry(2, 3, 30),
                entry(2, 4, 31)
            ]
        );
    }

    #[test]
    fn purge_everything_leaves_empty_log() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        append_and_sync(&store, (1..=4u64).map(|i| entry(1, i, i as u8)).collect());
        store
            .purge_log(crate::identity::test_log_id(1, 1, 4))
            .unwrap();
        let shared = store.shared_log();
        assert_eq!(shared.read_entries(1, 100, 100).unwrap().len(), 0);
        assert_eq!(
            shared.last_log_id().unwrap(),
            Some(crate::identity::test_log_id(1, 1, 4))
        );
        // Appends after a full purge roll a fresh segment.
        append_and_sync(&store, vec![entry(1, 5, 5)]);
        assert_eq!(shared.read_entries(1, 100, 100).unwrap().len(), 1);
        drop(store);
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        assert_eq!(shared.read_entries(1, 100, 100).unwrap().len(), 1);
        assert_eq!(
            shared.last_purged_log_id().unwrap(),
            Some(crate::identity::test_log_id(1, 1, 4))
        );
    }

    #[tokio::test]
    async fn deferred_policy_fires_callbacks_after_fsync() {
        let tmp = tempfile::tempdir().unwrap();
        let config = StorageConfig {
            fsync_policy: FsyncPolicy::Deferred {
                interval: Duration::from_millis(10),
            },
            ..StorageConfig::default()
        };
        let store = MongrelLogStore::open(tmp.path(), config).unwrap();
        store.write_frames(vec![entry(1, 1, 1)]).unwrap();
        // Entries are readable before the flusher runs.
        assert_eq!(store.shared_log().read_entries(1, 2, 1).unwrap().len(), 1);
        store.shared_log().close().unwrap(); // close fsyncs and releases pending callbacks
        drop(store);
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        assert_eq!(store.shared_log().read_entries(1, 2, 1).unwrap().len(), 1);
    }

    // -----------------------------------------------------------------------
    // LeaderDisk completion registry (S2C)
    // -----------------------------------------------------------------------

    fn command_id_of(seq: u8) -> [u8; 16] {
        [seq; 16]
    }

    #[tokio::test]
    async fn leader_disk_waiter_signals_only_after_fsync() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();

        let mut receiver = shared
            .register_leader_disk_waiter(command_id_of(10))
            .unwrap();
        // Not yet appended: no signal can fire.
        store.write_frames(vec![entry(1, 1, 11)]).unwrap();
        assert!(receiver.try_recv().is_err());

        // The append binds the waiter to the entry carrying its command.
        store.write_frames(vec![entry(1, 2, 10)]).unwrap();
        assert!(receiver.try_recv().is_err(), "no signal before fsync");

        // The fsync covering index 2 releases the signal with that log id.
        let watermark = store.fsync_active().unwrap();
        assert_eq!(watermark, 2);
        shared.signal_durable(watermark);
        let signaled = receiver.try_recv().unwrap().unwrap();
        assert_eq!(signaled, crate::identity::test_log_id(1, 1, 2));
    }

    #[tokio::test]
    async fn leader_disk_waiter_skips_blank_and_membership() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        let mut receiver = shared
            .register_leader_disk_waiter(command_id_of(10))
            .unwrap();
        // Blank frames carry no command: they never bind the waiter.
        store.write_frames(vec![blank_entry(1, 1)]).unwrap();
        let watermark = store.fsync_active().unwrap();
        shared.signal_durable(watermark);
        assert!(receiver.try_recv().is_err());
        // The command entry binds and signals normally afterwards.
        store.write_frames(vec![entry(1, 2, 10)]).unwrap();
        let watermark = store.fsync_active().unwrap();
        shared.signal_durable(watermark);
        assert_eq!(
            receiver.try_recv().unwrap().unwrap(),
            crate::identity::test_log_id(1, 1, 2)
        );
    }

    #[tokio::test]
    async fn leader_disk_truncate_fails_bound_waiter() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        let mut survives = shared
            .register_leader_disk_waiter(command_id_of(10))
            .unwrap();
        let mut truncated = shared
            .register_leader_disk_waiter(command_id_of(11))
            .unwrap();
        store
            .write_frames(vec![entry(1, 1, 10), entry(1, 2, 11)])
            .unwrap();
        // Truncate away index 2 before any fsync: its waiter fails with
        // Truncated; the index-1 waiter stays pending.
        store
            .truncate_log(crate::identity::test_log_id(1, 1, 2))
            .unwrap();
        assert_eq!(
            truncated.try_recv().unwrap(),
            Err(LeaderDiskDrop::Truncated)
        );
        assert!(survives.try_recv().is_err());
        let watermark = store.fsync_active().unwrap();
        assert_eq!(watermark, 1);
        shared.signal_durable(watermark);
        assert_eq!(
            survives.try_recv().unwrap().unwrap(),
            crate::identity::test_log_id(1, 1, 1)
        );
    }

    #[tokio::test]
    async fn leader_disk_unbound_waiter_reports_closed_on_close() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        let mut receiver = shared
            .register_leader_disk_waiter(command_id_of(10))
            .unwrap();
        // The command was never appended: shutdown resolves the waiter.
        shared.close().unwrap();
        assert_eq!(receiver.try_recv().unwrap(), Err(LeaderDiskDrop::Closed));
    }

    #[test]
    fn leader_disk_duplicate_registration_fails_fast() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        let _first = shared
            .register_leader_disk_waiter(command_id_of(10))
            .unwrap();
        assert!(shared
            .register_leader_disk_waiter(command_id_of(10))
            .is_err());
    }

    #[test]
    fn max_commit_ts_info_tracks_append_truncate_purge_and_reopen() {
        let entry_ts = |term: u64, index: u64, id_byte: u8, micros: u64| {
            let envelope = CommandEnvelope::new(1, [id_byte; 16], vec![id_byte; 4]);
            RaftLogEntry {
                log_id: crate::identity::test_log_id(term, 1, index),
                payload: EntryPayload::Normal(ReplicatedCommand::new(
                    CommandKind::Transaction,
                    envelope,
                    HlcTimestamp {
                        physical_micros: micros,
                        logical: 0,
                        node_tiebreaker: 1,
                    },
                )),
            }
        };
        let ts = |micros: u64| HlcTimestamp {
            physical_micros: micros,
            logical: 0,
            node_tiebreaker: 1,
        };

        let tmp = tempfile::tempdir().unwrap();
        {
            let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
            let shared = store.shared_log();
            assert_eq!(shared.max_commit_ts_info().unwrap(), (None, None));

            append_and_sync(
                &store,
                vec![
                    entry_ts(1, 1, 1, 100),
                    entry_ts(1, 2, 2, 250),
                    entry_ts(1, 3, 3, 300),
                    blank_entry(1, 4),
                ],
            );
            assert_eq!(shared.max_commit_ts_info().unwrap(), (None, Some(ts(300))));

            // Truncating index 3.. removes 300 and recomputes max to 250.
            store
                .truncate_log(crate::identity::test_log_id(1, 1, 3))
                .unwrap();
            assert_eq!(shared.max_commit_ts_info().unwrap(), (None, Some(ts(250))));

            // Re-append at index 3 and purge through index 2: retains 400 and
            // remembers purged 250.
            append_and_sync(&store, vec![entry_ts(2, 3, 4, 400)]);
            store
                .purge_log(crate::identity::test_log_id(1, 1, 2))
                .unwrap();
            assert_eq!(
                shared.max_commit_ts_info().unwrap(),
                (Some(2), Some(ts(400)))
            );

            // Purging index 3 leaves no retained entries, yet the in-memory
            // purged ceiling still reports 400.
            store
                .purge_log(crate::identity::test_log_id(2, 1, 3))
                .unwrap();
            assert_eq!(
                shared.max_commit_ts_info().unwrap(),
                (Some(3), Some(ts(400)))
            );
        }

        // Reopen on a store with retained entries reconstructs the maximum
        // across all retained frames (including already-applied ones).
        let tmp2 = tempfile::tempdir().unwrap();
        {
            let store = MongrelLogStore::open(tmp2.path(), StorageConfig::default()).unwrap();
            append_and_sync(&store, vec![entry_ts(1, 1, 1, 100), entry_ts(1, 2, 1, 550)]);
        }
        let store = MongrelLogStore::open(tmp2.path(), StorageConfig::default()).unwrap();
        assert_eq!(
            store.shared_log().max_commit_ts_info().unwrap(),
            (None, Some(ts(550)))
        );
    }

    #[tokio::test]
    async fn leader_disk_waiter_binds_exact_proposal_identity_and_guards_generation() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();

        let leader_t1 = openraft::impls::leader_id_adv::LeaderId {
            term: 1,
            node_id: 1,
        };
        let leader_t2 = openraft::impls::leader_id_adv::LeaderId {
            term: 2,
            node_id: 2,
        };
        let ts_a = HlcTimestamp {
            physical_micros: 100,
            logical: 0,
            node_tiebreaker: 1,
        };
        let ts_b = HlcTimestamp {
            physical_micros: 101,
            logical: 0,
            node_tiebreaker: 1,
        };

        // Register a LeaderDisk waiter for (cmd=10, leader=t1, ts=ts_b).
        let (guard_b, mut rx_b) = shared
            .register_leader_disk_waiter_for_proposal(command_id_of(10), leader_t1, ts_b)
            .unwrap();

        // Appending an earlier Quorum entry with the SAME command_id=10 but
        // ts=ts_a MUST NOT bind B's waiter!
        let make_entry = |term: u64, node: u64, idx: u64, ts: HlcTimestamp| RaftLogEntry {
            log_id: crate::identity::test_log_id(term, node, idx),
            payload: EntryPayload::Normal(ReplicatedCommand::new(
                CommandKind::Transaction,
                CommandEnvelope::new(1, command_id_of(10), vec![10; 4]),
                ts,
            )),
        };
        append_and_sync(&store, vec![make_entry(1, 1, 1, ts_a)]);
        shared.signal_durable(1);
        assert!(
            rx_b.try_recv().is_err(),
            "different commit_ts must never bind LeaderDisk waiter"
        );

        // Appending a replicated entry from a DIFFERENT leader (t2, node 2)
        // with the same command_id and even ts_b MUST NOT bind B's waiter!
        append_and_sync(&store, vec![make_entry(2, 2, 2, ts_b)]);
        shared.signal_durable(2);
        assert!(
            rx_b.try_recv().is_err(),
            "different leader_id must never bind LeaderDisk waiter"
        );

        // Appending the exact matching entry binds and signals B cleanly.
        append_and_sync(&store, vec![make_entry(1, 1, 3, ts_b)]);
        shared.signal_durable(3);
        assert_eq!(
            rx_b.try_recv().unwrap().unwrap(),
            crate::identity::test_log_id(1, 1, 3)
        );

        // ABA check: registering a new generation for cmd=10 and then dropping
        // the old `guard_b` MUST NOT remove the new waiter!
        let (guard_c, mut rx_c) = shared
            .register_leader_disk_waiter_for_proposal(command_id_of(10), leader_t2, ts_b)
            .unwrap();
        drop(guard_b); // intentionally not disarmed to exercise generation check!
        append_and_sync(&store, vec![make_entry(2, 2, 4, ts_b)]);
        shared.signal_durable(4);
        assert_eq!(
            rx_c.try_recv().unwrap().unwrap(),
            crate::identity::test_log_id(2, 2, 4)
        );
        drop(guard_c);

        // External drop / abort check: dropping an unconsumed guard immediately
        // frees the command_id slot for a subsequent registration.
        let (guard_aborted, _rx_aborted) = shared
            .register_leader_disk_waiter_for_proposal(command_id_of(11), leader_t1, ts_a)
            .unwrap();
        drop(guard_aborted);
        let (_guard_retry, _rx_retry) = shared
            .register_leader_disk_waiter_for_proposal(command_id_of(11), leader_t1, ts_b)
            .unwrap();
    }

    #[test]
    fn segment_rollover_within_single_batch_syncs_outgoing_segment() {
        let tmp = tempfile::tempdir().unwrap();
        let config = StorageConfig {
            segment_roll_bytes: 128,
            ..StorageConfig::default()
        };
        let store = MongrelLogStore::open(tmp.path(), config).unwrap();
        // A single multi-entry write_frames batch that triggers multiple
        // segment rollovers must succeed and persist every frame cleanly.
        let entries: Vec<_> = (1..=8u64).map(|i| entry(1, i, i as u8)).collect();
        store.write_frames(entries.clone()).unwrap();
        let watermark = store.fsync_active().unwrap();
        assert_eq!(watermark, 8);
        drop(store);

        let reopened = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        assert_eq!(
            reopened.shared_log().read_entries(1, 100, 100).unwrap(),
            entries
        );
    }

    #[test]
    fn closed_log_rejects_late_writes_and_waiter_registrations() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        append_and_sync(&store, vec![entry(1, 1, 1)]);
        shared.close().unwrap();

        assert!(store.write_frames(vec![entry(1, 2, 2)]).is_err());
        let leader = openraft::impls::leader_id_adv::LeaderId {
            term: 1,
            node_id: 1,
        };
        assert!(shared
            .register_leader_disk_waiter_for_proposal(command_id_of(2), leader, HlcTimestamp::ZERO)
            .is_err());
    }

    #[test]
    fn read_entries_checked_detects_purge_gap_atomically() {
        let tmp = tempfile::tempdir().unwrap();
        let store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        append_and_sync(&store, (1..=10u64).map(|i| entry(1, i, i as u8)).collect());

        // Batch 1 reads indices 1..=4 cleanly before any purge.
        match shared.read_entries_checked(1, 1, 11, 4).unwrap() {
            CheckedEntries::Entries(batch) => assert_eq!(batch.len(), 4),
            CheckedEntries::PurgedGap { .. } => panic!("unexpected purge gap"),
        }

        // Purging up to index 4 leaves index 5 intact -> reading with
        // `min_unpurged = 5` (after.index = 4, exact equality!) succeeds cleanly.
        store
            .purge_log(crate::identity::test_log_id(1, 1, 4))
            .unwrap();
        match shared.read_entries_checked(5, 5, 11, 3).unwrap() {
            CheckedEntries::Entries(batch) => {
                assert_eq!(batch.len(), 3);
                assert_eq!(batch[0].log_id.index, 5);
            }
            CheckedEntries::PurgedGap { .. } => panic!("unexpected purge gap at intact cursor"),
        }

        // Purging up to index 8 creates a gap before continuation cursor=8
        // -> atomic check reports PurgedGap instead of skipping entry 8.
        store
            .purge_log(crate::identity::test_log_id(1, 1, 8))
            .unwrap();
        match shared.read_entries_checked(8, 8, 11, 4).unwrap() {
            CheckedEntries::PurgedGap { purged_index } => assert_eq!(purged_index, 8),
            CheckedEntries::Entries(_) => panic!("expected PurgedGap when purge crosses cursor"),
        }
    }

    #[tokio::test]
    async fn deferred_save_vote_flushes_pending_log_frames_before_returning() {
        let tmp = tempfile::tempdir().unwrap();
        let config = StorageConfig {
            fsync_policy: FsyncPolicy::Deferred {
                interval: Duration::from_secs(60),
            },
            ..StorageConfig::default()
        };
        let mut store = MongrelLogStore::open(tmp.path(), config).unwrap();
        let shared = store.shared_log();

        let mut rx = shared
            .register_leader_disk_waiter(command_id_of(1))
            .unwrap();
        // Write frames WITHOUT fsyncing (Deferred path): waiter is bound, not
        // yet signaled because fsync hasn't run.
        store.write_frames(vec![entry(1, 1, 1)]).unwrap();
        assert!(rx.try_recv().is_err());

        // Persisting hard state (vote) MUST flush earlier deferred log frames
        // first and signal the covered LeaderDisk waiter BEFORE returning!
        let vote = openraft::Vote::new(2, 1);
        store.save_vote(&vote).await.unwrap();
        assert_eq!(
            rx.try_recv().unwrap().unwrap(),
            crate::identity::test_log_id(1, 1, 1)
        );
        assert_eq!(store.read_vote().await.unwrap(), Some(vote));
        shared.close().unwrap();
    }

    #[tokio::test]
    async fn reopened_store_conservatively_resyncs_recovered_frames_before_hard_state() {
        let tmp = tempfile::tempdir().unwrap();
        let config = StorageConfig {
            fsync_policy: FsyncPolicy::Deferred {
                interval: Duration::from_secs(60),
            },
            ..StorageConfig::default()
        };
        {
            let store = MongrelLogStore::open(tmp.path(), config.clone()).unwrap();
            // Simulate an unclean crash leaving an unsynced complete frame in
            // page cache (drop without close/fsync).
            store.write_frames(vec![entry(1, 1, 1)]).unwrap();
        }
        let mut reopened = MongrelLogStore::open(tmp.path(), config).unwrap();
        let shared = reopened.shared_log();
        // Round-5 H3 / Round-6 H1: recovered active-segment frames MUST NOT be
        // presumed durable on reopen (`flushed_watermark == None`).
        assert_eq!(shared.lock().unwrap().flushed_watermark, None);
        let vote = openraft::Vote::new(3, 1);
        reopened.save_vote(&vote).await.unwrap();
        // First hard-state write synchronized the recovered frame and advanced
        // `flushed_watermark` to cover index 1.
        assert_eq!(shared.lock().unwrap().flushed_watermark, Some(1));
        assert_eq!(reopened.read_vote().await.unwrap(), Some(vote));
        shared.close().unwrap();

        // Index-0 initial membership boundary (Round-6 H1): a store reopened
        // with ONLY an index-0 membership entry must still synchronize it
        // before `save_vote` persists hard state.
        let tmp_zero = tempfile::tempdir().unwrap();
        let zero_cfg = StorageConfig {
            fsync_policy: FsyncPolicy::Deferred {
                interval: Duration::from_secs(60),
            },
            ..StorageConfig::default()
        };
        {
            let store = MongrelLogStore::open(tmp_zero.path(), zero_cfg.clone()).unwrap();
            let membership_entry = RaftLogEntry {
                log_id: crate::identity::test_log_id(0, 0, 0),
                payload: EntryPayload::Membership(openraft::Membership::new_with_defaults(
                    vec![std::collections::BTreeSet::from([1u64])],
                    std::iter::empty::<u64>(),
                )),
            };
            store.write_frames(vec![membership_entry]).unwrap();
        }
        let mut reopened_zero = MongrelLogStore::open(tmp_zero.path(), zero_cfg).unwrap();
        let shared_zero = reopened_zero.shared_log();
        assert_eq!(shared_zero.lock().unwrap().flushed_watermark, None);
        let vote0 = openraft::Vote::new(1, 1);
        reopened_zero.save_vote(&vote0).await.unwrap();
        assert_eq!(shared_zero.lock().unwrap().flushed_watermark, Some(0));
        assert_eq!(reopened_zero.read_vote().await.unwrap(), Some(vote0));
        shared_zero.close().unwrap();
    }

    #[tokio::test]
    async fn seal_if_empty_rejects_write_frames_hard_state_truncate_purge_and_waiters() {
        // (1) Empty store seals cleanly and directly rejects EVERY mutation
        // path (`write_frames`, `save_vote`, `truncate_log`, `purge_log`,
        // waiter registration) without creating segment or hard-state files.
        let tmp = tempfile::tempdir().unwrap();
        let mut store = MongrelLogStore::open(tmp.path(), StorageConfig::default()).unwrap();
        let shared = store.shared_log();
        assert!(shared.seal_if_empty().unwrap());
        assert!(
            !shared.seal_if_empty().unwrap(),
            "second seal_if_empty on already-sealed store must return false"
        );

        assert!(matches!(
            store.write_frames(vec![entry(1, 1, 1)]),
            Err(StoreError::Io { verb: "write", .. })
        ));
        assert!(store.save_vote(&openraft::Vote::new(1, 1)).await.is_err());
        assert!(matches!(
            store.truncate_log(crate::identity::test_log_id(1, 1, 1)),
            Err(StoreError::Io {
                verb: "truncate",
                ..
            })
        ));
        assert!(matches!(
            store.purge_log(crate::identity::test_log_id(1, 1, 1)),
            Err(StoreError::Io { verb: "purge", .. })
        ));
        assert!(shared
            .register_leader_disk_waiter(command_id_of(1))
            .is_err());
        assert!(!tmp.path().join("raft/hard-state").exists());
        let seg_count = std::fs::read_dir(tmp.path().join("raft/log"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("seg-") && n.ends_with(".seg"))
            })
            .count();
        assert_eq!(
            seg_count, 0,
            "sealed store must not create any segment file"
        );

        // (2) Non-empty store (vote-only OR entry-present) refuses seal and
        // remains open/writable.
        let tmp_vote = tempfile::tempdir().unwrap();
        let mut vote_store =
            MongrelLogStore::open(tmp_vote.path(), StorageConfig::default()).unwrap();
        vote_store
            .save_vote(&openraft::Vote::new(2, 1))
            .await
            .unwrap();
        assert!(!vote_store.shared_log().seal_if_empty().unwrap());
        assert!(vote_store.write_frames(vec![entry(2, 1, 1)]).unwrap());
    }

    #[test]
    fn create_dir_all_durable_resolves_relative_anchor_and_handles_retry() {
        // Fresh single-component relative path: empty parent of `"__nonexistent__"`
        // MUST resolve to `"."`, never leaving `"__nonexistent__"` as its own anchor.
        let rel_probe = Path::new("__mongreldb_rel_anchor_probe__/nested/raft/log");
        let (missing, anchor) = collect_missing_and_anchor(rel_probe).unwrap();
        assert_eq!(anchor, Path::new("."));
        assert_eq!(
            missing,
            vec![
                PathBuf::from("__mongreldb_rel_anchor_probe__/nested/raft/log"),
                PathBuf::from("__mongreldb_rel_anchor_probe__/nested/raft"),
                PathBuf::from("__mongreldb_rel_anchor_probe__/nested"),
                PathBuf::from("__mongreldb_rel_anchor_probe__"),
            ]
        );
        assert_eq!(parent_dir_or_dot(Path::new("node")), Some(Path::new(".")));

        // Real nested relative path creation + retry idempotency (syncs on
        // second call too without failing).
        let unique = format!(
            "tmp-rel-durable-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        struct RemoveDirGuard(PathBuf);
        impl Drop for RemoveDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let rel_root = PathBuf::from("target").join(&unique);
        let _cleanup = RemoveDirGuard(rel_root.clone());
        // Deep 6-level relative path (`target/<unique>/a/b/raft/log`) proves
        // arbitrary depth beyond any fixed limit syncs every directory all the
        // way to `"."`, including after an interrupted fsync retry AND partial
        // creation retry!
        let deep_rel = rel_root.join("a").join("b").join("raft").join("log");
        assert!(deep_rel.is_relative());
        let expected_chain = vec![
            deep_rel.clone(),
            rel_root.join("a").join("b").join("raft"),
            rel_root.join("a").join("b"),
            rel_root.join("a"),
            rel_root.clone(),
            PathBuf::from("target"),
            PathBuf::from("."),
        ];

        // (1) First attempt creates all directories, then fails `fsync_dir` on
        // the 2nd directory before reaching `"."`.
        let mut failed_syncs = Vec::new();
        let err = create_dir_all_durable_with(&deep_rel, &mut |dir| {
            failed_syncs.push(dir.to_path_buf());
            if failed_syncs.len() == 2 {
                return Err(StoreError::io(dir, "dir fsync")(io::Error::other(
                    "injected mid-chain fsync failure",
                )));
            }
            fsync_dir(dir)
        });
        assert!(err.is_err());
        assert!(deep_rel.is_dir());
        assert_eq!(failed_syncs, expected_chain[..2]);

        // (2) Retry when all directories already exist (`missing.is_empty()`):
        // MUST still synchronize EVERY directory in the full chain up to `"."`!
        let mut retry_syncs = Vec::new();
        create_dir_all_durable_with(&deep_rel, &mut |dir| {
            retry_syncs.push(dir.to_path_buf());
            fsync_dir(dir)
        })
        .unwrap();
        assert_eq!(retry_syncs, expected_chain);

        // (3) Partial-creation retry: add a deeper leaf (`extra`) under the
        // already-created hierarchy and confirm full ancestor chain sync.
        let deeper_rel = deep_rel.join("extra");
        let mut partial_syncs = Vec::new();
        create_dir_all_durable_with(&deeper_rel, &mut |dir| {
            partial_syncs.push(dir.to_path_buf());
            fsync_dir(dir)
        })
        .unwrap();
        let mut expected_partial = vec![deeper_rel];
        expected_partial.extend(expected_chain);
        assert_eq!(partial_syncs, expected_partial);
    }
}
