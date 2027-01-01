//! Deterministic, idempotent apply state machine (spec section 11.2, S2B-004).
//!
//! The state machine persists, under `<group dir>/raft/`:
//!
//! ```text
//! raft/state/applied   last applied term/index, last applied command ID,
//!                      last applied commit timestamp, and the bounded
//!                      idempotency set (checkpointed every apply batch)
//! raft/membership      last applied membership (S2B-002)
//! raft/snapshot/       snapshot data frames + CURRENT metadata
//! ```
//!
//! # Idempotent apply (S2B-004)
//!
//! Every command carries a leader-assigned command ID. Applying an entry
//! whose ID equals the last applied command ID or is present in the bounded
//! recent-ID set is recognized as a replay and skipped without re-dispatching
//! to the [`ApplySink`]; the response is marked `duplicate`. The set is
//! checkpointed with the applied record (so client retries stay idempotent
//! across restarts) and travels inside snapshots (so it survives snapshot
//! install). Applied positions at or below the persisted watermark are
//! skipped outright.
//!
//! Dispatch order within a batch is sink-first, checkpoint-second: a crash in
//! that window can replay an entry the sink already saw. The engine's durable
//! idempotency ledger (`TXN_IDEMPOTENCY`, ADR-0003) is the backstop for that
//! window; the adapter set covers client-retry duplicates.
//!
//! # HLC observation (spec section 8.2)
//!
//! A received timestamp advances the local clock: when the state machine is
//! opened with a [`CommitTsObserver`] ([`MongrelStateMachine::open_with_clock`],
//! the [`crate::group::ConsensusGroup`] path), every applied command's
//! leader-assigned commit timestamp — and the checkpoint timestamp of every
//! installed snapshot — is handed to it so the group's HLC clock never
//! trails the commit timestamps that flowed past it, and a new leader cannot
//! stamp below an already-committed value after a failover. Observation is
//! best-effort and never blocks or fails apply: the replicated apply stream
//! keeps its order, and timestamp *allocation* remains the fail-closed path
//! (spec section 8.2).
//!
//! # Fault hooks (FND-006)
//!
//! `raft.sm.apply.before` / `raft.sm.apply.after`,
//! `raft.snapshot.install.before` / `raft.snapshot.install.after`.

use std::collections::{HashSet, VecDeque};
use std::io::{self, Cursor, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};

use futures::StreamExt;
use openraft::storage::{EntryResponder, RaftSnapshotBuilder, RaftStateMachine};
use openraft::type_config::TypeConfigExt;
use openraft::{ErrorSubject, ErrorVerb, Snapshot};
use openraft_legacy::network_v1::SnapshotReceiverFactory;
use sha2::{Digest, Sha256};

use crate::identity::{
    log_position_of, MongrelRaftConfig, RaftLogEntry, RaftLogId, RaftSnapshotMeta,
    RaftStorageError, RaftStoredMembership, ReplicatedCommand,
};
use crate::storage::{
    create_dir_all_durable, decode_versioned, encode_versioned, fsync_dir, parent_dir_or_dot,
    read_frame_file, write_frame_file, StoreError,
};
use mongreldb_log::commit_log::LogPosition;
use mongreldb_log::envelope::CommandEnvelope;
use mongreldb_types::hlc::HlcTimestamp;

/// Sink receiving every applied or snapshot-installed commit timestamp so
/// the group's HLC clock can advance past it (spec section 8.2). The
/// implementation must never fail, panic, or block: observation is
/// best-effort so the apply stream keeps the replicated order (a rejected
/// observation must still leave the clock's skew high-water intact so later
/// timestamp *allocation* fails closed).
pub type CommitTsObserver = Arc<dyn Fn(HlcTimestamp) + Send + Sync>;

const MEMBERSHIP_MAGIC: &[u8; 8] = b"MRFT-MB1";
const APPLIED_MAGIC: &[u8; 8] = b"MRFT-AP1";
const SNAP_CURRENT_MAGIC: &[u8; 8] = b"MRFT-SC1";
const SNAP_MAGIC: &[u8; 8] = b"MRFT-SN1";
const RESTORE_MARKER_MAGIC: &[u8; 8] = b"MRFT-RS1";
const RESTORE_MARKER_FILE: &str = "RESTORE_IN_PROGRESS";

/// Default bound on the idempotency set (recently applied command IDs).
pub const DEFAULT_IDEMPOTENCY_RETENTION: usize = 4096;

/// Errors produced by the apply state machine.
#[derive(Debug, thiserror::Error)]
pub enum StateMachineError {
    /// Underlying storage failure.
    #[error(transparent)]
    Store(#[from] StoreError),
    /// The [`ApplySink`] rejected or failed a dispatch.
    #[error("apply sink failure: {0}")]
    Sink(String),
    /// Snapshot or checkpoint bytes failed validation (fails closed).
    #[error("corrupt state machine data: {0}")]
    Corrupt(String),
}

fn raft_sm_error(
    subject: ErrorSubject<MongrelRaftConfig>,
    verb: ErrorVerb,
    err: StateMachineError,
) -> RaftStorageError {
    RaftStorageError::new(subject, verb, MongrelRaftConfig::err_from_error(&err))
}

// ---------------------------------------------------------------------------
// ApplySink
// ---------------------------------------------------------------------------

/// One command dispatched to applied state, in log order.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AppliedCommand {
    /// Position of the command's entry in the raft log.
    pub position: LogPosition,
    /// The replicated command (envelope + leader-assigned commit timestamp).
    pub command: ReplicatedCommand,
}

impl AppliedCommand {
    /// The carried command envelope.
    pub fn envelope(&self) -> Option<&CommandEnvelope> {
        self.command.envelope()
    }

    /// The leader-assigned commit timestamp.
    pub fn commit_ts(&self) -> Option<HlcTimestamp> {
        self.command.commit_ts()
    }

    /// The leader-assigned command ID (idempotent-apply identifier).
    pub fn command_id(&self) -> Option<[u8; 16]> {
        self.command.command_id()
    }
}

/// Destination of applied commands (the engine binding lands in the
/// integration wave; tests use [`InMemoryApplySink`]).
///
/// Implementations must be deterministic: every replica applies the same
/// commands in the same order.
///
/// # Idempotency / redelivery contract
///
/// The state machine skips an entry when (a) its log index is at or below
/// the persisted watermark, or (b) its command id is in the bounded recent
/// set (default 4096). A client retry that is re-proposed under a *new* log
/// index after more than 4096 intervening commands fails both checks and is
/// dispatched to the sink a second time (review finding **m3**). Landed
/// sinks tolerate this: the engine's visible-epoch watermark makes
/// re-apply a no-op, and the meta LWW guards converge deterministically.
/// Propose-side dedup by command id is the durable fix for wasted work; until
/// then, sinks must not assume "exactly once under aging".
pub trait ApplySink: Send + 'static {
    /// Dispatches one committed command. Never called twice for the same
    /// command ID unless the command crossed the crash window documented in
    /// the module docs, or aged out of the bounded recent set (see above;
    /// the engine ledger / meta LWW deduplicates those cases).
    fn apply(&mut self, command: &AppliedCommand) -> Result<(), StateMachineError>;

    /// Serializes the sink's applied state for inclusion in a snapshot.
    fn snapshot(&self) -> Result<Vec<u8>, StateMachineError>;

    /// Replaces the sink's state with snapshot payload produced by
    /// [`ApplySink::snapshot`].
    fn install(&mut self, data: &[u8]) -> Result<(), StateMachineError>;

    /// Advances metadata-only watermarks when a committed normal command was
    /// recognized as an idempotent duplicate and skipped without calling
    /// [`Self::apply`], or when recovering persisted watermarks at open. Sinks
    /// that mirror consensus watermarks into snapshots implement this to keep
    /// engine and consensus checkpoints aligned.
    fn advance_duplicate_watermark(
        &mut self,
        _position: LogPosition,
        _commit_ts: Option<HlcTimestamp>,
    ) -> Result<(), StateMachineError> {
        Ok(())
    }
}

/// In-memory [`ApplySink`] for tests: records every dispatched command and
/// round-trips them through snapshots.
#[derive(Clone, Default)]
pub struct InMemoryApplySink {
    state: Arc<Mutex<Vec<AppliedCommand>>>,
}

impl InMemoryApplySink {
    /// Creates an empty sink.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every command dispatched so far, in apply order.
    pub fn applied(&self) -> Vec<AppliedCommand> {
        self.state.lock().expect("sink lock poisoned").clone()
    }

    /// Number of dispatched commands.
    pub fn len(&self) -> usize {
        self.state.lock().expect("sink lock poisoned").len()
    }

    /// Whether no command was dispatched yet.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::fmt::Debug for InMemoryApplySink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InMemoryApplySink")
            .field("applied", &self.len())
            .finish()
    }
}

impl ApplySink for InMemoryApplySink {
    fn apply(&mut self, command: &AppliedCommand) -> Result<(), StateMachineError> {
        self.state
            .lock()
            .map_err(|_| StateMachineError::Sink("sink lock poisoned".to_owned()))?
            .push(command.clone());
        Ok(())
    }

    fn snapshot(&self) -> Result<Vec<u8>, StateMachineError> {
        let applied = self
            .state
            .lock()
            .map_err(|_| StateMachineError::Sink("sink lock poisoned".to_owned()))?;
        bincode::serialize(&*applied).map_err(|e| StateMachineError::Sink(e.to_string()))
    }

    fn install(&mut self, data: &[u8]) -> Result<(), StateMachineError> {
        let applied: Vec<AppliedCommand> =
            bincode::deserialize(data).map_err(|e| StateMachineError::Corrupt(e.to_string()))?;
        *self
            .state
            .lock()
            .map_err(|_| StateMachineError::Sink("sink lock poisoned".to_owned()))? = applied;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Applied record (S2B-004)
// ---------------------------------------------------------------------------

/// The apply checkpoint persisted to `raft/state/applied`.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct AppliedRecord {
    /// Last applied log id (term/index).
    pub last_applied: Option<RaftLogId>,
    /// Command ID of the last applied command.
    pub last_applied_command_id: Option<[u8; 16]>,
    /// Commit timestamp of the last applied command.
    pub last_applied_commit_ts: Option<HlcTimestamp>,
    /// Bounded set of recently applied command IDs (oldest first).
    pub recent_command_ids: VecDeque<[u8; 16]>,
}

impl AppliedRecord {
    /// The applied position as a commit-log [`LogPosition`].
    pub fn position(&self) -> LogPosition {
        self.last_applied
            .as_ref()
            .map_or(LogPosition::ZERO, log_position_of)
    }
}

/// A verified snapshot together with its exact embedded checkpoint timestamp.
pub(crate) struct CapturedSnapshot {
    pub meta: RaftSnapshotMeta,
    pub commit_ts: Option<HlcTimestamp>,
    pub framed: Vec<u8>,
}

/// Snapshot payload: apply checkpoint + membership + sink state.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct SmSnapshot {
    record: AppliedRecord,
    membership: RaftStoredMembership,
    sink_payload: Vec<u8>,
}

// ---------------------------------------------------------------------------
// SharedStateMachine
// ---------------------------------------------------------------------------

struct SmInner {
    record: AppliedRecord,
    recent_set: HashSet<[u8; 16]>,
    membership: RaftStoredMembership,
    /// Set once out-of-band local snapshot restoration acquires exclusive
    /// ownership; rejects any subsequent OpenRaft `apply_entries`, snapshot
    /// build/export, or incoming Raft `install_snapshot` RPCs until the node
    /// is closed and reopened.
    locally_restored: bool,
    /// Set before any snapshot installation (local OR replicated) mutates the
    /// sink, and cleared ONLY after checkpoint, membership, `CURRENT`, and
    /// marker cleanup all complete. Prevents an in-process failed/partial
    /// replicated restore from serving snapshots, exporting `CURRENT`, or
    /// applying entries over partially mutated state.
    restore_in_progress: bool,
}

impl SmInner {
    fn ensure_not_isolated(&self, op: &str) -> Result<(), StateMachineError> {
        if self.locally_restored {
            return Err(StateMachineError::Corrupt(format!(
                "cannot {op} after local restoration; close and reopen from disk first"
            )));
        }
        if self.restore_in_progress {
            return Err(StateMachineError::Corrupt(format!(
                "cannot {op} after an incomplete snapshot installation; recover or reopen from disk"
            )));
        }
        Ok(())
    }
}

/// Typed outcome of [`SharedStateMachine::install_local_snapshot_exclusively`]
/// distinguishing pre-mutation rejections from post-seal failures so callers
/// never re-enable bootstrap or transport after mutating operations began.
pub(crate) enum LocalRestoreError {
    /// Snapshot bytes failed pre-mutation validation (node left untouched).
    InvalidSnapshot(StateMachineError),
    /// Node already held durable log, hard-state, membership, or applied state
    /// (node left untouched; caller should transition to Active).
    AlreadyActive,
    /// Node was sealed for local restoration and failed during/after mutating
    /// operations; caller MUST stay LocallyRestored with transport detached.
    FailedAfterSeal(StateMachineError),
}

/// Cloneable access to the apply state, used by the group and `RaftCommitLog`
/// (same-crate only).
#[derive(Clone)]
pub(crate) struct SharedStateMachine {
    inner: Arc<Mutex<SmInner>>,
    /// Serializes state-machine mutations (`apply_entries`, `build_snapshot_now`,
    /// `install_framed_snapshot`) so live snapshot installation can never race
    /// concurrent apply and so `applied_watermark()` never blocks behind sink
    /// I/O. Lock ordering: ALWAYS acquire `apply_gate` BEFORE `sink` or `inner`;
    /// never hold `inner` while acquiring `sink`.
    apply_gate: Arc<Mutex<()>>,
    /// Per-instance test-only contention probe fired when `apply_gate_lock()`
    /// observes `try_lock() == WouldBlock` right before blocking on `lock()`.
    #[cfg(test)]
    gate_contention_tx: Arc<Mutex<Option<std::sync::mpsc::Sender<bool>>>>,
    /// `<group dir>/raft`.
    raft_dir: PathBuf,
    sink: Arc<Mutex<dyn ApplySink>>,
    retention: usize,
    /// Receives every applied/installed commit timestamp (spec section 8.2);
    /// `None` when opened without one.
    commit_ts_observer: Option<CommitTsObserver>,
}

impl SharedStateMachine {
    fn lock(&self) -> Result<MutexGuard<'_, SmInner>, StateMachineError> {
        self.inner
            .lock()
            .map_err(|_| StateMachineError::Corrupt("state machine lock poisoned".to_owned()))
    }

    fn apply_gate_lock(&self) -> Result<MutexGuard<'_, ()>, StateMachineError> {
        #[cfg(test)]
        if let Some(tx) = self
            .gate_contention_tx
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
        {
            match self.apply_gate.try_lock() {
                Ok(guard) => {
                    let _ = tx.send(false);
                    return Ok(guard);
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    let _ = tx.send(true);
                }
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    return Err(StateMachineError::Corrupt(
                        "apply gate lock poisoned".to_owned(),
                    ));
                }
            }
        }
        self.apply_gate
            .lock()
            .map_err(|_| StateMachineError::Corrupt("apply gate lock poisoned".to_owned()))
    }

    fn sink_lock(&self) -> Result<MutexGuard<'_, dyn ApplySink>, StateMachineError> {
        self.sink
            .lock()
            .map_err(|_| StateMachineError::Sink("sink lock poisoned".to_owned()))
    }

    fn snapshot_dir(&self) -> PathBuf {
        self.raft_dir.join("snapshot")
    }

    /// The current apply checkpoint.
    pub(crate) fn applied_record(&self) -> Result<AppliedRecord, StateMachineError> {
        Ok(self.lock()?.record.clone())
    }

    /// Lightweight O(1) read of `(applied_index, last_applied_commit_ts)`
    /// without cloning the bounded idempotency set or blocking behind sink I/O.
    pub(crate) fn applied_watermark(
        &self,
    ) -> Result<(u64, Option<HlcTimestamp>), StateMachineError> {
        let inner = self.lock()?;
        let index = inner
            .record
            .last_applied
            .as_ref()
            .map_or(0, |log_id| log_id.index);
        Ok((index, inner.record.last_applied_commit_ts))
    }

    /// Whether the state machine has a persisted membership configuration.
    pub(crate) fn has_membership(&self) -> Result<bool, StateMachineError> {
        Ok(self.lock()?.membership.log_id().is_some())
    }

    /// The applied position (`LogPosition::ZERO` before any apply).
    pub(crate) fn applied_position(&self) -> LogPosition {
        self.lock()
            .map_or(LogPosition::ZERO, |inner| inner.record.position())
    }

    /// Hands a replicated commit timestamp to the group's observer so the
    /// group clock can advance past it (spec section 8.2: a received
    /// timestamp advances the local clock). Best-effort: the observer never
    /// fails the apply path.
    fn observe_commit_ts(&self, commit_ts: HlcTimestamp) {
        if let Some(observer) = &self.commit_ts_observer {
            observer(commit_ts);
        }
    }

    fn persist_record(&self, record: &AppliedRecord) -> Result<(), StateMachineError> {
        let body = encode_versioned(record)?;
        write_frame_file(
            &self.raft_dir.join("state"),
            "applied",
            APPLIED_MAGIC,
            &body,
        )?;
        Ok(())
    }

    fn persist_membership(
        &self,
        membership: &RaftStoredMembership,
    ) -> Result<(), StateMachineError> {
        let body = encode_versioned(membership)?;
        write_frame_file(&self.raft_dir, "membership", MEMBERSHIP_MAGIC, &body)?;
        Ok(())
    }

    fn record_command_id(&self, inner: &mut SmInner, id: [u8; 16]) {
        inner.record.last_applied_command_id = Some(id);
        if inner.recent_set.insert(id) {
            inner.record.recent_command_ids.push_back(id);
            while inner.record.recent_command_ids.len() > self.retention {
                if let Some(evicted) = inner.record.recent_command_ids.pop_front() {
                    inner.recent_set.remove(&evicted);
                }
            }
        }
    }

    /// Durably repairs any legacy pre-patch `AppliedRecord` checkpoint AND any
    /// existing `CURRENT` snapshot on disk whose `last_applied_commit_ts`
    /// lagged behind an already-applied retained log entry (e.g., a trailing
    /// duplicate retry).
    ///
    /// Both halves are evaluated independently so an interruption/crash after
    /// persisting `raft/state/applied` and before rewriting `CURRENT` is
    /// cleanly resumed on the next startup. Existing snapshot `sink_payload`
    /// bytes are preserved verbatim (never overwritten from a fresh/empty
    /// sink), and the underlying sink watermark + clock observer are brought
    /// into alignment.
    pub(crate) fn repair_applied_commit_ts_floor(
        &self,
        shared_log: &crate::storage::SharedLog,
    ) -> Result<(), StateMachineError> {
        let _gate = self.apply_gate_lock()?;

        // Step 1: checkpoint + sink watermark + clock observer (crash-resumable).
        let (applied_log_id, applied_pos, applied_ts) = {
            let inner = self.lock()?;
            (
                inner.record.last_applied,
                inner.record.position(),
                inner.record.last_applied_commit_ts,
            )
        };
        let mut effective_applied_ts = applied_ts;
        if let Some(last_applied) = applied_log_id {
            let log_floor = shared_log.max_commit_ts_up_to(last_applied.index)?;
            let target_ts = match (applied_ts, log_floor) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            };
            if target_ts > applied_ts {
                let updated = {
                    let mut inner = self.lock()?;
                    inner.record.last_applied_commit_ts = target_ts;
                    inner.record.clone()
                };
                self.persist_record(&updated)?;
            }
            if let Some(ts) = target_ts {
                self.sink_lock()?
                    .advance_duplicate_watermark(applied_pos, Some(ts))?;
                self.observe_commit_ts(ts);
            }
            effective_applied_ts = target_ts;
        }

        // Step 2: independently inspect and repair any existing `CURRENT`
        // snapshot on disk, preserving its exact `sink_payload` verbatim.
        if let Some((_stored, mut snap)) = self.current_snapshot_decoded_locked()? {
            let snap_log_id = snap.record.last_applied;
            let log_floor_snap = match snap_log_id {
                Some(id) if id.index > 0 => shared_log.max_commit_ts_up_to(id.index)?,
                _ => None,
            };
            let same_checkpoint_ts = if snap_log_id.is_some() && snap_log_id == applied_log_id {
                effective_applied_ts
            } else {
                None
            };
            let mut snap_target = snap.record.last_applied_commit_ts;
            if let Some(ts) = log_floor_snap {
                snap_target = Some(snap_target.map_or(ts, |known| known.max(ts)));
            }
            if let Some(ts) = same_checkpoint_ts {
                snap_target = Some(snap_target.map_or(ts, |known| known.max(ts)));
            }
            if snap_target > snap.record.last_applied_commit_ts {
                snap.record.last_applied_commit_ts = snap_target;
                let body = encode_versioned(&snap)?;
                let snapshot_id = snapshot_id_of(&snap.record, &body);
                write_frame_file(
                    &self.snapshot_dir(),
                    &format!("snap-{snapshot_id}.snap"),
                    SNAP_MAGIC,
                    &body,
                )?;
                let stored_new = CurrentSnapshot {
                    last_log_id: snap.record.last_applied,
                    last_membership: snap.membership,
                    snapshot_id: snapshot_id.clone(),
                };
                let meta_body = encode_versioned(&stored_new)?;
                write_frame_file(
                    &self.snapshot_dir(),
                    "CURRENT",
                    SNAP_CURRENT_MAGIC,
                    &meta_body,
                )?;
                self.remove_stale_snapshots(&snapshot_id)?;
                if let Some(ts) = snap_target {
                    self.observe_commit_ts(ts);
                }
            }
        }
        Ok(())
    }

    /// Builds a snapshot of the current applied state, persists it under
    /// `raft/snapshot/`, and returns its metadata, exact checkpoint commit
    /// timestamp, and framed bytes.
    pub(crate) fn build_snapshot_now(&self) -> Result<CapturedSnapshot, StateMachineError> {
        let _gate = self.apply_gate_lock()?;
        self.build_snapshot_now_locked()
    }

    fn build_snapshot_now_locked(&self) -> Result<CapturedSnapshot, StateMachineError> {
        self.lock()?.ensure_not_isolated("build snapshot")?;
        let sink_payload = self.sink_lock()?.snapshot()?;
        let (record, membership) = {
            let inner = self.lock()?;
            (inner.record.clone(), inner.membership.clone())
        };
        let commit_ts = record.last_applied_commit_ts;
        let snapshot = SmSnapshot {
            record: record.clone(),
            membership: membership.clone(),
            sink_payload,
        };
        let body = encode_versioned(&snapshot)?;
        let snapshot_id = snapshot_id_of(&record, &body);
        // Stage the snapshot data file, then publish CURRENT atomically.
        write_frame_file(
            &self.snapshot_dir(),
            &format!("snap-{snapshot_id}.snap"),
            SNAP_MAGIC,
            &body,
        )?;
        let meta = RaftSnapshotMeta {
            last_log_id: record.last_applied,
            last_membership: membership.clone(),
        };
        let stored = CurrentSnapshot {
            last_log_id: meta.last_log_id,
            last_membership: membership,
            snapshot_id: snapshot_id.clone(),
        };
        let meta_body = encode_versioned(&stored)?;
        write_frame_file(
            &self.snapshot_dir(),
            "CURRENT",
            SNAP_CURRENT_MAGIC,
            &meta_body,
        )?;
        self.remove_stale_snapshots(&snapshot_id)?;
        Ok(CapturedSnapshot {
            meta,
            commit_ts,
            framed: framed_bytes(SNAP_MAGIC, &body),
        })
    }

    /// Reads the current snapshot metadata, exact embedded checkpoint commit
    /// timestamp, and framed bytes, if any. Serialized under [`Self::apply_gate`]
    /// so concurrent snapshot publication/rotation cannot unlink the file
    /// referenced by `CURRENT` mid-read, and cross-checks `CURRENT` metadata
    /// against the embedded snapshot checkpoint.
    pub(crate) fn current_snapshot(&self) -> Result<Option<CapturedSnapshot>, StateMachineError> {
        let _gate = self.apply_gate_lock()?;
        self.current_snapshot_locked()
    }

    fn current_snapshot_decoded_locked(
        &self,
    ) -> Result<Option<(CurrentSnapshot, SmSnapshot)>, StateMachineError> {
        let current_path = self.snapshot_dir().join("CURRENT");
        let Some(meta_body) = read_frame_file(&current_path, SNAP_CURRENT_MAGIC)? else {
            return Ok(None);
        };
        let stored: CurrentSnapshot = decode_versioned(&current_path, &meta_body)?;
        let snap_path = self
            .snapshot_dir()
            .join(format!("snap-{}.snap", stored.snapshot_id));
        let framed = std::fs::read(&snap_path).map_err(StoreError::io(&snap_path, "read"))?;
        let body = parse_framed(SNAP_MAGIC, &framed).map_err(|e| match e {
            StoreError::Corrupt { reason, .. } => StateMachineError::Corrupt(reason),
            other => StateMachineError::Store(other),
        })?;
        let decoded: SmSnapshot = decode_versioned(&snap_path, &body)?;
        if decoded.record.last_applied != stored.last_log_id
            || decoded.membership != stored.last_membership
        {
            return Err(StateMachineError::Corrupt(format!(
                "CURRENT snapshot metadata ({:?}) disagrees with embedded checkpoint ({:?})",
                stored.last_log_id, decoded.record.last_applied
            )));
        }
        Ok(Some((stored, decoded)))
    }

    fn current_snapshot_locked(&self) -> Result<Option<CapturedSnapshot>, StateMachineError> {
        self.lock()?.ensure_not_isolated("export snapshot")?;
        let current_path = self.snapshot_dir().join("CURRENT");
        let Some(meta_body) = read_frame_file(&current_path, SNAP_CURRENT_MAGIC)? else {
            return Ok(None);
        };
        let stored: CurrentSnapshot = decode_versioned(&current_path, &meta_body)?;
        let meta = RaftSnapshotMeta {
            last_log_id: stored.last_log_id,
            last_membership: stored.last_membership.clone(),
        };
        let snap_path = self
            .snapshot_dir()
            .join(format!("snap-{}.snap", stored.snapshot_id));
        let framed = std::fs::read(&snap_path).map_err(StoreError::io(&snap_path, "read"))?;
        // Verify the data frame and decode its embedded checkpoint before
        // handing it out (fail closed; guarantees CURRENT matches payload).
        let body = parse_framed(SNAP_MAGIC, &framed).map_err(|e| match e {
            StoreError::Corrupt { reason, .. } => StateMachineError::Corrupt(reason),
            other => StateMachineError::Store(other),
        })?;
        let decoded: SmSnapshot = decode_versioned(&snap_path, &body)?;
        if decoded.record.last_applied != stored.last_log_id
            || decoded.membership != stored.last_membership
        {
            return Err(StateMachineError::Corrupt(format!(
                "CURRENT snapshot metadata ({:?}) disagrees with embedded checkpoint ({:?})",
                stored.last_log_id, decoded.record.last_applied
            )));
        }
        Ok(Some(CapturedSnapshot {
            meta,
            commit_ts: decoded.record.last_applied_commit_ts,
            framed,
        }))
    }

    /// Validates framed local-snapshot bytes against the caller's expected
    /// position and commit timestamp without mutating live state.
    pub(crate) fn validate_local_snapshot(
        framed: &[u8],
        expected_position: LogPosition,
        expected_commit_ts: HlcTimestamp,
    ) -> Result<String, StateMachineError> {
        let body = parse_framed(SNAP_MAGIC, framed).map_err(|e| match e {
            StoreError::Corrupt { reason, .. } => StateMachineError::Corrupt(reason),
            other => StateMachineError::Store(other),
        })?;
        let snapshot: SmSnapshot = decode_versioned(Path::new("<snapshot>"), &body)?;
        let actual_pos = snapshot.record.position();
        if actual_pos != expected_position {
            return Err(StateMachineError::Corrupt(format!(
                "snapshot position {expected_position:?} does not match its checkpoint {actual_pos:?}"
            )));
        }
        let actual_ts = snapshot
            .record
            .last_applied_commit_ts
            .unwrap_or(HlcTimestamp::ZERO);
        if actual_ts != expected_commit_ts {
            return Err(StateMachineError::Corrupt(format!(
                "snapshot commit_ts {expected_commit_ts:?} does not match its checkpoint {actual_ts:?}"
            )));
        }
        Ok(snapshot_id_of(&snapshot.record, &body))
    }

    /// Atomically validates, seals, and installs a local snapshot on a fresh
    /// uninitialized node (the `CommitLog::install_snapshot` path).
    ///
    /// 1. Validates framing, `expected_position`, and `expected_commit_ts`
    ///    BEFORE acquiring `apply_gate` or sealing storage (`InvalidSnapshot`).
    /// 2. Under `apply_gate`, checks state-machine emptiness AND calls
    ///    `shared_log.seal_if_empty()` to atomically exclude already-dispatched
    ///    pre-detach Raft RPCs (`AlreadyActive` if anything already wrote).
    /// 3. Marks `inner.locally_restored = true` BEFORE any mutating step
    ///    (`sink.install`, watermark, membership, checkpoint) so ANY failure
    ///    after sealing returns `FailedAfterSeal` and keeps the node isolated.
    pub(crate) fn install_local_snapshot_exclusively(
        &self,
        framed: &[u8],
        expected_position: LogPosition,
        expected_commit_ts: HlcTimestamp,
        shared_log: &crate::storage::SharedLog,
    ) -> Result<AppliedRecord, LocalRestoreError> {
        let body = parse_framed(SNAP_MAGIC, framed)
            .map_err(|e| match e {
                StoreError::Corrupt { reason, .. } => StateMachineError::Corrupt(reason),
                other => StateMachineError::Store(other),
            })
            .map_err(LocalRestoreError::InvalidSnapshot)?;
        let snapshot: SmSnapshot = decode_versioned(Path::new("<snapshot>"), &body)
            .map_err(StateMachineError::from)
            .map_err(LocalRestoreError::InvalidSnapshot)?;
        let actual_pos = snapshot.record.position();
        if actual_pos != expected_position {
            return Err(LocalRestoreError::InvalidSnapshot(
                StateMachineError::Corrupt(format!(
                    "snapshot position {expected_position:?} does not match its checkpoint {actual_pos:?}"
                )),
            ));
        }
        let actual_ts = snapshot
            .record
            .last_applied_commit_ts
            .unwrap_or(HlcTimestamp::ZERO);
        if actual_ts != expected_commit_ts {
            return Err(LocalRestoreError::InvalidSnapshot(
                StateMachineError::Corrupt(format!(
                    "snapshot commit_ts {expected_commit_ts:?} does not match its checkpoint {actual_ts:?}"
                )),
            ));
        }
        let snapshot_id = snapshot_id_of(&snapshot.record, &body);

        let _gate = self
            .apply_gate_lock()
            .map_err(LocalRestoreError::InvalidSnapshot)?;
        {
            let inner = self.lock().map_err(LocalRestoreError::InvalidSnapshot)?;
            if inner.locally_restored
                || inner.membership.log_id().is_some()
                || inner.record.position() != LogPosition::ZERO
            {
                return Err(LocalRestoreError::AlreadyActive);
            }
        }
        let sealed = shared_log
            .seal_if_empty()
            .map_err(StateMachineError::from)
            .map_err(LocalRestoreError::InvalidSnapshot)?;
        if !sealed {
            return Err(LocalRestoreError::AlreadyActive);
        }
        // Point of no return: BOTH `shared_log` and `self` are now permanently
        // sealed against incoming Raft RPCs. Any subsequent error fails closed.
        self.lock()
            .map_err(LocalRestoreError::FailedAfterSeal)?
            .locally_restored = true;
        self.install_framed_snapshot_locked(&snapshot_id, &body, snapshot)
            .map_err(LocalRestoreError::FailedAfterSeal)
    }

    /// Installs framed snapshot bytes (staging → verify → replace → update
    /// last-applied → remove old state; spec section 11.5) while serialized
    /// under [`Self::apply_gate`] so concurrent apply cannot race freshness
    /// validation and replacement. When `expected_meta` is provided, BOTH
    /// `last_log_id` and `last_membership` must match the embedded checkpoint
    /// **before** mutating live state.
    pub(crate) fn install_framed_snapshot_checked(
        &self,
        snapshot_id: &str,
        framed: &[u8],
        expected_meta: Option<&RaftSnapshotMeta>,
    ) -> Result<AppliedRecord, StateMachineError> {
        let body = parse_framed(SNAP_MAGIC, framed).map_err(|e| match e {
            StoreError::Corrupt { reason, .. } => StateMachineError::Corrupt(reason),
            other => StateMachineError::Store(other),
        })?;
        let snapshot: SmSnapshot = decode_versioned(Path::new("<snapshot>"), &body)?;
        if let Some(meta) = expected_meta {
            if snapshot.record.last_applied != meta.last_log_id
                || snapshot.membership != meta.last_membership
            {
                return Err(StateMachineError::Corrupt(format!(
                    "snapshot metadata (last_log_id={:?}, membership={:?}) != checkpoint \
                     (last_log_id={:?}, membership={:?})",
                    meta.last_log_id,
                    meta.last_membership,
                    snapshot.record.last_applied,
                    snapshot.membership
                )));
            }
        }
        let _gate = self.apply_gate_lock()?;
        self.lock()?.ensure_not_isolated("install snapshot")?;
        self.install_framed_snapshot_locked(snapshot_id, &body, snapshot)
    }

    fn install_framed_snapshot_locked(
        &self,
        snapshot_id: &str,
        body: &[u8],
        snapshot: SmSnapshot,
    ) -> Result<AppliedRecord, StateMachineError> {
        mongreldb_fault::inject("raft.snapshot.install.before")
            .map_err(|f| StateMachineError::Sink(f.to_string()))?;

        // Freshness: refuse a strictly-stale snapshot (m4) OR any snapshot
        // whose embedded commit timestamp regresses an already-established
        // applied HLC floor (regardless of advancing log position, including
        // `None` over `Some(...)`).
        {
            let current = self.applied_record()?;
            let incoming = snapshot.record.position();
            let current_pos = current.position();
            if incoming.index < current_pos.index
                || (incoming.index == current_pos.index && incoming.term < current_pos.term)
                || (current.last_applied_commit_ts.is_some()
                    && snapshot.record.last_applied_commit_ts < current.last_applied_commit_ts)
            {
                return Err(StateMachineError::Corrupt(format!(
                    "refusing stale snapshot install: snapshot position term={} index={} ts={:?} \
                     is behind current applied term={} index={} ts={:?}",
                    incoming.term,
                    incoming.index,
                    snapshot.record.last_applied_commit_ts,
                    current_pos.term,
                    current_pos.index,
                    current.last_applied_commit_ts
                )));
            }
        }

        // Stage the new snapshot file before touching live state.
        write_frame_file(
            &self.snapshot_dir(),
            &format!("snap-{snapshot_id}.snap"),
            SNAP_MAGIC,
            body,
        )?;
        // Persist a durable restore-in-progress marker AND mark in-memory
        // `restore_in_progress = true` BEFORE the first mutating sink
        // operation so neither a crash/restart nor an in-process concurrent
        // snapshot/apply can observe partially restored application data.
        // Sync `raft/`, `<group_dir>/`, and `<group_dir>`'s parent (when
        // present) alongside `raft/snapshot/` so the full path to the marker
        // is power-loss durable before `sink.install()` runs. Both the marker
        // and the in-memory flag are cleared ONLY after checkpoint,
        // membership, and `CURRENT` publication all succeed.
        write_frame_file(
            &self.snapshot_dir(),
            RESTORE_MARKER_FILE,
            RESTORE_MARKER_MAGIC,
            snapshot_id.as_bytes(),
        )?;
        fsync_dir(&self.raft_dir)?;
        if let Some(group_dir) = parent_dir_or_dot(&self.raft_dir) {
            fsync_dir(group_dir)?;
            if let Some(group_parent) = parent_dir_or_dot(group_dir) {
                if group_parent != group_dir {
                    fsync_dir(group_parent)?;
                }
            }
        }
        self.lock()?.restore_in_progress = true;
        // Replace applied state: sink first, then bring the sink's watermark
        // into alignment with the snapshot's checkpoint timestamp (important
        // when a legacy snapshot had its checkpoint floor repaired while
        // preserving its original sink payload verbatim), then membership +
        // checkpoint, each through the atomic frame path.
        {
            let mut sink = self.sink_lock()?;
            sink.install(&snapshot.sink_payload)?;
            sink.advance_duplicate_watermark(
                snapshot.record.position(),
                snapshot.record.last_applied_commit_ts,
            )?;
        }
        self.persist_membership(&snapshot.membership)?;
        self.persist_record(&snapshot.record)?;
        {
            let mut inner = self.lock()?;
            inner.recent_set = snapshot.record.recent_command_ids.iter().copied().collect();
            inner.record = snapshot.record.clone();
            inner.membership = snapshot.membership.clone();
        }
        // The restored checkpoint timestamp is a received timestamp too:
        // advance the group clock past it (spec section 8.2).
        if let Some(commit_ts) = snapshot.record.last_applied_commit_ts {
            self.observe_commit_ts(commit_ts);
        }
        let stored = CurrentSnapshot {
            last_log_id: snapshot.record.last_applied,
            last_membership: snapshot.membership,
            snapshot_id: snapshot_id.to_owned(),
        };
        let meta_body = encode_versioned(&stored)?;
        write_frame_file(
            &self.snapshot_dir(),
            "CURRENT",
            SNAP_CURRENT_MAGIC,
            &meta_body,
        )?;
        self.remove_stale_snapshots(snapshot_id)?;
        let marker_path = self.snapshot_dir().join(RESTORE_MARKER_FILE);
        match std::fs::remove_file(&marker_path) {
            Ok(()) => fsync_dir(&self.snapshot_dir())?,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(StoreError::io(&marker_path, "delete")(err).into()),
        }
        self.lock()?.restore_in_progress = false;
        mongreldb_fault::inject("raft.snapshot.install.after")
            .map_err(|f| StateMachineError::Sink(f.to_string()))?;
        Ok(snapshot.record)
    }

    fn remove_stale_snapshots(&self, keep_id: &str) -> Result<(), StateMachineError> {
        let keep = format!("snap-{keep_id}.snap");
        for entry in std::fs::read_dir(self.snapshot_dir())
            .map_err(StoreError::io(&self.snapshot_dir(), "read dir"))?
        {
            let entry = entry.map_err(StoreError::io(&self.snapshot_dir(), "read dir"))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("snap-") && name.ends_with(".snap") && name != keep {
                std::fs::remove_file(entry.path())
                    .map_err(StoreError::io(&entry.path(), "delete"))?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Framing helpers for byte buffers (file framing lives in storage.rs).
// ---------------------------------------------------------------------------

/// Deterministic snapshot id from the checkpoint position and content hash,
/// so identical snapshots install under identical names everywhere.
/// On-disk CURRENT record. Field order matches the 0.9 `SnapshotMeta`
/// bincode layout (`last_log_id`, `last_membership`, `snapshot_id`) so an
/// existing snapshot pointer still opens. openraft 0.10 dropped `snapshot_id`
/// from its metadata type; the filename still needs it.
#[derive(serde::Serialize, serde::Deserialize)]
struct CurrentSnapshot {
    last_log_id: Option<RaftLogId>,
    last_membership: RaftStoredMembership,
    snapshot_id: String,
}

fn snapshot_id_of(record: &AppliedRecord, body: &[u8]) -> String {
    let hash = Sha256::digest(body);
    let (term, index) = record
        .last_applied
        .as_ref()
        .map_or((0, 0), |log_id| (log_id.leader_id.term, log_id.index));
    format!(
        "{term}-{index}-{}",
        hash.iter()
            .take(4)
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    )
}

/// Composes `MAGIC | sha256(body) | body` (same layout as frame files).
fn framed_bytes(magic: &[u8; 8], body: &[u8]) -> Vec<u8> {
    let hash = Sha256::digest(body);
    let mut out = Vec::with_capacity(8 + 32 + body.len());
    out.extend_from_slice(magic);
    out.extend_from_slice(&hash);
    out.extend_from_slice(body);
    out
}

/// Verifies and unwraps bytes produced by [`framed_bytes`].
fn parse_framed(magic: &[u8; 8], bytes: &[u8]) -> Result<Vec<u8>, StoreError> {
    let path = Path::new("<snapshot>");
    if bytes.len() < 8 + 32 || &bytes[..8] != magic {
        return Err(StoreError::corrupt(path, "bad magic or truncated header"));
    }
    let (tag, body) = bytes[8..].split_at(32);
    let calc = Sha256::digest(body);
    if tag != calc.as_slice() {
        return Err(StoreError::corrupt(path, "checksum mismatch"));
    }
    Ok(body.to_vec())
}

// ---------------------------------------------------------------------------
// MongrelStateMachine (openraft RaftStateMachine)
// ---------------------------------------------------------------------------

/// The openraft-facing state machine: deterministic, idempotent apply with a
/// persisted checkpoint and snapshot support (S2B-004).
pub struct MongrelStateMachine {
    shared: SharedStateMachine,
}

impl MongrelStateMachine {
    /// The durable apply checkpoint (public so engine sinks can seed their
    /// in-memory watermark after open — review finding m8).
    pub fn applied_record(&self) -> Result<AppliedRecord, StateMachineError> {
        self.shared.applied_record()
    }

    /// Opens (creating if needed) the state machine under `<group_dir>/raft/`.
    pub fn open(
        group_dir: &Path,
        sink: Arc<Mutex<dyn ApplySink>>,
        idempotency_retention: usize,
    ) -> Result<Self, StateMachineError> {
        Self::open_with_clock(group_dir, sink, idempotency_retention, None)
    }

    /// Opens the state machine with a [`CommitTsObserver`] that every
    /// applied or snapshot-installed commit timestamp is handed to (spec
    /// section 8.2; [`ConsensusGroup`](crate::group::ConsensusGroup) passes
    /// an observer advancing its stamping clock here).
    pub fn open_with_clock(
        group_dir: &Path,
        sink: Arc<Mutex<dyn ApplySink>>,
        idempotency_retention: usize,
        commit_ts_observer: Option<CommitTsObserver>,
    ) -> Result<Self, StateMachineError> {
        let raft_dir = group_dir.join("raft");
        let state_dir = raft_dir.join("state");
        let snapshot_dir = raft_dir.join("snapshot");
        // Durably create all missing directories (including `<group_dir>` and
        // any missing ancestors) and fsync each created directory plus the
        // pre-existing anchor directory so the full path to any restore marker
        // or checkpoint is power-loss durable (Round-7 H2 / Round-8 H2).
        create_dir_all_durable(&state_dir)?;
        create_dir_all_durable(&snapshot_dir)?;

        // Fail closed if a prior snapshot restore crashed or failed after
        // mutating application state and before completing checkpoint and
        // `CURRENT` publication (Round-6 H2 / Round-7 M1: propagate stat I/O
        // errors via `try_exists()` instead of failing open as `false`).
        let marker_path = snapshot_dir.join(RESTORE_MARKER_FILE);
        if marker_path
            .try_exists()
            .map_err(StoreError::io(&marker_path, "stat"))?
        {
            return Err(StateMachineError::Corrupt(format!(
                "incomplete snapshot restore marker present at {}; \
                 recover or wipe this node before reopening",
                marker_path.display()
            )));
        }

        let record: AppliedRecord =
            match read_frame_file(&state_dir.join("applied"), APPLIED_MAGIC)? {
                None => AppliedRecord::default(),
                Some(body) => decode_versioned(&state_dir.join("applied"), &body)?,
            };
        let membership: RaftStoredMembership =
            match read_frame_file(&raft_dir.join("membership"), MEMBERSHIP_MAGIC)? {
                None => RaftStoredMembership::default(),
                Some(body) => decode_versioned(&raft_dir.join("membership"), &body)?,
            };
        let recent_set: HashSet<[u8; 16]> = record.recent_command_ids.iter().copied().collect();
        // Seed watermark-aware sinks (including production `open_engine_sink()`
        // + `ConsensusGroup::create()` and composite sinks) from the durable
        // applied record so pre-write snapshots after restart stay aligned.
        if record.last_applied.is_some() {
            sink.lock()
                .map_err(|_| StateMachineError::Sink("sink lock poisoned".to_owned()))?
                .advance_duplicate_watermark(record.position(), record.last_applied_commit_ts)?;
        }
        Ok(MongrelStateMachine {
            shared: SharedStateMachine {
                inner: Arc::new(Mutex::new(SmInner {
                    record,
                    recent_set,
                    membership,
                    locally_restored: false,
                    restore_in_progress: false,
                })),
                apply_gate: Arc::new(Mutex::new(())),
                #[cfg(test)]
                gate_contention_tx: Arc::new(Mutex::new(None)),
                raft_dir,
                sink,
                retention: idempotency_retention,
                commit_ts_observer,
            },
        })
    }

    /// Shared access for the group and `RaftCommitLog`.
    pub(crate) fn shared(&self) -> SharedStateMachine {
        self.shared.clone()
    }

    /// Applies a single entry while the caller holds [`SharedStateMachine::apply_gate`].
    /// Never holds `self.shared.inner` across `ApplySink` dispatch or disk I/O
    /// so `applied_watermark()` readers stay non-blocking.
    fn apply_one_locked(
        &self,
        entry: &RaftLogEntry,
    ) -> Result<crate::identity::ApplyResponse, StateMachineError> {
        let position = log_position_of(&entry.log_id);
        let mut response = crate::identity::ApplyResponse {
            position,
            command_id: None,
            commit_ts: None,
            duplicate: false,
        };

        // Skip entries at or below the persisted watermark entirely.
        {
            let inner = self.shared.lock()?;
            if let Some(last) = &inner.record.last_applied {
                if entry.log_id.index <= last.index {
                    response.duplicate = true;
                    return Ok(response);
                }
            }
        }

        match &entry.payload {
            openraft::EntryPayload::Blank => {
                self.shared.lock()?.record.last_applied = Some(entry.log_id);
            }
            openraft::EntryPayload::Membership(membership) => {
                let stored = RaftStoredMembership::new(Some(entry.log_id), membership.clone());
                self.shared.persist_membership(&stored)?;
                let mut inner = self.shared.lock()?;
                inner.membership = stored;
                inner.record.last_applied = Some(entry.log_id);
            }
            openraft::EntryPayload::Normal(command) => {
                response.command_id = command.command_id();
                response.commit_ts = command.commit_ts();
                let duplicate = {
                    let inner = self.shared.lock()?;
                    command.command_id().is_some_and(|id| {
                        inner.record.last_applied_command_id == Some(id)
                            || inner.recent_set.contains(&id)
                    })
                };
                if duplicate {
                    response.duplicate = true;
                    self.shared
                        .sink_lock()?
                        .advance_duplicate_watermark(position, command.commit_ts())?;
                } else {
                    let applied = AppliedCommand {
                        position,
                        command: command.clone(),
                    };
                    self.shared.sink_lock()?.apply(&applied)?;
                }
                {
                    let mut inner = self.shared.lock()?;
                    if !duplicate {
                        if let Some(id) = command.command_id() {
                            self.shared.record_command_id(&mut inner, id);
                        }
                    }
                    if let Some(ts) = command.commit_ts() {
                        // Advance the durable commit-timestamp floor even on
                        // duplicate retries: the entry still occupies a committed
                        // raft log index with this commit_ts, so preserving it in
                        // the checkpoint prevents post-purge/post-restart HLC
                        // inversions and keeps Snapshot read barriers satisfiable.
                        inner.record.last_applied_commit_ts = Some(
                            inner
                                .record
                                .last_applied_commit_ts
                                .map_or(ts, |known| known.max(ts)),
                        );
                    }
                    inner.record.last_applied = Some(entry.log_id);
                }
                if let Some(ts) = command.commit_ts() {
                    // A received timestamp advances the local clock
                    // (spec section 8.2): the group clock learns every
                    // commit timestamp it applies, so a future leader on
                    // this node never stamps below them.
                    self.shared.observe_commit_ts(ts);
                }
            }
        }
        Ok(response)
    }

    /// Applies a batch and returns each entry's response. Tests use this
    /// directly; openraft's `apply` sends the same responses to waiters.
    pub async fn apply_entries(
        &mut self,
        entries: Vec<RaftLogEntry>,
    ) -> Result<Vec<crate::identity::ApplyResponse>, io::Error> {
        if entries.is_empty() {
            return Ok(Vec::new());
        }
        let _gate = self.shared.apply_gate_lock().map_err(|e| {
            sm_io(raft_sm_error(
                ErrorSubject::StateMachine,
                ErrorVerb::Write,
                e,
            ))
        })?;
        self.shared
            .lock()
            .and_then(|inner| inner.ensure_not_isolated("apply entries"))
            .map_err(|e| {
                sm_io(raft_sm_error(
                    ErrorSubject::StateMachine,
                    ErrorVerb::Write,
                    e,
                ))
            })?;
        mongreldb_fault::inject("raft.sm.apply.before")
            .map_err(|f| StateMachineError::Sink(f.to_string()))
            .map_err(|e| {
                sm_io(raft_sm_error(
                    ErrorSubject::StateMachine,
                    ErrorVerb::Write,
                    e,
                ))
            })?;
        let mut responses = Vec::with_capacity(entries.len());
        for entry in &entries {
            responses.push(self.apply_one_locked(entry).map_err(|e| {
                sm_io(raft_sm_error(
                    ErrorSubject::StateMachine,
                    ErrorVerb::Write,
                    e,
                ))
            })?);
        }
        let record = self.shared.applied_record().map_err(|e| {
            sm_io(raft_sm_error(
                ErrorSubject::StateMachine,
                ErrorVerb::Read,
                e,
            ))
        })?;
        self.shared.persist_record(&record).map_err(|e| {
            sm_io(raft_sm_error(
                ErrorSubject::StateMachine,
                ErrorVerb::Write,
                e,
            ))
        })?;
        mongreldb_fault::inject("raft.sm.apply.after")
            .map_err(|f| StateMachineError::Sink(f.to_string()))
            .map_err(|e| {
                sm_io(raft_sm_error(
                    ErrorSubject::StateMachine,
                    ErrorVerb::Write,
                    e,
                ))
            })?;
        Ok(responses)
    }
}

fn sm_io(error: RaftStorageError) -> io::Error {
    io::Error::other(error.to_string())
}

impl RaftStateMachine<MongrelRaftConfig> for MongrelStateMachine {
    type SnapshotData = Cursor<Vec<u8>>;
    type SnapshotBuilder = MongrelSnapshotBuilder;

    async fn applied_state(
        &mut self,
    ) -> Result<(Option<RaftLogId>, RaftStoredMembership), io::Error> {
        let inner = self.shared.lock().map_err(|e| {
            sm_io(raft_sm_error(
                ErrorSubject::StateMachine,
                ErrorVerb::Read,
                e,
            ))
        })?;
        Ok((inner.record.last_applied, inner.membership.clone()))
    }

    async fn apply<Strm>(&mut self, mut entries: Strm) -> Result<(), io::Error>
    where
        Strm: futures::Stream<Item = Result<EntryResponder<MongrelRaftConfig>, io::Error>>
            + Unpin
            + Send,
    {
        let mut batch = Vec::new();
        let mut responders = Vec::new();
        while let Some(item) = entries.next().await {
            let (entry, responder) = item?;
            batch.push(entry);
            responders.push(responder);
        }
        let responses = self.apply_entries(batch).await?;
        for (responder, response) in responders.into_iter().zip(responses) {
            if let Some(responder) = responder {
                responder.send(response);
            }
        }
        Ok(())
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        MongrelSnapshotBuilder {
            shared: self.shared.clone(),
        }
    }

    async fn install_snapshot(
        &mut self,
        meta: &RaftSnapshotMeta,
        mut snapshot: Self::SnapshotData,
    ) -> Result<(), io::Error> {
        // The received cursor is positioned at the end after the chunk
        // writes; rewind before reading.
        snapshot.seek(io::SeekFrom::Start(0))?;
        let mut framed = Vec::new();
        snapshot.read_to_end(&mut framed)?;
        let body = parse_framed(SNAP_MAGIC, &framed).map_err(|error| {
            sm_io(raft_sm_error(
                ErrorSubject::StateMachine,
                ErrorVerb::Read,
                StateMachineError::Store(error),
            ))
        })?;
        let decoded: SmSnapshot =
            decode_versioned(Path::new("<snapshot>"), &body).map_err(|error| {
                sm_io(raft_sm_error(
                    ErrorSubject::StateMachine,
                    ErrorVerb::Read,
                    StateMachineError::Store(error),
                ))
            })?;
        let snapshot_id = snapshot_id_of(&decoded.record, &body);
        self.shared
            .install_framed_snapshot_checked(&snapshot_id, &framed, Some(meta))
            .map_err(|e| {
                sm_io(raft_sm_error(
                    ErrorSubject::StateMachine,
                    ErrorVerb::Write,
                    e,
                ))
            })?;
        Ok(())
    }

    async fn get_current_snapshot(
        &mut self,
    ) -> Result<Option<crate::identity::RaftSnapshot>, io::Error> {
        let Some(snap) = self.shared.current_snapshot().map_err(|e| {
            sm_io(raft_sm_error(
                ErrorSubject::StateMachine,
                ErrorVerb::Read,
                e,
            ))
        })?
        else {
            return Ok(None);
        };
        Ok(Some(Snapshot {
            meta: snap.meta,
            snapshot: Cursor::new(snap.framed),
        }))
    }
}

/// Snapshot builder handed to openraft; captures shared handles and
/// serializes a consistent checkpoint at build time.
pub struct MongrelSnapshotBuilder {
    shared: SharedStateMachine,
}

impl SnapshotReceiverFactory<MongrelRaftConfig> for MongrelStateMachine {
    type SnapshotReceiver = Cursor<Vec<u8>>;

    async fn begin_receiving_snapshot(&mut self) -> Result<Self::SnapshotReceiver, io::Error> {
        Ok(Cursor::new(Vec::new()))
    }
}

impl RaftSnapshotBuilder<MongrelRaftConfig> for MongrelSnapshotBuilder {
    type SnapshotData = Cursor<Vec<u8>>;

    async fn build_snapshot(&mut self) -> Result<crate::identity::RaftSnapshot, io::Error> {
        let snap = self.shared.build_snapshot_now().map_err(|e| {
            sm_io(raft_sm_error(
                ErrorSubject::StateMachine,
                ErrorVerb::Write,
                e,
            ))
        })?;
        Ok(Snapshot {
            meta: snap.meta,
            snapshot: Cursor::new(snap.framed),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::identity::CommandKind;
    use mongreldb_types::hlc::HlcClock;

    /// An observer advancing `clock` with every handed-out timestamp (the
    /// production observer in `group.rs` additionally filters stale stamps).
    fn observing(clock: &Arc<HlcClock>) -> CommitTsObserver {
        let clock = clock.clone();
        Arc::new(move |commit_ts| {
            let _ = clock.observe(commit_ts);
        })
    }

    fn command(index: u64, id: u8) -> RaftLogEntry {
        let envelope = CommandEnvelope::new(1, [id; 16], vec![id; 4]);
        RaftLogEntry {
            log_id: crate::identity::test_log_id(1, 1, index),
            payload: openraft::EntryPayload::Normal(ReplicatedCommand::new(
                CommandKind::Transaction,
                envelope,
                HlcTimestamp {
                    physical_micros: 1_000 + index,
                    logical: 0,
                    node_tiebreaker: 0,
                },
            )),
        }
    }

    fn machine(dir: &Path, sink: Arc<Mutex<dyn ApplySink>>) -> MongrelStateMachine {
        MongrelStateMachine::open(dir, sink, DEFAULT_IDEMPOTENCY_RETENTION).unwrap()
    }

    #[tokio::test]
    async fn apply_records_checkpoint_and_skips_duplicates() {
        let tmp = tempfile::tempdir().unwrap();
        let test_sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let sink: Arc<Mutex<dyn ApplySink>> = test_sink.clone();
        let mut sm = machine(tmp.path(), sink);

        let responses = sm
            .apply_entries(vec![command(1, 7), command(2, 8)])
            .await
            .unwrap();
        assert_eq!(responses.len(), 2);
        assert!(!responses[0].duplicate);
        assert_eq!(test_sink.lock().unwrap().len(), 2);

        // Client retry of command id 8 under a new log index: skipped.
        let retry = command(3, 8);
        let responses = sm.apply_entries(vec![retry]).await.unwrap();
        assert!(responses[0].duplicate);
        assert_eq!(test_sink.lock().unwrap().len(), 2);

        // Checkpoint reflects the last applied entry, including the committed
        // retry's commit_ts so the durable commit floor never regresses after
        // snapshot/log purge + restart.
        let record = sm.shared.applied_record().unwrap();
        assert_eq!(record.last_applied.as_ref().map(|l| l.index), Some(3));
        assert_eq!(record.last_applied_command_id, Some([8u8; 16]));
        assert_eq!(
            record.last_applied_commit_ts,
            Some(HlcTimestamp {
                physical_micros: 1_003,
                logical: 0,
                node_tiebreaker: 0,
            })
        );
    }

    #[tokio::test]
    async fn idempotency_survives_restart() {
        let tmp = tempfile::tempdir().unwrap();
        let test_sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        {
            let mut sm = machine(tmp.path(), test_sink.clone());
            sm.apply_entries(vec![command(1, 42)]).await.unwrap();
        }
        // Reopen: replaying the same command id is skipped even though the
        // in-memory set was lost.
        let mut sm = machine(tmp.path(), test_sink.clone());
        let responses = sm.apply_entries(vec![command(2, 42)]).await.unwrap();
        assert!(responses[0].duplicate);
        assert_eq!(test_sink.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn watermark_skips_replayed_positions() {
        let tmp = tempfile::tempdir().unwrap();
        let test_sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let mut sm = machine(tmp.path(), test_sink.clone());
        sm.apply_entries(vec![command(5, 1)]).await.unwrap();
        // openraft re-delivers index 5 (e.g. after a crash before the
        // checkpoint fsync of a later batch): skipped by the watermark even
        // with a fresh command id.
        let responses = sm.apply_entries(vec![command(5, 99)]).await.unwrap();
        assert!(responses[0].duplicate);
        assert_eq!(test_sink.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn snapshot_round_trip_into_fresh_machine() {
        let tmp_a = tempfile::tempdir().unwrap();
        let tmp_b = tempfile::tempdir().unwrap();
        let sink_a = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let sink_b = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let mut sm_a = machine(tmp_a.path(), sink_a.clone());
        sm_a.apply_entries(vec![command(1, 1), command(2, 2)])
            .await
            .unwrap();
        let CapturedSnapshot { meta, framed, .. } = sm_a.shared.build_snapshot_now().unwrap();

        let mut sm_b = machine(tmp_b.path(), sink_b.clone());
        sm_b.install_snapshot(&meta, Cursor::new(framed))
            .await
            .unwrap();
        assert_eq!(
            sm_b.shared.applied_position(),
            LogPosition { term: 1, index: 2 }
        );
        assert_eq!(
            sink_a.lock().unwrap().applied(),
            sink_b.lock().unwrap().applied()
        );

        // Idempotency traveled with the snapshot: re-applying command 2 is a
        // duplicate on the fresh machine too.
        let responses = sm_b.apply_entries(vec![command(3, 2)]).await.unwrap();
        assert!(responses[0].duplicate);
        assert_eq!(sink_b.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn corrupted_snapshot_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let test_sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let mut sm = machine(tmp.path(), test_sink);
        let CapturedSnapshot {
            meta, mut framed, ..
        } = sm.shared.build_snapshot_now().unwrap();
        let last = framed.len() - 1;
        framed[last] ^= 0x01;
        assert!(sm
            .install_snapshot(&meta, Cursor::new(framed))
            .await
            .is_err());
    }

    fn wall_plus(offset: std::time::Duration) -> u64 {
        u64::try_from(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_micros()
                + offset.as_micros(),
        )
        .unwrap()
    }

    fn command_at(index: u64, id: u8, commit_ts: HlcTimestamp) -> RaftLogEntry {
        let envelope = CommandEnvelope::new(1, [id; 16], vec![id; 4]);
        RaftLogEntry {
            log_id: crate::identity::test_log_id(1, 1, index),
            payload: openraft::EntryPayload::Normal(ReplicatedCommand::new(
                CommandKind::Transaction,
                envelope,
                commit_ts,
            )),
        }
    }

    #[tokio::test]
    async fn applied_commit_ts_advances_the_group_clock() {
        let tmp = tempfile::tempdir().unwrap();
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let clock = Arc::new(HlcClock::new(1, std::time::Duration::from_secs(7_200)));
        let mut sm = MongrelStateMachine::open_with_clock(
            tmp.path(),
            sink,
            DEFAULT_IDEMPOTENCY_RETENTION,
            Some(observing(&clock)),
        )
        .unwrap();

        // A commit timestamp an hour ahead of the wall clock: observing it
        // advances the group clock past it (spec section 8.2).
        let ahead = HlcTimestamp {
            physical_micros: wall_plus(std::time::Duration::from_secs(3_600)),
            logical: 0,
            node_tiebreaker: 9,
        };
        sm.apply_entries(vec![command_at(1, 7, ahead)])
            .await
            .unwrap();
        let stamped = clock.now().unwrap();
        assert!(
            stamped > ahead,
            "the group clock must pass the applied commit timestamp: {stamped:?} <= {ahead:?}"
        );
    }

    #[tokio::test]
    async fn skewed_observation_never_wedges_apply() {
        let tmp = tempfile::tempdir().unwrap();
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        // A tight skew bound: observing a far-ahead commit timestamp is a
        // skew event, which must not fail the apply stream...
        let clock = Arc::new(HlcClock::new(1, std::time::Duration::from_millis(500)));
        let mut sm = MongrelStateMachine::open_with_clock(
            tmp.path(),
            sink.clone(),
            DEFAULT_IDEMPOTENCY_RETENTION,
            Some(observing(&clock)),
        )
        .unwrap();
        let far_ahead = HlcTimestamp {
            physical_micros: wall_plus(std::time::Duration::from_secs(3_600)),
            logical: 0,
            node_tiebreaker: 9,
        };
        sm.apply_entries(vec![command_at(1, 7, far_ahead)])
            .await
            .unwrap();
        assert_eq!(sink.lock().unwrap().len(), 1);
        // ...but allocation through that clock now fails closed (spec
        // section 8.2: excessive skew rejects timestamp allocation).
        assert!(clock.now().is_err());
    }

    #[tokio::test]
    async fn installed_snapshot_commit_ts_advances_the_group_clock() {
        let tmp_a = tempfile::tempdir().unwrap();
        let tmp_b = tempfile::tempdir().unwrap();
        let sink_a = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let sink_b = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let clock_b = Arc::new(HlcClock::new(2, std::time::Duration::from_secs(7_200)));

        let ahead = HlcTimestamp {
            physical_micros: wall_plus(std::time::Duration::from_secs(3_600)),
            logical: 3,
            node_tiebreaker: 1,
        };
        let mut sm_a = machine(tmp_a.path(), sink_a);
        sm_a.apply_entries(vec![command_at(1, 1, ahead)])
            .await
            .unwrap();
        let CapturedSnapshot { meta, framed, .. } = sm_a.shared.build_snapshot_now().unwrap();

        let mut sm_b = MongrelStateMachine::open_with_clock(
            tmp_b.path(),
            sink_b,
            DEFAULT_IDEMPOTENCY_RETENTION,
            Some(observing(&clock_b)),
        )
        .unwrap();
        sm_b.install_snapshot(&meta, Cursor::new(framed))
            .await
            .unwrap();
        let stamped = clock_b.now().unwrap();
        assert!(
            stamped > ahead,
            "snapshot install must advance the group clock past the \
             checkpoint timestamp: {stamped:?} <= {ahead:?}"
        );
    }

    #[tokio::test]
    async fn install_snapshot_rejects_mismatched_metadata_and_regressing_ts_before_mutating() {
        let tmp_a = tempfile::tempdir().unwrap();
        let tmp_b = tempfile::tempdir().unwrap();
        let sink_a = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let sink_b = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let mut sm_a = machine(tmp_a.path(), sink_a);
        sm_a.apply_entries(vec![command(1, 1)]).await.unwrap();
        let CapturedSnapshot {
            meta: valid_meta,
            framed,
            ..
        } = sm_a.shared.build_snapshot_now().unwrap();

        let snap_dir_b = tmp_b.path().join("raft").join("snapshot");
        let list_snaps = || -> Vec<String> {
            match std::fs::read_dir(&snap_dir_b) {
                Ok(rd) => {
                    let mut names: Vec<_> = rd
                        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                        .collect();
                    names.sort();
                    names
                }
                Err(_) => Vec::new(),
            }
        };

        // (1) Mismatched membership rejected before staging or mutating state.
        let mut bad_membership_meta = valid_meta.clone();
        bad_membership_meta.last_membership = RaftStoredMembership::new(
            valid_meta.last_log_id,
            openraft::Membership::new_with_defaults(
                vec![std::collections::BTreeSet::from([99u64])],
                std::iter::empty::<u64>(),
            ),
        );
        let mut sm_b = machine(tmp_b.path(), sink_b.clone());
        assert!(sm_b
            .install_snapshot(&bad_membership_meta, Cursor::new(framed.clone()))
            .await
            .is_err());
        assert_eq!(sm_b.shared.applied_position(), LogPosition::ZERO);
        assert!(sink_b.lock().unwrap().is_empty());
        assert!(
            list_snaps().is_empty(),
            "must not stage snapshot on bad membership"
        );
        assert!(!tmp_b
            .path()
            .join("raft")
            .join("state")
            .join("applied")
            .exists());

        // (2) Mismatched last_log_id rejected before staging or mutating state.
        let mut bad_log_id_meta = valid_meta.clone();
        bad_log_id_meta.last_log_id = Some(crate::identity::test_log_id(1, 1, 99));
        assert!(sm_b
            .install_snapshot(&bad_log_id_meta, Cursor::new(framed.clone()))
            .await
            .is_err());
        assert_eq!(sm_b.shared.applied_position(), LogPosition::ZERO);
        assert!(sink_b.lock().unwrap().is_empty());
        assert!(
            list_snaps().is_empty(),
            "must not stage snapshot on bad last_log_id"
        );
        assert!(!tmp_b
            .path()
            .join("raft")
            .join("state")
            .join("applied")
            .exists());

        // (3) Round-4 H3: once sm_b has an established applied HLC floor
        // (ts = 5_000 at index 1), an incoming snapshot at a HIGHER index (2)
        // with a LOWER commit_ts (4_000) OR `None` MUST be rejected before
        // staging or mutating state!
        let ts_high = HlcTimestamp {
            physical_micros: 5_000,
            logical: 0,
            node_tiebreaker: 1,
        };
        let ts_low = HlcTimestamp {
            physical_micros: 4_000,
            logical: 0,
            node_tiebreaker: 1,
        };
        let mut env_high = command(1, 1);
        if let openraft::EntryPayload::Normal(ReplicatedCommand::Transaction(ref mut tx)) =
            env_high.payload
        {
            tx.commit_ts = ts_high;
        }
        sm_b.apply_entries(vec![env_high]).await.unwrap();
        assert_eq!(
            sm_b.shared.applied_record().unwrap().last_applied_commit_ts,
            Some(ts_high)
        );

        // Craft a snapshot at index 2 with ts_low < ts_high.
        let tmp_c = tempfile::tempdir().unwrap();
        let mut sm_c = machine(tmp_c.path(), Arc::new(Mutex::new(InMemoryApplySink::new())));
        let mut env_low1 = command(1, 1);
        let mut env_low2 = command(2, 2);
        if let openraft::EntryPayload::Normal(ReplicatedCommand::Transaction(ref mut tx)) =
            env_low1.payload
        {
            tx.commit_ts = ts_low;
        }
        if let openraft::EntryPayload::Normal(ReplicatedCommand::Transaction(ref mut tx)) =
            env_low2.payload
        {
            tx.commit_ts = ts_low;
        }
        sm_c.apply_entries(vec![env_low1, env_low2]).await.unwrap();
        let CapturedSnapshot {
            meta: meta_low,
            framed: framed_low,
            ..
        } = sm_c.shared.build_snapshot_now().unwrap();
        assert_eq!(meta_low.last_log_id.unwrap().index, 2);
        assert!(sm_b
            .install_snapshot(&meta_low, Cursor::new(framed_low))
            .await
            .is_err());
        assert_eq!(sm_b.shared.applied_position().index, 1);
        assert_eq!(
            sm_b.shared.applied_record().unwrap().last_applied_commit_ts,
            Some(ts_high)
        );
        assert!(
            list_snaps().is_empty(),
            "must not stage regressing-ts snapshot"
        );

        // Also craft a snapshot at index 2 with `last_applied_commit_ts = None`.
        let tmp_d = tempfile::tempdir().unwrap();
        let mut sm_d = machine(tmp_d.path(), Arc::new(Mutex::new(InMemoryApplySink::new())));
        let noop2 = RaftLogEntry {
            log_id: crate::identity::test_log_id(1, 1, 2),
            payload: openraft::EntryPayload::Normal(ReplicatedCommand::Noop),
        };
        sm_d.apply_entries(vec![noop2]).await.unwrap();
        let CapturedSnapshot {
            meta: meta_none,
            framed: framed_none,
            ..
        } = sm_d.shared.build_snapshot_now().unwrap();
        assert!(sm_b
            .install_snapshot(&meta_none, Cursor::new(framed_none))
            .await
            .is_err());
        assert_eq!(sm_b.shared.applied_position().index, 1);
        assert_eq!(
            sm_b.shared.applied_record().unwrap().last_applied_commit_ts,
            Some(ts_high)
        );
        assert!(
            list_snaps().is_empty(),
            "must not stage None-ts regressing snapshot"
        );
    }

    #[tokio::test]
    async fn concurrent_build_snapshot_rejects_after_failed_local_restore() {
        use std::sync::mpsc;

        // Custom sink that signals when it enters `install()` (while `apply_gate`
        // is held), waits until a concurrent `build_snapshot_now()` thread is
        // launched and queued on `apply_gate`, mutates application state, and
        // then fails `advance_duplicate_watermark()`.
        struct BlockingFailWatermarkSink {
            inner: InMemoryApplySink,
            entered_tx: Option<mpsc::Sender<()>>,
            proceed_rx: mpsc::Receiver<()>,
        }

        impl ApplySink for BlockingFailWatermarkSink {
            fn apply(&mut self, command: &AppliedCommand) -> Result<(), StateMachineError> {
                self.inner.apply(command)
            }

            fn advance_duplicate_watermark(
                &mut self,
                _position: LogPosition,
                _commit_ts: Option<HlcTimestamp>,
            ) -> Result<(), StateMachineError> {
                Err(StateMachineError::Sink(
                    "injected post-install watermark failure".to_owned(),
                ))
            }

            fn snapshot(&self) -> Result<Vec<u8>, StateMachineError> {
                self.inner.snapshot()
            }

            fn install(&mut self, data: &[u8]) -> Result<(), StateMachineError> {
                self.inner.install(data)?;
                if let Some(tx) = self.entered_tx.take() {
                    let _ = tx.send(());
                }
                let _ = self.proceed_rx.recv();
                Ok(())
            }
        }

        let tmp_src = tempfile::tempdir().unwrap();
        let mut sm_src = machine(
            tmp_src.path(),
            Arc::new(Mutex::new(InMemoryApplySink::new())),
        );
        sm_src.apply_entries(vec![command(1, 1)]).await.unwrap();
        let CapturedSnapshot {
            meta,
            commit_ts,
            framed,
        } = sm_src.shared.build_snapshot_now().unwrap();
        let pos = log_position_of(&meta.last_log_id.unwrap());
        let ts = commit_ts.unwrap();

        let tmp_dst = tempfile::tempdir().unwrap();
        let log_store = crate::storage::MongrelLogStore::open(
            tmp_dst.path(),
            crate::storage::StorageConfig::default(),
        )
        .unwrap();
        let shared_log = log_store.shared_log();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (proceed_tx, proceed_rx) = mpsc::channel();
        let sink = Arc::new(Mutex::new(BlockingFailWatermarkSink {
            inner: InMemoryApplySink::new(),
            entered_tx: Some(entered_tx),
            proceed_rx,
        }));
        let sm_dst = MongrelStateMachine::open(
            tmp_dst.path(),
            sink.clone() as Arc<Mutex<dyn ApplySink>>,
            DEFAULT_IDEMPOTENCY_RETENTION,
        )
        .unwrap();
        let shared_sm = sm_dst.shared();

        let wait_timeout = std::time::Duration::from_secs(5);
        struct ReleaseOnDrop(Option<mpsc::Sender<()>>);
        impl Drop for ReleaseOnDrop {
            fn drop(&mut self) {
                if let Some(tx) = self.0.take() {
                    let _ = tx.send(());
                }
            }
        }

        // Thread 1 starts exclusive local restore and pauses inside `sink.install()`
        // (holding `apply_gate` with `locally_restored == true`).
        let mut release_local = ReleaseOnDrop(Some(proceed_tx));
        let sm_for_restore = shared_sm.clone();
        let log_for_restore = shared_log.clone();
        let framed_local = framed.clone();
        let restore_thread = std::thread::spawn(move || {
            sm_for_restore.install_local_snapshot_exclusively(
                &framed_local,
                pos,
                ts,
                &log_for_restore,
            )
        });
        entered_rx
            .recv_timeout(wait_timeout)
            .expect("restore thread must enter sink.install()");

        // Thread 2 simulates an already-admitted `snapshot_with_timeout()` call
        // that deterministically contends on `apply_gate` (`WouldBlock`) while
        // restore holds it — zero sleeps!
        let (contended_tx, contended_rx) = mpsc::channel();
        *shared_sm.gate_contention_tx.lock().unwrap() = Some(contended_tx);
        let sm_for_snap = shared_sm.clone();
        let snap_thread = std::thread::spawn(move || sm_for_snap.build_snapshot_now());
        // Blocks deterministically (with bounded timeout) until Thread 2's
        // `apply_gate_lock()` has observed `try_lock() == WouldBlock` right
        // before blocking on `lock()`.
        assert!(
            contended_rx
                .recv_timeout(wait_timeout)
                .expect("snapshot builder must hit apply_gate contention probe"),
            "snapshot builder must deterministically contend on apply_gate while restore holds it"
        );
        if let Some(tx) = release_local.0.take() {
            let _ = tx.send(());
        }

        let restore_res = restore_thread.join().unwrap();
        assert!(matches!(
            restore_res,
            Err(LocalRestoreError::FailedAfterSeal(_))
        ));
        // Round-7 H1: the queued `build_snapshot_now()` MUST fail closed on
        // `locally_restored` instead of publishing `CURRENT` with replaced
        // sink payload + empty checkpoint!
        let snap_res = snap_thread.join().unwrap();
        assert!(
            matches!(snap_res, Err(StateMachineError::Corrupt(_))),
            "concurrent build_snapshot_now must reject after failed local restore: {:?}",
            snap_res.err()
        );
        assert!(
            !tmp_dst.path().join("raft/snapshot/CURRENT").exists(),
            "failed restore + concurrent snapshot must never publish CURRENT"
        );
        assert!(
            matches!(
                shared_sm.current_snapshot(),
                Err(StateMachineError::Corrupt(_))
            ),
            "current_snapshot export must also fail closed on locally_restored state machine"
        );

        // Round-8 H1: also verify the REPLICATED installation path
        // (`install_framed_snapshot_checked`) fails closed on `restore_in_progress`
        // if `advance_duplicate_watermark()` fails after `sink.install()` —
        // blocking subsequent `build_snapshot_now`, `current_snapshot`,
        // `apply_entries`, AND another `install_framed_snapshot_checked`!
        let tmp_rep = tempfile::tempdir().unwrap();
        let rep_dir = tmp_rep.path().join("nested").join("group-rep");
        let (rep_entered_tx, rep_entered_rx) = mpsc::channel();
        let (rep_proceed_tx, rep_proceed_rx) = mpsc::channel();
        let mut release_rep = ReleaseOnDrop(Some(rep_proceed_tx));
        let rep_sink = Arc::new(Mutex::new(BlockingFailWatermarkSink {
            inner: InMemoryApplySink::new(),
            entered_tx: Some(rep_entered_tx),
            proceed_rx: rep_proceed_rx,
        }));
        let mut sm_rep = MongrelStateMachine::open(
            &rep_dir,
            rep_sink as Arc<Mutex<dyn ApplySink>>,
            DEFAULT_IDEMPOTENCY_RETENTION,
        )
        .unwrap();
        let shared_rep = sm_rep.shared();
        let framed_rep = framed.clone();
        let meta_rep = meta.clone();
        let rep_shared_clone = shared_rep.clone();
        let rep_thread = std::thread::spawn(move || {
            rep_shared_clone.install_framed_snapshot_checked(
                "rep-snap-1",
                &framed_rep,
                Some(&meta_rep),
            )
        });
        rep_entered_rx
            .recv_timeout(wait_timeout)
            .expect("replicated restore thread must enter sink.install()");

        let (rep_contended_tx, rep_contended_rx) = mpsc::channel();
        *shared_rep.gate_contention_tx.lock().unwrap() = Some(rep_contended_tx);
        let rep_snap_sm = shared_rep.clone();
        let rep_snap_thread = std::thread::spawn(move || rep_snap_sm.build_snapshot_now());
        assert!(
            rep_contended_rx
                .recv_timeout(wait_timeout)
                .expect("replicated snapshot builder must hit apply_gate contention probe"),
            "replicated restore must hold apply_gate while concurrent snapshot contends"
        );
        if let Some(tx) = release_rep.0.take() {
            let _ = tx.send(());
        }

        assert!(
            matches!(rep_thread.join().unwrap(), Err(StateMachineError::Sink(_))),
            "replicated restore must fail on injected watermark error"
        );
        let rep_snap_res = rep_snap_thread.join().unwrap();
        assert!(
            matches!(rep_snap_res, Err(StateMachineError::Corrupt(_))),
            "concurrent build_snapshot_now must reject after failed replicated restore: {:?}",
            rep_snap_res.err()
        );
        assert!(
            !rep_dir.join("raft/snapshot/CURRENT").exists(),
            "failed replicated restore must never publish CURRENT"
        );
        assert!(matches!(
            shared_rep.current_snapshot(),
            Err(StateMachineError::Corrupt(_))
        ));
        assert!(sm_rep.apply_entries(vec![command(2, 2)]).await.is_err());
        assert!(matches!(
            shared_rep.install_framed_snapshot_checked("rep-snap-2", &framed, Some(&meta)),
            Err(StateMachineError::Corrupt(_))
        ));
    }
}
