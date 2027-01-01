//! Consensus group lifecycle (spec section 6.5, 11.2; S2B-001).
//!
//! [`ConsensusGroup`] wraps one `openraft::Raft` node: one group per
//! replicated tablet, one committed log order, at most one effective leader
//! per term (spec section 4.2). It owns proposals, the linearizable read
//! barrier, snapshots, membership changes (joint consensus via openraft's
//! `change_membership`), best-effort leadership transfer, and observability
//! metrics (spec section 14.4).
//!
//! # Leadership transfer
//!
//! openraft 0.9 has no dedicated transfer-leadership RPC, so transfer is
//! orchestrated: the old leader pauses heartbeats and suppresses its own
//! candidacy, the transport asks the target to start an election, and the
//! target wins once the old leader's lease lapses. Runtime settings are
//! restored afterwards. This is
//! best-effort — it completes when the target is a healthy voter — and is
//! used only for planned failover and rolling upgrade (ADR-0010), never
//! required for correctness.

//! # Commit-timestamp monotonicity (spec section 8.2)
//!
//! The leader stamps every proposal's `commit_ts` from the group HLC clock
//! as `next_after(max(local now, commit floor))`. The floor is the persisted
//! last-applied commit timestamp (surviving restarts) raised by any command
//! timestamp in the unapplied local log tail (covering entries a previous
//! leader committed that this node applies *before* its own proposals), and
//! the state machine observes every applied or snapshot-installed commit
//! timestamp into the same clock. Commit timestamps therefore never regress
//! in log order across leader failover, clock steps backward, or restarts,
//! and timestamp-based read barriers (`ReadConsistency::Snapshot`) stay
//! satisfiable on the new leader.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use openraft::async_runtime::WatchReceiver;
use openraft::error::{
    ChangeMembershipError, ClientWriteError, Fatal, LinearizableReadError, RaftError,
};
use openraft::{BasicNode, ChangeMembers, SnapshotPolicy};

use crate::error::ConsensusError;
use crate::identity::{
    log_position_of, ApplyResponse, CommandKind, MongrelRaft, MongrelRaftConfig, RaftNodeId,
    ReplicatedCommand,
};
use crate::network::{RaftTransport, TransportNetworkFactory};
use crate::read::{ReadConsistency, ReadConsistencyError, ReadWatermark};
use crate::state_machine::{
    ApplySink, CommitTsObserver, LocalRestoreError, MongrelStateMachine, SharedStateMachine,
};
use crate::storage::{
    CheckedEntries, LeaderDiskDrop, MongrelLogStore, SharedLog, StorageConfig, StoreError,
};
use mongreldb_log::commit_log::{ExecutionControl, LogPosition};
use mongreldb_log::envelope::CommandEnvelope;
use mongreldb_types::hlc::{HlcClock, HlcTimestamp, WallClockSource};

pub use openraft::ServerState as RaftServerState;

struct LeadershipTransferRuntime<'a>(&'a MongrelRaft);

impl Drop for LeadershipTransferRuntime<'_> {
    fn drop(&mut self) {
        self.0.runtime_config().heartbeat(true);
        self.0.runtime_config().elect(true);
    }
}

/// Wall clock in microseconds since the Unix epoch (the group HLC clock's
/// default time source; mirrors `HlcClock::new`'s).
fn system_time_micros() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_micros())
            .unwrap_or(0),
    )
    .unwrap_or(u64::MAX)
}

/// Static configuration of one consensus group member.
#[derive(Clone)]
pub struct GroupConfig {
    /// Cluster name carried by openraft metrics/logging (the raft group id
    /// text form for MongrelDB groups).
    pub cluster_name: String,
    /// This node's projected raft id (see [`crate::identity::raft_node_id`]).
    pub node_id: RaftNodeId,
    /// Per-node local group directory (spec section 4.3: separate local
    /// directories per node).
    pub dir: PathBuf,
    /// Leader heartbeat interval.
    pub heartbeat_interval: Duration,
    /// Minimum election timeout (must exceed the heartbeat interval).
    pub election_timeout_min: Duration,
    /// Maximum election timeout.
    pub election_timeout_max: Duration,
    /// Timeout for one snapshot-send/install round.
    pub install_snapshot_timeout: Duration,
    /// Trigger a snapshot after this many logs since the last one.
    pub snapshot_policy_logs: u64,
    /// How many in-snapshot logs to keep before purging.
    pub max_in_snapshot_log_to_keep: u64,
    /// Follower lag (in logs) at which replication switches to snapshots.
    pub replication_lag_threshold: u64,
    /// Durable storage configuration (fsync policy, segment rolling).
    pub storage: StorageConfig,
    /// Bound on the apply idempotency set (S2B-004).
    pub idempotency_retention: usize,
    /// Maximum tolerated HLC clock skew for commit-timestamp stamping.
    pub hlc_max_skew: Duration,
    /// Wall-clock source for the group HLC clock; `None` reads the system
    /// clock. Tests inject controlled time to exercise clock regressions.
    pub hlc_time_source: Option<WallClockSource>,
}

impl std::fmt::Debug for GroupConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroupConfig")
            .field("cluster_name", &self.cluster_name)
            .field("node_id", &self.node_id)
            .field("dir", &self.dir)
            .field("heartbeat_interval", &self.heartbeat_interval)
            .field("election_timeout_min", &self.election_timeout_min)
            .field("election_timeout_max", &self.election_timeout_max)
            .field("install_snapshot_timeout", &self.install_snapshot_timeout)
            .field("snapshot_policy_logs", &self.snapshot_policy_logs)
            .field(
                "max_in_snapshot_log_to_keep",
                &self.max_in_snapshot_log_to_keep,
            )
            .field("replication_lag_threshold", &self.replication_lag_threshold)
            .field("storage", &self.storage)
            .field("idempotency_retention", &self.idempotency_retention)
            .field("hlc_max_skew", &self.hlc_max_skew)
            .field(
                "hlc_time_source",
                &self.hlc_time_source.as_ref().map(|_| "<injected>"),
            )
            .finish()
    }
}

impl GroupConfig {
    /// Production-shaped defaults for `node_id` at `dir`.
    pub fn new(cluster_name: impl Into<String>, node_id: RaftNodeId, dir: PathBuf) -> Self {
        GroupConfig {
            cluster_name: cluster_name.into(),
            node_id,
            dir,
            heartbeat_interval: Duration::from_millis(200),
            election_timeout_min: Duration::from_millis(600),
            election_timeout_max: Duration::from_millis(1_200),
            install_snapshot_timeout: Duration::from_millis(4_000),
            snapshot_policy_logs: 1_000,
            max_in_snapshot_log_to_keep: 500,
            replication_lag_threshold: 1_000,
            storage: StorageConfig::default(),
            idempotency_retention: crate::state_machine::DEFAULT_IDEMPOTENCY_RETENTION,
            hlc_max_skew: Duration::from_millis(500),
            hlc_time_source: None,
        }
    }

    fn openraft_config(&self) -> Result<Arc<openraft::Config>, ConsensusError> {
        let config = openraft::Config {
            cluster_name: self.cluster_name.clone(),
            heartbeat_interval: millis(&self.heartbeat_interval),
            election_timeout_min: millis(&self.election_timeout_min),
            election_timeout_max: millis(&self.election_timeout_max),
            install_snapshot_timeout: millis(&self.install_snapshot_timeout),
            snapshot_policy: SnapshotPolicy::LogsSinceLast(self.snapshot_policy_logs),
            max_in_snapshot_log_to_keep: self.max_in_snapshot_log_to_keep,
            replication_lag_threshold: self.replication_lag_threshold,
            ..Default::default()
        };
        config
            .validate()
            .map(Arc::new)
            .map_err(|e| ConsensusError::InvalidRequest(format!("invalid raft config: {e}")))
    }
}

fn millis(duration: &Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// Proof that a command was committed by the group (term/index from the raft
/// log, commit timestamp and command id assigned by the leader per S2B-003).
#[derive(Debug, Clone)]
pub struct GroupCommitReceipt {
    /// Committed log position.
    pub position: LogPosition,
    /// Leader-assigned commit timestamp.
    pub commit_ts: HlcTimestamp,
    /// Leader-assigned command id (the envelope's id).
    pub command_id: Option<[u8; 16]>,
    /// The apply response (including the idempotent-replay flag).
    pub response: ApplyResponse,
}

/// Outcome of a leader-local-durable propose (spec section 11.3, S2C).
///
/// # Honesty contract
///
/// The receipt is issued strictly after the segment fsync covering the
/// entry completed, so a crash before that fsync never acknowledges. The
/// entry is **not** declared committed: visibility still gates on quorum
/// commit + apply (spec section 4.4), and a LeaderDisk-acknowledged entry
/// can be truncated on leader loss (RPO > 0 — the documented
/// [`DurabilityLevel::LeaderDisk`](mongreldb_log::commit_log::DurabilityLevel)
/// trade-off). `quorum_committed` distinguishes the race where quorum
/// commit landed before the local fsync signal; the receipt then carries
/// quorum strength.
#[derive(Debug, Clone)]
pub struct LeaderDiskReceipt {
    /// Log position the leader assigned the entry.
    pub position: LogPosition,
    /// Leader-assigned commit timestamp (stamped before replication).
    pub commit_ts: HlcTimestamp,
    /// The command's id (the envelope's id).
    pub command_id: [u8; 16],
    /// `true` when quorum commit + apply landed before the local fsync
    /// signal; the receipt then carries quorum durability.
    pub quorum_committed: bool,
}

/// A point-in-time image of applied state at a log boundary (mirrors
/// `mongreldb_log::commit_log::LogSnapshot`).
#[derive(Debug, Clone)]
pub struct ConsensusSnapshot {
    /// Last log position included in the snapshot.
    pub position: LogPosition,
    /// Commit timestamp recorded at `position`.
    pub commit_ts: HlcTimestamp,
    /// Framed (checksummed) snapshot payload.
    pub data: Vec<u8>,
}

/// Observability snapshot of the group (spec section 14.4).
#[derive(Debug, Clone)]
pub struct GroupMetrics {
    /// This node's raft id.
    pub node_id: RaftNodeId,
    /// Raft server state (learner/follower/candidate/leader/shutdown).
    pub state: RaftServerState,
    /// Current raft term.
    pub current_term: u64,
    /// Current leader as seen by this node.
    pub current_leader: Option<RaftNodeId>,
    /// Highest log index appended locally.
    pub last_log_index: Option<u64>,
    /// Highest position applied to the state machine.
    pub last_applied: Option<LogPosition>,
    /// Position of the last log included in the current snapshot.
    pub snapshot: Option<LogPosition>,
    /// Last purged log position.
    pub purged: Option<LogPosition>,
    /// Leader only: milliseconds since a quorum last acknowledged.
    pub millis_since_quorum_ack: Option<u64>,
}

/// Mutually exclusive lifecycle states preventing out-of-band local snapshot
/// restoration from diverging from OpenRaft's active membership/log state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupLifecycle {
    /// Fresh handle with no durable Raft state and no local restore yet.
    Uninitialized,
    /// Opened with existing durable Raft state or entered `bootstrap()`;
    /// out-of-band local snapshot installation is permanently forbidden.
    Active,
    /// Restored out-of-band via [`ConsensusGroup::install_snapshot`];
    /// transport is detached and `bootstrap()` / live Raft operations are
    /// forbidden until the node is closed and reopened from disk.
    LocallyRestored,
    /// Group has entered graceful shutdown; transport is detached and must
    /// never be reattached by any concurrent restoration error path.
    Closed,
}

/// Replayable structured shutdown outcome preserving the exact error category
/// and storage I/O details across concurrent and repeated `shutdown()` calls.
#[derive(Clone)]
enum CachedShutdownError {
    Raft(String),
    StoreIo {
        path: PathBuf,
        verb: &'static str,
        kind: std::io::ErrorKind,
        message: String,
    },
    StoreCorrupt {
        path: PathBuf,
        reason: String,
    },
}

impl CachedShutdownError {
    fn from_consensus_error(err: &ConsensusError) -> Self {
        match err {
            ConsensusError::Store(StoreError::Io { path, verb, source }) => Self::StoreIo {
                path: path.clone(),
                verb,
                kind: source.kind(),
                message: source.to_string(),
            },
            ConsensusError::Store(StoreError::Corrupt { path, reason }) => Self::StoreCorrupt {
                path: path.clone(),
                reason: reason.clone(),
            },
            ConsensusError::Raft(msg) => Self::Raft(msg.clone()),
            other => Self::Raft(other.to_string()),
        }
    }

    fn to_consensus_error(&self) -> ConsensusError {
        match self {
            Self::Raft(msg) => ConsensusError::Raft(msg.clone()),
            Self::StoreIo {
                path,
                verb,
                kind,
                message,
            } => ConsensusError::Store(StoreError::Io {
                path: path.clone(),
                verb,
                source: std::io::Error::new(*kind, message.clone()),
            }),
            Self::StoreCorrupt { path, reason } => ConsensusError::Store(StoreError::Corrupt {
                path: path.clone(),
                reason: reason.clone(),
            }),
        }
    }
}

/// One member of a replicated consensus group.
pub struct ConsensusGroup<T: RaftTransport> {
    config: GroupConfig,
    raft: MongrelRaft,
    transport: Arc<T>,
    shared_log: SharedLog,
    sm: SharedStateMachine,
    /// The group commit-timestamp clock; shared with the state machine so
    /// every applied commit timestamp advances it (spec section 8.2).
    hlc: Arc<HlcClock>,
    /// Wall-clock source shared with [`Self::hlc`] (used for fail-closed skew
    /// validation of caller-supplied minimum commit timestamps).
    wall: WallClockSource,
    /// Serializes `(leader check, HLC commit-ts stamp, Raft FIFO enqueue)`
    /// across concurrent `propose*` / `propose_leader_durable*` callers while
    /// releasing the lock before awaiting quorum commit / fsync / apply.
    ///
    /// Stores the last successfully enqueued commit timestamp so even if
    /// `HlcClock::now()` saturates at `logical == u32::MAX` before OpenRaft
    /// appends the prior entry to `SharedLog`, the next proposal still rolls
    /// forward strictly above the last enqueued timestamp.
    ///
    /// This preserves strict HLC monotonicity along committed Raft log order
    /// without serializing across replication RTT: concurrent proposals still
    /// pipeline in flight and batch inside openraft's `BatchRaftMsgReceiver`.
    propose_sequencer: tokio::sync::Mutex<Option<HlcTimestamp>>,
    /// Serializes local out-of-band snapshot installation against `bootstrap`
    /// and tracks mutually exclusive lifecycle transitions so neither ordering
    /// can diverge OpenRaft's internal state from the state machine.
    lifecycle: std::sync::Mutex<GroupLifecycle>,
    /// Serializes concurrent/repeated `shutdown()` calls and caches the final
    /// structured outcome so later callers await completion and observe the
    /// exact error category and I/O details instead of receiving a false `Ok(())`.
    shutdown_gate: tokio::sync::Mutex<Option<Result<(), CachedShutdownError>>>,
    closed: AtomicBool,
}

impl<T: RaftTransport> ConsensusGroup<T> {
    /// Opens the group's durable state and starts the raft task. The node is
    /// passive until [`ConsensusGroup::bootstrap`] (first deployment) or until
    /// it is added as a learner by an existing leader.
    pub async fn create(
        config: GroupConfig,
        transport: Arc<T>,
        sink: Arc<std::sync::Mutex<dyn ApplySink>>,
    ) -> Result<Self, ConsensusError> {
        let wall: WallClockSource = match &config.hlc_time_source {
            Some(source) => source.clone(),
            None => Arc::new(system_time_micros),
        };
        let hlc = Arc::new(HlcClock::with_time_source(
            config.node_id as u32,
            config.hlc_max_skew,
            wall.clone(),
        ));
        // The apply path advances the group clock past every applied commit
        // timestamp (spec section 8.2; review M1). Only timestamps ahead of
        // the local wall are observed: a stale replicated entry reflects
        // replication latency, not clock skew, and any future stamp exceeds
        // it already — feeding it to `observe` would only poison the skew
        // high-water with ordinary apply lag (the skew guard stays reserved
        // for genuinely future-dated stamps). A rejected observation still
        // folds into the clock's high-water skew, keeping allocation
        // fail-closed; the apply stream itself never fails on observation.
        let commit_ts_observer: CommitTsObserver = {
            let hlc = hlc.clone();
            let wall = wall.clone();
            Arc::new(move |commit_ts: HlcTimestamp| {
                if commit_ts.physical_micros > wall() {
                    let _ = hlc.observe(commit_ts);
                }
            })
        };
        let log_store = MongrelLogStore::open(&config.dir, config.storage.clone())?;
        let shared_log = log_store.shared_log();
        let state_machine = MongrelStateMachine::open_with_clock(
            &config.dir,
            sink,
            config.idempotency_retention,
            Some(commit_ts_observer),
        )?;
        let sm = state_machine.shared();
        // Durably repair any legacy pre-patch AppliedRecord checkpoint or
        // CURRENT snapshot whose `last_applied_commit_ts` lagged behind an
        // already-applied retained log entry (e.g. a trailing duplicate retry)
        // before Raft starts serving reads, snapshots, or log purges.
        sm.repair_applied_commit_ts_floor(&shared_log)?;
        let initial_lifecycle = if log_store.has_hard_state()?
            || shared_log.last_log_id()?.is_some()
            || shared_log.last_purged_log_id()?.is_some()
            || sm.has_membership()?
            || sm.applied_position() != LogPosition::ZERO
        {
            GroupLifecycle::Active
        } else {
            GroupLifecycle::Uninitialized
        };
        let raft_config = config.openraft_config()?;
        let factory = TransportNetworkFactory::new(transport.clone(), config.node_id);
        let raft = MongrelRaft::new(
            config.node_id,
            raft_config,
            factory,
            log_store,
            state_machine,
        )
        .await
        .map_err(|e| ConsensusError::Raft(e.to_string()))?;
        transport.attach(config.node_id, raft.clone());
        Ok(ConsensusGroup {
            hlc,
            wall,
            propose_sequencer: tokio::sync::Mutex::new(None),
            lifecycle: std::sync::Mutex::new(initial_lifecycle),
            shutdown_gate: tokio::sync::Mutex::new(None),
            config,
            raft,
            transport,
            shared_log,
            sm,
            closed: AtomicBool::new(false),
        })
    }

    /// Bootstraps a pristine group with the given voter set (spec section
    /// 2.4). Safe to call on every pristine member with the same map; check
    /// [`ConsensusGroup::is_initialized`] before calling on a reopened node.
    pub async fn bootstrap(
        &self,
        members: BTreeMap<RaftNodeId, BasicNode>,
    ) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        {
            let mut lifecycle = self.lifecycle.lock().map_err(|_| {
                ConsensusError::Raft("consensus group lifecycle lock poisoned".to_owned())
            })?;
            match *lifecycle {
                GroupLifecycle::Closed => return Err(ConsensusError::Closed),
                GroupLifecycle::LocallyRestored => {
                    return Err(ConsensusError::InvalidRequest(
                        "cannot bootstrap a group after local snapshot installation; \
                         close and reopen the node from disk first"
                            .to_owned(),
                    ));
                }
                GroupLifecycle::Uninitialized => {
                    *lifecycle = GroupLifecycle::Active;
                }
                GroupLifecycle::Active => {}
            }
        }
        self.raft
            .initialize(members)
            .await
            .map_err(|e| ConsensusError::Raft(e.to_string()))
    }

    /// Whether this node already holds an initialized membership.
    pub async fn is_initialized(&self) -> Result<bool, ConsensusError> {
        self.raft
            .is_initialized()
            .await
            .map_err(|e| ConsensusError::Raft(e.to_string()))
    }

    /// This node's raft id.
    pub fn node_id(&self) -> RaftNodeId {
        self.config.node_id
    }

    /// The group's text identifier (session tokens carry it; spec section
    /// 11.4).
    pub fn group_id(&self) -> &str {
        &self.config.cluster_name
    }

    /// Waits until this node sees any leader and returns its id (event-driven
    /// wait on raft metrics).
    pub async fn wait_leader(&self, timeout: Duration) -> Result<RaftNodeId, ConsensusError> {
        self.ensure_open()?;
        let metrics = self
            .raft
            .wait(Some(timeout))
            .metrics(|m| m.current_leader.is_some(), "wait for a known leader")
            .await
            .map_err(|_| ConsensusError::DeadlineExceeded)?;
        Ok(metrics.current_leader.expect("predicate checked"))
    }

    /// Waits until this node's applied index reaches `index` (event-driven).
    pub async fn wait_applied_index(
        &self,
        index: u64,
        timeout: Duration,
    ) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        self.raft
            .wait(Some(timeout))
            .applied_index_at_least(Some(index), "wait applied index")
            .await
            .map_err(|_| ConsensusError::DeadlineExceeded)?;
        Ok(())
    }

    fn ensure_open(&self) -> Result<(), ConsensusError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(ConsensusError::Closed);
        }
        let lifecycle = self.lifecycle.lock().map_err(|_| {
            ConsensusError::Raft("consensus group lifecycle lock poisoned".to_owned())
        })?;
        match *lifecycle {
            GroupLifecycle::Closed => Err(ConsensusError::Closed),
            GroupLifecycle::LocallyRestored => Err(ConsensusError::InvalidRequest(
                "consensus group was restored locally from a snapshot; \
                 close and reopen the node from disk before resuming raft operations"
                    .to_owned(),
            )),
            GroupLifecycle::Uninitialized | GroupLifecycle::Active => Ok(()),
        }
    }

    fn check_control(&self, control: &ExecutionControl) -> Result<(), ConsensusError> {
        control.check().map_err(|e| match e {
            mongreldb_log::commit_log::LogError::Cancelled => ConsensusError::Cancelled,
            mongreldb_log::commit_log::LogError::DeadlineExceeded => {
                ConsensusError::DeadlineExceeded
            }
            other => ConsensusError::Raft(other.to_string()),
        })
    }

    /// Returns the committed leader id if this node is currently the leader,
    /// or [`ConsensusError::NotLeader`] / [`ConsensusError::Closed`] /
    /// [`ConsensusError::Raft`] otherwise.
    ///
    /// Fast path reads the metrics watch without a channel round-trip; only
    /// when metrics do not currently show this node as leader does it fall
    /// back to querying `RaftCore` directly (handling both brand-new elections
    /// before `flush_metrics` publishes and accurate non-leader hints).
    async fn current_committed_leader(
        &self,
        control: &ExecutionControl,
    ) -> Result<openraft::type_config::alias::CommittedLeaderIdOf<MongrelRaftConfig>, ConsensusError>
    {
        {
            let metrics_rx = self.raft.metrics();
            let metrics = metrics_rx.borrow_watched();
            if let Err(fatal) = &metrics.running_state {
                return Err(map_fatal(fatal.clone()));
            }
        }
        if let Ok(leader) = self.raft.as_leader() {
            return Ok(leader.to_committed_leader_id());
        }
        let local_id = self.config.node_id;
        let state_result = await_with_control(
            control,
            self.raft.with_raft_state(move |st| {
                let vote = st.vote_ref();
                if vote.is_committed() {
                    let leader_id = *vote.leader_id();
                    if leader_id.node_id == local_id {
                        return Ok(leader_id);
                    }
                    return Err(Some(leader_id.node_id));
                }
                Err(None)
            }),
        )
        .await?
        .map_err(map_fatal)?;
        state_result.map_err(|leader| ConsensusError::NotLeader {
            leader: leader.or_else(|| self.other_leader()),
        })
    }

    /// Maps a dropped client-write responder back to `RaftCore`'s terminal
    /// state (mirroring `openraft::RaftInner::recv_msg`), distinguishing
    /// storage/protocol fatal errors from graceful shutdown and unexplained
    /// responder loss while respecting both `control`'s deadline and
    /// cooperative cancellation.
    async fn responder_dropped_error(&self, control: &ExecutionControl) -> ConsensusError {
        if let Err(err) = self.check_control(control) {
            return err;
        }
        let mut rx = self.raft.metrics();
        if let Err(fatal) = rx.borrow_watched().running_state.clone() {
            return map_fatal(fatal);
        }
        let observe = async {
            loop {
                if let Err(fatal) = rx.borrow_watched().running_state.clone() {
                    return map_fatal(fatal);
                }
                if rx.changed().await.is_err() {
                    return if self.closed.load(Ordering::Acquire) {
                        ConsensusError::Closed
                    } else {
                        ConsensusError::Raft(
                            "raft core stopped unexpectedly without reporting a fatal error"
                                .to_owned(),
                        )
                    };
                }
            }
        };
        tokio::select! {
            biased;
            fired = wait_control(control) => fired,
            diag = tokio::time::timeout(Duration::from_millis(500), observe) => match diag {
                Ok(err) => err,
                Err(_) => {
                    if self.closed.load(Ordering::Acquire) {
                        ConsensusError::Closed
                    } else {
                        ConsensusError::Raft(
                            "raft write responder dropped while raft core was still running"
                                .to_owned(),
                        )
                    }
                }
            }
        }
    }

    /// Stamps the commit timestamp for a new proposal (spec section 8.2):
    /// atomically allocates strictly above
    /// `max(local now, trusted commit floor, last_enqueued, min_commit_ts)`
    /// via [`HlcClock::allocate_after_checked`], validating BOTH caller
    /// headroom and the actual final candidate timestamp against
    /// `hlc_max_skew` and `u64::MAX` saturation **before** mutating `self.hlc`.
    ///
    /// A rejected allocation never mutates `self.hlc` or poisons
    /// `max_observed_skew`: once physical time advances back within
    /// `hlc_max_skew`, subsequent allocations recover cleanly.
    ///
    /// Callers must hold [`Self::propose_sequencer`] across both stamping and
    /// enqueuing into openraft's FIFO `tx_api` channel so Raft log order
    /// strictly matches commit-timestamp order.
    fn stamp_commit_ts(
        &self,
        min_commit_ts: Option<HlcTimestamp>,
        last_enqueued: Option<HlcTimestamp>,
    ) -> Result<HlcTimestamp, ConsensusError> {
        let mut floor = merge_max_ts(self.commit_ts_floor()?, last_enqueued);
        if let Some(min_ts) = min_commit_ts {
            let wall = (self.wall)();
            let (cand_phys, cand_logical) = next_hlc_components(min_ts).ok_or_else(|| {
                ConsensusError::Clock(format!("minimum commit timestamp {min_ts} saturates HLC"))
            })?;
            // Require at least 1 tick of logical headroom at the skew boundary
            // so a caller cannot jump straight to `(wall + max_skew, u32::MAX)`
            // in one call.
            let headroom_phys = if cand_logical == u32::MAX {
                cand_phys.checked_add(1).ok_or_else(|| {
                    ConsensusError::Clock(format!(
                        "minimum commit timestamp {min_ts} leaves no HLC rollover headroom"
                    ))
                })?
            } else {
                cand_phys
            };
            if headroom_phys > wall {
                let skew = Duration::from_micros(headroom_phys - wall);
                if skew > self.config.hlc_max_skew {
                    return Err(ConsensusError::Clock(format!(
                        "minimum commit timestamp {min_ts} exceeds configured max skew {:?} (skew {skew:?})",
                        self.config.hlc_max_skew
                    )));
                }
            }
            floor = merge_max_ts(floor, Some(min_ts));
        }
        self.hlc
            .allocate_after_checked(floor)
            .map_err(|e| ConsensusError::Clock(e.to_string()))
    }

    /// The highest commit timestamp a new stamp must exceed: the persisted
    /// last-applied commit timestamp (the durable floor, surviving restarts)
    /// combined with the O(1) maximum commit timestamp tracked across all
    /// retained and purged entries in `SharedLog`.
    ///
    /// Reading `SharedLog::max_commit_ts_info()` covers both unapplied entries
    /// replicated from a previous leader and any already-applied retained
    /// entries (recovering legacy checkpoints written before duplicate retries
    /// updated `last_applied_commit_ts`). Neither call performs disk I/O or
    /// blocks on `fsync` / `ApplySink::apply`.
    fn commit_ts_floor(&self) -> Result<Option<HlcTimestamp>, ConsensusError> {
        let (applied_index_before, applied_ts_before) = self.sm.applied_watermark()?;
        let (last_purged_index, log_max) = self.shared_log.max_commit_ts_info()?;
        let mut floor = merge_max_ts(applied_ts_before, log_max);
        // If a snapshot install or purge advanced past our first watermark
        // read, fold in the updated applied watermark (persisted before purge).
        if last_purged_index.is_some_and(|purged| purged > applied_index_before) {
            let (_, applied_ts_after) = self.sm.applied_watermark()?;
            floor = merge_max_ts(floor, applied_ts_after);
        }
        Ok(floor)
    }

    /// Proposes one command and waits until it is committed and applied
    /// (quorum durability; spec section 11.3). The leader stamps the commit
    /// timestamp from the group HLC clock before replication so every replica
    /// applies the identical value; stamping and FIFO enqueue into openraft
    /// are serialized atomically under [`Self::propose_sequencer`] while
    /// releasing the lock before awaiting quorum replication, preserving both
    /// strict log-order HLC monotonicity and pipelined WAN concurrency
    /// (spec section 8.2).
    ///
    /// Note on cancellation: `control` is checked immediately before enqueuing
    /// so an already-expired deadline or already-fired cancellation never
    /// submits a new command. Once enqueued into openraft, cancellation or
    /// deadline expiration ends local waiting with an ambiguous outcome (the
    /// command may still commit in the background).
    pub async fn propose(
        &self,
        kind: CommandKind,
        envelope: CommandEnvelope,
        control: &ExecutionControl,
    ) -> Result<GroupCommitReceipt, ConsensusError> {
        self.propose_inner(kind, envelope, None, control).await
    }

    /// Like [`Self::propose`], additionally guaranteeing the stamped commit
    /// timestamp is strictly greater than `min_commit_ts` (e.g. a transaction's
    /// highest participant read timestamp; spec section 8.2).
    pub async fn propose_with_min_ts(
        &self,
        kind: CommandKind,
        envelope: CommandEnvelope,
        min_commit_ts: HlcTimestamp,
        control: &ExecutionControl,
    ) -> Result<GroupCommitReceipt, ConsensusError> {
        self.propose_inner(kind, envelope, Some(min_commit_ts), control)
            .await
    }

    async fn propose_inner(
        &self,
        kind: CommandKind,
        envelope: CommandEnvelope,
        min_commit_ts: Option<HlcTimestamp>,
        control: &ExecutionControl,
    ) -> Result<GroupCommitReceipt, ConsensusError> {
        self.ensure_open()?;
        self.check_control(control)?;
        envelope.verify()?;
        let command_id = envelope.command_id;

        let (commit_ts, complete_rx) = {
            let mut last_enqueued =
                await_with_control(control, self.propose_sequencer.lock()).await?;
            self.ensure_open()?;
            self.check_control(control)?;
            let expected_leader = self.current_committed_leader(control).await?;
            let commit_ts = self.stamp_commit_ts(min_commit_ts, *last_enqueued)?;
            // Recheck control right before submission so expiration or
            // cancellation during preparation never enqueues a new write.
            self.check_control(control)?;
            let command = ReplicatedCommand::new(kind, envelope, commit_ts);
            let (responder, complete_rx) = openraft::impls::ProgressResponder::<
                MongrelRaftConfig,
                openraft::raft::ClientWriteResult<MongrelRaftConfig>,
            >::complete_only();
            await_with_control(
                control,
                self.raft
                    .write(command)
                    .with_leader(expected_leader)
                    .responder(responder),
            )
            .await?
            .map_err(map_fatal)?;
            *last_enqueued = merge_max_ts(*last_enqueued, Some(commit_ts));
            let _ = mongreldb_fault::inject("raft.propose.enqueued");
            (commit_ts, complete_rx)
        };

        let write_result = await_with_control(control, complete_rx).await?;
        let response = match write_result {
            Ok(Ok(response)) => response,
            Ok(Err(write_error)) => {
                return Err(map_client_write_api_error(
                    write_error,
                    self.config.node_id,
                    self.other_leader(),
                ));
            }
            Err(_) => return Err(self.responder_dropped_error(control).await),
        };

        Ok(GroupCommitReceipt {
            position: log_position_of(&response.log_id),
            commit_ts,
            command_id: Some(command_id),
            response: response.data,
        })
    }

    /// Proposes a no-op barrier (advances the commit index; used to confirm
    /// leadership in a fresh term).
    pub async fn propose_noop(
        &self,
        control: &ExecutionControl,
    ) -> Result<GroupCommitReceipt, ConsensusError> {
        self.ensure_open()?;
        self.check_control(control)?;
        let write = self.raft.client_write(ReplicatedCommand::Noop);
        let response = match remaining(control) {
            Some(deadline) => tokio::time::timeout(deadline, write)
                .await
                .map_err(|_| ConsensusError::DeadlineExceeded)?,
            None => write.await,
        }
        .map_err(|err| map_client_write_error(err, self.config.node_id, self.other_leader()))?;
        Ok(GroupCommitReceipt {
            position: log_position_of(&response.log_id),
            commit_ts: HlcTimestamp::ZERO,
            command_id: None,
            response: response.data,
        })
    }

    /// Leader-local-durable propose (spec section 11.3, S2C): registers an
    /// fsync completion waiter bound to this exact proposal (`command_id`,
    /// `expected_leader`, and leader-stamped `commit_ts`), submits the command
    /// fire-and-forget, and races the post-fsync signal against quorum
    /// commit/apply and the caller's [`ExecutionControl`].
    ///
    /// The returned receipt is **not** a commit declaration — see
    /// [`LeaderDiskReceipt`] for the honesty contract. Leadership is
    /// enforced by the raft write path itself: a non-leader's fire-and-
    /// forget write is answered with [`ConsensusError::NotLeader`] by the
    /// raft core, and waiters bind strictly to entries matching the expected
    /// leader term and commit timestamp (conflicting old-term entries are
    /// truncated, failing their waiters with [`LeaderDiskDrop::Truncated`]).
    pub async fn propose_leader_durable(
        &self,
        kind: CommandKind,
        envelope: CommandEnvelope,
        control: &ExecutionControl,
    ) -> Result<LeaderDiskReceipt, ConsensusError> {
        self.propose_leader_durable_inner(kind, envelope, None, control)
            .await
    }

    /// Like [`Self::propose_leader_durable`], additionally guaranteeing the
    /// stamped commit timestamp is strictly greater than `min_commit_ts`
    /// (spec section 8.2).
    pub async fn propose_leader_durable_with_min_ts(
        &self,
        kind: CommandKind,
        envelope: CommandEnvelope,
        min_commit_ts: HlcTimestamp,
        control: &ExecutionControl,
    ) -> Result<LeaderDiskReceipt, ConsensusError> {
        self.propose_leader_durable_inner(kind, envelope, Some(min_commit_ts), control)
            .await
    }

    async fn propose_leader_durable_inner(
        &self,
        kind: CommandKind,
        envelope: CommandEnvelope,
        min_commit_ts: Option<HlcTimestamp>,
        control: &ExecutionControl,
    ) -> Result<LeaderDiskReceipt, ConsensusError> {
        self.ensure_open()?;
        self.check_control(control)?;
        envelope.verify()?;
        let command_id = envelope.command_id;

        let (commit_ts, mut waiter_guard, mut fsync_rx, mut ff_rx) = {
            let mut last_enqueued =
                await_with_control(control, self.propose_sequencer.lock()).await?;
            self.ensure_open()?;
            self.check_control(control)?;
            // Review N10: refuse non-leaders before registering a LeaderDisk
            // waiter. A follower that accepted the same command id via
            // replication could otherwise surface a LeaderDisk receipt whose
            // durability is honest (local fsync) but not "leader-local".
            let expected_leader = self.current_committed_leader(control).await?;
            let commit_ts = self.stamp_commit_ts(min_commit_ts, *last_enqueued)?;
            // Recheck control immediately before waiter registration and
            // enqueue so already-expired / cancelled callers never submit.
            self.check_control(control)?;
            let command = ReplicatedCommand::new(kind, envelope, commit_ts);

            // Register before proposing so the append cannot bind ahead of the
            // registration; the guard deregisters only this generation on any
            // early return, timeout, or external task drop.
            let (waiter_guard, fsync_rx) = self
                .shared_log
                .register_leader_disk_waiter_for_proposal(command_id, expected_leader, commit_ts)?;
            let (responder, ff_rx) = openraft::impls::ProgressResponder::<
                MongrelRaftConfig,
                openraft::raft::ClientWriteResult<MongrelRaftConfig>,
            >::complete_only();
            await_with_control(
                control,
                self.raft
                    .write(command)
                    .with_leader(expected_leader)
                    .responder(responder),
            )
            .await?
            .map_err(map_fatal)?;
            *last_enqueued = merge_max_ts(*last_enqueued, Some(commit_ts));
            let _ = mongreldb_fault::inject("raft.propose.enqueued");
            (commit_ts, waiter_guard, fsync_rx, ff_rx)
        };

        tokio::select! {
            biased;
            // Quorum commit + apply landing first upgrades the receipt to
            // quorum strength (never weaker than asked). Dropping the guard
            // deregisters only this generation without disturbing newer retries.
            ff = &mut ff_rx => {
                drop(waiter_guard);
                match ff {
                    Ok(Ok(response)) => Ok(LeaderDiskReceipt {
                        position: log_position_of(&response.log_id),
                        commit_ts,
                        command_id,
                        quorum_committed: true,
                    }),
                    Ok(Err(write_error)) => Err(map_client_write_api_error(
                        write_error,
                        self.config.node_id,
                        self.other_leader(),
                    )),
                    // The raft core stopped without answering.
                    Err(_) => Err(self.responder_dropped_error(control).await),
                }
            }
            // The entry is durable on the leader's disk. The fire-and-forget
            // receiver is dropped: the entry still commits (or is truncated
            // on leader loss) normally — only the waiting ends here.
            signal = &mut fsync_rx => {
                waiter_guard.disarm();
                match signal {
                    Ok(Ok(log_id)) => Ok(LeaderDiskReceipt {
                        position: log_position_of(&log_id),
                        commit_ts,
                        command_id,
                        quorum_committed: false,
                    }),
                    Ok(Err(LeaderDiskDrop::Truncated)) => Err(ConsensusError::NotLeader {
                        leader: self.other_leader(),
                    }),
                    Ok(Err(LeaderDiskDrop::Closed)) => Err(ConsensusError::Closed),
                    Err(_) => Err(ConsensusError::Raft(
                        "LeaderDisk waiter dropped before its fsync outcome".to_owned(),
                    )),
                }
            }
            fired = wait_control(control) => {
                drop(waiter_guard);
                Err(fired)
            }
        }
    }

    /// Linearizable read barrier (spec section 11.4): confirms leadership
    /// with a quorum and waits until the state machine has applied the
    /// leader's read position. Reads at or below the returned position are
    /// linearizable. Never served by an unconfirmed leader.
    pub async fn read_index(
        &self,
        control: &ExecutionControl,
    ) -> Result<LogPosition, ConsensusError> {
        self.ensure_open()?;
        self.check_control(control)?;
        let (read_log_id, applied) = self
            .raft
            .get_read_log_id(openraft::ReadPolicy::ReadIndex)
            .await
            .map_err(|err| {
                map_check_is_leader_error(err, self.config.node_id, self.other_leader())
            })?;
        let read_log_id = *read_log_id.log_id();
        let applied_index = applied.as_ref().map_or(0, |log_id| log_id.index);
        if read_log_id.index > applied_index {
            let wait = self.raft.wait(remaining(control));
            wait.applied_index_at_least(Some(read_log_id.index), "linearizable read barrier")
                .await
                .map_err(|_| ConsensusError::DeadlineExceeded)?;
        }
        Ok(log_position_of(&read_log_id))
    }

    /// The current applied watermark (position + last applied commit
    /// timestamp) for read-barrier answers.
    fn read_watermark(&self) -> Result<ReadWatermark, ReadConsistencyError> {
        let record = self
            .sm
            .applied_record()
            .map_err(|e| ReadConsistencyError::Internal(e.to_string()))?;
        Ok(ReadWatermark {
            position: record.position(),
            commit_ts: record.last_applied_commit_ts,
        })
    }

    /// Waits until the local state machine applied at least `target.index`
    /// (read-your-writes primitive, spec section 11.4), then returns the
    /// applied watermark. Committed log prefixes are identical across
    /// replicas, so the index alone identifies the position; `target.term`
    /// is not consulted.
    pub async fn wait_applied(
        &self,
        target: LogPosition,
        control: &ExecutionControl,
    ) -> Result<ReadWatermark, ReadConsistencyError> {
        self.ensure_open().map_err(ReadConsistencyError::from)?;
        self.check_control(control)
            .map_err(ReadConsistencyError::from)?;
        self.raft
            .wait(remaining(control))
            .applied_index_at_least(Some(target.index), "read barrier wait applied")
            .await
            .map_err(|_| ReadConsistencyError::DeadlineExceeded)?;
        self.read_watermark()
    }

    /// Read barrier for one [`ReadConsistency`] level (spec section 11.4,
    /// Stage 2D). On success the caller may serve the read at or below the
    /// returned applied watermark.
    pub async fn consistent_read(
        &self,
        consistency: &ReadConsistency,
        control: &ExecutionControl,
    ) -> Result<ReadWatermark, ReadConsistencyError> {
        self.ensure_open().map_err(ReadConsistencyError::from)?;
        self.check_control(control)
            .map_err(ReadConsistencyError::from)?;
        match consistency {
            // read_index confirms leadership with a quorum and waits for the
            // local apply of the read position; an unconfirmed leader never
            // serves it (its ForwardToLeader / quorum-lack errors surface as
            // NotLeader / LeaderUnknown).
            ReadConsistency::Linearizable => {
                let _confirmed = self
                    .read_index(control)
                    .await
                    .map_err(ReadConsistencyError::from)?;
                self.read_watermark()
            }
            ReadConsistency::ReadYourWrites { token } => {
                if token.group_id != self.config.cluster_name {
                    return Err(ReadConsistencyError::InvalidSessionToken(format!(
                        "token group `{}` does not match this group `{}`",
                        token.group_id, self.config.cluster_name
                    )));
                }
                self.wait_applied(
                    LogPosition {
                        term: 0,
                        index: token.commit_index,
                    },
                    control,
                )
                .await
            }
            // Serve at the requested timestamp once the applied watermark
            // covers it. The watermark is monotonic in apply order (leaders
            // stamp above the commit floor and the state machine observes
            // every applied commit timestamp into the group clock — review
            // M1), so a satisfiable barrier stays satisfiable across leader
            // failover. The wait is caller-bounded: `control` firing maps to
            // `ReadConsistencyError::DeadlineExceeded`/`Cancelled`, which is
            // also the answer for a timestamp no committed entry will ever
            // cover (e.g. one from a truncated LeaderDisk write) — callers
            // must always set a deadline.
            ReadConsistency::Snapshot { timestamp } => loop {
                let watermark = self.read_watermark()?;
                if watermark
                    .commit_ts
                    .is_some_and(|applied| applied >= *timestamp)
                {
                    return Ok(watermark);
                }
                self.check_control(control)
                    .map_err(ReadConsistencyError::from)?;
                tokio::time::sleep(BARRIER_POLL_INTERVAL).await;
            },
            // Serve only if the replica is fresh (review m9; see
            // `read::evaluate_bounded_staleness` for the exact rule and the
            // best-effort caveat). The clock is only consulted when the
            // replica is behind, so skew fail-closed cannot refuse a
            // caught-up read.
            ReadConsistency::BoundedStaleness { max_lag_ms } => {
                let watermark = self.read_watermark()?;
                let last_known_index = self.raft.metrics().borrow_watched().last_log_index;
                crate::read::evaluate_bounded_staleness(
                    &watermark,
                    last_known_index,
                    || {
                        self.hlc
                            .now()
                            .map_err(|e| ReadConsistencyError::Clock(e.to_string()))
                    },
                    *max_lag_ms,
                )?;
                Ok(watermark)
            }
            ReadConsistency::Eventual => self.read_watermark(),
        }
    }

    /// Committed entries strictly after `after`, in log order, bounded by the
    /// applied watermark (applied is always `<=` committed, so this never
    /// exposes an uncommitted entry). Command-less entries (blank,
    /// membership) are skipped.
    ///
    /// Review **N5**: if the first unread index (`after.index + 1`, or the
    /// oldest retained index established at call start for `LogPosition::ZERO`)
    /// is covered by a log purge before or during pagination, the gap is
    /// reported as [`ConsensusError::LogPurgedGap`] instead of a silent
    /// hole-skip. Equality (`after.index == last_purged.index`) is intact and
    /// resumes cleanly at `after.index + 1`.
    pub fn read_committed(
        &self,
        after: LogPosition,
        limit: usize,
    ) -> Result<Vec<mongreldb_log::commit_log::CommittedEntry>, ConsensusError> {
        // Establish the first unread index atomically against the current purge
        // point before reading `applied_watermark`, then enforce `min_unpurged
        // = cursor` on every batch so neither an initial concurrent purge from
        // `ZERO` nor a mid-pagination purge can silently skip unread entries.
        let mut cursor = if after.index > 0 {
            let first_unread = after.index.saturating_add(1);
            if let Some(purged) = self.shared_log.last_purged_log_id()? {
                if purged.index >= first_unread {
                    return Err(ConsensusError::LogPurgedGap {
                        after_index: after.index,
                        purged_index: purged.index,
                    });
                }
            }
            first_unread
        } else {
            self.shared_log
                .last_purged_log_id()?
                .map_or(1, |purged| purged.index.saturating_add(1))
        };
        let (bound, _) = self.sm.applied_watermark()?;
        if bound < cursor || limit == 0 {
            return Ok(Vec::new());
        }
        // Scan raw log batches until `limit` deliverable commands are
        // collected or `bound` is reached so skipped Blank/Membership/Noop
        // entries never cause a premature empty page.
        let mut committed = Vec::new();
        while cursor <= bound && committed.len() < limit {
            let batch_size = (limit - committed.len()).max(16);
            let entries = match self.shared_log.read_entries_checked(
                cursor,
                cursor,
                bound.saturating_add(1),
                batch_size,
            )? {
                CheckedEntries::Entries(entries) => entries,
                CheckedEntries::PurgedGap { purged_index } => {
                    return Err(ConsensusError::LogPurgedGap {
                        after_index: cursor.saturating_sub(1),
                        purged_index,
                    });
                }
            };
            if entries.is_empty() {
                break;
            }
            for entry in entries {
                cursor = entry.log_id.index.saturating_add(1);
                if let openraft::EntryPayload::Normal(command) = entry.payload {
                    // Skip command-less normal entries (such as `ReplicatedCommand::Noop`).
                    let Some(envelope) = command.envelope() else {
                        continue;
                    };
                    committed.push(mongreldb_log::commit_log::CommittedEntry {
                        position: log_position_of(&entry.log_id),
                        commit_ts: command.commit_ts().unwrap_or(HlcTimestamp::ZERO),
                        envelope: envelope.clone(),
                    });
                    if committed.len() >= limit {
                        break;
                    }
                }
            }
        }
        Ok(committed)
    }

    /// The highest position the local state machine has applied.
    pub fn applied_position(&self) -> LogPosition {
        self.sm.applied_position()
    }

    /// Triggers a raft snapshot and waits until it covers the current applied
    /// position, then returns its framed bytes. Snapshot building is driven
    /// by the group's snapshot policy; this forces one (log compaction and
    /// follower catch-up, spec section 11.5).
    ///
    /// Uses a 10 s default wait (historical). Prefer
    /// [`Self::snapshot_with_timeout`] (or pass the caller's
    /// [`ExecutionControl`] deadline via that helper) when the caller has a
    /// tighter budget — review **N4**.
    pub async fn snapshot(&self) -> Result<ConsensusSnapshot, ConsensusError> {
        self.snapshot_with_timeout(Duration::from_secs(10)).await
    }

    /// Like [`Self::snapshot`], but the wait for the snapshot to cover the
    /// applied watermark is bounded by `timeout` (review **N4**).
    pub async fn snapshot_with_timeout(
        &self,
        timeout: Duration,
    ) -> Result<ConsensusSnapshot, ConsensusError> {
        self.ensure_open()?;
        let (applied_index, _) = self.sm.applied_watermark()?;
        if applied_index == 0 {
            // Nothing applied: build directly (raft has nothing to compact).
            let snap = self.sm.build_snapshot_now()?;
            return Ok(ConsensusSnapshot {
                position: snap
                    .meta
                    .last_log_id
                    .as_ref()
                    .map_or(LogPosition::ZERO, log_position_of),
                commit_ts: snap.commit_ts.unwrap_or(HlcTimestamp::ZERO),
                data: snap.framed,
            });
        }
        self.raft
            .trigger()
            .snapshot()
            .await
            .map_err(|e| ConsensusError::Raft(e.to_string()))?;
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(snap) = self.sm.current_snapshot()? {
                let covers = snap
                    .meta
                    .last_log_id
                    .as_ref()
                    .is_some_and(|log_id| log_id.index >= applied_index);
                if covers {
                    return Ok(ConsensusSnapshot {
                        position: snap
                            .meta
                            .last_log_id
                            .as_ref()
                            .map_or(LogPosition::ZERO, log_position_of),
                        commit_ts: snap.commit_ts.unwrap_or(HlcTimestamp::ZERO),
                        data: snap.framed,
                    });
                }
            }
            if Instant::now() >= deadline {
                return Err(ConsensusError::DeadlineExceeded);
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Replaces local applied state with a snapshot produced by
    /// [`ConsensusGroup::snapshot`] (never installed over live state without
    /// staging; spec section 11.5). The snapshot's embedded position and
    /// commit timestamp are validated against `snapshot` **before** mutating
    /// live state, installation is serialized against concurrent apply, and
    /// out-of-band installation into an already-initialized active raft group
    /// is refused so openraft's log/commit state cannot diverge from the state
    /// machine.
    pub fn install_snapshot(&self, snapshot: &ConsensusSnapshot) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        let mut lifecycle = self.lifecycle.lock().map_err(|_| {
            ConsensusError::Raft("consensus group lifecycle lock poisoned".to_owned())
        })?;
        match *lifecycle {
            GroupLifecycle::Closed => return Err(ConsensusError::Closed),
            GroupLifecycle::Active => {
                return Err(ConsensusError::InvalidRequest(
                    "cannot install local snapshot into an active initialized raft group; \
                     use raft replication or restore into an uninitialized node"
                        .to_owned(),
                ));
            }
            GroupLifecycle::LocallyRestored => {
                return Err(ConsensusError::InvalidRequest(
                    "local snapshot already installed on this handle; \
                     close and reopen the node from disk first"
                        .to_owned(),
                ));
            }
            GroupLifecycle::Uninitialized => {}
        }
        if self.closed.load(Ordering::Acquire) {
            *lifecycle = GroupLifecycle::Closed;
            return Err(ConsensusError::Closed);
        }
        let check_live_initialized = || -> Result<bool, ConsensusError> {
            let metrics_initialized = {
                let metrics_rx = self.raft.metrics();
                let metrics = metrics_rx.borrow_watched();
                metrics.current_term > 0
                    || metrics.membership_config.log_id().is_some()
                    || metrics.last_log_index.is_some()
            };
            Ok(metrics_initialized
                || self.shared_log.last_log_id()?.is_some()
                || self.shared_log.last_purged_log_id()?.is_some()
                || self.sm.has_membership()?
                || self.sm.applied_position() != LogPosition::ZERO)
        };
        if check_live_initialized()? {
            *lifecycle = GroupLifecycle::Active;
            return Err(ConsensusError::InvalidRequest(
                "cannot install local snapshot into an active initialized raft group; \
                 use raft replication or restore into an uninitialized node"
                    .to_owned(),
            ));
        }
        // Validate snapshot framing, position, and commit_ts BEFORE detaching
        // transport or sealing storage so malformed snapshots leave a fresh
        // node cleanly uninitialized.
        SharedStateMachine::validate_local_snapshot(
            &snapshot.data,
            snapshot.position,
            snapshot.commit_ts,
        )?;
        // Detach transport and atomically acquire exclusive restoration
        // ownership across BOTH `SharedStateMachine` (`apply_gate` +
        // `locally_restored`) AND `SharedLog` (`seal_if_empty`), excluding
        // already-dispatched pre-detach Raft RPCs. Once sealed, any subsequent
        // failure keeps transport detached and `LocallyRestored` fail-closed.
        self.transport.detach(self.config.node_id);
        match self.sm.install_local_snapshot_exclusively(
            &snapshot.data,
            snapshot.position,
            snapshot.commit_ts,
            &self.shared_log,
        ) {
            Ok(_) => {
                *lifecycle = GroupLifecycle::LocallyRestored;
                Ok(())
            }
            Err(LocalRestoreError::InvalidSnapshot(err)) => {
                if self.closed.load(Ordering::Acquire) {
                    *lifecycle = GroupLifecycle::Closed;
                    return Err(ConsensusError::Closed);
                }
                self.transport
                    .attach(self.config.node_id, self.raft.clone());
                Err(err.into())
            }
            Err(LocalRestoreError::AlreadyActive) => {
                if self.closed.load(Ordering::Acquire) {
                    *lifecycle = GroupLifecycle::Closed;
                    return Err(ConsensusError::Closed);
                }
                self.transport
                    .attach(self.config.node_id, self.raft.clone());
                *lifecycle = GroupLifecycle::Active;
                Err(ConsensusError::InvalidRequest(
                    "cannot install local snapshot into an active initialized raft group; \
                     use raft replication or restore into an uninitialized node"
                        .to_owned(),
                ))
            }
            Err(LocalRestoreError::FailedAfterSeal(err)) => {
                *lifecycle = GroupLifecycle::LocallyRestored;
                Err(err.into())
            }
        }
    }

    /// Adds a node as a learner and blocks until it is line-rate (spec
    /// section 11.6 step "add learner, catch up").
    ///
    /// A freshly established leader cannot append a membership entry until
    /// its blank log is committed. This waits that condition out.
    pub async fn add_learner(
        &self,
        node_id: RaftNodeId,
        node: BasicNode,
    ) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        let deadline = Instant::now() + MEMBERSHIP_COMMIT_WAIT;
        loop {
            let result = self.raft.add_learner(node_id, node.clone(), true).await;
            if self
                .accept_membership_write(result, deadline)
                .await?
                .is_some()
            {
                return Ok(());
            }
        }
    }

    /// Promotes a learner to voter through joint consensus (openraft's
    /// two-step `change_membership`).
    pub async fn promote(&self, node_id: RaftNodeId) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        let deadline = Instant::now() + MEMBERSHIP_COMMIT_WAIT;
        loop {
            let mut voters = BTreeSet::new();
            voters.insert(node_id);
            let result = self
                .raft
                .change_membership(ChangeMembers::AddVoterIds(voters), true)
                .await;
            if self
                .accept_membership_write(result, deadline)
                .await?
                .is_some()
            {
                return Ok(());
            }
        }
    }

    /// Removes a voter (or learner) through joint consensus; the node is not
    /// retained as a learner. Transfer leadership first when removing the
    /// leader (spec section 11.6).
    pub async fn remove(&self, node_id: RaftNodeId) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        let deadline = Instant::now() + MEMBERSHIP_COMMIT_WAIT;
        loop {
            let mut voters = BTreeSet::new();
            voters.insert(node_id);
            let result = self
                .raft
                .change_membership(ChangeMembers::RemoveVoters(voters), false)
                .await;
            if self
                .accept_membership_write(result, deadline)
                .await?
                .is_some()
            {
                return Ok(());
            }
        }
    }

    /// `Ok(Some)` when the membership write committed. `Ok(None)` when the
    /// leader has not yet committed a log of its own term and the caller
    /// should retry. Any other rejection is returned.
    async fn accept_membership_write<R>(
        &self,
        result: Result<R, RaftError<MongrelRaftConfig, ClientWriteError<MongrelRaftConfig>>>,
        deadline: Instant,
    ) -> Result<Option<R>, ConsensusError> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(RaftError::APIError(ClientWriteError::ChangeMembershipError(
                ChangeMembershipError::UncommittedLeaderLog(_),
            ))) => {
                if Instant::now() >= deadline {
                    return Err(ConsensusError::DeadlineExceeded);
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
                Ok(None)
            }
            Err(other) => Err(map_client_write_error(
                other,
                self.config.node_id,
                self.other_leader(),
            )),
        }
    }

    /// Current membership as seen by this node: `(voters, learners)`.
    pub fn members(&self) -> (Vec<RaftNodeId>, Vec<RaftNodeId>) {
        let metrics_rx = self.raft.metrics();
        let metrics = metrics_rx.borrow_watched();
        let membership = metrics.membership_config.membership();
        (
            membership.voter_ids().collect(),
            membership.non_write_voter_ids().collect(),
        )
    }

    /// Whether the group's committed membership is a joint (in-transition)
    /// config.
    pub fn is_joint_membership(&self) -> bool {
        let metrics_rx = self.raft.metrics();
        let metrics = metrics_rx.borrow_watched();
        metrics
            .membership_config
            .membership()
            .get_joint_config()
            .len()
            > 1
    }

    /// Waits until a committed membership exists and is uniform (no in-flight
    /// membership change). Membership changes are serialized — openraft
    /// rejects a second one while another is in flight, including the initial
    /// bootstrap change before it commits — so a caller racing an in-flight
    /// change must wait it out rather than retry immediately.
    pub async fn wait_uniform_membership(&self, timeout: Duration) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        let deadline = Instant::now() + timeout;
        loop {
            {
                let metrics_rx = self.raft.metrics();
                let metrics = metrics_rx.borrow_watched();
                let settled = metrics.membership_config.log_id().is_some()
                    && metrics
                        .membership_config
                        .membership()
                        .get_joint_config()
                        .len()
                        == 1;
                if settled {
                    return Ok(());
                }
            }
            if Instant::now() >= deadline {
                return Err(ConsensusError::DeadlineExceeded);
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    /// Best-effort leadership transfer to `target` (see module docs).
    pub async fn transfer_leader(
        &self,
        target: RaftNodeId,
        timeout: Duration,
    ) -> Result<(), ConsensusError> {
        self.ensure_open()?;
        let metrics = self.raft.metrics().borrow_watched().clone();
        if metrics.current_leader != Some(self.config.node_id) {
            return Err(ConsensusError::NotLeader {
                leader: metrics.current_leader,
            });
        }
        if target == self.config.node_id {
            return Ok(());
        }
        let (voters, _) = self.members();
        if !voters.contains(&target) {
            return Err(ConsensusError::InvalidRequest(format!(
                "transfer target {target} is not a voter"
            )));
        }
        // Stop renewing follower leases and keep this node from campaigning
        // during the handoff. A single forced election can lose while the old
        // lease is still live, so retry within the caller's one deadline.
        self.raft.runtime_config().heartbeat(false);
        self.raft.runtime_config().elect(false);
        let _runtime = LeadershipTransferRuntime(&self.raft);
        async {
            let deadline = Instant::now() + timeout;
            let attempt_timeout = self
                .config
                .election_timeout_max
                .saturating_mul(2)
                .max(Duration::from_millis(10));
            loop {
                self.transport.trigger_election(target).await?;
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(ConsensusError::DeadlineExceeded);
                }
                if self
                    .raft
                    .wait(Some(remaining.min(attempt_timeout)))
                    .current_leader(target, "leadership transfer")
                    .await
                    .is_ok()
                {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    return Err(ConsensusError::DeadlineExceeded);
                }
            }
        }
        .await
    }

    /// Leader id to put on a routed `NotLeader` when openraft omitted one.
    ///
    /// Openraft 0.10 builds `ForwardToLeader` from effective membership. A
    /// learner that already has a committed vote (metrics `current_leader`)
    /// but has not applied that membership yet gets an empty forward, so the
    /// gateway would have nowhere to retry. Metrics still name the leader.
    /// A hint of this node is a lease expiry, not a route, and stays unset.
    fn other_leader(&self) -> Option<RaftNodeId> {
        self.metrics()
            .current_leader
            .filter(|id| *id != self.config.node_id)
    }

    /// Observability metrics (spec section 14.4).
    pub fn metrics(&self) -> GroupMetrics {
        let metrics = self.raft.metrics().borrow_watched().clone();
        GroupMetrics {
            node_id: self.config.node_id,
            state: metrics.state,
            current_term: metrics.current_term,
            current_leader: metrics.current_leader,
            last_log_index: metrics.last_log_index,
            last_applied: metrics.last_applied.as_ref().map(log_position_of),
            snapshot: metrics.snapshot.as_ref().map(log_position_of),
            purged: metrics.purged.as_ref().map(log_position_of),
            // openraft 0.10 stores an absolute ack time and still fills this
            // derived field for callers that report milliseconds.
            #[allow(deprecated)]
            millis_since_quorum_ack: metrics.millis_since_quorum_ack,
        }
    }

    /// A watch receiver of openraft's raw metrics (event-driven waits in
    /// tests and the server wave).
    pub fn raw_metrics(
        &self,
    ) -> openraft::type_config::alias::WatchReceiverOf<
        MongrelRaftConfig,
        openraft::RaftMetrics<MongrelRaftConfig>,
    > {
        self.raft.metrics()
    }

    /// Graceful shutdown: fsyncs and stops storage, then stops the raft task.
    ///
    /// Concurrent or repeated callers await the single serialized shutdown
    /// completion and observe its exact recorded outcome (including any fsync
    /// failure) rather than returning early with a false `Ok(())`.
    pub async fn shutdown(&self) -> Result<(), ConsensusError> {
        self.closed.store(true, Ordering::Release);
        let mut outcome = self.shutdown_gate.lock().await;
        if let Some(finished) = outcome.as_ref() {
            return match finished {
                Ok(()) => Ok(()),
                Err(cached) => Err(cached.to_consensus_error()),
            };
        }
        // Serialize transition to Closed + transport detach + storage seal
        // against any concurrent local snapshot restoration so no restoration
        // error path can ever reattach a shutting-down Raft handle.
        let close_result = {
            let mut lifecycle = self.lifecycle.lock().map_err(|_| {
                ConsensusError::Raft("consensus group lifecycle lock poisoned".to_owned())
            })?;
            *lifecycle = GroupLifecycle::Closed;
            self.transport.detach(self.config.node_id);
            drop(lifecycle);
            self.shared_log.close()
        };
        let raft_result = self
            .raft
            .try_shutdown()
            .await
            .map_err(|e| ConsensusError::Raft(e.to_string()));
        let final_result = match (raft_result, close_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(err), _) => Err(err),
            (Ok(()), Err(err)) => Err(ConsensusError::from(err)),
        };
        *outcome = Some(
            final_result
                .as_ref()
                .map(|_| ())
                .map_err(CachedShutdownError::from_consensus_error),
        );
        final_result
    }

    /// Process-free crash simulation for durability tests: detaches and stops
    /// the raft task **without** the graceful storage close. Everything
    /// fsynced survives (the crash-durability contract); anything merely
    /// written may not.
    pub async fn crash(self) {
        self.transport.detach(self.config.node_id);
        let _ = self.raft.shutdown().await;
    }
}

fn remaining(control: &ExecutionControl) -> Option<Duration> {
    control
        .deadline
        .map(|deadline| deadline.saturating_duration_since(Instant::now()))
}

/// Poll interval for cooperative cancellation/deadline checks and the
/// snapshot-read apply wait (ExecutionControl has no async notification).
const BARRIER_POLL_INTERVAL: Duration = Duration::from_millis(5);

/// How long a membership change waits for the leader to commit a log entry
/// of its own term. Openraft 0.10 rejects the change until that blank log is
/// quorum-committed, which a freshly elected leader has not done yet.
const MEMBERSHIP_COMMIT_WAIT: Duration = Duration::from_secs(30);

/// Resolves when `control` fires (cancellation or deadline); pends forever
/// when neither is configured. Used to bound the LeaderDisk fsync race and
/// cooperative-cancellation waits.
async fn wait_control(control: &ExecutionControl) -> ConsensusError {
    if control.deadline.is_none() && control.cancellation.is_none() {
        return std::future::pending().await;
    }
    loop {
        if let Err(err) = control.check() {
            return match err {
                mongreldb_log::commit_log::LogError::Cancelled => ConsensusError::Cancelled,
                mongreldb_log::commit_log::LogError::DeadlineExceeded => {
                    ConsensusError::DeadlineExceeded
                }
                other => ConsensusError::Raft(other.to_string()),
            };
        }
        tokio::time::sleep(BARRIER_POLL_INTERVAL).await;
    }
}

/// Merges two optional timestamps by taking the maximum.
fn merge_max_ts(a: Option<HlcTimestamp>, b: Option<HlcTimestamp>) -> Option<HlcTimestamp> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, y) => x.or(y),
    }
}

/// Returns the smallest `(physical_micros, logical)` pair strictly greater
/// than `ts` regardless of node tiebreaker, or `None` if `ts` saturates `u64`.
fn next_hlc_components(ts: HlcTimestamp) -> Option<(u64, u32)> {
    if ts.logical < u32::MAX {
        Some((ts.physical_micros, ts.logical + 1))
    } else {
        ts.physical_micros.checked_add(1).map(|p| (p, 0))
    }
}

fn map_control_err(err: mongreldb_log::commit_log::LogError) -> ConsensusError {
    match err {
        mongreldb_log::commit_log::LogError::Cancelled => ConsensusError::Cancelled,
        mongreldb_log::commit_log::LogError::DeadlineExceeded => ConsensusError::DeadlineExceeded,
        other => ConsensusError::Raft(other.to_string()),
    }
}

/// Awaits `future` while respecting `control`'s deadline and cooperative
/// cancellation without polling when neither (or only a deadline) is set.
/// Checks `control` before **every** poll of `future` (including wakeups
/// following channel backpressure) so an expired deadline or fired
/// cancellation never initiates or completes a pending enqueue.
async fn await_with_control<F, T>(
    control: &ExecutionControl,
    future: F,
) -> Result<T, ConsensusError>
where
    F: std::future::IntoFuture<Output = T>,
{
    if let Err(err) = control.check() {
        return Err(map_control_err(err));
    }
    let future = future.into_future();
    tokio::pin!(future);
    let checked = std::future::poll_fn(|cx| {
        if let Err(err) = control.check() {
            return std::task::Poll::Ready(Err(map_control_err(err)));
        }
        std::future::Future::poll(future.as_mut(), cx).map(Ok)
    });
    if control.cancellation.is_some() {
        tokio::select! {
            biased;
            fired = wait_control(control) => Err(fired),
            output = checked => output,
        }
    } else if let Some(deadline) = remaining(control) {
        if deadline.is_zero() {
            return Err(ConsensusError::DeadlineExceeded);
        }
        match tokio::time::timeout(deadline, checked).await {
            Ok(result) => result,
            Err(_) => Err(ConsensusError::DeadlineExceeded),
        }
    } else {
        checked.await
    }
}

/// Maps a fatal raft-core failure (returned by `client_write_ff`).
fn map_fatal(err: Fatal<MongrelRaftConfig>) -> ConsensusError {
    match err {
        Fatal::Stopped => ConsensusError::Closed,
        other => ConsensusError::Raft(other.to_string()),
    }
}

/// Maps the raft core's client-write answer (the `ForwardToLeader` reply a
/// non-leader sends through the responder, spec section 11.7).
/// `known_other_leader` fills a hint openraft left empty; self-hints (such as
/// a stale-term conditional rejection after leadership bounced back to this
/// node) are filtered consistently with [`ConsensusGroup::other_leader`].
fn map_client_write_api_error(
    err: ClientWriteError<MongrelRaftConfig>,
    local_node_id: RaftNodeId,
    known_other_leader: Option<RaftNodeId>,
) -> ConsensusError {
    match err {
        ClientWriteError::ForwardToLeader(forward)
        | ClientWriteError::LogEntryDiscarded(forward) => ConsensusError::NotLeader {
            leader: forward
                .leader_id
                .filter(|id| *id != local_node_id)
                .or(known_other_leader),
        },
        ClientWriteError::PreconditionFailed(error) => {
            ConsensusError::InvalidRequest(error.to_string())
        }
        ClientWriteError::ChangeMembershipError(e) => match e {
            openraft::error::ChangeMembershipError::InProgress(_) => {
                ConsensusError::MembershipInProgress
            }
            other => ConsensusError::InvalidRequest(other.to_string()),
        },
    }
}

fn map_client_write_error(
    err: RaftError<MongrelRaftConfig, ClientWriteError<MongrelRaftConfig>>,
    local_node_id: RaftNodeId,
    known_other_leader: Option<RaftNodeId>,
) -> ConsensusError {
    match err {
        RaftError::APIError(api) => {
            map_client_write_api_error(api, local_node_id, known_other_leader)
        }
        RaftError::Fatal(Fatal::Stopped) => ConsensusError::Closed,
        other => ConsensusError::Raft(other.to_string()),
    }
}

fn map_check_is_leader_error(
    err: RaftError<MongrelRaftConfig, LinearizableReadError<MongrelRaftConfig>>,
    local_node_id: RaftNodeId,
    known_other_leader: Option<RaftNodeId>,
) -> ConsensusError {
    match err {
        RaftError::APIError(LinearizableReadError::ForwardToLeader(forward)) => {
            ConsensusError::NotLeader {
                leader: forward
                    .leader_id
                    .filter(|id| *id != local_node_id)
                    .or(known_other_leader),
            }
        }
        RaftError::APIError(LinearizableReadError::QuorumNotEnough(_)) => {
            ConsensusError::NotLeader { leader: None }
        }
        RaftError::Fatal(Fatal::Stopped) => ConsensusError::Closed,
        other => ConsensusError::Raft(other.to_string()),
    }
}
