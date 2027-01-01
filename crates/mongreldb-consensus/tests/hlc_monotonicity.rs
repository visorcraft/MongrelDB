//! Commit-timestamp monotonicity across leader failover, restart, and idle
//! periods (spec section 8.2; review findings M1 and m9).
//!
//! A new leader must never stamp a `commit_ts` at or below an
//! already-committed value, even when its wall clock trails the previous
//! leader's: the state machine observes every applied commit timestamp into
//! the shared group HLC clock, and the leader stamps
//! `next_after(max(local now, commit floor))` where the floor is the
//! persisted apply checkpoint plus the unapplied local log tail. The tests
//! below inject regressed wall clocks so the pre-fix behavior would produce
//! visibly smaller timestamps.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use mongreldb_consensus::error::ConsensusError;
use mongreldb_consensus::group::{ConsensusGroup, GroupConfig};
use mongreldb_consensus::identity::{CommandKind, MongrelRaft, MongrelRaftConfig, RaftNodeId};
use mongreldb_consensus::network::{
    AppendRpcError, InMemoryTransport, LinkPolicy, RaftTransport, SnapshotRpcError, TransportError,
    VoteRpcError,
};
use mongreldb_consensus::read::{ReadConsistency, ReadConsistencyError};
use mongreldb_consensus::state_machine::{
    AppliedCommand, ApplySink, InMemoryApplySink, StateMachineError,
};
use mongreldb_log::commit_log::{CommittedEntry, ExecutionControl, LogPosition};
use mongreldb_log::envelope::CommandEnvelope;
use mongreldb_types::hlc::{HlcTimestamp, WallClockSource};
use openraft::raft::{AppendEntriesRequest, AppendEntriesResponse, VoteRequest, VoteResponse};
use openraft::BasicNode;
use openraft_legacy::network_v1::{InstallSnapshotRequest, InstallSnapshotResponse};
use tempfile::TempDir;
use tokio::sync::Barrier;

const FAST: Duration = Duration::from_millis(5);
const LEADER_TIMEOUT: Duration = Duration::from_secs(10);
/// How far behind the system clock the injected regressed sources sit.
const CLOCK_REGRESSION: Duration = Duration::from_secs(3_600);
/// Skew bound wide enough to tolerate the injected regression (the fail-
/// closed skew path is `HlcClock`'s own tested behavior, not under test here).
const SKEW_BOUND: Duration = Duration::from_secs(7_200);

fn envelope(seq: u64) -> CommandEnvelope {
    let mut id = [0u8; 16];
    id[..8].copy_from_slice(&seq.to_le_bytes());
    CommandEnvelope::new(1, id, format!("cmd-{seq}").into_bytes())
}

fn system_micros() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock")
            .as_micros(),
    )
    .unwrap_or(u64::MAX)
}

/// A wall-clock source lagging the system clock by a fixed offset: the
/// pre-fix regression scenario (a new leader whose physical time trails the
/// previous leader's stamps).
fn lagging_clock(lag: Duration) -> WallClockSource {
    let lag_micros = u64::try_from(lag.as_micros()).unwrap_or(u64::MAX);
    Arc::new(move || system_micros().saturating_sub(lag_micros))
}

fn group_config(
    node: u64,
    dir: &std::path::Path,
    cluster: &str,
    time_source: Option<WallClockSource>,
) -> GroupConfig {
    let mut config = GroupConfig::new(cluster, node, dir.to_path_buf());
    config.heartbeat_interval = Duration::from_millis(50);
    config.election_timeout_min = Duration::from_millis(150);
    config.election_timeout_max = Duration::from_millis(300);
    config.install_snapshot_timeout = Duration::from_millis(1_000);
    config.hlc_max_skew = SKEW_BOUND;
    config.hlc_time_source = time_source;
    config
}

struct TestCluster {
    tmp: TempDir,
    transport: Arc<InMemoryTransport>,
    groups: BTreeMap<u64, Arc<ConsensusGroup<InMemoryTransport>>>,
    sinks: BTreeMap<u64, Arc<Mutex<InMemoryApplySink>>>,
}

impl TestCluster {
    fn new() -> Self {
        TestCluster {
            tmp: tempfile::tempdir().unwrap(),
            transport: Arc::new(InMemoryTransport::new()),
            groups: BTreeMap::new(),
            sinks: BTreeMap::new(),
        }
    }

    async fn start_node(&mut self, id: u64, time_source: Option<WallClockSource>) {
        let dir = self.tmp.path().join(format!("node-{id}"));
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let dyn_sink: Arc<Mutex<dyn ApplySink>> = sink.clone();
        let group = ConsensusGroup::create(
            group_config(id, &dir, "test-cluster", time_source),
            self.transport.clone(),
            dyn_sink,
        )
        .await
        .unwrap();
        self.groups.insert(id, Arc::new(group));
        self.sinks.insert(id, sink);
    }

    async fn bootstrapped(ids: &[u64], lagging: &[u64]) -> Self {
        let mut cluster = TestCluster::new();
        for &id in ids {
            let time_source = lagging
                .contains(&id)
                .then(|| lagging_clock(CLOCK_REGRESSION));
            cluster.start_node(id, time_source).await;
        }
        let members: BTreeMap<u64, BasicNode> = ids
            .iter()
            .map(|&id| (id, BasicNode::new(format!("node-{id}"))))
            .collect();
        cluster.groups[&ids[0]].bootstrap(members).await.unwrap();
        cluster
    }

    fn group(&self, id: u64) -> Arc<ConsensusGroup<InMemoryTransport>> {
        self.groups[&id].clone()
    }

    /// Waits until every listed node agrees on one leader; returns its id.
    async fn wait_consensus_leader(&self, among: &[u64]) -> u64 {
        let deadline = Instant::now() + LEADER_TIMEOUT;
        loop {
            let mut leaders = BTreeMap::new();
            for &id in among {
                if let Some(group) = self.groups.get(&id) {
                    if let Some(leader) = group.metrics().current_leader {
                        leaders.insert(id, leader);
                    }
                }
            }
            if leaders.len() == among.len()
                && leaders
                    .values()
                    .all(|l| *l == *leaders.values().next().unwrap())
            {
                return *leaders.values().next().unwrap();
            }
            assert!(
                Instant::now() < deadline,
                "no consensus leader among {among:?} (saw {leaders:?})"
            );
            tokio::time::sleep(FAST).await;
        }
    }

    /// Waits until the listed nodes agree on a leader other than `not`.
    async fn wait_new_leader(&self, among: &[u64], not: u64) -> u64 {
        let deadline = Instant::now() + LEADER_TIMEOUT;
        loop {
            let leader = self.wait_consensus_leader(among).await;
            if leader != not {
                return leader;
            }
            assert!(
                Instant::now() < deadline,
                "no new leader among {among:?} (still {not})"
            );
            tokio::time::sleep(FAST).await;
        }
    }

    async fn shutdown(self) {
        for group in self.groups.values() {
            let _ = group.shutdown().await;
        }
    }
}

fn deadline_control(ms: u64) -> ExecutionControl {
    ExecutionControl {
        deadline: Some(Instant::now() + Duration::from_millis(ms)),
        cancellation: None,
    }
}

/// Review M1: after a failover, the new leader's commit timestamps must
/// exceed the previous leader's last committed timestamp even though the new
/// leader's wall clock trails by an hour — and a Snapshot read at the old
/// committed timestamp completes on the new leader instead of hanging on a
/// regressed watermark.
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn commit_ts_stays_monotonic_across_leader_failover() {
    // Node 1 reads the system clock; nodes 2 and 3 lag it by an hour, so a
    // pre-fix leader on 2/3 would stamp visibly *below* node 1's stamps.
    let cluster = TestCluster::bootstrapped(&[1, 2, 3], &[2, 3]).await;
    let elected = cluster.wait_consensus_leader(&[1, 2, 3]).await;
    if elected != 1 {
        cluster
            .group(elected)
            .transfer_leader(1, LEADER_TIMEOUT)
            .await
            .unwrap();
        assert_eq!(cluster.wait_consensus_leader(&[1, 2, 3]).await, 1);
    }

    let mut last_ts = HlcTimestamp::ZERO;
    let mut last_index = 0;
    for seq in 1..=3u64 {
        let receipt = cluster
            .group(1)
            .propose(
                CommandKind::Transaction,
                envelope(seq),
                &ExecutionControl::default(),
            )
            .await
            .unwrap();
        assert!(
            receipt.commit_ts > last_ts,
            "same-leader stamps must be strictly monotonic"
        );
        last_ts = receipt.commit_ts;
        last_index = receipt.position.index;
    }

    // Kill the leader; the lagging-clock survivors elect a new one.
    cluster.group(1).shutdown().await.unwrap();
    let survivors = [2, 3];
    let new_leader = cluster.wait_new_leader(&survivors, 1).await;

    // The new leader applied the old leader's committed prefix, and a
    // Snapshot read at the old committed timestamp completes (no hang on a
    // regressed watermark) both before and after its first own commit.
    for &id in &survivors {
        cluster
            .group(id)
            .wait_applied_index(last_index, LEADER_TIMEOUT)
            .await
            .unwrap();
        let watermark = cluster
            .group(id)
            .consistent_read(
                &ReadConsistency::Snapshot { timestamp: last_ts },
                &deadline_control(10_000),
            )
            .await
            .unwrap();
        assert!(
            watermark
                .commit_ts
                .is_some_and(|applied| applied >= last_ts),
            "applied watermark {:?} regressed below {last_ts:?}",
            watermark.commit_ts
        );
    }

    let receipt = cluster
        .group(new_leader)
        .propose(
            CommandKind::Transaction,
            envelope(4),
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    assert!(
        receipt.commit_ts > last_ts,
        "new leader commit_ts {:?} must exceed the previous leader's last \
         committed {last_ts:?} despite the regressed wall clock",
        receipt.commit_ts
    );

    // The barrier stays satisfiable once the new commit lands.
    cluster
        .group(new_leader)
        .wait_applied_index(receipt.position.index, LEADER_TIMEOUT)
        .await
        .unwrap();
    let watermark = cluster
        .group(new_leader)
        .consistent_read(
            &ReadConsistency::Snapshot { timestamp: last_ts },
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    assert!(watermark
        .commit_ts
        .is_some_and(|applied| applied >= last_ts));

    cluster.shutdown().await;
}

/// Review M1, restart leg: the commit floor is the persisted apply
/// checkpoint, so a node restarted with a fresh HLC clock and a wall clock
/// an hour behind still stamps above everything it committed before.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn commit_ts_floor_survives_restart() {
    let mut cluster = TestCluster::new();
    cluster.start_node(1, None).await;
    cluster
        .group(1)
        .bootstrap(BTreeMap::from([(1, BasicNode::new("node-1"))]))
        .await
        .unwrap();
    cluster.group(1).wait_leader(LEADER_TIMEOUT).await.unwrap();

    let mut last_ts = HlcTimestamp::ZERO;
    for seq in 1..=2u64 {
        last_ts = cluster
            .group(1)
            .propose(
                CommandKind::Transaction,
                envelope(seq),
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
            .commit_ts;
    }

    // Process-free crash; everything fsynced (including the applied-record
    // checkpoint carrying the commit floor) survives.
    let group = cluster.group(1);
    let transport = cluster.transport.clone();
    let dir = cluster.tmp.path().join("node-1");
    drop(cluster.groups.remove(&1));
    let crashed = Arc::into_inner(group).expect("sole group owner");
    crashed.crash().await;

    // Reopen on the same directory with a fresh clock whose wall time lags
    // the pre-crash stamps by an hour.
    let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let dyn_sink: Arc<Mutex<dyn ApplySink>> = sink;
    let reopened = ConsensusGroup::create(
        group_config(
            1,
            &dir,
            "test-cluster",
            Some(lagging_clock(CLOCK_REGRESSION)),
        ),
        transport,
        dyn_sink,
    )
    .await
    .unwrap();
    reopened.wait_leader(LEADER_TIMEOUT).await.unwrap();

    let receipt = reopened
        .propose(
            CommandKind::Transaction,
            envelope(3),
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    assert!(
        receipt.commit_ts > last_ts,
        "restarted node's commit_ts {:?} must exceed the pre-crash \
         {last_ts:?} (persisted floor) despite the regressed wall clock",
        receipt.commit_ts
    );
    reopened.shutdown().await.unwrap();
}

/// The Snapshot barrier's timeout mapping: a timestamp no committed entry
/// will ever cover waits until the caller's deadline and surfaces
/// `ReadConsistencyError::DeadlineExceeded` (never an unbounded hang when a
/// deadline is set).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn snapshot_read_at_uncovered_ts_maps_to_deadline() {
    let cluster = TestCluster::bootstrapped(&[1], &[]).await;
    cluster.group(1).wait_leader(LEADER_TIMEOUT).await.unwrap();
    cluster
        .group(1)
        .propose(
            CommandKind::Transaction,
            envelope(1),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();

    let unreachable = HlcTimestamp {
        physical_micros: u64::MAX / 2,
        logical: 0,
        node_tiebreaker: 0,
    };
    let result = cluster
        .group(1)
        .consistent_read(
            &ReadConsistency::Snapshot {
                timestamp: unreachable,
            },
            &deadline_control(300),
        )
        .await;
    assert!(
        matches!(result, Err(ReadConsistencyError::DeadlineExceeded)),
        "uncoverable snapshot read must map to DeadlineExceeded, got {result:?}"
    );
    cluster.shutdown().await;
}

/// Review m9: bounded-staleness reads measure *known missing data*, not
/// time since the last write. An idle but caught-up cluster is fresh, and
/// a cluster with no writes at all is fresh too.
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn bounded_staleness_idle_cluster_is_fresh() {
    let cluster = TestCluster::bootstrapped(&[1, 2, 3], &[]).await;
    let leader = cluster.wait_consensus_leader(&[1, 2, 3]).await;
    let receipt = cluster
        .group(leader)
        .propose(
            CommandKind::Transaction,
            envelope(1),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();
    for &id in &[1, 2, 3] {
        cluster
            .group(id)
            .wait_applied_index(receipt.position.index, LEADER_TIMEOUT)
            .await
            .unwrap();
    }

    // Let the cluster go idle far beyond the staleness bound below.
    tokio::time::sleep(Duration::from_millis(250)).await;

    for &id in &[1, 2, 3] {
        let watermark = cluster
            .group(id)
            .consistent_read(
                &ReadConsistency::BoundedStaleness { max_lag_ms: 1 },
                &deadline_control(5_000),
            )
            .await
            .unwrap_or_else(|e| panic!("caught-up replica {id} must be fresh: {e}"));
        assert_eq!(watermark.position.index, receipt.position.index);
    }
    cluster.shutdown().await;

    // No writes at all: nothing is missing, so the read is fresh. (A fresh
    // leader appends and applies a blank entry first; wait for that.)
    let quiet = TestCluster::bootstrapped(&[1], &[]).await;
    quiet.group(1).wait_leader(LEADER_TIMEOUT).await.unwrap();
    let last = quiet.group(1).metrics().last_log_index.unwrap_or(0);
    quiet
        .group(1)
        .wait_applied_index(last, LEADER_TIMEOUT)
        .await
        .unwrap();
    let watermark = quiet
        .group(1)
        .consistent_read(
            &ReadConsistency::BoundedStaleness { max_lag_ms: 1 },
            &deadline_control(5_000),
        )
        .await
        .expect("a write-less cluster is fresh");
    assert_eq!(watermark.commit_ts, None);
    quiet.shutdown().await;
}

/// Asserts that every adjacent entry in `entries` has strictly increasing log
/// index AND strictly increasing `commit_ts` (zero same-term or cross-term
/// HLC inversions).
fn assert_strictly_monotonic_committed_log(entries: &[CommittedEntry], label: &str) {
    assert!(!entries.is_empty(), "{label}: expected non-empty log");
    for pair in entries.windows(2) {
        let prev = &pair[0];
        let next = &pair[1];
        assert!(
            next.position.index > prev.position.index,
            "{label}: log indices must strictly increase: {:?} -> {:?}",
            prev.position,
            next.position
        );
        assert!(
            next.commit_ts > prev.commit_ts,
            "{label}: HLC inversion in committed log order: \
             pos {:?} commit_ts {:?} >= pos {:?} commit_ts {:?}",
            prev.position,
            prev.commit_ts,
            next.position,
            next.commit_ts
        );
    }
}

/// Verifies that every node in `ids` has applied through `target_index` and
/// observed the exact same strictly monotonic committed log and apply stream.
async fn assert_cluster_log_consistency(
    cluster: &TestCluster,
    ids: &[u64],
    target_index: u64,
    expected_count: usize,
    label: &str,
) -> Vec<CommittedEntry> {
    let mut reference: Option<Vec<CommittedEntry>> = None;
    for &id in ids {
        cluster
            .group(id)
            .wait_applied_index(target_index, LEADER_TIMEOUT)
            .await
            .unwrap();
        let committed = cluster
            .group(id)
            .read_committed(LogPosition::ZERO, expected_count + 64)
            .unwrap();
        assert_eq!(
            committed.len(),
            expected_count,
            "{label}: node {id} committed entry count mismatch"
        );
        assert_strictly_monotonic_committed_log(&committed, &format!("{label} node-{id} log"));

        let applied = cluster.sinks[&id].lock().unwrap().applied();
        let mut seen_ids = BTreeSet::new();
        let expected_applied: Vec<(LogPosition, HlcTimestamp, [u8; 16])> = committed
            .iter()
            .filter(|entry| seen_ids.insert(entry.envelope.command_id))
            .map(|entry| (entry.position, entry.commit_ts, entry.envelope.command_id))
            .collect();
        let applied_ts: Vec<(LogPosition, HlcTimestamp, [u8; 16])> = applied
            .iter()
            .filter_map(|cmd| Some((cmd.position, cmd.commit_ts()?, cmd.command_id()?)))
            .collect();
        assert_eq!(
            applied_ts, expected_applied,
            "{label}: node {id} apply sink stream must match complete unique committed stream"
        );

        if let Some(ref expected) = reference {
            assert_eq!(committed.len(), expected.len());
            for (a, b) in expected.iter().zip(committed.iter()) {
                assert_eq!(a.position, b.position, "{label}: node {id} position drift");
                assert_eq!(
                    a.commit_ts, b.commit_ts,
                    "{label}: node {id} commit_ts drift"
                );
                assert_eq!(
                    a.envelope.command_id, b.envelope.command_id,
                    "{label}: node {id} command_id drift"
                );
            }
        } else {
            reference = Some(committed);
        }
    }
    reference.expect("at least one node")
}

/// Concurrent `c = 16..32` `ConsensusGroup::propose()` and
/// `propose_with_min_ts()` stress test verifying:
/// 1. **Deterministic pipelined concurrency**: with followers partitioned so
///    no quorum commit can finish, all 32 concurrent proposals still enter
///    the leader's Raft log simultaneously in flight BEFORE the partition heals
///    (proving the sequencer releases before quorum RTT with zero timing
///    flakiness).
/// 2. **Zero** HLC inversions along committed Raft log order (on leader and
///    all followers, with full apply-stream verification).
/// 3. Caller-supplied `min_commit_ts` floors are strictly respected, and
///    excessively skewed / saturated `min_commit_ts` fails closed without
///    poisoning the group clock.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_propose_hlc_strictly_monotonic_and_pipelined() {
    let mut cluster = TestCluster::new();
    for id in [1, 2, 3] {
        let dir = cluster.tmp.path().join(format!("node-{id}"));
        let mut cfg = group_config(id, &dir, "concurrent-hlc", None);
        cfg.hlc_max_skew = Duration::from_millis(500);
        // Slow election timeouts during the brief deterministic pipelining
        // partition so leadership stays stable while all 32 writes enter the
        // leader log before quorum acks resume.
        cfg.election_timeout_min = Duration::from_millis(1_500);
        cfg.election_timeout_max = Duration::from_millis(3_000);
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let dyn_sink: Arc<Mutex<dyn ApplySink>> = sink.clone();
        let group = ConsensusGroup::create(cfg, cluster.transport.clone(), dyn_sink)
            .await
            .unwrap();
        cluster.groups.insert(id, Arc::new(group));
        cluster.sinks.insert(id, sink);
    }
    let members: BTreeMap<u64, BasicNode> = [1, 2, 3]
        .iter()
        .map(|&id| (id, BasicNode::new(format!("node-{id}"))))
        .collect();
    cluster.group(1).bootstrap(members).await.unwrap();
    let leader_id = cluster.wait_consensus_leader(&[1, 2, 3]).await;
    let leader = cluster.group(leader_id);
    let followers: Vec<u64> = [1, 2, 3]
        .into_iter()
        .filter(|id| *id != leader_id)
        .collect();

    // Warm up the leader's blank entry before starting the deterministic
    // pipelining leg.
    let warmup = leader
        .propose(
            CommandKind::Transaction,
            envelope(0),
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    let start_log_index = warmup.position.index;

    // Part 1: Deterministic pipelining proof (no wall-clock threshold!).
    // Partition followers away so ZERO quorum commits can complete, then
    // launch 32 concurrent proposals. If `propose()` serialized on quorum RTT,
    // at most 1 entry could enter the leader's log. Pipelined enqueue lets all
    // 32 enter the leader's log while applied_position stays at start_log_index.
    cluster.transport.partition(&[leader_id], &followers);
    let wave_tasks = 32usize;
    let barrier = Arc::new(Barrier::new(wave_tasks));
    let mut handles = Vec::with_capacity(wave_tasks);
    for task_idx in 0..wave_tasks {
        let group = leader.clone();
        let barrier = barrier.clone();
        handles.push(tokio::spawn(async move {
            let seq = 1 + task_idx as u64;
            barrier.wait().await;
            if task_idx % 2 == 0 {
                group
                    .propose(
                        CommandKind::Transaction,
                        envelope(seq),
                        &deadline_control(10_000),
                    )
                    .await
                    .unwrap()
            } else {
                let min_ts = HlcTimestamp {
                    physical_micros: system_micros() + ((task_idx as u64 % 5) * 10_000),
                    logical: task_idx as u32,
                    node_tiebreaker: 99,
                };
                let receipt = group
                    .propose_with_min_ts(
                        CommandKind::Transaction,
                        envelope(seq),
                        min_ts,
                        &deadline_control(10_000),
                    )
                    .await
                    .unwrap();
                assert!(
                    receipt.commit_ts > min_ts,
                    "commit_ts {:?} must strictly exceed min_ts {:?}",
                    receipt.commit_ts,
                    min_ts
                );
                receipt
            }
        }));
    }

    // Wait until ALL 32 entries are appended into the leader's local log while
    // followers are still partitioned and zero wave entries have committed!
    let target_appended = start_log_index + wave_tasks as u64;
    let append_deadline = Instant::now() + Duration::from_secs(5);
    while leader.metrics().last_log_index.unwrap_or(0) < target_appended {
        assert!(
            Instant::now() < append_deadline,
            "expected all {wave_tasks} concurrent proposals to pipeline into leader log \
             before quorum ack (last_log_index={:?}, target={target_appended})",
            leader.metrics().last_log_index
        );
        tokio::time::sleep(FAST).await;
    }
    assert_eq!(
        leader.applied_position().index,
        start_log_index,
        "all 32 proposals must have entered the leader log before any wave quorum commit landed"
    );

    // Heal the partition (with a brief 15 ms link delay to also exercise
    // replicated WAN batch commit) and confirm every pipelined proposal commits.
    cluster.transport.heal();
    for &peer in &followers {
        cluster.transport.set_link(
            leader_id,
            peer,
            LinkPolicy {
                delay: Duration::from_millis(15),
                drop: false,
            },
        );
    }
    let mut max_index = 0u64;
    for handle in handles {
        let receipt = handle.await.unwrap();
        max_index = max_index.max(receipt.position.index);
    }
    cluster.transport.heal();

    // Part 2: Sustained c = 16 concurrent burst submitting 256 proposals
    // mixing plain proposes and varied read-timestamp floors (stale past,
    // current wall, and near-future within hlc_max_skew).
    let tasks = 16usize;
    let per_task = 16usize;
    let barrier = Arc::new(Barrier::new(tasks));
    let mut handles = Vec::with_capacity(tasks);
    for task_idx in 0..tasks {
        let group = leader.clone();
        let barrier = barrier.clone();
        handles.push(tokio::spawn(async move {
            let mut last_index = 0u64;
            barrier.wait().await;
            for step in 0..per_task {
                let seq = 1_000 + (task_idx * per_task + step) as u64;
                let receipt = match (task_idx + step) % 4 {
                    0 => group
                        .propose(
                            CommandKind::Transaction,
                            envelope(seq),
                            &deadline_control(15_000),
                        )
                        .await
                        .unwrap(),
                    1 => {
                        // Past read-timestamp floor (5 s old): must not trip skew.
                        let min_ts = HlcTimestamp {
                            physical_micros: system_micros().saturating_sub(5_000_000),
                            logical: 7,
                            node_tiebreaker: 42,
                        };
                        let r = group
                            .propose_with_min_ts(
                                CommandKind::Transaction,
                                envelope(seq),
                                min_ts,
                                &deadline_control(15_000),
                            )
                            .await
                            .unwrap();
                        assert!(r.commit_ts > min_ts);
                        r
                    }
                    2 => {
                        // Near-future floor within hlc_max_skew (20..100 ms ahead).
                        let ahead_us = (20 + ((task_idx * 7 + step * 3) as u64 % 80)) * 1_000;
                        let min_ts = HlcTimestamp {
                            physical_micros: system_micros() + ahead_us,
                            logical: step as u32,
                            node_tiebreaker: u32::MAX,
                        };
                        let r = group
                            .propose_with_min_ts(
                                CommandKind::Transaction,
                                envelope(seq),
                                min_ts,
                                &deadline_control(15_000),
                            )
                            .await
                            .unwrap();
                        assert!(r.commit_ts > min_ts);
                        r
                    }
                    _ => {
                        // Equal-wall floor with max tiebreaker forces logical bump.
                        let min_ts = HlcTimestamp {
                            physical_micros: system_micros(),
                            logical: 0,
                            node_tiebreaker: u32::MAX,
                        };
                        let r = group
                            .propose_with_min_ts(
                                CommandKind::Transaction,
                                envelope(seq),
                                min_ts,
                                &deadline_control(15_000),
                            )
                            .await
                            .unwrap();
                        assert!(r.commit_ts > min_ts);
                        r
                    }
                };
                last_index = last_index.max(receipt.position.index);
            }
            last_index
        }));
    }
    for handle in handles {
        max_index = max_index.max(handle.await.unwrap());
    }

    let total_expected = 1 + wave_tasks + tasks * per_task;
    let committed =
        assert_cluster_log_consistency(&cluster, &[1, 2, 3], max_index, total_expected, "quorum")
            .await;
    let last_committed_ts = committed.last().unwrap().commit_ts;

    // Part 3: Excessively skewed or saturated `min_commit_ts` fails closed
    // WITHOUT poisoning the group HLC clock for subsequent proposals.
    let too_far_ahead = HlcTimestamp {
        physical_micros: system_micros() + 10_000_000, // +10 s > 500 ms bound
        logical: 0,
        node_tiebreaker: 0,
    };
    let skew_err = leader
        .propose_with_min_ts(
            CommandKind::Transaction,
            envelope(99_001),
            too_far_ahead,
            &deadline_control(5_000),
        )
        .await
        .expect_err("min_commit_ts beyond hlc_max_skew must fail closed");
    assert!(
        matches!(skew_err, ConsensusError::Clock(_)),
        "expected ConsensusError::Clock, got {skew_err:?}"
    );
    let max_err = leader
        .propose_with_min_ts(
            CommandKind::Transaction,
            envelope(99_002),
            HlcTimestamp::MAX,
            &deadline_control(5_000),
        )
        .await
        .expect_err("saturated HlcTimestamp::MAX floor must fail closed");
    assert!(
        matches!(max_err, ConsensusError::Clock(_)),
        "expected ConsensusError::Clock, got {max_err:?}"
    );

    // Group clock stays healthy and strictly monotonic after rejected floors.
    let after_reject = leader
        .propose(
            CommandKind::Transaction,
            envelope(99_003),
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    assert!(after_reject.commit_ts > last_committed_ts);
    assert_cluster_log_consistency(
        &cluster,
        &[1, 2, 3],
        after_reject.position.index,
        total_expected + 1,
        "post-reject",
    )
    .await;

    cluster.shutdown().await;
}

/// Mixing concurrent `propose*` (Quorum) and `propose_leader_durable*`
/// (LeaderDisk) calls across 16 tasks shares the same sequencer, preserving
/// strict log-order HLC monotonicity across both durability paths.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_mixed_quorum_and_leader_disk_hlc_strictly_monotonic() {
    let cluster = TestCluster::bootstrapped(&[1, 2, 3], &[]).await;
    let leader_id = cluster.wait_consensus_leader(&[1, 2, 3]).await;
    let leader = cluster.group(leader_id);

    let tasks = 16usize;
    let per_task = 16usize;
    let barrier = Arc::new(Barrier::new(tasks));
    let mut handles = Vec::with_capacity(tasks);
    for task_idx in 0..tasks {
        let group = leader.clone();
        let barrier = barrier.clone();
        handles.push(tokio::spawn(async move {
            let mut receipts = Vec::with_capacity(per_task);
            barrier.wait().await;
            for step in 0..per_task {
                let seq = 1 + (task_idx * per_task + step) as u64;
                if task_idx < tasks / 2 {
                    let r = if step % 2 == 0 {
                        group
                            .propose(
                                CommandKind::Transaction,
                                envelope(seq),
                                &deadline_control(15_000),
                            )
                            .await
                            .unwrap()
                    } else {
                        let min_ts = HlcTimestamp {
                            physical_micros: system_micros() + ((step as u64 % 4) * 5_000),
                            logical: step as u32,
                            node_tiebreaker: 5,
                        };
                        let r = group
                            .propose_with_min_ts(
                                CommandKind::Transaction,
                                envelope(seq),
                                min_ts,
                                &deadline_control(15_000),
                            )
                            .await
                            .unwrap();
                        assert!(r.commit_ts > min_ts);
                        r
                    };
                    receipts.push((r.position, r.commit_ts, r.command_id.unwrap()));
                } else {
                    let r = if step % 2 == 0 {
                        group
                            .propose_leader_durable(
                                CommandKind::Transaction,
                                envelope(seq),
                                &deadline_control(15_000),
                            )
                            .await
                            .unwrap()
                    } else {
                        let min_ts = HlcTimestamp {
                            physical_micros: system_micros() + ((step as u64 % 4) * 5_000),
                            logical: step as u32,
                            node_tiebreaker: 6,
                        };
                        let r = group
                            .propose_leader_durable_with_min_ts(
                                CommandKind::Transaction,
                                envelope(seq),
                                min_ts,
                                &deadline_control(15_000),
                            )
                            .await
                            .unwrap();
                        assert!(r.commit_ts > min_ts);
                        r
                    };
                    receipts.push((r.position, r.commit_ts, r.command_id));
                }
            }
            receipts
        }));
    }

    let mut all_receipts = Vec::with_capacity(tasks * per_task);
    let mut max_index = 0u64;
    for handle in handles {
        for item in handle.await.unwrap() {
            max_index = max_index.max(item.0.index);
            all_receipts.push(item);
        }
    }

    let committed = assert_cluster_log_consistency(
        &cluster,
        &[1, 2, 3],
        max_index,
        tasks * per_task,
        "mixed-quorum-leader-disk",
    )
    .await;

    // Every Quorum and LeaderDisk receipt matches its exact committed entry.
    let by_index: BTreeMap<u64, &CommittedEntry> = committed
        .iter()
        .map(|entry| (entry.position.index, entry))
        .collect();
    for (pos, ts, cmd_id) in all_receipts {
        let entry = by_index
            .get(&pos.index)
            .expect("receipt position must appear in committed log");
        assert_eq!(entry.position, pos);
        assert_eq!(entry.commit_ts, ts);
        assert_eq!(entry.envelope.command_id, cmd_id);
    }

    cluster.shutdown().await;
}

/// Concurrent writes stay strictly monotonic across leader failovers and
/// leadership bounce (`1 -> 2 (lagging 1 hour) -> 1`) across all terms and
/// replicas.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_propose_across_leader_failover_and_re_election() {
    let cluster = TestCluster::bootstrapped(&[1, 2, 3], &[2, 3]).await;
    let elected = cluster.wait_consensus_leader(&[1, 2, 3]).await;
    if elected != 1 {
        cluster
            .group(elected)
            .transfer_leader(1, LEADER_TIMEOUT)
            .await
            .unwrap();
        assert_eq!(cluster.wait_consensus_leader(&[1, 2, 3]).await, 1);
    }

    async fn run_concurrent_wave(
        group: Arc<ConsensusGroup<InMemoryTransport>>,
        base_seq: u64,
        tasks: usize,
        per_task: usize,
    ) -> (u64, HlcTimestamp, HlcTimestamp) {
        let barrier = Arc::new(Barrier::new(tasks));
        let mut handles = Vec::with_capacity(tasks);
        for task_idx in 0..tasks {
            let group = group.clone();
            let barrier = barrier.clone();
            handles.push(tokio::spawn(async move {
                let mut local_max_index = 0u64;
                let mut local_min_ts = HlcTimestamp::MAX;
                let mut local_max_ts = HlcTimestamp::ZERO;
                barrier.wait().await;
                for step in 0..per_task {
                    let seq = base_seq + (task_idx * per_task + step) as u64;
                    let receipt = group
                        .propose(
                            CommandKind::Transaction,
                            envelope(seq),
                            &deadline_control(15_000),
                        )
                        .await
                        .unwrap();
                    local_max_index = local_max_index.max(receipt.position.index);
                    local_min_ts = local_min_ts.min(receipt.commit_ts);
                    local_max_ts = local_max_ts.max(receipt.commit_ts);
                }
                (local_max_index, local_min_ts, local_max_ts)
            }));
        }
        let mut max_index = 0u64;
        let mut min_ts = HlcTimestamp::MAX;
        let mut max_ts = HlcTimestamp::ZERO;
        for handle in handles {
            let (idx, lo, hi) = handle.await.unwrap();
            max_index = max_index.max(idx);
            min_ts = min_ts.min(lo);
            max_ts = max_ts.max(hi);
        }
        (max_index, min_ts, max_ts)
    }

    // Wave 1 on node 1 (real wall clock).
    let (idx1, _, max_ts1) = run_concurrent_wave(cluster.group(1), 1, 16, 8).await;

    // Transfer leadership to lagging node 2 (wall clock trails by 1 hour).
    cluster
        .group(1)
        .transfer_leader(2, LEADER_TIMEOUT)
        .await
        .unwrap();
    assert_eq!(cluster.wait_consensus_leader(&[1, 2, 3]).await, 2);

    // Wave 2 on lagging node 2: every timestamp must strictly exceed wave 1.
    let (idx2, min_ts2, max_ts2) = run_concurrent_wave(cluster.group(2), 1_000, 16, 8).await;
    assert!(
        min_ts2 > max_ts1,
        "lagging new leader min_ts {min_ts2:?} must exceed prior leader max_ts {max_ts1:?}"
    );
    assert!(idx2 > idx1);

    // Bounce leadership back to node 1 (term T -> T+1 -> T+2).
    cluster
        .group(2)
        .transfer_leader(1, LEADER_TIMEOUT)
        .await
        .unwrap();
    assert_eq!(cluster.wait_consensus_leader(&[1, 2, 3]).await, 1);

    // Wave 3 back on node 1: every timestamp must strictly exceed wave 2.
    let (idx3, min_ts3, _) = run_concurrent_wave(cluster.group(1), 2_000, 16, 4).await;
    assert!(
        min_ts3 > max_ts2,
        "re-elected leader min_ts {min_ts3:?} must exceed prior term max_ts {max_ts2:?}"
    );
    assert!(idx3 > idx2);

    // Verify zero same-term or cross-term inversions across all 320 entries
    // on every replica.
    let total = 16 * 8 + 16 * 8 + 16 * 4;
    let committed =
        assert_cluster_log_consistency(&cluster, &[1, 2, 3], idx3, total, "failover-bounce").await;
    let distinct_terms: BTreeSet<u64> = committed.iter().map(|e| e.position.term).collect();
    assert!(
        distinct_terms.len() >= 3,
        "expected commits across >= 3 terms, saw {distinct_terms:?}"
    );

    cluster.shutdown().await;
}

/// Concurrent idempotent retries (overlapping command IDs) plus snapshot and
/// crash/restart with a 1-hour regressed wall clock preserve both
/// apply-once idempotency and strict log-order HLC monotonicity.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn concurrent_idempotent_retries_and_snapshot_restart_hlc_monotonic() {
    let mut cluster = TestCluster::new();
    cluster.start_node(1, None).await;
    cluster
        .group(1)
        .bootstrap(BTreeMap::from([(1, BasicNode::new("node-1"))]))
        .await
        .unwrap();
    cluster.group(1).wait_leader(LEADER_TIMEOUT).await.unwrap();

    // 16 concurrent tasks proposing 128 commands over only 32 unique command
    // IDs (each command ID proposed 4 times concurrently).
    let tasks = 16usize;
    let per_task = 8usize;
    let unique_ids = 32u64;
    let barrier = Arc::new(Barrier::new(tasks));
    let mut handles = Vec::with_capacity(tasks);
    for task_idx in 0..tasks {
        let group = cluster.group(1);
        let barrier = barrier.clone();
        handles.push(tokio::spawn(async move {
            let mut dups = 0usize;
            let mut non_dups = 0usize;
            barrier.wait().await;
            for step in 0..per_task {
                let seq = 1 + ((task_idx * per_task + step) as u64 % unique_ids);
                let receipt = group
                    .propose(
                        CommandKind::Transaction,
                        envelope(seq),
                        &deadline_control(15_000),
                    )
                    .await
                    .unwrap();
                if receipt.response.duplicate {
                    dups += 1;
                } else {
                    non_dups += 1;
                }
            }
            (dups, non_dups)
        }));
    }
    let mut total_dups = 0usize;
    let mut total_non_dups = 0usize;
    for handle in handles {
        let (d, nd) = handle.await.unwrap();
        total_dups += d;
        total_non_dups += nd;
    }
    assert_eq!(total_non_dups, unique_ids as usize);
    assert_eq!(total_dups, tasks * per_task - unique_ids as usize);
    assert_eq!(
        cluster.sinks[&1].lock().unwrap().len(),
        unique_ids as usize,
        "ApplySink must dispatch each unique command_id exactly once"
    );

    let pre_committed = cluster
        .group(1)
        .read_committed(LogPosition::ZERO, 512)
        .unwrap();
    assert_eq!(pre_committed.len(), tasks * per_task);
    assert_strictly_monotonic_committed_log(&pre_committed, "pre-snapshot-idempotent");
    let last_pre_ts = pre_committed.last().unwrap().commit_ts;

    // Force a snapshot covering the concurrent idempotent wave.
    let snapshot = cluster.group(1).snapshot().await.unwrap();
    assert!(snapshot.position.index >= pre_committed.last().unwrap().position.index);
    assert!(snapshot.commit_ts > HlcTimestamp::ZERO);

    // Crash and reopen on the same directory with a 1-hour lagging wall clock.
    let group = cluster.group(1);
    let transport = cluster.transport.clone();
    let dir = cluster.tmp.path().join("node-1");
    drop(cluster.groups.remove(&1));
    let crashed = Arc::into_inner(group).expect("sole group owner");
    crashed.crash().await;

    let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let dyn_sink: Arc<Mutex<dyn ApplySink>> = sink.clone();
    let reopened = Arc::new(
        ConsensusGroup::create(
            group_config(
                1,
                &dir,
                "test-cluster",
                Some(lagging_clock(CLOCK_REGRESSION)),
            ),
            transport,
            dyn_sink,
        )
        .await
        .unwrap(),
    );
    reopened.wait_leader(LEADER_TIMEOUT).await.unwrap();

    // Verify the Snapshot barrier at the last pre-restart timestamp BEFORE
    // submitting any post-restart writes, proving the restored watermark
    // itself covers the trailing duplicate-retry entry.
    let pre_write_watermark = reopened
        .consistent_read(
            &ReadConsistency::Snapshot {
                timestamp: last_pre_ts,
            },
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(pre_write_watermark
        .commit_ts
        .is_some_and(|applied| applied >= last_pre_ts));

    // Concurrent wave after restart must strictly exceed EVERY pre-restart
    // committed timestamp (including trailing duplicate-retry entries).
    let post_tasks = 16usize;
    let post_per_task = 4usize;
    let barrier = Arc::new(Barrier::new(post_tasks));
    let mut handles = Vec::with_capacity(post_tasks);
    for task_idx in 0..post_tasks {
        let group = reopened.clone();
        let barrier = barrier.clone();
        handles.push(tokio::spawn(async move {
            let mut min_ts = HlcTimestamp::MAX;
            barrier.wait().await;
            for step in 0..post_per_task {
                let seq = 5_000 + (task_idx * post_per_task + step) as u64;
                let receipt = group
                    .propose(
                        CommandKind::Transaction,
                        envelope(seq),
                        &deadline_control(15_000),
                    )
                    .await
                    .unwrap();
                min_ts = min_ts.min(receipt.commit_ts);
            }
            min_ts
        }));
    }
    for handle in handles {
        let post_min = handle.await.unwrap();
        assert!(
            post_min > last_pre_ts,
            "post-restart commit_ts {post_min:?} must strictly exceed \
             last pre-restart commit_ts {last_pre_ts:?} despite 1h clock regression"
        );
    }

    // Snapshot barrier at the last pre-restart timestamp is immediately satisfied.
    let watermark = reopened
        .consistent_read(
            &ReadConsistency::Snapshot {
                timestamp: last_pre_ts,
            },
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(watermark
        .commit_ts
        .is_some_and(|applied| applied >= last_pre_ts));

    let full_committed = reopened.read_committed(LogPosition::ZERO, 1_024).unwrap();
    assert_eq!(
        full_committed.len(),
        tasks * per_task + post_tasks * post_per_task
    );
    assert_strictly_monotonic_committed_log(&full_committed, "full-post-restart");

    reopened.shutdown().await.unwrap();

    // Leg 2: Snapshot + full log purge (`max_in_snapshot_log_to_keep = 0`)
    // immediately after a trailing duplicate retry, then crash & reopen with a
    // 1-hour lagging wall clock. Because the log is purged on disk, only the
    // persisted AppliedRecord checkpoint preserves the trailing duplicate's
    // commit_ts floor.
    let tmp_purged = tempfile::tempdir().unwrap();
    let purged_transport = Arc::new(InMemoryTransport::new());
    let purged_dir = tmp_purged.path().join("node-1");
    let mut cfg = group_config(1, &purged_dir, "purged-dup-floor", None);
    cfg.max_in_snapshot_log_to_keep = 0;
    let sink_p = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let g = ConsensusGroup::create(cfg, purged_transport.clone(), sink_p)
        .await
        .unwrap();
    g.bootstrap(BTreeMap::from([(1, BasicNode::new("node-1"))]))
        .await
        .unwrap();
    g.wait_leader(LEADER_TIMEOUT).await.unwrap();
    let orig = g
        .propose(
            CommandKind::Transaction,
            envelope(777),
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    assert!(!orig.response.duplicate);
    let dup = g
        .propose(
            CommandKind::Transaction,
            envelope(777),
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    assert!(dup.response.duplicate);
    assert!(dup.commit_ts > orig.commit_ts);

    let snap = g.snapshot().await.unwrap();
    assert!(snap.position.index >= dup.position.index);
    assert!(snap.commit_ts >= dup.commit_ts);
    // Wait briefly for openraft's async log purge to complete through dup.index.
    let purge_deadline = Instant::now() + LEADER_TIMEOUT;
    while g
        .metrics()
        .purged
        .is_none_or(|p| p.index < dup.position.index)
    {
        assert!(
            Instant::now() < purge_deadline,
            "expected log purge through {:?}",
            dup.position
        );
        tokio::time::sleep(FAST).await;
    }
    g.crash().await;

    let mut reopen_cfg = group_config(
        1,
        &purged_dir,
        "purged-dup-floor",
        Some(lagging_clock(CLOCK_REGRESSION)),
    );
    reopen_cfg.max_in_snapshot_log_to_keep = 0;
    let sink_p2 = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let g2 = ConsensusGroup::create(reopen_cfg, purged_transport, sink_p2)
        .await
        .unwrap();
    g2.wait_leader(LEADER_TIMEOUT).await.unwrap();
    // Verify the Snapshot read barrier at the purged trailing duplicate's
    // timestamp succeeds IMMEDIATELY after reopen (BEFORE any new writes!).
    let pre_write_wm = g2
        .consistent_read(
            &ReadConsistency::Snapshot {
                timestamp: dup.commit_ts,
            },
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(pre_write_wm
        .commit_ts
        .is_some_and(|applied| applied >= dup.commit_ts));
    let post = g2
        .propose(
            CommandKind::Transaction,
            envelope(778),
            &deadline_control(10_000),
        )
        .await
        .unwrap();
    assert!(
        post.commit_ts > dup.commit_ts,
        "post-purge+restart commit_ts {:?} must strictly exceed purged trailing \
         duplicate's commit_ts {:?}",
        post.commit_ts,
        dup.commit_ts
    );
    g2.shutdown().await.unwrap();
}

/// Exact skew-boundary rollover, zero-skew, and physical-saturation checks
/// with a frozen wall clock (review H2 + C1):
/// - Rejecting `(W + S, u32::MAX - 1)` prevents a caller from pinning the clock
///   with zero logical headroom at the skew ceiling and wedging the next write.
/// - Rejecting `(W, u32::MAX - 1)` when `S == 0` enforces the same headroom.
/// - True `(u64::MAX, u32::MAX)` saturation fails closed cleanly without
///   poisoning normal operation when wall < u64::MAX.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn skew_boundary_rollover_and_physical_saturation_fail_closed() {
    let fixed_wall: u64 = 1_700_000_000_000_000;
    let wall_src: WallClockSource = Arc::new(move || fixed_wall);

    // Case A: max_skew = 500 ms with frozen wall.
    {
        let tmp = tempfile::tempdir().unwrap();
        let transport = Arc::new(InMemoryTransport::new());
        let mut cfg = group_config(
            1,
            &tmp.path().join("n1"),
            "skew-boundary",
            Some(wall_src.clone()),
        );
        cfg.hlc_max_skew = Duration::from_millis(500);
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let group = ConsensusGroup::create(cfg, transport, sink).await.unwrap();
        group
            .bootstrap(BTreeMap::from([(1, BasicNode::new("n1"))]))
            .await
            .unwrap();
        group.wait_leader(LEADER_TIMEOUT).await.unwrap();

        let boundary_phys = fixed_wall + 500_000;
        // Landing at `(W + S, u32::MAX)` leaves zero headroom -> rejected BEFORE
        // mutating `HlcClock`.
        let err = group
            .propose_with_min_ts(
                CommandKind::Transaction,
                envelope(1),
                HlcTimestamp {
                    physical_micros: boundary_phys,
                    logical: u32::MAX - 1,
                    node_tiebreaker: 99,
                },
                &deadline_control(5_000),
            )
            .await
            .expect_err("must reject min_commit_ts leaving zero logical headroom at skew boundary");
        assert!(matches!(err, ConsensusError::Clock(_)));

        // Rolling directly to `W + S + 1` -> rejected.
        let err2 = group
            .propose_with_min_ts(
                CommandKind::Transaction,
                envelope(2),
                HlcTimestamp {
                    physical_micros: boundary_phys,
                    logical: u32::MAX,
                    node_tiebreaker: 0,
                },
                &deadline_control(5_000),
            )
            .await
            .expect_err("must reject min_commit_ts rolling past skew boundary");
        assert!(matches!(err2, ConsensusError::Clock(_)));

        // Clock was NOT poisoned: boundary floor with ample logical headroom
        // succeeds, AND a subsequent ordinary write succeeds too!
        let ok1 = group
            .propose_with_min_ts(
                CommandKind::Transaction,
                envelope(3),
                HlcTimestamp {
                    physical_micros: boundary_phys,
                    logical: 0,
                    node_tiebreaker: 99,
                },
                &deadline_control(5_000),
            )
            .await
            .unwrap();
        assert_eq!(ok1.commit_ts.physical_micros, boundary_phys);
        assert_eq!(ok1.commit_ts.logical, 1);

        let ok2 = group
            .propose(
                CommandKind::Transaction,
                envelope(4),
                &deadline_control(5_000),
            )
            .await
            .unwrap();
        assert!(ok2.commit_ts > ok1.commit_ts);
        assert_eq!(ok2.commit_ts.physical_micros, boundary_phys);
        group.shutdown().await.unwrap();
    }

    // Case A2 (review H2): `MAX - 2` sequence followed by ordinary proposals
    // must reject rollover past `W + S` WITHOUT permanently poisoning `hlc`,
    // and recover automatically the moment wall time advances by 1 µs!
    {
        let wall_cell = Arc::new(AtomicU64::new(fixed_wall));
        let manual_wall: WallClockSource = {
            let wall_cell = wall_cell.clone();
            Arc::new(move || wall_cell.load(AtomicOrdering::Relaxed))
        };
        let tmp = tempfile::tempdir().unwrap();
        let transport = Arc::new(InMemoryTransport::new());
        let mut cfg = group_config(
            1,
            &tmp.path().join("n1"),
            "skew-max-minus-2",
            Some(manual_wall),
        );
        cfg.hlc_max_skew = Duration::from_millis(500);
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let group = ConsensusGroup::create(cfg, transport, sink).await.unwrap();
        group
            .bootstrap(BTreeMap::from([(1, BasicNode::new("n1"))]))
            .await
            .unwrap();
        group.wait_leader(LEADER_TIMEOUT).await.unwrap();

        let boundary_phys = fixed_wall + 500_000;
        let r1 = group
            .propose_with_min_ts(
                CommandKind::Transaction,
                envelope(30),
                HlcTimestamp {
                    physical_micros: boundary_phys,
                    logical: u32::MAX - 2,
                    node_tiebreaker: 99,
                },
                &deadline_control(5_000),
            )
            .await
            .unwrap();
        assert_eq!(r1.commit_ts.physical_micros, boundary_phys);
        assert_eq!(r1.commit_ts.logical, u32::MAX - 1);

        // Subsequent ordinary writes while wall is still frozen at `W`: once
        // logical reaches `u32::MAX`, the rollover to `W + S + 1` MUST fail
        // with `ConsensusError::Clock` WITHOUT permanently poisoning the clock.
        let mut hit_rollover_reject = false;
        let mut last_ok_ts = r1.commit_ts;
        for seq in 31..=33u64 {
            match group
                .propose(
                    CommandKind::Transaction,
                    envelope(seq),
                    &deadline_control(5_000),
                )
                .await
            {
                Ok(r) => {
                    assert!(r.commit_ts > last_ok_ts);
                    assert_eq!(r.commit_ts.physical_micros, boundary_phys);
                    last_ok_ts = r.commit_ts;
                }
                Err(ConsensusError::Clock(_)) => {
                    hit_rollover_reject = true;
                    break;
                }
                Err(other) => panic!("unexpected error during boundary rollover: {other:?}"),
            }
        }
        assert!(
            hit_rollover_reject,
            "rollover past W + S must be rejected while wall is frozen"
        );

        // Advance physical wall by 1 µs: clock was NOT permanently poisoned,
        // so the very next ordinary write succeeds immediately at `(W+S+1, 0)`!
        wall_cell.store(fixed_wall + 1, AtomicOrdering::Relaxed);
        let recovered = group
            .propose(
                CommandKind::Transaction,
                envelope(34),
                &deadline_control(5_000),
            )
            .await
            .unwrap();
        assert!(recovered.commit_ts > last_ok_ts);
        assert_eq!(recovered.commit_ts.physical_micros, boundary_phys + 1);
        assert_eq!(recovered.commit_ts.logical, 0);
        group.shutdown().await.unwrap();
    }

    // Case B: zero skew (`hlc_max_skew = Duration::ZERO`) with frozen wall.
    {
        let tmp = tempfile::tempdir().unwrap();
        let transport = Arc::new(InMemoryTransport::new());
        let mut cfg = group_config(1, &tmp.path().join("n1"), "zero-skew", Some(wall_src));
        cfg.hlc_max_skew = Duration::ZERO;
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let group = ConsensusGroup::create(cfg, transport, sink).await.unwrap();
        group
            .bootstrap(BTreeMap::from([(1, BasicNode::new("n1"))]))
            .await
            .unwrap();
        group.wait_leader(LEADER_TIMEOUT).await.unwrap();

        let err = group
            .propose_with_min_ts(
                CommandKind::Transaction,
                envelope(10),
                HlcTimestamp {
                    physical_micros: fixed_wall,
                    logical: u32::MAX - 1,
                    node_tiebreaker: 99,
                },
                &deadline_control(5_000),
            )
            .await
            .expect_err("zero-skew must reject floor leaving no rollover headroom");
        assert!(matches!(err, ConsensusError::Clock(_)));

        let ok = group
            .propose(
                CommandKind::Transaction,
                envelope(11),
                &deadline_control(5_000),
            )
            .await
            .unwrap();
        assert_eq!(ok.commit_ts.physical_micros, fixed_wall);
        group.shutdown().await.unwrap();
    }

    // Case C: true physical saturation (`wall = u64::MAX`, `min_ts = HlcTimestamp::MAX`).
    {
        let tmp = tempfile::tempdir().unwrap();
        let transport = Arc::new(InMemoryTransport::new());
        let max_wall: WallClockSource = Arc::new(|| u64::MAX);
        let mut cfg = group_config(1, &tmp.path().join("n1"), "max-sat", Some(max_wall));
        cfg.hlc_max_skew = Duration::ZERO;
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let group = ConsensusGroup::create(cfg, transport, sink).await.unwrap();
        group
            .bootstrap(BTreeMap::from([(1, BasicNode::new("n1"))]))
            .await
            .unwrap();
        group.wait_leader(LEADER_TIMEOUT).await.unwrap();

        let err = group
            .propose_with_min_ts(
                CommandKind::Transaction,
                envelope(20),
                HlcTimestamp::MAX,
                &deadline_control(5_000),
            )
            .await
            .expect_err("HlcTimestamp::MAX at wall=u64::MAX must fail on allocator saturation");
        assert!(matches!(err, ConsensusError::Clock(_)));
        group.shutdown().await.unwrap();
    }
}

/// Upgrade recovery fixture (review H1): simulates a legacy pre-patch
/// `raft/state/applied` checkpoint where index 2 was a duplicate retry with
/// `commit_ts = T2 > T1`, yet the legacy checkpoint only recorded `T1`.
/// Verifies the full durability lifecycle across upgrade:
/// 1. Upgrade repairs and persists `T2` into `AppliedRecord`.
/// 2. `ReadConsistency::Snapshot { timestamp: T2 }` succeeds BEFORE any writes.
/// 3. Snapshot + full log purge (`max_in_snapshot_log_to_keep = 0`).
/// 4. Second restart with a 1-hour regressed clock.
/// 5. `ReadConsistency::Snapshot { timestamp: T2 }` succeeds again BEFORE
///    writes, AND a new proposal stamps strictly above `T2`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn legacy_checkpoint_with_stale_duplicate_floor_recovers_from_retained_log() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("node-1");
    let transport = Arc::new(InMemoryTransport::new());
    let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let mut initial_cfg = group_config(1, &dir, "legacy-upgrade", None);
    // Keep log entries retained across the initial legacy snapshot so the
    // retained log frames exist on disk when simulating the pre-patch binary.
    initial_cfg.max_in_snapshot_log_to_keep = 500;
    let group = ConsensusGroup::create(initial_cfg, transport.clone(), sink)
        .await
        .unwrap();
    group
        .bootstrap(BTreeMap::from([(1, BasicNode::new("node-1"))]))
        .await
        .unwrap();
    group.wait_leader(LEADER_TIMEOUT).await.unwrap();

    let first = group
        .propose(
            CommandKind::Transaction,
            envelope(1),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    let dup = group
        .propose(
            CommandKind::Transaction,
            envelope(1),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(dup.response.duplicate);
    assert!(dup.commit_ts > first.commit_ts);
    // Keep the log retained on this first run so the legacy snapshot + log
    // frame both exist on disk when simulating the pre-patch binary state.
    let pre_snap = group.snapshot().await.unwrap();
    assert_eq!(pre_snap.position, dup.position);
    group.shutdown().await.unwrap();

    // Rewrite BOTH `raft/state/applied` AND the existing `CURRENT` snapshot
    // file to mimic a pre-patch binary where `last_applied` points at
    // `dup.position` while `last_applied_commit_ts` still holds `first.commit_ts`!
    let applied_path = dir.join("raft/state/applied");
    let raw = std::fs::read(&applied_path).unwrap();
    assert_eq!(&raw[..8], b"MRFT-AP1");
    let version = u32::from_le_bytes(raw[40..44].try_into().unwrap());
    let mut record: mongreldb_consensus::state_machine::AppliedRecord =
        bincode::deserialize(&raw[44..]).unwrap();
    assert_eq!(record.last_applied_commit_ts, Some(dup.commit_ts));
    record.last_applied_commit_ts = Some(first.commit_ts);
    let mut body = Vec::new();
    body.extend_from_slice(&version.to_le_bytes());
    body.extend_from_slice(&bincode::serialize(&record).unwrap());
    let hash = <sha2::Sha256 as sha2::Digest>::digest(&body);
    let mut framed = Vec::with_capacity(8 + 32 + body.len());
    framed.extend_from_slice(b"MRFT-AP1");
    framed.extend_from_slice(&hash);
    framed.extend_from_slice(&body);
    std::fs::write(&applied_path, framed).unwrap();

    // Helper to read and decode the on-disk `CURRENT` snapshot DIRECTLY
    // (without triggering `group.snapshot()`, which could mask a missed
    // startup repair!).
    #[derive(serde::Serialize, serde::Deserialize)]
    struct RawSmSnapshot {
        record: mongreldb_consensus::state_machine::AppliedRecord,
        membership: mongreldb_consensus::identity::RaftStoredMembership,
        sink_payload: Vec<u8>,
    }
    #[derive(serde::Serialize, serde::Deserialize)]
    struct RawCurrentSnapshot {
        last_log_id: Option<mongreldb_consensus::identity::RaftLogId>,
        last_membership: mongreldb_consensus::identity::RaftStoredMembership,
        snapshot_id: String,
    }
    let read_disk_current_snapshot = |snap_dir: &std::path::Path| -> (RawSmSnapshot, Vec<u8>) {
        let cur_raw = std::fs::read(snap_dir.join("CURRENT")).unwrap();
        assert_eq!(&cur_raw[..8], b"MRFT-SC1");
        let cur: RawCurrentSnapshot = bincode::deserialize(&cur_raw[44..]).unwrap();
        let snap_bytes =
            std::fs::read(snap_dir.join(format!("snap-{}.snap", cur.snapshot_id))).unwrap();
        assert_eq!(&snap_bytes[..8], b"MRFT-SN1");
        let decoded: RawSmSnapshot = bincode::deserialize(&snap_bytes[44..]).unwrap();
        (decoded, snap_bytes)
    };
    let rewrite_disk_snapshot_ts = |snap_dir: &std::path::Path, stale_ts: HlcTimestamp| {
        let cur_raw = std::fs::read(snap_dir.join("CURRENT")).unwrap();
        let cur: RawCurrentSnapshot = bincode::deserialize(&cur_raw[44..]).unwrap();
        let snap_file = snap_dir.join(format!("snap-{}.snap", cur.snapshot_id));
        let snap_raw = std::fs::read(&snap_file).unwrap();
        assert_eq!(&snap_raw[..8], b"MRFT-SN1");
        let snap_ver = u32::from_le_bytes(snap_raw[40..44].try_into().unwrap());
        let mut sm_snap: RawSmSnapshot = bincode::deserialize(&snap_raw[44..]).unwrap();
        sm_snap.record.last_applied_commit_ts = Some(stale_ts);
        let mut snap_body = Vec::new();
        snap_body.extend_from_slice(&snap_ver.to_le_bytes());
        snap_body.extend_from_slice(&bincode::serialize(&sm_snap).unwrap());
        let snap_hash = <sha2::Sha256 as sha2::Digest>::digest(&snap_body);
        let mut snap_framed = Vec::with_capacity(8 + 32 + snap_body.len());
        snap_framed.extend_from_slice(b"MRFT-SN1");
        snap_framed.extend_from_slice(&snap_hash);
        snap_framed.extend_from_slice(&snap_body);
        std::fs::write(&snap_file, snap_framed).unwrap();
    };

    // Also rewrite the existing snapshot on disk so its embedded
    // `AppliedRecord` carries stale `first.commit_ts` while keeping its
    // original `sink_payload` containing `envelope(1)`.
    let snap_dir = dir.join("raft/snapshot");
    let (pre_upgrade_snap, _) = read_disk_current_snapshot(&snap_dir);
    let expected_payload = pre_upgrade_snap.sink_payload.clone();
    rewrite_disk_snapshot_ts(&snap_dir, first.commit_ts);

    // Step 1: Upgrade open with a 1-hour regressed clock AND a brand-new empty
    // `InMemoryApplySink` must repair BOTH `AppliedRecord` AND on-disk
    // `CURRENT` snapshot WITHOUT overwriting `CURRENT`'s `sink_payload`!
    let sink2 = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let mut cfg2 = group_config(
        1,
        &dir,
        "legacy-upgrade",
        Some(lagging_clock(CLOCK_REGRESSION)),
    );
    cfg2.max_in_snapshot_log_to_keep = 0;
    let upgraded = ConsensusGroup::create(cfg2, transport.clone(), sink2)
        .await
        .unwrap();

    // Verify on-disk `CURRENT` DIRECTLY (BEFORE calling `upgraded.snapshot()`)
    // so we prove startup repair itself fixed `CURRENT` AND preserved the
    // exact original application payload!
    let (repaired_disk_snap, repaired_disk_bytes) = read_disk_current_snapshot(&snap_dir);
    assert_eq!(
        repaired_disk_snap.record.last_applied_commit_ts,
        Some(dup.commit_ts),
        "startup repair must rewrite stale CURRENT snapshot to dup.commit_ts"
    );
    assert_eq!(
        repaired_disk_snap.sink_payload, expected_payload,
        "Round-4 C1: startup repair MUST preserve existing snapshot sink_payload verbatim"
    );
    upgraded.wait_leader(LEADER_TIMEOUT).await.unwrap();

    // Step 2: Snapshot read at `dup.commit_ts` succeeds BEFORE any new write!
    let wm1 = upgraded
        .consistent_read(
            &ReadConsistency::Snapshot {
                timestamp: dup.commit_ts,
            },
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(wm1
        .commit_ts
        .is_some_and(|applied| applied >= dup.commit_ts));

    // Step 3: Install the startup-repaired on-disk snapshot directly into a
    // fresh replica: verify BOTH `dup.commit_ts` AND the original applied
    // command `envelope(1)` survive restoration!
    let disk_consensus_snap = mongreldb_consensus::group::ConsensusSnapshot {
        position: repaired_disk_snap.record.position(),
        commit_ts: dup.commit_ts,
        data: repaired_disk_bytes,
    };
    let tmp_replica = tempfile::tempdir().unwrap();
    let replica_dir = tmp_replica.path().join("r99");
    let replica_sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let replica_transport = Arc::new(InMemoryTransport::new());
    let replica = ConsensusGroup::create(
        group_config(
            99,
            &replica_dir,
            "legacy-upgrade-replica",
            Some(lagging_clock(CLOCK_REGRESSION)),
        ),
        replica_transport.clone(),
        replica_sink.clone(),
    )
    .await
    .unwrap();
    replica.install_snapshot(&disk_consensus_snap).unwrap();
    let restored_envelopes: Vec<CommandEnvelope> = replica_sink
        .lock()
        .unwrap()
        .applied()
        .into_iter()
        .filter_map(|cmd| cmd.envelope().cloned())
        .collect();
    assert_eq!(
        restored_envelopes,
        vec![envelope(1)],
        "restored replica MUST retain original application payload envelope(1)"
    );
    // Round-4 H2: calling `bootstrap()` on a `LocallyRestored` handle MUST
    // fail closed until closed and reopened from disk!
    let boot_after_restore = replica
        .bootstrap(BTreeMap::from([(99, BasicNode::new("r99"))]))
        .await
        .expect_err("bootstrap after local install_snapshot must fail closed");
    assert!(matches!(
        boot_after_restore,
        ConsensusError::InvalidRequest(_)
    ));
    replica.shutdown().await.unwrap();
    // Reopen restored replica from disk and verify Snapshot read at `dup.commit_ts`.
    let replica_reopened = ConsensusGroup::create(
        group_config(
            99,
            &replica_dir,
            "legacy-upgrade-replica",
            Some(lagging_clock(CLOCK_REGRESSION)),
        ),
        replica_transport,
        Arc::new(Mutex::new(InMemoryApplySink::new())),
    )
    .await
    .unwrap();
    let replica_wm = replica_reopened
        .consistent_read(
            &ReadConsistency::Snapshot {
                timestamp: dup.commit_ts,
            },
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(replica_wm
        .commit_ts
        .is_some_and(|applied| applied >= dup.commit_ts));
    replica_reopened.shutdown().await.unwrap();

    // Round-4 H1 crash-resumability check: shut down `upgraded`, rewrite ONLY
    // `CURRENT` snapshot back to stale `first.commit_ts` while leaving
    // `raft/state/applied` ALREADY at `dup.commit_ts` (simulating a crash
    // right between `persist_record()` and `CURRENT` replacement!). Reopen and
    // confirm startup repair STILL repairs `CURRENT` to `dup.commit_ts` while
    // preserving `expected_payload`!
    upgraded.shutdown().await.unwrap();
    rewrite_disk_snapshot_ts(&snap_dir, first.commit_ts);
    let sink_resume = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let mut cfg_resume = group_config(
        1,
        &dir,
        "legacy-upgrade",
        Some(lagging_clock(CLOCK_REGRESSION)),
    );
    cfg_resume.max_in_snapshot_log_to_keep = 0;
    let resumed = ConsensusGroup::create(cfg_resume, transport.clone(), sink_resume)
        .await
        .unwrap();
    let (resumed_disk_snap, _) = read_disk_current_snapshot(&snap_dir);
    assert_eq!(
        resumed_disk_snap.record.last_applied_commit_ts,
        Some(dup.commit_ts),
        "Round-4 H1: interrupted repair must resume and fix CURRENT even when AppliedRecord already has dup.commit_ts"
    );
    assert_eq!(
        resumed_disk_snap.sink_payload, expected_payload,
        "Round-4 C1+H1: resumed snapshot repair must preserve sink_payload"
    );
    resumed.wait_leader(LEADER_TIMEOUT).await.unwrap();
    let _ = resumed.snapshot().await.unwrap();
    let purge_deadline = Instant::now() + LEADER_TIMEOUT;
    while resumed
        .metrics()
        .purged
        .is_none_or(|p| p.index < dup.position.index)
    {
        assert!(
            Instant::now() < purge_deadline,
            "expected full log purge through {:?}",
            dup.position
        );
        tokio::time::sleep(FAST).await;
    }
    resumed.shutdown().await.unwrap();

    // Step 4: Second restart with a 1-hour regressed clock after full log purge.
    let sink3 = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let mut cfg3 = group_config(
        1,
        &dir,
        "legacy-upgrade",
        Some(lagging_clock(CLOCK_REGRESSION)),
    );
    cfg3.max_in_snapshot_log_to_keep = 0;
    let reopened = ConsensusGroup::create(cfg3, transport, sink3)
        .await
        .unwrap();
    reopened.wait_leader(LEADER_TIMEOUT).await.unwrap();

    // Step 5: Snapshot read at `dup.commit_ts` STILL succeeds before new writes,
    // AND the first post-purge write stamps strictly above `dup.commit_ts`.
    let wm2 = reopened
        .consistent_read(
            &ReadConsistency::Snapshot {
                timestamp: dup.commit_ts,
            },
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(wm2
        .commit_ts
        .is_some_and(|applied| applied >= dup.commit_ts));

    let next = reopened
        .propose(
            CommandKind::Transaction,
            envelope(2),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    assert!(
        next.commit_ts > dup.commit_ts,
        "post-upgrade+purge+restart commit_ts {:?} must strictly exceed {:?}",
        next.commit_ts,
        dup.commit_ts
    );
    reopened.shutdown().await.unwrap();
}

/// Review H5: an already-expired deadline or already-fired cancellation must
/// fail immediately WITHOUT enqueuing a write into the Raft log.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelled_or_expired_control_never_enqueues_write() {
    let cluster = TestCluster::bootstrapped(&[1], &[]).await;
    let group = cluster.group(1);
    group.wait_leader(LEADER_TIMEOUT).await.unwrap();
    let base = group
        .propose(
            CommandKind::Transaction,
            envelope(1),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    let base_index = base.position.index;

    let expired = ExecutionControl {
        deadline: Some(
            Instant::now()
                .checked_sub(Duration::from_millis(1))
                .unwrap_or_else(Instant::now),
        ),
        cancellation: None,
    };
    let err_exp = group
        .propose(CommandKind::Transaction, envelope(2), &expired)
        .await
        .expect_err("expired control must fail");
    assert!(matches!(err_exp, ConsensusError::DeadlineExceeded));

    let cancel = Arc::new(AtomicBool::new(true));
    let cancelled = ExecutionControl {
        deadline: Some(Instant::now() + Duration::from_secs(10)),
        cancellation: Some(cancel),
    };
    let err_can = group
        .propose(CommandKind::Transaction, envelope(3), &cancelled)
        .await
        .expect_err("cancelled control must fail");
    assert!(matches!(err_can, ConsensusError::Cancelled));

    let err_ld = group
        .propose_leader_durable(CommandKind::Transaction, envelope(4), &cancelled)
        .await
        .expect_err("cancelled LeaderDisk control must fail");
    assert!(matches!(err_ld, ConsensusError::Cancelled));

    // Confirm no stray entry was enqueued or committed.
    tokio::time::sleep(Duration::from_millis(30)).await;
    assert_eq!(group.metrics().last_log_index, Some(base_index));
    assert_eq!(
        group.read_committed(LogPosition::ZERO, 16).unwrap().len(),
        1
    );
    cluster.shutdown().await;
}

/// Review L1 + M4 + H3:
/// - Interleaving `propose_noop()` with Quorum and LeaderDisk writes never
///   panics `read_committed()` and preserves strict HLC monotonicity across
///   all stamped commands.
/// - `install_snapshot()` validates BOTH position and commit_ts BEFORE
///   mutating live state.
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn noop_interleaving_and_snapshot_validation_preserve_invariants() {
    let cluster = TestCluster::bootstrapped(&[1, 2, 3], &[]).await;
    let leader_id = cluster.wait_consensus_leader(&[1, 2, 3]).await;
    let leader = cluster.group(leader_id);

    let mut last_index = 0u64;
    for round in 0..8u64 {
        let q = leader
            .propose(
                CommandKind::Transaction,
                envelope(100 + round),
                &deadline_control(10_000),
            )
            .await
            .unwrap();
        let noop = leader
            .propose_noop(&deadline_control(10_000))
            .await
            .unwrap();
        assert_eq!(noop.command_id, None);
        let ld = leader
            .propose_leader_durable(
                CommandKind::Transaction,
                envelope(200 + round),
                &deadline_control(10_000),
            )
            .await
            .unwrap();
        last_index = last_index
            .max(q.position.index)
            .max(noop.position.index)
            .max(ld.position.index);
    }

    // read_committed skips Noop entries without panicking and returns all 16
    // stamped commands in strictly monotonic HLC order across all 3 replicas.
    let committed =
        assert_cluster_log_consistency(&cluster, &[1, 2, 3], last_index, 16, "noop-mixed").await;
    // Review L1: `limit = 1` starting immediately before a `Noop` followed by
    // a `Transaction` must skip the `Noop` and still return the next command
    // instead of returning a premature empty page!
    let page1 = leader.read_committed(committed[0].position, 1).unwrap();
    assert_eq!(page1.len(), 1);
    assert_eq!(page1[0].position, committed[1].position);
    assert_eq!(page1[0].envelope, committed[1].envelope);

    let snap = leader.snapshot().await.unwrap();
    assert_eq!(snap.commit_ts, committed.last().unwrap().commit_ts);

    // Review H3: out-of-band local `install_snapshot()` into an already
    // initialized active Raft group must fail closed — BOTH on a running
    // leader AND immediately after reopening an initialized node BEFORE
    // waiting for leadership or metrics publication!
    let live_err = leader
        .install_snapshot(&snap)
        .expect_err("live initialized group must refuse out-of-band local snapshot install");
    assert!(matches!(live_err, ConsensusError::InvalidRequest(_)));

    let reopen_tmp = tempfile::tempdir().unwrap();
    let reopen_dir = reopen_tmp.path().join("n1");
    let reopen_transport = Arc::new(InMemoryTransport::new());
    let g_init = ConsensusGroup::create(
        group_config(1, &reopen_dir, "reopen-guard", None),
        reopen_transport.clone(),
        Arc::new(Mutex::new(InMemoryApplySink::new())),
    )
    .await
    .unwrap();
    g_init
        .bootstrap(BTreeMap::from([(1, BasicNode::new("n1"))]))
        .await
        .unwrap();
    g_init.wait_leader(LEADER_TIMEOUT).await.unwrap();
    g_init
        .propose(
            CommandKind::Transaction,
            envelope(999),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    g_init.shutdown().await.unwrap();

    // Immediately reopen WITHOUT waiting for leadership or metrics:
    // durable-state `initialized` flag must refuse `install_snapshot()` at t=0!
    let g_reopened = ConsensusGroup::create(
        group_config(1, &reopen_dir, "reopen-guard", None),
        reopen_transport,
        Arc::new(Mutex::new(InMemoryApplySink::new())),
    )
    .await
    .unwrap();
    let immediate_err = g_reopened
        .install_snapshot(&snap)
        .expect_err("immediately reopened initialized group must refuse local snapshot install");
    assert!(matches!(immediate_err, ConsensusError::InvalidRequest(_)));
    g_reopened.shutdown().await.unwrap();

    // Pre-mutation validation: a mismatched `commit_ts` or `position` fails
    // before modifying live state on a fresh group.
    let tmp_fresh = tempfile::tempdir().unwrap();
    let fresh_sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let fresh = ConsensusGroup::create(
        group_config(9, &tmp_fresh.path().join("n9"), "snap-check", None),
        Arc::new(InMemoryTransport::new()),
        fresh_sink.clone(),
    )
    .await
    .unwrap();
    let mut bad_ts = snap.clone();
    bad_ts.commit_ts = HlcTimestamp::ZERO;
    assert!(fresh.install_snapshot(&bad_ts).is_err());
    assert_eq!(fresh.applied_position(), LogPosition::ZERO);
    assert!(fresh_sink.lock().unwrap().is_empty());

    let mut bad_pos = snap.clone();
    bad_pos.position.index += 1;
    assert!(fresh.install_snapshot(&bad_pos).is_err());
    assert_eq!(fresh.applied_position(), LogPosition::ZERO);
    assert!(fresh_sink.lock().unwrap().is_empty());

    // Valid snapshot installs cleanly (16 stamped commands + 8 Noops = 24
    // AppliedCommands recorded by InMemoryApplySink).
    fresh.install_snapshot(&snap).unwrap();
    assert_eq!(fresh.applied_position(), snap.position);
    let restored = fresh_sink.lock().unwrap().applied();
    assert_eq!(restored.len(), 24);
    assert_eq!(
        restored
            .iter()
            .filter(|cmd| cmd.envelope().is_some())
            .count(),
        16
    );
    // Round-4 H2: after local install_snapshot, BOTH `bootstrap()` AND a
    // second `install_snapshot()` AND `propose()` MUST fail closed on the same
    // handle!
    assert!(matches!(
        fresh
            .bootstrap(BTreeMap::from([(9, BasicNode::new("n9"))]))
            .await,
        Err(ConsensusError::InvalidRequest(_))
    ));
    assert!(matches!(
        fresh.install_snapshot(&snap),
        Err(ConsensusError::InvalidRequest(_))
    ));
    assert!(matches!(
        fresh
            .propose(
                CommandKind::Transaction,
                envelope(901),
                &deadline_control(5_000),
            )
            .await,
        Err(ConsensusError::InvalidRequest(_))
    ));

    // Round-4 M1: `read_committed()` boundary at exact equality
    // (`after.index == last_purged.index`) must succeed and return entries
    // starting at `purged + 1`, whereas `after.index < last_purged.index`
    // must return `LogPurgedGap`.
    let purge_tmp = tempfile::tempdir().unwrap();
    let mut purge_cfg = group_config(11, &purge_tmp.path().join("n11"), "purge-boundary", None);
    purge_cfg.max_in_snapshot_log_to_keep = 0;
    let purge_group = ConsensusGroup::create(
        purge_cfg,
        Arc::new(InMemoryTransport::new()),
        Arc::new(Mutex::new(InMemoryApplySink::new())),
    )
    .await
    .unwrap();
    purge_group
        .bootstrap(BTreeMap::from([(11, BasicNode::new("n11"))]))
        .await
        .unwrap();
    purge_group.wait_leader(LEADER_TIMEOUT).await.unwrap();
    let r1 = purge_group
        .propose(
            CommandKind::Transaction,
            envelope(701),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    let r2 = purge_group
        .propose(
            CommandKind::Transaction,
            envelope(702),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    let _ = purge_group.snapshot().await.unwrap();
    let purge_deadline = Instant::now() + LEADER_TIMEOUT;
    let purged_pos = loop {
        if let Some(p) = purge_group.metrics().purged {
            if p.index >= r2.position.index {
                break p;
            }
        }
        assert!(Instant::now() < purge_deadline, "expected purge through r2");
        tokio::time::sleep(FAST).await;
    };
    let r3 = purge_group
        .propose(
            CommandKind::Transaction,
            envelope(703),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    // Exact equality `after.index == purged_pos.index`: first unread is
    // `purged_pos.index + 1` (r3), which is intact -> MUST succeed!
    let at_boundary = purge_group.read_committed(purged_pos, 16).unwrap();
    assert_eq!(at_boundary.len(), 1);
    assert_eq!(at_boundary[0].position, r3.position);
    assert_eq!(at_boundary[0].envelope, envelope(703));
    // Strictly behind purge (`r1.position.index < purged_pos.index`): MUST
    // report `LogPurgedGap`.
    assert!(matches!(
        purge_group.read_committed(r1.position, 16),
        Err(ConsensusError::LogPurgedGap { .. })
    ));
    purge_group.shutdown().await.unwrap();

    fresh.shutdown().await.unwrap();
    cluster.shutdown().await;
}

/// Round-5 H1 regression: if local snapshot installation fails AFTER
/// `sink.install()` has already mutated application state (e.g., during
/// `advance_duplicate_watermark()`), the handle MUST remain isolated in
/// `LocallyRestored` with transport detached and MUST refuse `bootstrap()`
/// and `propose()` until recovery.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_local_restore_after_sink_install_stays_isolated_and_rejects_bootstrap() {
    struct FailWatermarkAfterInstallSink {
        inner: InMemoryApplySink,
        installed: bool,
    }

    impl ApplySink for FailWatermarkAfterInstallSink {
        fn apply(&mut self, command: &AppliedCommand) -> Result<(), StateMachineError> {
            self.inner.apply(command)
        }

        fn advance_duplicate_watermark(
            &mut self,
            _position: LogPosition,
            _commit_ts: Option<HlcTimestamp>,
        ) -> Result<(), StateMachineError> {
            Err(StateMachineError::Sink(
                "injected watermark advancement failure after sink.install".to_owned(),
            ))
        }

        fn snapshot(&self) -> Result<Vec<u8>, StateMachineError> {
            self.inner.snapshot()
        }

        fn install(&mut self, data: &[u8]) -> Result<(), StateMachineError> {
            self.inner.install(data)?;
            self.installed = true;
            Ok(())
        }
    }

    let cluster = TestCluster::bootstrapped(&[1], &[]).await;
    let leader = cluster.group(1);
    leader.wait_leader(LEADER_TIMEOUT).await.unwrap();
    leader
        .propose(
            CommandKind::Transaction,
            envelope(501),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    let snap = leader.snapshot().await.unwrap();

    let tmp_target = tempfile::tempdir().unwrap();
    let target_dir = tmp_target.path().join("n2");
    let sink = Arc::new(Mutex::new(FailWatermarkAfterInstallSink {
        inner: InMemoryApplySink::new(),
        installed: false,
    }));
    let target = ConsensusGroup::create(
        group_config(2, &target_dir, "h1-fail-restore", None),
        Arc::new(InMemoryTransport::new()),
        sink.clone() as Arc<Mutex<dyn ApplySink>>,
    )
    .await
    .unwrap();

    let err = target
        .install_snapshot(&snap)
        .expect_err("watermark failure after sink.install must fail install_snapshot");
    assert!(
        sink.lock().unwrap().installed,
        "test requires sink.install() to have mutated state before failing: {err:?}"
    );
    assert!(
        !sink.lock().unwrap().inner.is_empty(),
        "mutated sink payload must be present after sink.install()"
    );
    // Because the node was sealed before mutating operations began, BOTH
    // `bootstrap()` and `propose()` MUST fail closed with `InvalidRequest`!
    assert!(matches!(
        target
            .bootstrap(BTreeMap::from([(2, BasicNode::new("n2"))]))
            .await,
        Err(ConsensusError::InvalidRequest(_))
    ));
    assert!(matches!(
        target
            .propose(
                CommandKind::Transaction,
                envelope(502),
                &deadline_control(5_000),
            )
            .await,
        Err(ConsensusError::InvalidRequest(_))
    ));
    assert!(matches!(
        target.snapshot().await,
        Err(ConsensusError::InvalidRequest(_))
    ));
    target.shutdown().await.unwrap();

    // Round-6 H2: the durable `RESTORE_IN_PROGRESS` marker persists across
    // restart so reopening the failed target MUST fail closed instead of
    // reclassifying the partially restored directory as `Uninitialized`!
    let reopen_res = ConsensusGroup::create(
        group_config(2, &target_dir, "h1-fail-restore", None),
        Arc::new(InMemoryTransport::new()),
        Arc::new(Mutex::new(InMemoryApplySink::new())),
    )
    .await;
    assert!(
        matches!(
            reopen_res,
            Err(ConsensusError::StateMachine(StateMachineError::Corrupt(_)))
        ),
        "reopening a node whose local restore failed after sink.install must fail closed, got {:?}",
        reopen_res.err()
    );
    cluster.shutdown().await;
}

/// Round-5 H2 regression: an incoming Raft RPC that ALREADY cloned the target
/// `MongrelRaft` handle from transport BEFORE `install_snapshot()` detached
/// transport MUST be excluded by the atomic log + state-machine seal and MUST
/// NOT write hard state, append log entries, or mutate restored state!
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pre_detach_raft_rpc_clone_excluded_by_local_snapshot_restore() {
    struct CapturingTransport {
        inner: InMemoryTransport,
        captured: Mutex<BTreeMap<RaftNodeId, MongrelRaft>>,
    }

    impl CapturingTransport {
        fn new() -> Self {
            Self {
                inner: InMemoryTransport::new(),
                captured: Mutex::new(BTreeMap::new()),
            }
        }

        fn handle_of(&self, id: RaftNodeId) -> MongrelRaft {
            self.captured.lock().unwrap().get(&id).cloned().unwrap()
        }
    }

    impl RaftTransport for CapturingTransport {
        async fn append_entries(
            &self,
            from: RaftNodeId,
            target: RaftNodeId,
            rpc: AppendEntriesRequest<MongrelRaftConfig>,
        ) -> Result<AppendEntriesResponse<MongrelRaftConfig>, AppendRpcError> {
            self.inner.append_entries(from, target, rpc).await
        }

        async fn vote(
            &self,
            from: RaftNodeId,
            target: RaftNodeId,
            rpc: VoteRequest<MongrelRaftConfig>,
        ) -> Result<VoteResponse<MongrelRaftConfig>, VoteRpcError> {
            self.inner.vote(from, target, rpc).await
        }

        async fn install_snapshot(
            &self,
            from: RaftNodeId,
            target: RaftNodeId,
            rpc: InstallSnapshotRequest<MongrelRaftConfig>,
        ) -> Result<InstallSnapshotResponse<MongrelRaftConfig>, SnapshotRpcError> {
            self.inner.install_snapshot(from, target, rpc).await
        }

        fn attach(&self, node_id: RaftNodeId, raft: MongrelRaft) {
            self.captured.lock().unwrap().insert(node_id, raft.clone());
            self.inner.attach(node_id, raft);
        }

        fn detach(&self, node_id: RaftNodeId) {
            self.inner.detach(node_id);
        }

        async fn trigger_election(&self, target: RaftNodeId) -> Result<(), TransportError> {
            self.inner.trigger_election(target).await
        }
    }

    let cluster = TestCluster::bootstrapped(&[1], &[]).await;
    let leader = cluster.group(1);
    leader.wait_leader(LEADER_TIMEOUT).await.unwrap();
    leader
        .propose(
            CommandKind::Transaction,
            envelope(601),
            &deadline_control(5_000),
        )
        .await
        .unwrap();
    let snap = leader.snapshot().await.unwrap();

    let count_segments = |dir: &std::path::Path| -> usize {
        std::fs::read_dir(dir.join("raft").join("log"))
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(|n| n.starts_with("seg-") && n.ends_with(".seg"))
            })
            .count()
    };

    // Target A: independently exercise pre-detach `VoteRequest` rejection.
    let tmp_a = tempfile::tempdir().unwrap();
    let dir_a = tmp_a.path().join("n2");
    let cap_a = Arc::new(CapturingTransport::new());
    let sink_a = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let target_a = ConsensusGroup::create(
        group_config(2, &dir_a, "h2-pre-detach-vote", None),
        cap_a.clone(),
        sink_a.clone(),
    )
    .await
    .unwrap();
    let pre_detach_vote_raft = cap_a.handle_of(2);
    target_a.install_snapshot(&snap).unwrap();
    let restored_a = sink_a.lock().unwrap().applied().len();
    assert_eq!(target_a.applied_position(), snap.position);
    assert!(
        !dir_a
            .join("raft")
            .join("snapshot")
            .join("RESTORE_IN_PROGRESS")
            .exists(),
        "successful restore must clear RESTORE_IN_PROGRESS marker"
    );

    let vote_res = pre_detach_vote_raft
        .vote(VoteRequest::new(openraft::Vote::new(5, 1), None))
        .await;
    assert!(
        vote_res.is_err(),
        "pre-detach vote RPC must be rejected by sealed storage: {vote_res:?}"
    );
    assert!(!dir_a.join("raft").join("hard-state").exists());
    assert_eq!(count_segments(&dir_a), 0);
    assert_eq!(target_a.applied_position(), snap.position);
    assert_eq!(sink_a.lock().unwrap().applied().len(), restored_a);
    target_a.shutdown().await.unwrap();

    // Target B (Round-6 L1): independently exercise pre-detach committed-leader
    // `AppendEntriesRequest` carrying a REAL log entry on a fresh target whose
    // Raft core has NOT been stopped by any prior vote error.
    let tmp_b = tempfile::tempdir().unwrap();
    let dir_b = tmp_b.path().join("n3");
    let cap_b = Arc::new(CapturingTransport::new());
    let sink_b = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let target_b = ConsensusGroup::create(
        group_config(3, &dir_b, "h2-pre-detach-append", None),
        cap_b.clone(),
        sink_b.clone(),
    )
    .await
    .unwrap();
    let pre_detach_append_raft = cap_b.handle_of(3);
    target_b.install_snapshot(&snap).unwrap();
    let restored_b = sink_b.lock().unwrap().applied().len();
    assert_eq!(target_b.applied_position(), snap.position);

    let real_entry = mongreldb_consensus::identity::RaftLogEntry {
        log_id: openraft::LogId::new(
            openraft::impls::leader_id_adv::LeaderId {
                term: 5,
                node_id: 1,
            },
            0,
        ),
        payload: openraft::EntryPayload::Normal(
            mongreldb_consensus::identity::ReplicatedCommand::new(
                CommandKind::Transaction,
                envelope(602),
                HlcTimestamp {
                    physical_micros: 9_999_999,
                    logical: 0,
                    node_tiebreaker: 1,
                },
            ),
        ),
    };
    let append_res = pre_detach_append_raft
        .append_entries(AppendEntriesRequest {
            vote: openraft::Vote::new_committed(5, 1),
            prev_log_id: None,
            entries: vec![real_entry],
            leader_commit: None,
        })
        .await;
    assert!(
        append_res.is_err(),
        "pre-detach append_entries with real entry must be rejected by sealed storage: {append_res:?}"
    );
    assert!(
        !dir_b.join("raft").join("hard-state").exists(),
        "sealed node must not persist hard-state from pre-detach append_entries"
    );
    assert_eq!(
        count_segments(&dir_b),
        0,
        "sealed node must not create any log segment from pre-detach append_entries"
    );
    assert_eq!(target_b.applied_position(), snap.position);
    assert_eq!(sink_b.lock().unwrap().applied().len(), restored_b);

    target_b.shutdown().await.unwrap();
    cluster.shutdown().await;
}
