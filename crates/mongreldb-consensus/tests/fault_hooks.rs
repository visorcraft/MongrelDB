//! Fault-injection coverage (FND-006) for the consensus adapter.
//!
//! The `mongreldb_fault` registry is process-global, so these tests live in
//! their own integration-test binary: no other test process can arm or clear
//! hooks underneath them. Both scenarios run in one test function so they
//! cannot interleave within this binary either.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use mongreldb_consensus::error::ConsensusError;
use mongreldb_consensus::group::{ConsensusGroup, GroupConfig};
use mongreldb_consensus::identity::{CommandKind, MongrelRaft, MongrelRaftConfig, RaftNodeId};
use mongreldb_consensus::network::{
    AppendRpcError, InMemoryTransport, RaftTransport, SnapshotRpcError, TransportError,
    VoteRpcError,
};
use mongreldb_consensus::state_machine::{ApplySink, InMemoryApplySink};
use mongreldb_consensus::storage::StoreError;
use mongreldb_fault::{Action, BarrierAction, ScopedGuard};
use mongreldb_log::commit_log::{ExecutionControl, LogPosition};
use mongreldb_log::envelope::CommandEnvelope;
use mongreldb_types::hlc::{HlcTimestamp, WallClockSource};
use openraft::raft::{AppendEntriesRequest, AppendEntriesResponse, VoteRequest, VoteResponse};
use openraft::BasicNode;
use openraft_legacy::network_v1::{InstallSnapshotRequest, InstallSnapshotResponse};

/// Wraps `InMemoryTransport` and captures each attached `MongrelRaft` handle
/// so fault-hook tests can send direct Raft RPCs (e.g. `vote`) to exercise
/// concurrent hard-state writes against background flushes.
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

    fn captured_handle(&self, node_id: RaftNodeId) -> MongrelRaft {
        self.captured
            .lock()
            .unwrap()
            .get(&node_id)
            .cloned()
            .expect("captured handle")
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

/// Deterministic pause gate for `Action::Callback` hooks: blocks the firing
/// thread inside the hook until the test observes arrival and releases it.
struct PauseGate {
    state: Mutex<(bool, bool)>, // (entered, released)
    cv: Condvar,
}

struct PauseGateGuard(Arc<PauseGate>);

impl Drop for PauseGateGuard {
    fn drop(&mut self) {
        self.0.release();
    }
}

impl PauseGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new((false, false)),
            cv: Condvar::new(),
        })
    }

    fn guard(self: &Arc<Self>) -> PauseGateGuard {
        PauseGateGuard(self.clone())
    }

    fn action(self: &Arc<Self>) -> Action {
        let gate = self.clone();
        Action::Callback(Arc::new(move |_| {
            let mut s = gate.state.lock().unwrap_or_else(|e| e.into_inner());
            s.0 = true;
            gate.cv.notify_all();
            let deadline = Instant::now() + Duration::from_secs(30);
            while !s.1 {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (guard, _) = gate
                    .cv
                    .wait_timeout(s, rem)
                    .unwrap_or_else(|e| e.into_inner());
                s = guard;
            }
        }))
    }

    fn wait_entered(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while !s.0 {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                // Drop the mutex guard BEFORE panicking so unwinding never
                // poisons `self.state` and `PauseGateGuard::drop()` cannot
                // double-panic.
                drop(s);
                panic!("timed out waiting for hook arrival");
            }
            let (guard, _) = self
                .cv
                .wait_timeout(s, rem)
                .unwrap_or_else(|e| e.into_inner());
            s = guard;
        }
    }

    fn release(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.1 = true;
        self.cv.notify_all();
    }
}

fn group_config(node: u64, dir: &std::path::Path) -> GroupConfig {
    let mut config = GroupConfig::new("fault-hooks", node, dir.to_path_buf());
    config.heartbeat_interval = Duration::from_millis(50);
    config.election_timeout_min = Duration::from_millis(150);
    config.election_timeout_max = Duration::from_millis(300);
    config
}

fn envelope(seq: u64) -> CommandEnvelope {
    let mut id = [0u8; 16];
    id[..8].copy_from_slice(&seq.to_le_bytes());
    CommandEnvelope::new(1, id, format!("cmd-{seq}").into_bytes())
}

async fn start(
    tmp: &tempfile::TempDir,
    transport: Arc<InMemoryTransport>,
    id: u64,
) -> (
    Arc<ConsensusGroup<InMemoryTransport>>,
    Arc<Mutex<InMemoryApplySink>>,
) {
    let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
    let dyn_sink: Arc<Mutex<dyn ApplySink>> = sink.clone();
    let group = ConsensusGroup::create(
        group_config(id, &tmp.path().join(format!("node-{id}"))),
        transport,
        dyn_sink,
    )
    .await
    .unwrap();
    (Arc::new(group), sink)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn injected_faults_surface_and_recover() {
    let tmp = tempfile::tempdir().unwrap();
    let transport = Arc::new(InMemoryTransport::new());

    // (a) A storage fault at the append boundary fails the proposal. openraft
    // treats storage errors as fatal to the raft core, so this node is done;
    // the point is that the injected failure surfaces, is counted, and the
    // group shuts down cleanly instead of corrupting state.
    let (group, _sink) = start(&tmp, transport.clone(), 1).await;
    group
        .bootstrap(BTreeMap::from([(1, BasicNode::new("node-1"))]))
        .await
        .unwrap();
    group.wait_leader(Duration::from_secs(10)).await.unwrap();
    // Exercise the append path once so the leader's blank entry is durable
    // before the hook is armed (the firing below is then deterministically
    // the proposal's own append).
    group
        .propose(
            CommandKind::Transaction,
            envelope(0),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();
    {
        let _guard = ScopedGuard::limited("raft.log.append.before", Action::Fail, 1);
        let result = group
            .propose(
                CommandKind::Transaction,
                envelope(1),
                &ExecutionControl::default(),
            )
            .await;
        assert!(
            matches!(result, Err(ConsensusError::Raft(_))),
            "injected storage fault must surface as ConsensusError::Raft, got {result:?}"
        );
        assert!(mongreldb_fault::hits("raft.log.append.before") >= 1);
    }
    group.shutdown().await.unwrap();

    // (b) A network fault on the vote path is retryable: with a bounded
    // firing budget the election fails twice, then succeeds once the hook
    // passes through.
    let (n1, _s1) = start(&tmp, transport.clone(), 2).await;
    let (n2, _s2) = start(&tmp, transport.clone(), 3).await;
    let members = BTreeMap::from([(2, BasicNode::new("node-2")), (3, BasicNode::new("node-3"))]);
    {
        let _guard = ScopedGuard::limited("raft.net.vote.before", Action::Fail, 2);
        n1.bootstrap(members.clone()).await.unwrap();
        n2.bootstrap(members).await.unwrap();
        let leader = n1.wait_leader(Duration::from_secs(10)).await.unwrap();
        assert!(leader == 2 || leader == 3);
        // Two firings consumed the budget; later evaluations pass through and
        // still count as hits, so assert the floor only.
        assert!(mongreldb_fault::hits("raft.net.vote.before") >= 2);
        let mut leader_group = if leader == 2 { &n1 } else { &n2 };
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            match leader_group
                .propose(
                    CommandKind::Transaction,
                    envelope(7),
                    &ExecutionControl::default(),
                )
                .await
            {
                Ok(_) => break,
                Err(ConsensusError::NotLeader { .. }) if std::time::Instant::now() < deadline => {
                    let leader = n1.wait_leader(Duration::from_secs(10)).await.unwrap();
                    leader_group = if leader == 2 { &n1 } else { &n2 };
                }
                Err(error) => panic!("proposal after recovered election failed: {error:?}"),
            }
        }
    }
    n1.shutdown().await.unwrap();
    n2.shutdown().await.unwrap();

    // (c) Deterministic C1 regression: frozen wall clock + `raft.log.append.before`
    // barrier proving that even when Proposal A lands at `(W, u32::MAX)` and has
    // NOT yet been appended to `SharedLog`, Proposal B still rolls over to
    // `(W + 1, 0)` strictly above A via the sequencer's in-flight floor.
    {
        let fixed_wall: u64 = 1_700_000_000_000_000;
        let wall_src: WallClockSource = Arc::new(move || fixed_wall);
        let mut cfg = group_config(4, &tmp.path().join("node-4"));
        cfg.hlc_max_skew = Duration::from_secs(60);
        cfg.hlc_time_source = Some(wall_src);
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let g = Arc::new(
            ConsensusGroup::create(cfg, transport.clone(), sink)
                .await
                .unwrap(),
        );
        g.bootstrap(BTreeMap::from([(4, BasicNode::new("node-4"))]))
            .await
            .unwrap();
        g.wait_leader(Duration::from_secs(10)).await.unwrap();
        g.propose(
            CommandKind::Transaction,
            envelope(40),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();

        let gate = PauseGate::new();
        let _release_gate = gate.guard();
        let append_guard = ScopedGuard::limited("raft.log.append.before", gate.action(), 1);
        let enq_guard = ScopedGuard::new(
            "raft.propose.enqueued",
            Action::Barrier(BarrierAction::new("c1-enqueued")),
        );
        let g_a = g.clone();
        let handle_a = tokio::spawn(async move {
            g_a.propose_with_min_ts(
                CommandKind::Transaction,
                envelope(41),
                HlcTimestamp {
                    physical_micros: fixed_wall,
                    logical: u32::MAX - 1,
                    node_tiebreaker: 99,
                },
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
        });
        // Wait until Proposal A is blocked INSIDE `append.before` (so it is
        // enqueued in openraft, NOT yet written to SharedLog!).
        tokio::task::block_in_place(|| gate.wait_entered(Duration::from_secs(5)));
        // While A is blocked before SharedLog append, submit Proposal B.
        let g_b = g.clone();
        let handle_b = tokio::spawn(async move {
            g_b.propose(
                CommandKind::Transaction,
                envelope(42),
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
        });
        // Deterministic proof (zero sleep): wait until BOTH A and B have
        // stamped and enqueued into openraft while A is still blocked in
        // `append.before`!
        tokio::task::block_in_place(|| {
            mongreldb_fault::wait_barrier("c1-enqueued", 2, Duration::from_secs(5)).unwrap();
        });
        gate.release();
        drop(enq_guard);
        drop(append_guard);

        let ra = handle_a.await.unwrap();
        let rb = handle_b.await.unwrap();
        assert_eq!(ra.commit_ts.physical_micros, fixed_wall);
        assert_eq!(ra.commit_ts.logical, u32::MAX);
        assert!(
            rb.position.index > ra.position.index,
            "B must land after A in log order"
        );
        assert!(
            rb.commit_ts > ra.commit_ts,
            "B ({:?}) must strictly exceed saturated in-flight A ({:?})",
            rb.commit_ts,
            ra.commit_ts
        );
        assert_eq!(rb.commit_ts.physical_micros, fixed_wall + 1);
        assert_eq!(rb.commit_ts.logical, 0);
        g.shutdown().await.unwrap();
    }

    // (d) Deterministic C2 regression: Quorum Proposal A (command_id = 50)
    // held at `raft.log.append.before`, while LeaderDisk Proposal B submits
    // the EXACT SAME `command_id = 50`. B's waiter must bind ONLY to B's own
    // entry (`index_B, ts_B`), never to A's entry (`index_A, ts_A`).
    {
        let (g, _sink) = start(&tmp, transport.clone(), 5).await;
        g.bootstrap(BTreeMap::from([(5, BasicNode::new("node-5"))]))
            .await
            .unwrap();
        g.wait_leader(Duration::from_secs(10)).await.unwrap();
        g.propose(
            CommandKind::Transaction,
            envelope(49),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();

        let gate = PauseGate::new();
        let _release_gate = gate.guard();
        let append_guard = ScopedGuard::limited("raft.log.append.before", gate.action(), 1);
        let enq_guard = ScopedGuard::new(
            "raft.propose.enqueued",
            Action::Barrier(BarrierAction::new("c2-enqueued")),
        );
        let g_a = g.clone();
        let handle_a = tokio::spawn(async move {
            g_a.propose(
                CommandKind::Transaction,
                envelope(50),
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
        });
        tokio::task::block_in_place(|| gate.wait_entered(Duration::from_secs(5)));
        let g_b = g.clone();
        let handle_b = tokio::spawn(async move {
            g_b.propose_leader_durable(
                CommandKind::Transaction,
                envelope(50),
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
        });
        // Deterministic proof (zero sleep): wait until B has registered its
        // LeaderDisk waiter and enqueued into openraft BEFORE releasing A!
        tokio::task::block_in_place(|| {
            mongreldb_fault::wait_barrier("c2-enqueued", 2, Duration::from_secs(5)).unwrap();
        });
        gate.release();
        drop(enq_guard);
        drop(append_guard);

        let ra = handle_a.await.unwrap();
        let rb = handle_b.await.unwrap();
        assert_ne!(
            rb.position, ra.position,
            "LeaderDisk retry B must never bind to earlier Quorum proposal A's position"
        );
        assert!(rb.position.index > ra.position.index);
        assert!(rb.commit_ts > ra.commit_ts);
        g.wait_applied_index(rb.position.index, Duration::from_secs(10))
            .await
            .unwrap();
        let committed = g.read_committed(LogPosition::ZERO, 16).unwrap();
        let entry_a = committed
            .iter()
            .find(|e| e.position == ra.position)
            .unwrap();
        let entry_b = committed
            .iter()
            .find(|e| e.position == rb.position)
            .unwrap();
        assert_eq!(entry_a.commit_ts, ra.commit_ts);
        assert_eq!(entry_b.commit_ts, rb.commit_ts);
        g.shutdown().await.unwrap();
    }

    // (e) Deterministic C3 regression: injected fsync failure on outgoing
    // segment rollover MUST fail the append and NEVER issue a receipt.
    {
        let mut cfg = group_config(6, &tmp.path().join("node-6"));
        cfg.storage.segment_roll_bytes = 128;
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let g = ConsensusGroup::create(cfg, transport.clone(), sink)
            .await
            .unwrap();
        g.bootstrap(BTreeMap::from([(6, BasicNode::new("node-6"))]))
            .await
            .unwrap();
        g.wait_leader(Duration::from_secs(10)).await.unwrap();
        g.propose(
            CommandKind::Transaction,
            envelope(60),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();

        let _roll_fail = ScopedGuard::limited("raft.log.rollover.fsync.before", Action::Fail, 1);
        let mut failed_on_rollover = false;
        for seq in 61..=70u64 {
            match g
                .propose_leader_durable(
                    CommandKind::Transaction,
                    envelope(seq),
                    &ExecutionControl::default(),
                )
                .await
            {
                Ok(_) => {}
                Err(ConsensusError::Raft(_)) | Err(ConsensusError::Closed) => {
                    failed_on_rollover = true;
                    break;
                }
                Err(other) => panic!("unexpected rollover failure error: {other:?}"),
            }
        }
        assert!(
            failed_on_rollover,
            "outgoing-segment rollover fsync failure must prevent acknowledgment"
        );
        assert!(mongreldb_fault::hits("raft.log.rollover.fsync.before") >= 1);
        let _ = g.shutdown().await;
    }

    // (f) Deterministic Round-2 C1 / Round-4 M4 regression: warm up so the
    // leader's blank entry is already committed, hold an ALREADY-ENQUEUED
    // Deferred proposal at `raft.log.append.before` (past `ensure_open()` and
    // `RaftCore`), pause `SharedLog::close()` right before its final fsync,
    // and release ONLY the append while `close()` remains paused. Wait
    // deterministically for the `raft.log.write_frames.closed` barrier BEFORE
    // releasing `close()` — proving `write_frames()` itself rejected the late
    // write while `close()` was mid-fsync.
    {
        let mut cfg = group_config(7, &tmp.path().join("node-7"));
        cfg.storage.fsync_policy = mongreldb_consensus::storage::FsyncPolicy::Deferred {
            interval: Duration::from_millis(20),
        };
        cfg.storage.segment_roll_bytes = 128;
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let g = Arc::new(
            ConsensusGroup::create(cfg, transport.clone(), sink)
                .await
                .unwrap(),
        );
        g.bootstrap(BTreeMap::from([(7, BasicNode::new("node-7"))]))
            .await
            .unwrap();
        g.wait_leader(Duration::from_secs(10)).await.unwrap();
        // Warm-up proposal ensures the leader's blank entry is already durable
        // so the hook below deterministically intercepts command 71.
        g.propose(
            CommandKind::Transaction,
            envelope(70),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();

        let append_gate = PauseGate::new();
        let _release_append = append_gate.guard();
        let append_guard = ScopedGuard::limited("raft.log.append.before", append_gate.action(), 1);
        let closed_write_guard = ScopedGuard::new(
            "raft.log.write_frames.closed",
            Action::Barrier(BarrierAction::new("c1-write-closed")),
        );
        let g_late = g.clone();
        let late_handle = tokio::spawn(async move {
            g_late
                .propose(
                    CommandKind::Transaction,
                    envelope(71),
                    &ExecutionControl::default(),
                )
                .await
        });
        tokio::task::block_in_place(|| append_gate.wait_entered(Duration::from_secs(5)));

        // Start shutdown and pause `SharedLog::close()` mid-fsync (after it
        // atomically sealed `inner.closed = true` and drained pre-close
        // callbacks).
        let close_gate = PauseGate::new();
        let _release_close = close_gate.guard();
        let close_guard =
            ScopedGuard::limited("raft.log.close.fsync.before", close_gate.action(), 1);
        let g_close = g.clone();
        let close_handle = tokio::spawn(async move { g_close.shutdown().await });
        tokio::task::block_in_place(|| close_gate.wait_entered(Duration::from_secs(5)));

        // Release ONLY the in-flight append WHILE `close()` stays paused
        // mid-fsync, and wait deterministically for storage's closed-write
        // rejection barrier before unblocking `close()` or dropping guards
        // (ScopedGuard::drop calls `mongreldb_fault::clear()`).
        append_gate.release();
        tokio::task::block_in_place(|| {
            mongreldb_fault::wait_barrier("c1-write-closed", 1, Duration::from_secs(5)).unwrap();
        });
        close_gate.release();
        drop(append_guard);
        drop(close_guard);
        drop(closed_write_guard);

        close_handle.await.unwrap().unwrap();
        let late_res = late_handle.await.unwrap();
        assert!(
            late_res.is_err(),
            "in-flight append hitting storage during close() must never acknowledge: {late_res:?}"
        );
    }

    // (g) Deterministic Round-4 M3 regression: concurrent and repeated
    // `shutdown()` callers must wait for the single serialized shutdown to
    // finish and observe its exact outcome (never returning a false `Ok(())`
    // while close is still mid-fsync or after fsync fails).
    {
        // (g1) Second caller waits while first caller is paused mid-fsync.
        let (g1, _s1) = start(&tmp, transport.clone(), 8).await;
        g1.bootstrap(BTreeMap::from([(8, BasicNode::new("node-8"))]))
            .await
            .unwrap();
        g1.wait_leader(Duration::from_secs(10)).await.unwrap();
        g1.propose(
            CommandKind::Transaction,
            envelope(80),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();

        let close_gate = PauseGate::new();
        let _release_close = close_gate.guard();
        let close_guard =
            ScopedGuard::limited("raft.log.close.fsync.before", close_gate.action(), 1);
        let c1 = {
            let g = g1.clone();
            tokio::spawn(async move { g.shutdown().await })
        };
        tokio::task::block_in_place(|| close_gate.wait_entered(Duration::from_secs(5)));
        let mut c2 = {
            let g = g1.clone();
            tokio::spawn(async move { g.shutdown().await })
        };
        assert!(
            tokio::time::timeout(Duration::from_millis(80), &mut c2)
                .await
                .is_err(),
            "concurrent shutdown() must wait for active close fsync rather than returning Ok(()) early"
        );
        close_gate.release();
        drop(close_guard);
        c1.await.unwrap().unwrap();
        c2.await.unwrap().unwrap();

        // (g2) Injected close fsync failure must surface to BOTH concurrent
        // callers and a subsequent repeated caller (no discarded failure).
        let (g2, _s2) = start(&tmp, transport.clone(), 9).await;
        g2.bootstrap(BTreeMap::from([(9, BasicNode::new("node-9"))]))
            .await
            .unwrap();
        g2.wait_leader(Duration::from_secs(10)).await.unwrap();
        g2.propose(
            CommandKind::Transaction,
            envelope(81),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();
        let _fail_close = ScopedGuard::limited("raft.log.close.fsync.before", Action::Fail, 1);
        let (r1, r2) = tokio::join!(g2.shutdown(), g2.shutdown());
        let r3 = g2.shutdown().await;
        let extract_io_kind = |res: &Result<(), ConsensusError>, label: &str| {
            match res {
                Err(ConsensusError::Store(StoreError::Io {
                    verb: "fsync",
                    source,
                    ..
                })) => source.kind(),
                other => panic!(
                    "{label} must preserve ConsensusError::Store(StoreError::Io {{ verb: \"fsync\" }}), got {other:?}"
                ),
            }
        };
        let k1 = extract_io_kind(&r1, "first shutdown");
        let k2 = extract_io_kind(&r2, "concurrent second shutdown");
        let k3 = extract_io_kind(&r3, "repeated shutdown");
        assert_eq!(k1, k2, "concurrent shutdown must preserve io::ErrorKind");
        assert_eq!(k1, k3, "repeated shutdown must preserve io::ErrorKind");

        // (g3) Round-6 M2: a panicked RaftCore task join failure must be
        // surfaced by `try_shutdown()` (NOT discarded by OpenRaft's
        // `shutdown()`) and cached across concurrent & repeated callers as
        // `ConsensusError::Raft`.
        let (g3, _s3) = start(&tmp, transport.clone(), 13).await;
        g3.bootstrap(BTreeMap::from([(13, BasicNode::new("node-13"))]))
            .await
            .unwrap();
        g3.wait_leader(Duration::from_secs(10)).await.unwrap();
        g3.propose(
            CommandKind::Transaction,
            envelope(82),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();
        {
            let _panic_append = ScopedGuard::limited("raft.log.append.before", Action::Panic, 1);
            let _ = g3
                .propose(
                    CommandKind::Transaction,
                    envelope(83),
                    &ExecutionControl::default(),
                )
                .await;
        }
        let (s1, s2) = tokio::join!(g3.shutdown(), g3.shutdown());
        let s3 = g3.shutdown().await;
        assert!(
            matches!(s1, Err(ConsensusError::Raft(_))),
            "first shutdown must surface RaftCore panic join failure: {s1:?}"
        );
        assert!(
            matches!(s2, Err(ConsensusError::Raft(_))),
            "concurrent shutdown must observe cached RaftCore panic join failure: {s2:?}"
        );
        assert!(
            matches!(s3, Err(ConsensusError::Raft(_))),
            "repeated shutdown must replay cached RaftCore panic join failure: {s3:?}"
        );
    }

    // (h) Deterministic Round-4 M5 regression: a blocked outgoing segment
    // rollover (holding `LogInner` across simulated slow fsync) MUST NOT stall
    // `propose_sequencer` when a concurrent `LeaderDisk` proposal and a
    // concurrent `Quorum` proposal register and enqueue into OpenRaft!
    {
        let mut cfg = group_config(10, &tmp.path().join("node-10"));
        cfg.storage.segment_roll_bytes = 64;
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let g = Arc::new(
            ConsensusGroup::create(cfg, transport.clone(), sink)
                .await
                .unwrap(),
        );
        g.bootstrap(BTreeMap::from([(10, BasicNode::new("node-10"))]))
            .await
            .unwrap();
        g.wait_leader(Duration::from_secs(10)).await.unwrap();
        g.propose(
            CommandKind::Transaction,
            envelope(90),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();

        let roll_gate = PauseGate::new();
        let _release_roll = roll_gate.guard();
        let roll_guard =
            ScopedGuard::limited("raft.log.rollover.fsync.before", roll_gate.action(), 1);
        // Trigger a rollover with a payload large enough to exceed 128 B.
        let big_payload = vec![0xABu8; 256];
        let mut trigger_id = [0u8; 16];
        trigger_id[..8].copy_from_slice(&91u64.to_le_bytes());
        let trigger_env = CommandEnvelope::new(1, trigger_id, big_payload);
        let g_trig = g.clone();
        let trig_handle = tokio::spawn(async move {
            g_trig
                .propose(
                    CommandKind::Transaction,
                    trigger_env,
                    &ExecutionControl::default(),
                )
                .await
                .unwrap()
        });
        tokio::task::block_in_place(|| roll_gate.wait_entered(Duration::from_secs(5)));

        // While rollover holds `LogInner`, submit BOTH a LeaderDisk proposal
        // AND a Quorum proposal; BOTH must stamp, register (via the leaf
        // `waiters` lock), and enqueue into OpenRaft without blocking!
        let enq_guard = ScopedGuard::new(
            "raft.propose.enqueued",
            Action::Barrier(BarrierAction::new("m5-enqueued")),
        );
        let g_ld = g.clone();
        let ld_handle = tokio::spawn(async move {
            g_ld.propose_leader_durable(
                CommandKind::Transaction,
                envelope(92),
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
        });
        let g_q = g.clone();
        let q_handle = tokio::spawn(async move {
            g_q.propose(
                CommandKind::Transaction,
                envelope(93),
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
        });
        tokio::task::block_in_place(|| {
            mongreldb_fault::wait_barrier("m5-enqueued", 2, Duration::from_secs(5)).unwrap();
        });
        roll_gate.release();
        drop(enq_guard);
        drop(roll_guard);

        let r_trig = trig_handle.await.unwrap();
        let r_ld = ld_handle.await.unwrap();
        let r_q = q_handle.await.unwrap();
        assert!(r_ld.position.index > r_trig.position.index);
        assert!(r_q.position.index > r_trig.position.index);
        g.shutdown().await.unwrap();
    }

    // (i) Deterministic Round-5 M1 regression: pause `deferred_flush_loop`
    // right AFTER `sync_data()` and BEFORE callback/waiter notification
    // (`raft.log.deferred_flush.before_notify`), then trigger a concurrent
    // `save_vote` via a higher-term `VoteRequest`. Because `_fsync` remains
    // held across non-blocking notification delivery, `save_vote` MUST wait
    // until callbacks and LeaderDisk waiters have been delivered before
    // persisting hard state!
    {
        let cap_transport = Arc::new(CapturingTransport::new());
        let mut cfg = group_config(11, &tmp.path().join("node-11"));
        cfg.storage.fsync_policy = mongreldb_consensus::storage::FsyncPolicy::Deferred {
            interval: Duration::from_millis(20),
        };
        let sink = Arc::new(Mutex::new(InMemoryApplySink::new()));
        let g = Arc::new(
            ConsensusGroup::create(cfg, cap_transport.clone(), sink)
                .await
                .unwrap(),
        );
        g.bootstrap(BTreeMap::from([(11, BasicNode::new("node-11"))]))
            .await
            .unwrap();
        g.wait_leader(Duration::from_secs(10)).await.unwrap();
        g.propose(
            CommandKind::Transaction,
            envelope(100),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();
        let raft_handle = cap_transport.captured_handle(11);

        let notify_gate = PauseGate::new();
        let _release_notify = notify_gate.guard();
        let notify_guard = ScopedGuard::limited(
            "raft.log.deferred_flush.before_notify",
            notify_gate.action(),
            1,
        );
        let g_ld = g.clone();
        let mut ld_handle = tokio::spawn(async move {
            g_ld.propose_leader_durable(
                CommandKind::Transaction,
                envelope(101),
                &ExecutionControl::default(),
            )
            .await
            .unwrap()
        });
        tokio::task::block_in_place(|| notify_gate.wait_entered(Duration::from_secs(5)));

        // While `deferred_flush_loop` is paused BEFORE delivering callbacks
        // and waiters, send a higher-term committed leader `AppendEntries`
        // RPC so Raft immediately steps down and invokes `save_vote` (bypassing
        // the leader lease). It MUST wait behind `_fsync` rather than
        // publishing hard state ahead of callback/waiter delivery!
        let mut vote_handle = tokio::spawn(async move {
            raft_handle
                .append_entries(AppendEntriesRequest {
                    vote: openraft::Vote::new_committed(99, 99),
                    prev_log_id: None,
                    entries: vec![],
                    leader_commit: None,
                })
                .await
        });
        assert!(
            tokio::time::timeout(Duration::from_millis(80), &mut vote_handle)
                .await
                .is_err(),
            "save_vote must wait for deferred_flush_loop callback/waiter delivery before publishing hard state"
        );
        assert!(
            tokio::time::timeout(Duration::from_millis(10), &mut ld_handle)
                .await
                .is_err(),
            "LeaderDisk waiter must still be pending before notification resumes"
        );

        notify_gate.release();
        drop(notify_guard);
        let ld_receipt = ld_handle.await.unwrap();
        assert_eq!(ld_receipt.command_id, envelope(101).command_id);
        let rpc_res = vote_handle.await.unwrap();
        assert!(
            rpc_res.is_ok(),
            "higher-term AppendEntries must have invoked save_vote and completed: {rpc_res:?}"
        );
        g.shutdown().await.unwrap();
    }

    // (j) Deterministic Round-5 H3 regression: after an unclean crash
    // (`ConsensusGroup::crash()`, bypassing `close()`), reopening MUST NOT
    // presume recovered active-segment frames were fsynced — the first hard-
    // state write (`save_vote` on election) MUST fire
    // `raft.log.hard_state_sync.before` and synchronize the active segment
    // before persisting hard state.
    {
        let dir_j = tmp.path().join("node-12");
        let mut cfg = group_config(12, &dir_j);
        cfg.storage.fsync_policy = mongreldb_consensus::storage::FsyncPolicy::Deferred {
            interval: Duration::from_millis(20),
        };
        let g = ConsensusGroup::create(
            cfg,
            transport.clone(),
            Arc::new(Mutex::new(InMemoryApplySink::new())),
        )
        .await
        .unwrap();
        g.bootstrap(BTreeMap::from([(12, BasicNode::new("node-12"))]))
            .await
            .unwrap();
        g.wait_leader(Duration::from_secs(10)).await.unwrap();
        g.propose(
            CommandKind::Transaction,
            envelope(110),
            &ExecutionControl::default(),
        )
        .await
        .unwrap();
        // Crash without graceful close.
        g.crash().await;

        let sync_guard = ScopedGuard::new(
            "raft.log.hard_state_sync.before",
            Action::Barrier(BarrierAction::new("h3-reopen-sync")),
        );
        let mut cfg_reopen = group_config(12, &dir_j);
        cfg_reopen.storage.fsync_policy = mongreldb_consensus::storage::FsyncPolicy::Deferred {
            interval: Duration::from_millis(20),
        };
        let reopened = ConsensusGroup::create(
            cfg_reopen,
            transport.clone(),
            Arc::new(Mutex::new(InMemoryApplySink::new())),
        )
        .await
        .unwrap();
        reopened.wait_leader(Duration::from_secs(10)).await.unwrap();
        tokio::task::block_in_place(|| {
            mongreldb_fault::wait_barrier("h3-reopen-sync", 1, Duration::from_secs(5)).unwrap();
        });
        drop(sync_guard);
        reopened.shutdown().await.unwrap();
    }
}
