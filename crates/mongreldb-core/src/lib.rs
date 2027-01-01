//! MongrelDB core — a log-structured columnar store with sub-ms writes, learned
//! indexes over a shared row-id space, page-level native encryption, an
//! MVCC-tagged content-addressed cache, and an AI-native access layer.
//!
//! The crate owns the WAL + memtable + Bε-tree write path, sorted-run container
//! formats, MVCC snapshots, page cache, encryption, compaction, and indexes.

#![allow(clippy::module_inception)]
#![recursion_limit = "2048"]

pub mod ai_generation;
pub mod auth;
pub mod auth_state;
pub mod backup;
pub mod be_tree;
pub mod cache;
pub mod catalog;
pub mod catalog_cmds;
pub mod certification;
pub mod cluster_import;
pub mod columnar;
pub mod commit_log;
pub mod compaction;
pub mod constraint;
pub mod core;
pub mod cursor;
pub mod database;
pub mod durable_file;
pub mod embedding;
pub mod embedding_jobs;
pub mod encryption;
pub mod engine;
pub mod epoch;
pub mod error;
pub mod execution;
pub mod external_table;
pub mod gc;
pub mod global_idx;
pub mod handle;
pub mod index;
pub mod jobs;
pub mod locks;
pub mod manager;
pub mod manifest;
pub mod memory;
pub mod memtable;
pub mod migrate_mysql;
pub mod mutable_run;
pub mod node_governor;
pub mod ops_jobs;
pub mod page;
pub mod pitr;
pub mod pma;
pub mod procedure;
pub mod query;
pub mod replicated_apply;
pub mod replication;
pub mod reservoir;
pub mod resource;
pub mod result_cache;
pub mod retention;
pub(crate) mod row_id_set;
pub mod rowid;
pub mod run_lookup;
pub mod scheduler;
pub mod schema;
pub mod security;
pub mod security_hardening;
pub mod service_principal;
pub mod sorted_run;
pub mod spill;
pub mod storage_mode;
pub mod trace;
pub mod trigger;
pub mod tsv;
pub mod txn;
pub mod wal;

pub(crate) const MAX_READ_GENERATION_LAYERS: usize = 8;
/// Soft cap for ANN frozen layers. Seal never rebuilds the HNSW graph; when
/// this many frozen layers accumulate, the next writer maintenance pass merges
/// delta entries into a clone of the base graph.
pub(crate) const ANN_COMPACT_LAYER_THRESHOLD: usize = 8;
/// Hard cap for ANN frozen layers. Reader pins may incrementally merge only
/// when this many layers have accumulated, so search never fans out without
/// bound while a writer is idle.
pub(crate) const ANN_MAX_FROZEN_LAYERS: usize = 32;

/// Foreground delta-consolidation ceiling (entries/vectors/docs) below which
/// small layers collapse into one; layers exceeding this stay immutable
/// `Arc`-shared bases while only bounded recent delta suffixes merge (Wave 2
/// P1.3).
pub(crate) const FOREGROUND_DELTA_MERGE_MAX_ENTRIES: usize = 4_096;
/// Foreground delta-consolidation ceiling in bytes for row-tier structures
/// (`Memtable`, `MutableRun`).
pub(crate) const FOREGROUND_DELTA_MERGE_MAX_BYTES: usize = 1024 * 1024;
/// Geometric size-tier ratio for bounded foreground suffix consolidation
/// (`O(N log N)` cumulative copy amplification across repeated tiny seals).
const TIERED_DELTA_MERGE_RATIO: usize = 2;

/// Hard cap for frozen read-generation layers across all non-FM/non-Sparse
/// tiered structures (`Bitmap`, `Hot`, `MinHash`, `Bm25`, `Memtable`,
/// `MutableRun`, `ReversePkMap`, `AnnIndex`) so sustained oversized seals
/// never grow layer count without bound (Wave 2 P1.3).
pub(crate) const HARD_MAX_FROZEN_LAYERS: usize = 32;

/// Select a contiguous `[start, end)` range inside `sizes` (representing
/// immutable frozen layers in oldest-to-newest order) to consolidate in the
/// foreground without deep-cloning a large immutable base layer.
///
/// - When the total work across all layers fits within `max_merge_work`,
///   collapses `0..sizes.len()` into 1 layer (keeping small tables single-layer).
/// - When a large immutable base exists (`total > max_merge_work`), keeps
///   large leading base layer(s) `Arc`-shared untouched and merges ONLY the
///   bounded geometric suffix `[start..end]` (`end - start >= 2`, `sum <=
///   max_merge_work`).
/// - If no bounded suffix fits and `sizes.len() >= HARD_MAX_FROZEN_LAYERS`,
///   merges the adjacent pair `(best_i, best_i + 2)` with minimum combined
///   size (breaking ties toward newer layers so the oldest large base stays
///   `Arc`-shared untouched) so layer count remains strictly bounded.
pub(crate) fn select_tiered_suffix_merge_range(
    sizes: &[usize],
    max_merge_work: usize,
) -> Option<(usize, usize)> {
    let n = sizes.len();
    if n < 2 {
        return None;
    }
    let total = sizes.iter().fold(0usize, |acc, &s| acc.saturating_add(s));
    if total <= max_merge_work {
        return Some((0, n));
    }
    let end = n;
    let mut start = end - 1;
    let mut suffix = sizes[start];
    if suffix <= max_merge_work {
        while start > 0 {
            let prev = sizes[start - 1];
            let next_total = suffix.saturating_add(prev);
            if next_total > max_merge_work {
                break;
            }
            if prev > suffix.max(1).saturating_mul(TIERED_DELTA_MERGE_RATIO) {
                break;
            }
            start -= 1;
            suffix = next_total;
        }
        if end - start >= 2 {
            return Some((start, end));
        }
    }
    if n >= HARD_MAX_FROZEN_LAYERS {
        let mut best_i = n - 2;
        let mut best_sum = usize::MAX;
        for i in 0..(n - 1) {
            let pair_sum = sizes[i].saturating_add(sizes[i + 1]);
            if pair_sum <= best_sum {
                best_sum = pair_sum;
                best_i = i;
            }
        }
        return Some((best_i, best_i + 2));
    }
    None
}

pub use crate::core::{DatabaseFileIdentity, LifecycleController, LifecycleState, OperationGuard};
pub use ai_generation::{
    evaluate_readiness, readiness_action, AiIndexGeneration, AiIndexGenerationRegistry, IndexId,
    IndexReadinessError, ReadinessAction,
};
pub use auth::{
    hash_password, verify_password, ColumnAccess, ColumnOperation, MysqlCachingSha2Verifier,
    Permission, Principal, RoleEntry, UserEntry,
};
pub use backup::{verify_backup, BackupFile, BackupManifest, BackupReport};
pub use be_tree::BeTree;
pub use cache::PageCache;
pub use catalog::{
    IncrementalAggregateKind, IncrementalAggregateOutput, IncrementalAggregateView,
    MaterializedViewEntry,
};
pub use catalog_cmds::{required_permission, CatalogCommand, CatalogCommandRecord, CatalogDelta};
pub use certification::{
    ArchitectureQualification, ArchitectureStage, ArchitectureStatus, CertificationManifest,
    CertificationStatus, CertificationTest, EvidenceClass, MANDATORY_ARCHITECTURE_TASK_IDS,
    RESIDUAL_ALIAS_TASK_IDS,
};
pub use cluster_import::{
    cluster_import_prepare, hash_rows_canonical, ImportPlan, ImportTablePlan,
};
pub use columnar::{decode_column, encode_column};
pub use cursor::{drain_cursor_to_columns, Cursor, MultiRunCursor, NativePageCursor};
pub use database::{
    lock_table_with_context, AuthorizedReadSnapshot, AuthorizedReadStamp, CdcBatch, ChangeEvent,
    CheckIssue, Database, DatabaseCore, DatabaseOpenMetrics, ExternalTriggerBaseWrite,
    ExternalTriggerBridge, ExternalTriggerWrite, ExternalTriggerWriteResult,
    IndexCompactionOutcome, OpenOptions, ReadAuthorization, TableGenerationStats, TableGuard,
    TableHandle, TablePinsReport, TableReadGeneration, DEFAULT_MEMORY_BUDGET_BYTES,
    DEFAULT_TEMP_DISK_BUDGET_BYTES,
};
pub use embedding::{
    EmbeddingError, EmbeddingFailurePolicy, EmbeddingFuture, EmbeddingGenerationStatus,
    EmbeddingLimits, EmbeddingModelMeta, EmbeddingNormalization, EmbeddingProvider,
    EmbeddingProviderRef, EmbeddingProviderRegistry, EmbeddingRequest, EmbeddingResponse,
    EmbeddingSource, FixedVectorProvider, GeneratedEmbeddingMetadata, GeneratedEmbeddingSpec,
    GeneratedEmbeddingValue, ProviderExecutionMode, ProviderHealth, ProviderStatus, RerankProvider,
    SparseEmbeddingProvider, SparseRole, TextRetrieveProvenance, TextRetrieveResult,
    TextSearchOptions,
};
pub use embedding_jobs::{
    check_provider_readiness, embedding_status_is_ann_eligible, EmbeddingGenerationSlot,
    EmbeddingJob, ProviderReadiness, ProviderReadinessEntry, ProviderReadinessReport,
    ReEmbeddingCoordinator, ReEmbeddingJob, ReEmbeddingState,
};
pub use encryption::{Cipher, PlaintextCipher};
pub use engine::{
    AggState, ApproxAgg, ApproxResult, CachedAgg, CheckpointOptions, ColumnStat,
    IncrementalAggResult, IndexBuildPolicy, NativeAgg, NativeAggResult, ReadGeneration,
    RunCompression, Table, TableDeltas,
};
pub use epoch::{Epoch, EpochAuthority, EpochClock, GcFloor, MaintenanceReceipt, Snapshot};
pub use error::{MongrelError, Result};
pub use execution::{CancellationReason, ExecutionControl};
pub use external_table::{
    ExternalTableDefinition, ExternalTableEntry, ModuleArg, ModuleCapabilities,
};
pub use gc::{CheckReport, DoctorReport, GcReport, GcVersionsReport};
pub use handle::{
    AuthorizedMongrelSession, AuthorizedSession, AuthorizedTransaction, DatabaseHandle,
    HandleAccess, HandleIdentity, OpenIdentity, SecretString,
};
pub use index::{
    encode_sparse_text_v1, sparse_terms_from_text_v1, AnnDistance, AnnIndex, BitmapIndex,
    ColumnLearnedRange, FmIndex, HotIndex, IndexFamilyGeneration, IndexGeneration, LearnedIndex,
    SparseIndex,
};
pub use jobs::{
    CancellationToken, JobError, JobKind, JobProgress, JobRecord, JobRegistry, JobState, JobTarget,
    JOBS_FILENAME,
};
pub use locks::{LockError, LockKey, LockManager, LockMode, LockRequest};
pub use manager::DatabaseManager;
pub use manifest::TtlPolicy;
pub use memory::{
    EscalationLevel, EscalationThresholds, GovernorConfig, GovernorStats, MemoryClass, MemoryError,
    MemoryGovernor, Reclaimable, Reservation, SpillGrant,
};
pub use memtable::{Memtable, Row, Value};
pub use migrate_mysql::{
    dialect_matrix, map_mysql_type, plan_mysql_migration, run_migrate_pipeline,
    run_migrate_pipeline_controlled, CdcOp, DialectFeature, DialectSupport, MemoryMigrateIo,
    MigrateIo, MigrateRunReport, MigrateStage, MigrateTablePlan, MysqlMigratePlan,
    MysqlWireRequest, SourceRow, TypeMapping, DEFAULT_COPY_BATCH, DUAL_WRITE_WARNING,
};
pub use mutable_run::MutableRun;
pub use node_governor::{GovernorAction, NodeMemoryGovernor, NodePressureInputs};
pub use ops_jobs::{OpsJob, OpsJobError, OpsJobKind, OpsJobState, OpsJobStore};
pub use page::{CachedPage, Encoding, PageStat};
pub use pitr::{
    read_pitr_manifest, restore_pitr, PitrArchiveManifest, PitrArchiveReport, PitrChunkRef,
    PitrCommitPoint, PitrCredentials, PitrTarget,
};
pub use procedure::{
    ProcedureBody, ProcedureCallOutput, ProcedureCallResult, ProcedureCallRow, ProcedureCondition,
    ProcedureEntry, ProcedureMode, ProcedureParam, ProcedureStep, ProcedureValue, StoredProcedure,
};
pub use security_hardening::{
    node_cert_matches_id, redact_secrets, validate_jwt_claims, verify_jwt, IssuedServiceToken, Jwk,
    JwksCache, JwksDocument, JwksFetch, JwksProvider, JwtAlgorithm, JwtClaims, JwtError,
    JwtValidationConfig, KeyManagementError, KeyManagementHealth, KeyManagementProvider,
    KeyRotationJournal, KeyRotationPhase, KeyRotationRecord, KmsDatabaseKeyEnvelope, KmsWrappedKey,
    ScramChannelBindingPolicy, ScramClientSession, ScramServerSession, ScramVerifier,
    SecurityHardeningError, ServiceToken, ServiceTokenRegistry, UnsupportedKeyManagementProvider,
    VerifiedJwt,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct BuildInfo {
    pub artifact_version: &'static str,
    pub engine_version: &'static str,
    pub mongreldb_git_sha: &'static str,
    pub target_triple: &'static str,
    pub build_profile: &'static str,
}

pub fn build_info() -> BuildInfo {
    BuildInfo {
        artifact_version: env!("CARGO_PKG_VERSION"),
        engine_version: env!("CARGO_PKG_VERSION"),
        mongreldb_git_sha: env!("MONGRELDB_GIT_SHA"),
        target_triple: env!("MONGRELDB_TARGET_TRIPLE"),
        build_profile: env!("MONGRELDB_BUILD_PROFILE"),
    }
}
pub use query::{Condition, Query};
pub use replicated_apply::{
    EngineSnapshot, EngineSnapshotFile, EngineSnapshotTable, ReplicatedTxnPayload,
    COMMAND_TYPE_CATALOG_COMMAND, COMMAND_TYPE_MAINTENANCE, ENGINE_SNAPSHOT_FORMAT_VERSION,
    REPLICATED_TXN_FORMAT_VERSION,
};
pub use replication::{
    is_replica, replica_epoch, replica_source_id, write_replica_epoch, ReplicationBatch,
    ReplicationSnapshot,
};
pub use reservoir::Reservoir;
pub use resource::{ResourceError, ResourceGroup, ResourceGroupRegistry, WorkloadClass};
pub use retention::{
    OwnedSnapshotGuard, PinGuard, PinInfo, PinRegistry, PinSource, PinsReport, SnapshotGuard,
    SnapshotRegistry,
};
pub use rowid::{RowId, RowIdAllocator};
pub use scheduler::{
    ClassConfig, ClassStats, HierarchicalScheduler, SchedulerError, SchedulerStats, TenantQuota,
    WorkItem,
};
pub use schema::{
    AlterColumn, ColumnDef, ColumnFlags, DefaultExpr, IndexDef, IndexKind, Schema, TypeId,
};
pub use security::{
    ColumnMask, MaskStrategy, PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr,
};
pub use service_principal::{ServicePrincipalDefinition, ServicePrincipalStore};
pub use sorted_run::{
    read_column_dir, read_header, write_run, write_run_with, ColumnPayload, RunHeader, RunReader,
    RunSpec, RunWriter,
};
pub use spill::{
    SpillConfig, SpillError, SpillHandle, SpillManager, SpillReader, SpillSession, SpillStats,
    SpillWriter,
};
pub use storage_mode::{StorageMode, StorageModeError, STORAGE_MODE_FILENAME};
pub use trace::{IndexRebuild, OpenProfile, QueryTrace, ScanMode};
pub use trigger::{
    StoredTrigger, TriggerCell, TriggerCondition, TriggerConfig, TriggerDefinition, TriggerEntry,
    TriggerEvent, TriggerExpr, TriggerProgram, TriggerRaiseAction, TriggerStep, TriggerTarget,
    TriggerTiming, TriggerValue,
};
pub use txn::{IsolationLevel, OwnedRow, PutResult, UpsertAction, UpsertActionKind, UpsertResult};
pub use wal::{
    AddedRun, DdlOp, Op, Record, SharedWal, Wal, WalReader, WalReplayLimits, SYSTEM_TXN_ID,
};

pub use encryption::{AesCipher, ColumnKeyDescriptor, EncryptionDescriptor, Kek};
pub use result_cache::{
    decode_frame, decode_persisted_entry, decrypt_payload, encode_frame, encode_persisted_entry,
    encrypt_payload, read_header_only, real_io_final_path, spawn_persistent_cache_worker,
    CacheLoadRejection, CachePersistError, DrainOutcome, DrainedOp, IoError, IoErrorKind,
    PersistContext, PersistableEntry, PersistedFrame, PersistedHeader, PersistenceDisabledReason,
    PersistentCacheIdentity, PersistentCacheIo, PersistentPublicationState,
    PersistentResultCacheWriter, RealPersistentCacheIo, StalenessGuard, WriterLimits,
    WriterStalenessGuard, FRAME_FORMAT_VERSION, FRAME_MAGIC,
};
