//! Bounded, cancellable embedding generation over materialized vectors.
//!
//! Schema stores portable provider/model identity. Node-local configuration
//! resolves that identity to model files or remote endpoints. Secrets and
//! filesystem paths never enter replicated schema.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DEFAULT_MAX_EMBEDDING_TEXTS: usize = 256;
pub const DEFAULT_MAX_EMBEDDING_TEXT_BYTES: usize = 64 * 1024;
pub const DEFAULT_MAX_EMBEDDING_INPUT_BYTES: usize = 1024 * 1024;
pub const DEFAULT_MAX_EMBEDDING_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingNormalization {
    #[default]
    None,
    L2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingFailurePolicy {
    /// Provider failure aborts the source write. Source and vector commit
    /// atomically or not at all.
    #[default]
    AbortWrite,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingGenerationStatus {
    Ready,
    Pending,
    Failed,
}

/// Immutable cryptographic identity of a semantic embedding model and its preprocessing space.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EmbeddingProviderRef {
    pub provider_id: String,
    pub provider_version: String,
    pub model_id: String,
    pub model_version: String,
    pub model_artifact_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
    pub preprocessing_sha256: [u8; 32],
    pub dimension: u32,
    pub normalization: EmbeddingNormalization,
}

impl EmbeddingProviderRef {
    pub(crate) fn validate_retrieval(&self) -> Result<(), EmbeddingError> {
        if [
            &self.provider_id,
            &self.provider_version,
            &self.model_id,
            &self.model_version,
        ]
        .iter()
        .any(|s| s.trim().is_empty() || s.contains('\0'))
            || self.model_artifact_sha256 == [0; 32]
            || self.tokenizer_sha256 == [0; 32]
            || self.preprocessing_sha256 == [0; 32]
            || self.dimension == 0
            || self.normalization != EmbeddingNormalization::None
        {
            return Err(EmbeddingError::Execution(
                "invalid retrieval model identity".into(),
            ));
        }
        Ok(())
    }

    pub fn fingerprint_sha256(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(self.provider_id.as_bytes());
        hasher.update([0]);
        hasher.update(self.provider_version.as_bytes());
        hasher.update([0]);
        hasher.update(self.model_id.as_bytes());
        hasher.update([0]);
        hasher.update(self.model_version.as_bytes());
        hasher.update([0]);
        hasher.update(self.model_artifact_sha256);
        hasher.update(self.tokenizer_sha256);
        hasher.update(self.preprocessing_sha256);
        hasher.update(self.dimension.to_le_bytes());
        hasher.update([self.normalization as u8]);
        hasher.finalize().into()
    }
    pub fn versioned_identity_key(&self) -> (&str, &str, &str, &str) {
        (
            &self.provider_id,
            &self.provider_version,
            &self.model_id,
            &self.model_version,
        )
    }
}

/// Durable provenance for a generated embedding value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedEmbeddingMetadata {
    pub provider_id: String,
    pub model_id: String,
    pub model_version: String,
    pub preprocessing_version: String,
    pub source_fingerprint: [u8; 32],
    pub status: EmbeddingGenerationStatus,
    pub last_error_category: Option<mongreldb_types::errors::ErrorCategory>,
    pub attempt_count: u32,
    pub semantic_identity: EmbeddingProviderRef,
    pub provider_registry_generation: u64,
}

/// Generated vector and its durable provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedEmbeddingValue {
    pub vector: Vec<f32>,
    pub metadata: GeneratedEmbeddingMetadata,
}

/// Portable generated-column contract stored in schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedEmbeddingSpec {
    pub provider_id: String,
    pub model_id: String,
    pub model_version: String,
    pub source_columns: Vec<u16>,
    /// Template placeholders use `{column_name}`. Empty means source values
    /// joined with one newline in `source_columns` order.
    pub input_template: String,
    pub dimension: u32,
    pub normalization: EmbeddingNormalization,
    pub failure_policy: EmbeddingFailurePolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EmbeddingSource {
    #[default]
    SuppliedByApplication,
    /// Compatibility shape for 0.60.3 Kit clients. The node-local path is
    /// accepted in memory but never serialized into replicated schema.
    LocalModel {
        model_id: String,
        #[serde(skip)]
        model_path: std::path::PathBuf,
    },
    /// Compatibility shape for explicit Kit embedding calls. Ordinary writes
    /// do not materialize this legacy source.
    GeneratedColumn {
        provider: String,
    },
    /// A local provider resolved from node configuration. No path is stored.
    ConfiguredModel {
        provider_id: String,
        model_id: String,
        model_version: String,
    },
    GeneratedColumnSpec {
        spec: GeneratedEmbeddingSpec,
    },
    GeneratedSparse {
        source_column: u16,
        provider: EmbeddingProviderRef,
        max_terms_doc: usize,
        max_terms_query: usize,
    },
}

impl EmbeddingSource {
    pub fn label(&self) -> &str {
        match self {
            Self::GeneratedSparse { .. } => "generated_sparse",
            Self::SuppliedByApplication => "supplied_by_application",
            Self::LocalModel { .. } | Self::ConfiguredModel { .. } => "local_model",
            Self::GeneratedColumn { .. } | Self::GeneratedColumnSpec { .. } => "generated_column",
        }
    }

    pub fn provider_id(&self) -> Option<&str> {
        match self {
            Self::SuppliedByApplication => None,
            Self::LocalModel { model_id, .. } => Some(model_id),
            Self::GeneratedColumn { provider } => Some(provider),
            Self::ConfiguredModel { provider_id, .. } => Some(provider_id),
            Self::GeneratedColumnSpec { spec } => Some(&spec.provider_id),
            Self::GeneratedSparse { provider, .. } => Some(&provider.provider_id),
        }
    }

    pub fn model_id(&self) -> Option<&str> {
        match self {
            Self::SuppliedByApplication => None,
            Self::LocalModel { model_id, .. } => Some(model_id),
            Self::GeneratedColumn { .. } => None,
            Self::ConfiguredModel { model_id, .. } => Some(model_id),
            Self::GeneratedColumnSpec { spec } => Some(&spec.model_id),
            Self::GeneratedSparse { provider, .. } => Some(&provider.model_id),
        }
    }

    pub fn model_version(&self) -> Option<&str> {
        match self {
            Self::SuppliedByApplication => None,
            Self::LocalModel { .. } | Self::GeneratedColumn { .. } => None,
            Self::ConfiguredModel { model_version, .. } => Some(model_version),
            Self::GeneratedColumnSpec { spec } => Some(&spec.model_version),
            Self::GeneratedSparse { provider, .. } => Some(&provider.model_version),
        }
    }

    pub fn requires_provider(&self) -> bool {
        !matches!(self, Self::SuppliedByApplication)
    }

    /// Generated or declared model columns reject raw application vectors.
    pub fn requires_model_identity(&self) -> bool {
        !matches!(self, Self::SuppliedByApplication)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum EmbeddingError {
    #[error("embedding provider {0:?} is not registered")]
    ProviderNotFound(String),
    #[error("embedding provider {0:?} is already registered")]
    ProviderAlreadyRegistered(String),
    #[error(
        "embedding provider {provider:?} generation mismatch: expected {expected}, got {actual}"
    )]
    ProviderGenerationMismatch {
        provider: String,
        expected: u64,
        actual: u64,
    },
    #[error("embedding provider {provider:?} is referenced by {references} schema columns")]
    ProviderInUse { provider: String, references: usize },
    #[error("embedding provider {provider:?}: {message}")]
    ProviderFailed { provider: String, message: String },
    #[error("embedding source is SuppliedByApplication")]
    SuppliedByApplication,
    #[error("embedding provider identity mismatch: expected {expected:?}, got {got:?}")]
    ProviderIdentityMismatch { expected: String, got: String },
    #[error("embedding model identity mismatch: expected {expected:?}, got {got:?}")]
    ModelIdentityMismatch { expected: String, got: String },
    #[error("embedding model version mismatch: expected {expected:?}, got {got:?}")]
    ModelVersionMismatch { expected: String, got: String },
    #[error("embedding provider {provider:?} replacement under versioned identity (provider_version={provider_version:?}, model_id={model_id:?}, model_version={model_version:?}) changed cryptographic semantic fingerprints; bump provider/model version for a new semantic space")]
    SemanticIdentityImmutable {
        provider: String,
        provider_version: String,
        model_id: String,
        model_version: String,
    },
    #[error("ANN generation semantic identity mismatch for column {column_id}: expected fingerprint {expected:x?}, got {got:x?}")]
    AnnSemanticIdentityMismatch {
        column_id: u16,
        expected: [u8; 32],
        got: [u8; 32],
    },
    #[error("embedding output count mismatch: expected {expected}, got {got}")]
    OutputCountMismatch { expected: usize, got: usize },
    #[error("embedding dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: u32, got: u32 },
    #[error("embedding request exceeds {resource}: requested {requested}, limit {limit}")]
    LimitExceeded {
        resource: &'static str,
        requested: usize,
        limit: usize,
    },
    #[error("embedding output is not finite")]
    NonFiniteOutput,
    #[error("embedding output is not L2 normalized")]
    NormalizationMismatch,
    #[error("embedding execution cancelled or timed out: {0}")]
    Execution(String),
    #[error("no active ANN semantic identity for embedding column {0}")]
    NoActiveAnnIdentity(u16),
    #[error("raw vector write rejected for model-bound embedding column '{column}'")]
    RawVectorRejected { column: String },
    #[error("caller-supplied generated vector rejected for column '{column}', omit it and write through a database transaction")]
    GeneratedVectorRejected { column: String },
    #[error("legacy embedding column '{column}' has no input mapping, migrate to GeneratedColumnSpec with explicit source_columns before writing")]
    MissingInputMapping { column: String },
    #[error("raw vector query rejected for model-bound embedding column {column_id}; supply matching model identity or use retrieve_text")]
    RawQueryRejected { column_id: u16 },
    #[error(
        "embedding query dimension mismatch for column {column_id}: expected {expected}, got {got}"
    )]
    QueryDimensionMismatch {
        column_id: u16,
        expected: u32,
        got: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderHealth {
    Ready,
    Degraded,
    Unavailable,
}

/// Where provider work executes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProviderExecutionMode {
    /// Short work that cooperatively checks [`crate::ExecutionControl`].
    #[default]
    Cooperative,
    /// CPU-heavy or blocking local work. The registry runs it on its bounded
    /// blocking pool.
    Blocking,
    /// A genuinely asynchronous remote transport implemented by
    /// [`EmbeddingProvider::embed_async`].
    Remote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingLimits {
    pub max_texts: usize,
    pub max_text_bytes: usize,
    pub max_total_input_bytes: usize,
    pub max_dimension: u32,
    pub max_output_bytes: usize,
}

impl Default for EmbeddingLimits {
    fn default() -> Self {
        Self {
            max_texts: DEFAULT_MAX_EMBEDDING_TEXTS,
            max_text_bytes: DEFAULT_MAX_EMBEDDING_TEXT_BYTES,
            max_total_input_bytes: DEFAULT_MAX_EMBEDDING_INPUT_BYTES,
            max_dimension: crate::schema::Schema::MAX_EMBEDDING_DIM,
            max_output_bytes: DEFAULT_MAX_EMBEDDING_OUTPUT_BYTES,
        }
    }
}

pub struct EmbeddingRequest<'a> {
    pub texts: &'a [&'a str],
    pub control: &'a crate::ExecutionControl,
    pub trace_id: &'a str,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingResponse {
    pub vectors: Vec<Vec<f32>>,
}

pub type EmbeddingFuture<'a> =
    Pin<Box<dyn Future<Output = Result<EmbeddingResponse, EmbeddingError>> + Send + 'a>>;

pub trait EmbeddingProvider: Send + Sync {
    fn provider_id(&self) -> &str;
    fn model_id(&self) -> &str;
    fn model_version(&self) -> &str;
    fn dimension(&self) -> u32;
    fn normalization(&self) -> EmbeddingNormalization;
    fn preprocessing_version(&self) -> &str;
    fn provider_version(&self) -> &str {
        "1"
    }
    fn model_artifact_sha256(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"model-artifact:");
        hasher.update(self.model_id().as_bytes());
        hasher.update([0]);
        hasher.update(self.model_version().as_bytes());
        hasher.finalize().into()
    }
    fn tokenizer_sha256(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"tokenizer:");
        hasher.update(self.model_id().as_bytes());
        hasher.update([0]);
        hasher.update(self.preprocessing_version().as_bytes());
        hasher.finalize().into()
    }
    fn preprocessing_sha256(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(b"preprocessing:");
        hasher.update(self.preprocessing_version().as_bytes());
        hasher.update([0]);
        hasher.update([self.normalization() as u8]);
        hasher.finalize().into()
    }
    fn semantic_identity(&self) -> EmbeddingProviderRef {
        EmbeddingProviderRef {
            provider_id: self.provider_id().to_owned(),
            provider_version: self.provider_version().to_owned(),
            model_id: self.model_id().to_owned(),
            model_version: self.model_version().to_owned(),
            model_artifact_sha256: self.model_artifact_sha256(),
            tokenizer_sha256: self.tokenizer_sha256(),
            preprocessing_sha256: self.preprocessing_sha256(),
            dimension: self.dimension(),
            normalization: self.normalization(),
        }
    }
    fn execution_mode(&self) -> ProviderExecutionMode {
        ProviderExecutionMode::Cooperative
    }

    fn health(&self) -> ProviderHealth {
        ProviderHealth::Ready
    }

    /// Controlled synchronous inference used by transactional generated
    /// columns. Implementations must checkpoint during long work.
    fn embed(&self, request: EmbeddingRequest<'_>) -> Result<EmbeddingResponse, EmbeddingError>;

    /// Async transport hook for remote providers. The default is suitable only
    /// for short cooperative local inference; heavy local implementations must
    /// override this and use a bounded blocking executor.
    fn embed_async<'a>(&'a self, request: EmbeddingRequest<'a>) -> EmbeddingFuture<'a> {
        Box::pin(async move { self.embed(request) })
    }
}

#[derive(Clone)]
struct ProviderEntry {
    generation: u64,
    provider: Provider,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseRole {
    Document,
    Query,
}

/// The identity dimension is the vocabulary size. Return one vector per input, in order.
pub trait SparseEmbeddingProvider: Send + Sync {
    fn semantic_identity(&self) -> EmbeddingProviderRef;
    fn health(&self) -> ProviderHealth {
        ProviderHealth::Ready
    }
    fn embed_sparse(
        &self,
        role: SparseRole,
        texts: &[&str],
        control: &crate::ExecutionControl,
    ) -> Result<Vec<Vec<(u32, f32)>>, EmbeddingError>;
}

/// Return one raw logit per document in input order.
pub trait RerankProvider: Send + Sync {
    fn semantic_identity(&self) -> EmbeddingProviderRef;
    fn health(&self) -> ProviderHealth {
        ProviderHealth::Ready
    }
    fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        control: &crate::ExecutionControl,
    ) -> Result<Vec<f64>, EmbeddingError>;
}

#[derive(Clone)]
enum Provider {
    Dense(Arc<dyn EmbeddingProvider>),
    Sparse(Arc<dyn SparseEmbeddingProvider>),
    Rerank(Arc<dyn RerankProvider>),
}

impl Provider {
    fn semantic_identity(&self) -> EmbeddingProviderRef {
        match self {
            Self::Dense(p) => p.semantic_identity(),
            Self::Sparse(p) => p.semantic_identity(),
            Self::Rerank(p) => p.semantic_identity(),
        }
    }
    fn health(&self) -> ProviderHealth {
        match self {
            Self::Dense(p) => p.health(),
            Self::Sparse(p) => p.health(),
            Self::Rerank(p) => p.health(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderStatus {
    pub provider_id: String,
    pub model_id: String,
    pub model_version: String,
    pub generation: u64,
    pub health: ProviderHealth,
    pub semantic_identity: EmbeddingProviderRef,
}

#[derive(Clone)]
pub struct EmbeddingProviderRegistry {
    inner: Arc<RwLock<BTreeMap<String, ProviderEntry>>>,
    blocking_slots: Arc<tokio::sync::Semaphore>,
}

impl Default for EmbeddingProviderRegistry {
    fn default() -> Self {
        let concurrency = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .clamp(1, 32);
        Self {
            inner: Arc::new(RwLock::new(BTreeMap::new())),
            blocking_slots: Arc::new(tokio::sync::Semaphore::new(concurrency)),
        }
    }
}

impl std::fmt::Debug for EmbeddingProviderRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingProviderRegistry")
            .field("providers", &self.list_ids())
            .finish()
    }
}

impl EmbeddingProviderRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry with an explicit blocking-provider concurrency ceiling.
    pub fn with_max_blocking_concurrency(max_concurrency: usize) -> Self {
        Self {
            inner: Arc::new(RwLock::new(BTreeMap::new())),
            blocking_slots: Arc::new(tokio::sync::Semaphore::new(max_concurrency.max(1))),
        }
    }

    pub fn register_new(
        &self,
        provider: Arc<dyn EmbeddingProvider>,
    ) -> Result<u64, EmbeddingError> {
        self.insert(provider.provider_id().to_owned(), Provider::Dense(provider))
    }

    pub fn register_sparse(
        &self,
        provider: Arc<dyn SparseEmbeddingProvider>,
    ) -> Result<u64, EmbeddingError> {
        let identity = provider.semantic_identity();
        identity.validate_retrieval()?;
        self.insert(identity.provider_id, Provider::Sparse(provider))
    }

    pub fn register_rerank(
        &self,
        provider: Arc<dyn RerankProvider>,
    ) -> Result<u64, EmbeddingError> {
        let identity = provider.semantic_identity();
        identity.validate_retrieval()?;
        self.insert(identity.provider_id, Provider::Rerank(provider))
    }

    fn insert(&self, id: String, provider: Provider) -> Result<u64, EmbeddingError> {
        let mut providers = self
            .inner
            .write()
            .unwrap_or_else(|error| error.into_inner());
        if providers.contains_key(&id) {
            return Err(EmbeddingError::ProviderAlreadyRegistered(id));
        }
        providers.insert(
            id,
            ProviderEntry {
                generation: 1,
                provider,
            },
        );
        Ok(1)
    }

    /// Compatibility entry point for 0.60.3 Kit clients. Duplicate IDs keep
    /// the existing provider instead of silently replacing it.
    #[deprecated(note = "use register_new and handle duplicate provider IDs")]
    pub fn register(&self, provider: Arc<dyn EmbeddingProvider>) {
        let _ = self.register_new(provider);
    }

    pub fn replace(
        &self,
        expected_generation: u64,
        provider: Arc<dyn EmbeddingProvider>,
    ) -> Result<u64, EmbeddingError> {
        let id = provider.provider_id().to_owned();
        let new_identity = provider.semantic_identity();
        let mut providers = self
            .inner
            .write()
            .unwrap_or_else(|error| error.into_inner());
        let entry = providers
            .get_mut(&id)
            .ok_or_else(|| EmbeddingError::ProviderNotFound(id.clone()))?;
        if entry.generation != expected_generation {
            return Err(EmbeddingError::ProviderGenerationMismatch {
                provider: id,
                expected: expected_generation,
                actual: entry.generation,
            });
        }
        if !matches!(entry.provider, Provider::Dense(_)) {
            return Err(EmbeddingError::Execution(
                "cannot replace a retrieval provider with a dense provider".into(),
            ));
        }
        let existing_identity = entry.provider.semantic_identity();
        if existing_identity.versioned_identity_key() == new_identity.versioned_identity_key()
            && existing_identity != new_identity
        {
            return Err(EmbeddingError::SemanticIdentityImmutable {
                provider: id,
                provider_version: new_identity.provider_version,
                model_id: new_identity.model_id,
                model_version: new_identity.model_version,
            });
        }
        entry.generation = entry.generation.saturating_add(1);
        entry.provider = Provider::Dense(provider);
        Ok(entry.generation)
    }

    pub(crate) fn unregister_unreferenced(
        &self,
        provider_id: &str,
        references: usize,
    ) -> Result<bool, EmbeddingError> {
        if references != 0 {
            return Err(EmbeddingError::ProviderInUse {
                provider: provider_id.to_owned(),
                references,
            });
        }
        Ok(self
            .inner
            .write()
            .unwrap_or_else(|error| error.into_inner())
            .remove(provider_id)
            .is_some())
    }

    pub fn get(&self, provider_id: &str) -> Option<Arc<dyn EmbeddingProvider>> {
        self.get_with_generation(provider_id).map(|(_, p)| p)
    }
    pub fn get_with_generation(
        &self,
        provider_id: &str,
    ) -> Option<(u64, Arc<dyn EmbeddingProvider>)> {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(provider_id)
            .and_then(|e| match &e.provider {
                Provider::Dense(p) => Some((e.generation, Arc::clone(p))),
                _ => None,
            })
    }
    pub fn generation(&self, provider_id: &str) -> Option<u64> {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(provider_id)
            .map(|e| e.generation)
    }
    pub fn list_ids(&self) -> Vec<String> {
        self.inner
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .keys()
            .cloned()
            .collect()
    }

    pub fn status(&self, provider_id: &str) -> Option<ProviderStatus> {
        let providers = self.inner.read().unwrap_or_else(|error| error.into_inner());
        let entry = providers.get(provider_id)?;
        let identity = entry.provider.semantic_identity();
        Some(ProviderStatus {
            provider_id: provider_id.to_owned(),
            model_id: identity.model_id.clone(),
            model_version: identity.model_version.clone(),
            generation: entry.generation,
            health: entry.provider.health(),
            semantic_identity: identity,
        })
    }
    pub fn resolve(
        &self,
        source: &EmbeddingSource,
    ) -> Result<Arc<dyn EmbeddingProvider>, EmbeddingError> {
        Ok(self.resolve_with_generation(source)?.1)
    }
    pub fn resolve_with_generation(
        &self,
        source: &EmbeddingSource,
    ) -> Result<(u64, Arc<dyn EmbeddingProvider>), EmbeddingError> {
        if matches!(source, EmbeddingSource::GeneratedSparse { .. }) {
            return Err(EmbeddingError::Execution(
                "managed sparse requires a sparse provider".into(),
            ));
        }
        let provider_id = source
            .provider_id()
            .ok_or(EmbeddingError::SuppliedByApplication)?;
        self.get_with_generation(provider_id)
            .ok_or_else(|| EmbeddingError::ProviderNotFound(provider_id.to_owned()))
    }
    pub fn resolve_by_semantic_identity(
        &self,
        identity: &EmbeddingProviderRef,
    ) -> Result<(u64, Arc<dyn EmbeddingProvider>), EmbeddingError> {
        let providers = self.inner.read().unwrap_or_else(|e| e.into_inner());
        for entry in providers.values() {
            let Provider::Dense(p) = &entry.provider else {
                continue;
            };
            if &p.semantic_identity() == identity {
                return Ok((entry.generation, Arc::clone(p)));
            }
        }
        Err(EmbeddingError::ProviderNotFound(format!(
            "semantic identity provider_id={} model_id={} model_version={}",
            identity.provider_id, identity.model_id, identity.model_version
        )))
    }

    pub fn embed(
        &self,
        source: &EmbeddingSource,
        texts: &[&str],
        expected_dim: u32,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        self.embed_controlled(
            source,
            texts,
            expected_dim,
            &crate::ExecutionControl::new(None),
            "embedding",
            EmbeddingLimits::default(),
        )
    }

    pub fn embed_controlled(
        &self,
        source: &EmbeddingSource,
        texts: &[&str],
        expected_dim: u32,
        control: &crate::ExecutionControl,
        trace_id: &str,
        limits: EmbeddingLimits,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        control
            .checkpoint()
            .map_err(|error| EmbeddingError::Execution(error.to_string()))?;
        validate_request(texts, expected_dim, limits)?;
        let provider = self.resolve(source)?;
        validate_identity(source, provider.as_ref())?;
        if provider.health() == ProviderHealth::Unavailable {
            return Err(EmbeddingError::ProviderFailed {
                provider: provider.provider_id().to_owned(),
                message: "provider unavailable".into(),
            });
        }
        if provider.dimension() != expected_dim {
            return Err(EmbeddingError::DimensionMismatch {
                expected: expected_dim,
                got: provider.dimension(),
            });
        }
        let response = provider.embed(EmbeddingRequest {
            texts,
            control,
            trace_id,
        })?;
        control
            .checkpoint()
            .map_err(|error| EmbeddingError::Execution(error.to_string()))?;
        validate_response(
            provider.as_ref(),
            texts.len(),
            expected_dim,
            limits,
            &response.vectors,
        )?;
        Ok(response.vectors)
    }

    /// Async provider execution for server/runtime callers.
    ///
    /// Blocking local providers run under a bounded semaphore on Tokio's
    /// blocking pool. Remote providers must implement `embed_async`; both
    /// paths stop waiting when the execution control is cancelled or expires.
    pub async fn embed_async_controlled(
        &self,
        source: &EmbeddingSource,
        texts: &[&str],
        expected_dim: u32,
        control: &crate::ExecutionControl,
        trace_id: &str,
        limits: EmbeddingLimits,
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        control
            .checkpoint()
            .map_err(|error| EmbeddingError::Execution(error.to_string()))?;
        validate_request(texts, expected_dim, limits)?;
        let provider = self.resolve(source)?;
        validate_identity(source, provider.as_ref())?;
        if provider.health() == ProviderHealth::Unavailable {
            return Err(EmbeddingError::ProviderFailed {
                provider: provider.provider_id().to_owned(),
                message: "provider unavailable".into(),
            });
        }
        if provider.dimension() != expected_dim {
            return Err(EmbeddingError::DimensionMismatch {
                expected: expected_dim,
                got: provider.dimension(),
            });
        }

        let response = match provider.execution_mode() {
            ProviderExecutionMode::Cooperative | ProviderExecutionMode::Remote => {
                let request = EmbeddingRequest {
                    texts,
                    control,
                    trace_id,
                };
                tokio::select! {
                    result = provider.embed_async(request) => result?,
                    _ = control.cancelled() => {
                        return Err(execution_stopped(control));
                    }
                }
            }
            ProviderExecutionMode::Blocking => {
                let permit = tokio::select! {
                    result = Arc::clone(&self.blocking_slots).acquire_owned() => {
                        result.map_err(|_| EmbeddingError::Execution(
                            "embedding blocking executor closed".into()
                        ))?
                    }
                    _ = control.cancelled() => {
                        return Err(execution_stopped(control));
                    }
                };
                let provider = Arc::clone(&provider);
                let owned_texts = texts
                    .iter()
                    .map(|text| (*text).to_owned())
                    .collect::<Vec<_>>();
                let owned_control = control.clone();
                let owned_trace_id = trace_id.to_owned();
                let task = tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    let text_refs = owned_texts.iter().map(String::as_str).collect::<Vec<_>>();
                    provider.embed(EmbeddingRequest {
                        texts: &text_refs,
                        control: &owned_control,
                        trace_id: &owned_trace_id,
                    })
                });
                tokio::select! {
                    result = task => {
                        result
                            .map_err(|error| EmbeddingError::Execution(
                                format!("embedding blocking task failed: {error}")
                            ))??
                    }
                    _ = control.cancelled() => {
                        return Err(execution_stopped(control));
                    }
                }
            }
        };

        control
            .checkpoint()
            .map_err(|error| EmbeddingError::Execution(error.to_string()))?;
        validate_response(
            provider.as_ref(),
            texts.len(),
            expected_dim,
            limits,
            &response.vectors,
        )?;
        Ok(response.vectors)
    }
}

/// Only constructed inside an authorized database read or write attempt.
pub(crate) struct RetrievalProviders<'a> {
    pub registry: &'a EmbeddingProviderRegistry,
    pub control: &'a crate::ExecutionControl,
    pub governor: &'a crate::memory::MemoryGovernor,
    pub check_security: &'a dyn Fn() -> crate::Result<()>,
}

impl RetrievalProviders<'_> {
    pub fn reserve(&self, bytes: usize) -> crate::Result<crate::memory::Reservation> {
        self.governor
            .try_reserve(bytes as u64, crate::memory::MemoryClass::AiCandidates)
            .map_err(|e| crate::MongrelError::ResourceLimitExceeded {
                resource: "retrieval memory",
                requested: bytes,
                limit: match e {
                    crate::memory::MemoryError::Exhausted { available, .. } => available as usize,
                    _ => 0,
                },
            })
    }

    fn call<T>(
        &self,
        identity: &EmbeddingProviderRef,
        texts: &[&str],
        output_bytes: usize,
        invoke: impl FnOnce(&Provider) -> Result<T, EmbeddingError>,
    ) -> crate::Result<T> {
        use crate::MongrelError::{EmbeddingIdentity, InvalidArgument};
        let limits = EmbeddingLimits::default();
        self.control.checkpoint()?;
        validate_request(texts, 1, limits).map_err(EmbeddingIdentity)?;
        if texts.iter().any(|text| text.trim().is_empty()) {
            return Err(InvalidArgument("empty provider input".into()));
        }
        let _reservation =
            self.reserve(output_bytes + texts.iter().map(|s| s.len()).sum::<usize>())?;
        let id = &identity.provider_id;
        let provider = self
            .registry
            .inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(id)
            .ok_or_else(|| EmbeddingIdentity(EmbeddingError::ProviderNotFound(id.clone())))?
            .provider
            .clone();
        let check = || {
            self.control.checkpoint()?;
            let actual = provider.semantic_identity();
            if &actual != identity {
                return Err(EmbeddingIdentity(
                    EmbeddingError::ProviderIdentityMismatch {
                        expected: format!("{:x?}", identity.fingerprint_sha256()),
                        got: format!("{:x?}", actual.fingerprint_sha256()),
                    },
                ));
            }
            let current = self
                .registry
                .inner
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if !current
                .get(id)
                .is_some_and(|entry| match (&provider, &entry.provider) {
                    (Provider::Sparse(a), Provider::Sparse(b)) => Arc::ptr_eq(a, b),
                    (Provider::Rerank(a), Provider::Rerank(b)) => Arc::ptr_eq(a, b),
                    _ => false,
                })
            {
                return Err(crate::MongrelError::Conflict(
                    "retrieval provider changed".into(),
                ));
            }
            drop(current);
            (self.check_security)()
        };
        if provider.health() == ProviderHealth::Unavailable {
            return Err(EmbeddingIdentity(EmbeddingError::ProviderFailed {
                provider: id.clone(),
                message: "unavailable".into(),
            }));
        }
        let _permit = self.registry.blocking_slots.try_acquire().map_err(|_| {
            EmbeddingIdentity(EmbeddingError::ProviderFailed {
                provider: id.clone(),
                message: "concurrency limit reached".into(),
            })
        })?;
        check()?;
        let start = std::time::Instant::now();
        let result = invoke(&provider);
        crate::QueryTrace::record(|trace| {
            trace.provider_nanos += start.elapsed().as_nanos() as u64
        });
        check()?;
        result.map_err(EmbeddingIdentity)
    }

    pub fn sparse(
        &self,
        source: &EmbeddingSource,
        role: SparseRole,
        texts: &[&str],
    ) -> crate::Result<Vec<Vec<(u32, f32)>>> {
        use crate::MongrelError::{EmbeddingIdentity, InvalidArgument};
        let EmbeddingSource::GeneratedSparse {
            provider,
            max_terms_doc,
            max_terms_query,
            ..
        } = source
        else {
            return Err(InvalidArgument(
                "LearnedSparse requires a managed sparse column".into(),
            ));
        };
        let cap = match role {
            SparseRole::Document => *max_terms_doc,
            SparseRole::Query => *max_terms_query,
        };
        let budget = (provider.dimension as usize)
            .saturating_mul(texts.len())
            .saturating_mul(8)
            .min(DEFAULT_MAX_EMBEDDING_OUTPUT_BYTES);
        let mut vectors = self.call(provider, texts, budget, |p| match p {
            Provider::Sparse(p) => p.embed_sparse(role, texts, self.control),
            _ => Err(EmbeddingError::Execution("expected sparse provider".into())),
        })?;
        if vectors.len() != texts.len() {
            return Err(EmbeddingIdentity(EmbeddingError::OutputCountMismatch {
                expected: texts.len(),
                got: vectors.len(),
            }));
        }
        let mut remaining = budget / 8;
        for terms in &mut vectors {
            self.control.checkpoint()?;
            if terms.is_empty()
                || terms.len() > remaining
                || terms.len() > provider.dimension as usize
                || terms
                    .iter()
                    .any(|&(id, w)| id >= provider.dimension || !w.is_finite() || w <= 0.0)
            {
                return Err(InvalidArgument("invalid sparse provider output".into()));
            }
            remaining -= terms.len();
            terms.sort_unstable_by_key(|t| t.0);
            if terms.windows(2).any(|w| w[0].0 == w[1].0) {
                return Err(InvalidArgument("duplicate sparse provider token".into()));
            }
            if terms.len() > cap {
                terms.select_nth_unstable_by(cap, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                terms.truncate(cap);
                terms.sort_unstable_by_key(|t| t.0);
            }
        }
        Ok(vectors)
    }

    pub fn rerank(
        &self,
        identity: &EmbeddingProviderRef,
        query: &str,
        documents: &[&str],
    ) -> crate::Result<Vec<f64>> {
        let mut texts = documents.to_vec();
        texts.push(query);
        let scores = self.call(identity, &texts, documents.len() * 8, |p| match p {
            Provider::Rerank(p) => p.rerank(query, documents, self.control),
            _ => Err(EmbeddingError::Execution("expected rerank provider".into())),
        })?;
        if scores.len() != documents.len() || scores.iter().any(|s| !s.is_finite()) {
            return Err(crate::MongrelError::InvalidArgument(
                "invalid rerank provider output".into(),
            ));
        }
        Ok(scores)
    }
}

fn execution_stopped(control: &crate::ExecutionControl) -> EmbeddingError {
    let message = control
        .checkpoint()
        .expect_err("cancelled future completed without an execution error")
        .to_string();
    EmbeddingError::Execution(message)
}

fn validate_identity(
    source: &EmbeddingSource,
    provider: &dyn EmbeddingProvider,
) -> Result<(), EmbeddingError> {
    if let EmbeddingSource::GeneratedColumnSpec { spec } = source {
        if spec.normalization != provider.normalization() {
            return Err(EmbeddingError::NormalizationMismatch);
        }
        if spec.dimension != provider.dimension() {
            return Err(EmbeddingError::DimensionMismatch {
                expected: spec.dimension,
                got: provider.dimension(),
            });
        }
    }
    if source
        .provider_id()
        .is_some_and(|id| id != provider.provider_id())
    {
        return Err(EmbeddingError::ProviderIdentityMismatch {
            expected: source.provider_id().unwrap_or_default().to_owned(),
            got: provider.provider_id().to_owned(),
        });
    }
    if source
        .model_id()
        .is_some_and(|id| id != provider.model_id())
    {
        return Err(EmbeddingError::ModelIdentityMismatch {
            expected: source.model_id().unwrap_or_default().to_owned(),
            got: provider.model_id().to_owned(),
        });
    }
    if source
        .model_version()
        .is_some_and(|version| version != provider.model_version())
    {
        return Err(EmbeddingError::ModelVersionMismatch {
            expected: source.model_version().unwrap_or_default().to_owned(),
            got: provider.model_version().to_owned(),
        });
    }
    Ok(())
}

fn validate_request(
    texts: &[&str],
    dimension: u32,
    limits: EmbeddingLimits,
) -> Result<(), EmbeddingError> {
    if texts.len() > limits.max_texts {
        return Err(EmbeddingError::LimitExceeded {
            resource: "text count",
            requested: texts.len(),
            limit: limits.max_texts,
        });
    }
    if dimension > limits.max_dimension {
        return Err(EmbeddingError::LimitExceeded {
            resource: "dimension",
            requested: dimension as usize,
            limit: limits.max_dimension as usize,
        });
    }
    let mut total = 0usize;
    for text in texts {
        if text.len() > limits.max_text_bytes {
            return Err(EmbeddingError::LimitExceeded {
                resource: "text bytes",
                requested: text.len(),
                limit: limits.max_text_bytes,
            });
        }
        total = total.saturating_add(text.len());
    }
    if total > limits.max_total_input_bytes {
        return Err(EmbeddingError::LimitExceeded {
            resource: "total input bytes",
            requested: total,
            limit: limits.max_total_input_bytes,
        });
    }
    Ok(())
}

pub fn validate_response(
    provider: &dyn EmbeddingProvider,
    expected_count: usize,
    expected_dim: u32,
    limits: EmbeddingLimits,
    vectors: &[Vec<f32>],
) -> Result<(), EmbeddingError> {
    if vectors.len() != expected_count {
        return Err(EmbeddingError::OutputCountMismatch {
            expected: expected_count,
            got: vectors.len(),
        });
    }
    let output_bytes = vectors
        .len()
        .saturating_mul(expected_dim as usize)
        .saturating_mul(std::mem::size_of::<f32>());
    if output_bytes > limits.max_output_bytes {
        return Err(EmbeddingError::LimitExceeded {
            resource: "output bytes",
            requested: output_bytes,
            limit: limits.max_output_bytes,
        });
    }
    for vector in vectors {
        if vector.len() as u32 != expected_dim {
            return Err(EmbeddingError::DimensionMismatch {
                expected: expected_dim,
                got: vector.len() as u32,
            });
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(EmbeddingError::NonFiniteOutput);
        }
        if provider.normalization() == EmbeddingNormalization::L2 {
            let norm = vector
                .iter()
                .map(|value| (*value as f64) * (*value as f64))
                .sum::<f64>()
                .sqrt();
            if (norm - 1.0).abs() > 1e-4 {
                return Err(EmbeddingError::NormalizationMismatch);
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct FixedVectorProvider {
    pub id: String,
    pub model_id: String,
    pub model_version: String,
    pub normalization: EmbeddingNormalization,
    pub vector: Vec<f32>,
    pub provider_version: String,
    pub model_artifact_sha256: Option<[u8; 32]>,
    pub tokenizer_sha256: Option<[u8; 32]>,
    pub preprocessing_sha256: Option<[u8; 32]>,
}
impl FixedVectorProvider {
    pub fn new(
        id: impl Into<String>,
        model_id: impl Into<String>,
        model_version: impl Into<String>,
        normalization: EmbeddingNormalization,
        vector: Vec<f32>,
    ) -> Self {
        Self {
            id: id.into(),
            model_id: model_id.into(),
            model_version: model_version.into(),
            normalization,
            vector,
            provider_version: "1".into(),
            model_artifact_sha256: None,
            tokenizer_sha256: None,
            preprocessing_sha256: None,
        }
    }
    pub fn with_artifact_sha256(mut self, sha: [u8; 32]) -> Self {
        self.model_artifact_sha256 = Some(sha);
        self
    }
}
impl EmbeddingProvider for FixedVectorProvider {
    fn provider_id(&self) -> &str {
        &self.id
    }
    fn model_id(&self) -> &str {
        &self.model_id
    }
    fn model_version(&self) -> &str {
        &self.model_version
    }
    fn dimension(&self) -> u32 {
        self.vector.len() as u32
    }
    fn normalization(&self) -> EmbeddingNormalization {
        self.normalization
    }
    fn preprocessing_version(&self) -> &str {
        "fixed-test-v1"
    }
    fn provider_version(&self) -> &str {
        &self.provider_version
    }
    fn model_artifact_sha256(&self) -> [u8; 32] {
        self.model_artifact_sha256.unwrap_or_else(|| {
            let mut h = Sha256::new();
            h.update(b"model-artifact:");
            h.update(self.model_id.as_bytes());
            h.update([0]);
            h.update(self.model_version.as_bytes());
            h.finalize().into()
        })
    }
    fn tokenizer_sha256(&self) -> [u8; 32] {
        self.tokenizer_sha256.unwrap_or_else(|| {
            let mut h = Sha256::new();
            h.update(b"tokenizer:");
            h.update(self.model_id.as_bytes());
            h.update([0]);
            h.update(b"fixed-test-v1");
            h.finalize().into()
        })
    }
    fn preprocessing_sha256(&self) -> [u8; 32] {
        self.preprocessing_sha256.unwrap_or_else(|| {
            let mut h = Sha256::new();
            h.update(b"preprocessing:");
            h.update(b"fixed-test-v1");
            h.update([0]);
            h.update([self.normalization as u8]);
            h.finalize().into()
        })
    }
    fn embed(&self, request: EmbeddingRequest<'_>) -> Result<EmbeddingResponse, EmbeddingError> {
        request
            .control
            .checkpoint()
            .map_err(|e| EmbeddingError::Execution(e.to_string()))?;
        Ok(EmbeddingResponse {
            vectors: request.texts.iter().map(|_| self.vector.clone()).collect(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct EmbeddingModelMeta {
    pub provider_id: Option<String>,
    pub model_id: Option<String>,
    pub model_version: Option<String>,
    pub preprocessing_version: Option<String>,
    pub normalization: EmbeddingNormalization,
    pub dimension: u32,
    pub source_kind: Option<String>,
    #[serde(default)]
    pub semantic_identity: Option<EmbeddingProviderRef>,
}
impl EmbeddingModelMeta {
    pub fn from_provider(source: &EmbeddingSource, provider: &dyn EmbeddingProvider) -> Self {
        Self {
            provider_id: Some(provider.provider_id().to_owned()),
            model_id: Some(provider.model_id().to_owned()),
            model_version: Some(provider.model_version().to_owned()),
            preprocessing_version: Some(provider.preprocessing_version().to_owned()),
            normalization: provider.normalization(),
            dimension: provider.dimension(),
            source_kind: Some(source.label().to_owned()),
            semantic_identity: Some(provider.semantic_identity()),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSearchOptions {
    pub k: usize,
}
impl Default for TextSearchOptions {
    fn default() -> Self {
        Self { k: 10 }
    }
}
impl TextSearchOptions {
    pub fn new(k: usize) -> Self {
        Self { k }
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextRetrieveProvenance {
    pub semantic_identity: EmbeddingProviderRef,
    pub provider_registry_generation: u64,
    pub query_source_fingerprint: [u8; 32],
    pub embedding_column: u16,
}
#[derive(Debug, Clone, PartialEq)]
pub struct TextRetrieveResult {
    pub hits: Vec<crate::query::RetrieverHit>,
    pub provenance: TextRetrieveProvenance,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SlowBlockingProvider;

    impl EmbeddingProvider for SlowBlockingProvider {
        fn provider_id(&self) -> &str {
            "slow-blocking"
        }
        fn model_id(&self) -> &str {
            "slow"
        }
        fn model_version(&self) -> &str {
            "1"
        }
        fn dimension(&self) -> u32 {
            2
        }
        fn normalization(&self) -> EmbeddingNormalization {
            EmbeddingNormalization::None
        }
        fn preprocessing_version(&self) -> &str {
            "slow-v1"
        }
        fn execution_mode(&self) -> ProviderExecutionMode {
            ProviderExecutionMode::Blocking
        }
        fn embed(
            &self,
            request: EmbeddingRequest<'_>,
        ) -> Result<EmbeddingResponse, EmbeddingError> {
            std::thread::sleep(std::time::Duration::from_millis(50));
            Ok(EmbeddingResponse {
                vectors: request.texts.iter().map(|_| vec![1.0, 2.0]).collect(),
            })
        }
    }

    fn provider() -> Arc<FixedVectorProvider> {
        Arc::new(FixedVectorProvider::new(
            "local-test",
            "fixed",
            "1",
            EmbeddingNormalization::L2,
            vec![0.0, 1.0],
        ))
    }

    fn source() -> EmbeddingSource {
        EmbeddingSource::GeneratedColumnSpec {
            spec: GeneratedEmbeddingSpec {
                provider_id: "local-test".into(),
                model_id: "fixed".into(),
                model_version: "1".into(),
                source_columns: vec![1],
                input_template: "{text}".into(),
                dimension: 2,
                normalization: EmbeddingNormalization::L2,
                failure_policy: EmbeddingFailurePolicy::AbortWrite,
            },
        }
    }

    #[test]
    fn registration_requires_expected_generation() {
        let registry = EmbeddingProviderRegistry::new();
        assert_eq!(registry.register_new(provider()).unwrap(), 1);
        assert!(matches!(
            registry.register_new(provider()),
            Err(EmbeddingError::ProviderAlreadyRegistered(_))
        ));
        assert!(matches!(
            registry.replace(9, provider()),
            Err(EmbeddingError::ProviderGenerationMismatch { .. })
        ));
        assert_eq!(registry.replace(1, provider()).unwrap(), 2);
        assert_eq!(registry.status("local-test").unwrap().generation, 2);
    }

    #[test]
    fn validates_count_dimension_finiteness_limits_and_cancellation() {
        let registry = EmbeddingProviderRegistry::new();
        registry.register_new(provider()).unwrap();
        assert_eq!(registry.embed(&source(), &["a", "b"], 2).unwrap().len(), 2);
        let control = crate::ExecutionControl::new(None);
        control.cancel(crate::CancellationReason::ClientRequest);
        assert!(matches!(
            registry.embed_controlled(
                &source(),
                &["a"],
                2,
                &control,
                "cancelled",
                EmbeddingLimits::default(),
            ),
            Err(EmbeddingError::Execution(_))
        ));
        assert!(matches!(
            registry.embed_controlled(
                &source(),
                &["too long"],
                2,
                &crate::ExecutionControl::new(None),
                "bounded",
                EmbeddingLimits {
                    max_text_bytes: 2,
                    ..EmbeddingLimits::default()
                },
            ),
            Err(EmbeddingError::LimitExceeded { .. })
        ));
    }

    #[test]
    fn legacy_local_model_path_is_process_local_only() {
        let source = EmbeddingSource::LocalModel {
            model_id: "legacy".into(),
            model_path: "/node-only/model.onnx".into(),
        };
        let encoded = serde_json::to_string(&source).unwrap();
        assert!(!encoded.contains("node-only"));
        assert_eq!(
            serde_json::from_str::<EmbeddingSource>(&encoded).unwrap(),
            EmbeddingSource::LocalModel {
                model_id: "legacy".into(),
                model_path: std::path::PathBuf::new(),
            }
        );
    }

    struct WrongCount;
    impl EmbeddingProvider for WrongCount {
        fn provider_id(&self) -> &str {
            "wrong"
        }
        fn model_id(&self) -> &str {
            "wrong-model"
        }
        fn model_version(&self) -> &str {
            "1"
        }
        fn dimension(&self) -> u32 {
            2
        }
        fn normalization(&self) -> EmbeddingNormalization {
            EmbeddingNormalization::None
        }
        fn preprocessing_version(&self) -> &str {
            "1"
        }
        fn embed(
            &self,
            _request: EmbeddingRequest<'_>,
        ) -> Result<EmbeddingResponse, EmbeddingError> {
            Ok(EmbeddingResponse {
                vectors: Vec::new(),
            })
        }
    }

    #[test]
    fn rejects_wrong_output_count() {
        let registry = EmbeddingProviderRegistry::new();
        registry.register_new(Arc::new(WrongCount)).unwrap();
        let source = EmbeddingSource::ConfiguredModel {
            provider_id: "wrong".into(),
            model_id: "wrong-model".into(),
            model_version: "1".into(),
        };
        assert!(matches!(
            registry.embed(&source, &["a"], 2),
            Err(EmbeddingError::OutputCountMismatch {
                expected: 1,
                got: 0
            })
        ));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn async_path_bounds_blocking_provider_and_honors_deadline() {
        let registry = EmbeddingProviderRegistry::with_max_blocking_concurrency(1);
        registry
            .register_new(Arc::new(SlowBlockingProvider))
            .unwrap();
        let source = EmbeddingSource::ConfiguredModel {
            provider_id: "slow-blocking".into(),
            model_id: "slow".into(),
            model_version: "1".into(),
        };
        let control = crate::ExecutionControl::with_timeout(std::time::Duration::from_millis(5));
        assert!(matches!(
            registry
                .embed_async_controlled(
                    &source,
                    &["text"],
                    2,
                    &control,
                    "deadline-test",
                    EmbeddingLimits::default(),
                )
                .await,
            Err(EmbeddingError::Execution(_))
        ));
    }
}
