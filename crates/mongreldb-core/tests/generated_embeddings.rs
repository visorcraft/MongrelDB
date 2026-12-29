use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use mongreldb_core::schema::{ColumnDef, ColumnFlags, Schema, TypeId};
use mongreldb_core::{
    CancellationReason, Database, EmbeddingError, EmbeddingFailurePolicy,
    EmbeddingGenerationStatus, EmbeddingNormalization, EmbeddingProvider, EmbeddingRequest,
    EmbeddingResponse, EmbeddingSource, ExecutionControl, GeneratedEmbeddingSpec, Permission,
    PolicyCommand, RowPolicy, SecurityCatalog, SecurityExpr, StoredTrigger, TriggerCell,
    TriggerDefinition, TriggerEvent, TriggerProgram, TriggerStep, TriggerTarget, TriggerTiming,
    TriggerValue, Value,
};
use sha2::{Digest, Sha256};
use tempfile::tempdir;

#[derive(Clone, Copy)]
enum ProviderOutput {
    Valid,
    Failed,
    Empty,
    WrongDimension,
    NonFinite,
}

struct TextProvider {
    calls: Arc<AtomicUsize>,
    output: ProviderOutput,
    model_version: &'static str,
}

impl TextProvider {
    fn valid() -> Self {
        Self {
            calls: Arc::new(AtomicUsize::new(0)),
            output: ProviderOutput::Valid,
            model_version: "1",
        }
    }

    fn with_output(calls: Arc<AtomicUsize>, output: ProviderOutput) -> Self {
        Self {
            calls,
            output,
            model_version: "1",
        }
    }
}

impl EmbeddingProvider for TextProvider {
    fn provider_id(&self) -> &str {
        "text-test"
    }

    fn model_id(&self) -> &str {
        "length-and-sum"
    }

    fn model_version(&self) -> &str {
        self.model_version
    }

    fn dimension(&self) -> u32 {
        2
    }

    fn normalization(&self) -> EmbeddingNormalization {
        EmbeddingNormalization::None
    }

    fn preprocessing_version(&self) -> &str {
        "raw-utf8-v1"
    }

    fn embed(&self, request: EmbeddingRequest<'_>) -> Result<EmbeddingResponse, EmbeddingError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        match self.output {
            ProviderOutput::Valid => Ok(EmbeddingResponse {
                vectors: request
                    .texts
                    .iter()
                    .map(|text| {
                        vec![
                            text.len() as f32,
                            text.bytes().map(u32::from).sum::<u32>() as f32,
                        ]
                    })
                    .collect(),
            }),
            ProviderOutput::Failed => Err(EmbeddingError::ProviderFailed {
                provider: self.provider_id().into(),
                message: "injected failure".into(),
            }),
            ProviderOutput::Empty => Ok(EmbeddingResponse {
                vectors: Vec::new(),
            }),
            ProviderOutput::WrongDimension => Ok(EmbeddingResponse {
                vectors: vec![vec![1.0]],
            }),
            ProviderOutput::NonFinite => Ok(EmbeddingResponse {
                vectors: vec![vec![f32::NAN, 0.0]],
            }),
        }
    }
}

fn schema() -> Schema {
    Schema {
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
                name: "text".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "embedding".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: Some(EmbeddingSource::GeneratedColumnSpec {
                    spec: GeneratedEmbeddingSpec {
                        provider_id: "text-test".into(),
                        model_id: "length-and-sum".into(),
                        model_version: "1".into(),
                        source_columns: vec![2],
                        input_template: "{text}".into(),
                        dimension: 2,
                        normalization: EmbeddingNormalization::None,
                        failure_policy: EmbeddingFailurePolicy::AbortWrite,
                    },
                }),
            },
        ],
        ..Schema::default()
    }
}

fn assert_generated(value: &Value, vector: &[f32], source: &str) {
    assert_eq!(value.as_embedding(), Some(vector));
    let metadata = value.generated_embedding_metadata().unwrap();
    assert_eq!(metadata.provider_id, "text-test");
    assert_eq!(metadata.model_id, "length-and-sum");
    assert_eq!(metadata.model_version, "1");
    assert_eq!(metadata.preprocessing_version, "raw-utf8-v1");
    assert_eq!(
        metadata.source_fingerprint,
        <[u8; 32]>::from(Sha256::digest(source.as_bytes()))
    );
    assert_eq!(metadata.status, EmbeddingGenerationStatus::Ready);
    assert_eq!(metadata.last_error_category, None);
    assert_eq!(metadata.attempt_count, 1);
    assert_eq!(metadata.semantic_identity.provider_id, "text-test");
    assert_eq!(metadata.semantic_identity.model_id, "length-and-sum");
    assert_eq!(metadata.semantic_identity.model_version, "1");
    assert_eq!(metadata.semantic_identity.dimension, 2);
    assert_eq!(metadata.provider_registry_generation, 1);
}

#[test]
fn insert_and_update_materialize_generated_embeddings() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.embedding_providers()
        .register_new(Arc::new(TextProvider::valid()))
        .unwrap();
    db.create_table("documents", schema()).unwrap();

    let mut insert = db.begin();
    insert
        .put(
            "documents",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"cat".to_vec()))],
        )
        .unwrap();
    insert.commit().unwrap();

    let row = db.rows_for("documents", None).unwrap().remove(0);
    assert_generated(row.columns.get(&3).unwrap(), &[3.0, 312.0], "cat");

    let mut update = db.begin();
    update
        .update_many(
            "documents",
            vec![(row.row_id, vec![(2, Value::Bytes(b"horse".to_vec()))])],
        )
        .unwrap();
    update.commit().unwrap();

    let row = db.rows_for("documents", None).unwrap().remove(0);
    assert_generated(row.columns.get(&3).unwrap(), &[5.0, 545.0], "horse");

    db.table("documents").unwrap().lock().flush().unwrap();
    drop(db);
    let reopened = Database::open(dir.path()).unwrap();
    let row = reopened.rows_for("documents", None).unwrap().remove(0);
    assert_generated(row.columns.get(&3).unwrap(), &[5.0, 545.0], "horse");
}

#[test]
fn provider_failures_and_invalid_outputs_roll_back_source_rows() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("documents", schema()).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut generation = db
        .embedding_providers()
        .register_new(Arc::new(TextProvider::with_output(
            Arc::clone(&calls),
            ProviderOutput::Failed,
        )))
        .unwrap();

    for (id, output) in [
        (1, ProviderOutput::Failed),
        (2, ProviderOutput::Empty),
        (3, ProviderOutput::WrongDimension),
        (4, ProviderOutput::NonFinite),
    ] {
        if id != 1 {
            generation = db
                .embedding_providers()
                .replace(
                    generation,
                    Arc::new(TextProvider::with_output(Arc::clone(&calls), output)),
                )
                .unwrap();
        }
        let mut transaction = db.begin();
        transaction
            .put(
                "documents",
                vec![(1, Value::Int64(id)), (2, Value::Bytes(b"secret".to_vec()))],
            )
            .unwrap();
        assert!(transaction.commit().is_err());
        assert!(db.rows_for("documents", None).unwrap().is_empty());
    }
    assert_eq!(calls.load(Ordering::Relaxed), 4);

    drop(db);
    let reopened = Database::open(dir.path()).unwrap();
    assert!(reopened.rows_for("documents", None).unwrap().is_empty());
}

#[test]
fn model_version_cancellation_and_deadline_abort_before_wal() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("documents", schema()).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let generation = db
        .embedding_providers()
        .register_new(Arc::new(TextProvider {
            calls: Arc::clone(&calls),
            output: ProviderOutput::Valid,
            model_version: "2",
        }))
        .unwrap();

    let mut transaction = db.begin();
    transaction
        .put(
            "documents",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"one".to_vec()))],
        )
        .unwrap();
    assert!(transaction.commit().is_err());
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    db.embedding_providers()
        .replace(
            generation,
            Arc::new(TextProvider::with_output(
                Arc::clone(&calls),
                ProviderOutput::Valid,
            )),
        )
        .unwrap();

    for (id, control) in [
        {
            let control = ExecutionControl::new(None);
            control.cancel(CancellationReason::ClientRequest);
            (2, control)
        },
        (3, ExecutionControl::with_timeout(Duration::ZERO)),
    ] {
        let mut transaction = db.begin();
        transaction
            .put(
                "documents",
                vec![(1, Value::Int64(id)), (2, Value::Bytes(b"two".to_vec()))],
            )
            .unwrap();
        assert!(transaction.commit_controlled(&control, || Ok(())).is_err());
    }
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(db.rows_for("documents", None).unwrap().is_empty());
}

#[test]
fn triggers_run_before_generated_embedding_materialization() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.embedding_providers()
        .register_new(Arc::new(TextProvider::valid()))
        .unwrap();
    db.create_table("documents", schema()).unwrap();
    db.create_trigger(
        StoredTrigger::new(
            "replace_text",
            TriggerDefinition {
                target: TriggerTarget::Table("documents".into()),
                timing: TriggerTiming::Before,
                event: TriggerEvent::Insert,
                update_of: Vec::new(),
                target_columns: Vec::new(),
                when: None,
                program: TriggerProgram {
                    steps: vec![TriggerStep::SetNew {
                        cells: vec![TriggerCell {
                            column_id: 2,
                            value: TriggerValue::Literal(Value::Bytes(b"dog".to_vec())),
                        }],
                    }],
                },
            },
            0,
        )
        .unwrap(),
    )
    .unwrap();

    let mut transaction = db.begin();
    transaction
        .put(
            "documents",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"cat".to_vec()))],
        )
        .unwrap();
    transaction.commit().unwrap();

    let row = db.rows_for("documents", None).unwrap().remove(0);
    assert_eq!(row.columns.get(&2), Some(&Value::Bytes(b"dog".to_vec())));
    assert_generated(row.columns.get(&3).unwrap(), &[3.0, 314.0], "dog");
}

#[test]
fn rls_rejection_happens_before_provider_receives_input() {
    let dir = tempdir().unwrap();
    let admin = Database::create_with_credentials(dir.path(), "admin", "admin-password").unwrap();
    admin.create_table("documents", schema()).unwrap();
    admin.create_user("alice", "alice-password").unwrap();
    admin.create_role("writer").unwrap();
    admin
        .grant_permission(
            "writer",
            Permission::Insert {
                table: "documents".into(),
            },
        )
        .unwrap();
    admin.grant_role("alice", "writer").unwrap();
    admin
        .set_security_catalog(SecurityCatalog {
            rls_tables: vec!["documents".into()],
            policies: vec![RowPolicy {
                name: "owner_only".into(),
                table: "documents".into(),
                command: PolicyCommand::Insert,
                subjects: vec!["public".into()],
                permissive: true,
                using: None,
                with_check: Some(SecurityExpr::ColumnEqCurrentUser { column: 2 }),
            }],
            masks: Vec::new(),
        })
        .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    admin
        .embedding_providers()
        .register_new(Arc::new(TextProvider::with_output(
            Arc::clone(&calls),
            ProviderOutput::Valid,
        )))
        .unwrap();
    let alice = admin.resolve_principal("alice").unwrap();

    let mut transaction = admin.begin_as(Some(alice));
    transaction
        .put(
            "documents",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"bob".to_vec()))],
        )
        .unwrap();
    assert!(transaction.commit().is_err());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn replication_applies_committed_vectors_without_provider() {
    let dir = tempdir().unwrap();
    let leader_path = dir.path().join("leader");
    let follower_path = dir.path().join("follower");
    let leader = Database::create(&leader_path).unwrap();
    leader
        .embedding_providers()
        .register_new(Arc::new(TextProvider::valid()))
        .unwrap();
    leader.create_table("documents", schema()).unwrap();

    let snapshot = leader.replication_snapshot().unwrap();
    snapshot.install(&follower_path).unwrap();

    let mut transaction = leader.begin();
    transaction
        .put(
            "documents",
            vec![(1, Value::Int64(1)), (2, Value::Bytes(b"cat".to_vec()))],
        )
        .unwrap();
    transaction.commit().unwrap();
    let batch = leader.replication_batch_since(snapshot.epoch()).unwrap();

    let follower = Database::open(&follower_path).unwrap();
    assert!(follower.embedding_providers().list_ids().is_empty());
    follower.append_replication_batch(&batch).unwrap();
    drop(follower);
    let follower = Database::open(&follower_path).unwrap();
    assert!(follower.embedding_providers().list_ids().is_empty());
    let row = follower.rows_for("documents", None).unwrap().remove(0);
    assert_generated(row.columns.get(&3).unwrap(), &[3.0, 312.0], "cat");
}

#[test]
fn managed_writes_reject_supplied_vectors_but_preserve_update_preimages() {
    use mongreldb_core::MongrelError;
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.embedding_providers()
        .register_new(Arc::new(TextProvider::valid()))
        .unwrap();
    let mut definition = schema();
    definition.columns.push(ColumnDef {
        id: 4,
        name: "counter".into(),
        ty: TypeId::Int64,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    db.create_table("docs", definition).unwrap();
    let source = |id| {
        vec![
            (1, Value::Int64(id)),
            (2, Value::Bytes(b"cat".to_vec())),
            (4, Value::Int64(0)),
        ]
    };
    db.bulk_load("docs", vec![source(1)]).unwrap();
    let old = db.rows_for("docs", None).unwrap().remove(0);
    let generated = old.columns[&3].clone();
    let mut forged = generated.clone();
    let Value::GeneratedEmbedding(ref mut value) = forged else {
        panic!()
    };
    value.metadata.semantic_identity.model_artifact_sha256 = [7; 32];
    for vector in [Value::Embedding(vec![9.0, 9.0]), generated.clone(), forged] {
        let mut cells = source(2);
        cells.push((3, vector.clone()));
        let mut tx = db.begin();
        tx.put("docs", cells.clone()).unwrap();
        assert!(matches!(
            tx.commit(),
            Err(MongrelError::EmbeddingIdentity(_))
        ));
        assert!(matches!(
            db.bulk_load("docs", vec![cells.clone()]),
            Err(MongrelError::EmbeddingIdentity(_))
        ));
        let handle = db.table("docs").unwrap();
        assert!(matches!(
            handle.lock().put(cells.clone()),
            Err(MongrelError::EmbeddingIdentity(_))
        ));
        assert!(matches!(
            handle.lock().put_batch(vec![cells]),
            Err(MongrelError::EmbeddingIdentity(_))
        ));
        if vector != generated {
            let mut tx = db.begin();
            tx.update_many("docs", vec![(old.row_id, vec![(3, vector)])])
                .unwrap();
            assert!(matches!(
                tx.commit(),
                Err(MongrelError::EmbeddingIdentity(_))
            ));
        }
    }
    let mut tx = db.begin();
    tx.update_many(
        "docs",
        vec![(
            old.row_id,
            vec![(3, generated.clone()), (4, Value::Int64(1))],
        )],
    )
    .unwrap();
    tx.commit().unwrap();
    let rows = db.rows_for("docs", None).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].columns[&3], generated);
    assert_eq!(rows[0].columns[&4], Value::Int64(1));
}

#[test]
fn legacy_embedding_sources_require_an_explicit_input_mapping() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    for (name, source) in [
        (
            "configured",
            EmbeddingSource::ConfiguredModel {
                provider_id: "p".into(),
                model_id: "m".into(),
                model_version: "1".into(),
            },
        ),
        (
            "generated",
            EmbeddingSource::GeneratedColumn {
                provider: "p".into(),
            },
        ),
        (
            "local",
            EmbeddingSource::LocalModel {
                model_id: "m".into(),
                model_path: Default::default(),
            },
        ),
    ] {
        let mut definition = schema();
        definition.columns[2].embedding_source = Some(source);
        db.create_table(name, definition).unwrap();
        let mut cells = vec![(1, Value::Int64(1)), (2, Value::Bytes(b"cat".to_vec()))];
        for _ in 0..2 {
            let error = db.bulk_load(name, vec![cells.clone()]).unwrap_err();
            assert!(error.to_string().contains("GeneratedColumnSpec"), "{error}");
            cells.push((3, Value::Embedding(vec![1.0, 2.0])));
        }
    }
}
