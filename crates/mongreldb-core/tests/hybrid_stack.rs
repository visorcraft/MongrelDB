use mongreldb_core::query::{
    encode_sparse_vector, AiExecutionContext, Condition, Fusion, NamedRetriever, Rerank, Retriever,
    RetrieverScore, SearchAfter, SearchRequest,
};
use mongreldb_core::schema::{
    AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId,
};
use mongreldb_core::{
    ColumnMask, Database, EmbeddingError, EmbeddingProviderRef, EmbeddingSource, ExecutionControl,
    MaskStrategy, Permission, PolicyCommand, Principal, Query, RerankProvider, RowId, RowPolicy,
    SecurityCatalog, SecurityExpr, SparseEmbeddingProvider, SparseRole, Value,
};
use std::sync::{Arc, Mutex};
use tempfile::tempdir;

fn identity(name: &str) -> EmbeddingProviderRef {
    EmbeddingProviderRef {
        provider_id: name.into(),
        provider_version: "1".into(),
        model_id: name.into(),
        model_version: "v1".into(),
        model_artifact_sha256: [1; 32],
        tokenizer_sha256: [2; 32],
        preprocessing_sha256: [3; 32],
        dimension: if name == "terms" { 10 } else { 1 },
        normalization: Default::default(),
    }
}

#[derive(Default)]
struct Recorder(Mutex<Vec<Vec<String>>>);
impl SparseEmbeddingProvider for Recorder {
    fn semantic_identity(&self) -> EmbeddingProviderRef {
        identity("terms")
    }
    fn embed_sparse(
        &self,
        role: SparseRole,
        texts: &[&str],
        _: &ExecutionControl,
    ) -> Result<Vec<Vec<(u32, f32)>>, EmbeddingError> {
        self.0
            .lock()
            .unwrap()
            .push(texts.iter().map(|s| s.to_string()).collect());
        if texts[0] == "short" {
            return Ok(vec![]);
        }
        Ok(texts
            .iter()
            .map(|&text| match text {
                "dup" => vec![(1, 3.), (2, 2.), (1, 1.)],
                "nan" => vec![(1, f32::NAN)],
                "oob" => vec![(10, 1.)],
                "zero" => vec![(2, 0.)],
                "empty" => vec![],
                _ if role == SparseRole::Query => vec![(2, 1.), (1, 1.)],
                _ => vec![
                    (3, 1.),
                    (2, 1.),
                    (1, if text.starts_with("red") { 3. } else { 2. }),
                ],
            })
            .collect())
    }
}

impl RerankProvider for Recorder {
    fn semantic_identity(&self) -> EmbeddingProviderRef {
        identity("logits")
    }
    fn rerank(
        &self,
        query: &str,
        docs: &[&str],
        _: &ExecutionControl,
    ) -> Result<Vec<f64>, EmbeddingError> {
        self.0
            .lock()
            .unwrap()
            .push(docs.iter().map(|s| s.to_string()).collect());
        Ok(match query {
            "short" => vec![],
            "nan" => vec![f64::NAN; docs.len()],
            "overflow" => vec![f64::MAX, -f64::MAX],
            _ => (0..docs.len()).map(|i| i as f64 * 9.0 - 7.0).collect(),
        })
    }
}

fn register(db: &Database) -> Arc<Recorder> {
    let model = Arc::new(Recorder::default());
    db.embedding_providers()
        .register_sparse(model.clone())
        .unwrap();
    db.embedding_providers()
        .register_rerank(model.clone())
        .unwrap();
    model
}

fn schema() -> Schema {
    let mut columns: Vec<_> = ["id", "body", "learned", "owner", "dense", "raw"]
        .iter()
        .enumerate()
        .map(|(i, name)| ColumnDef {
            id: i as u16 + 1,
            name: name.to_string(),
            ty: match i {
                0 => TypeId::Int64,
                4 => TypeId::Embedding { dim: 2 },
                _ => TypeId::Bytes,
            },
            default_value: None,
            flags: ColumnFlags::empty(),
            embedding_source: None,
        })
        .collect();
    columns[0].flags = ColumnFlags::empty().with(ColumnFlags::PRIMARY_KEY);
    columns[2].embedding_source = Some(EmbeddingSource::GeneratedSparse {
        source_column: 2,
        provider: identity("terms"),
        max_terms_doc: 2,
        max_terms_query: 1,
    });
    let mut indexes: Vec<_> = [
        IndexKind::Bm25,
        IndexKind::Sparse,
        IndexKind::Bitmap,
        IndexKind::Ann,
        IndexKind::Sparse,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, kind)| IndexDef {
        name: format!("ix{i}"),
        kind,
        column_id: i as u16 + 2,
        predicate: None,
        options: Default::default(),
    })
    .collect();
    indexes[3].options.ann = Some(AnnOptions {
        quantization: AnnQuantization::Dense,
        ..Default::default()
    });
    Schema {
        columns,
        indexes,
        ..Default::default()
    }
}
fn bytes(s: &str) -> Value {
    Value::Bytes(s.as_bytes().to_vec())
}
fn row(id: i64, body: &str, owner: &str) -> Vec<(u16, Value)> {
    vec![
        (1, Value::Int64(id)),
        (2, bytes(body)),
        (4, bytes(owner)),
        (
            5,
            Value::Embedding(if id == 1 { vec![1., 0.] } else { vec![0., 1.] }),
        ),
        (
            6,
            Value::Bytes(encode_sparse_vector(&[(1, id as f32)]).unwrap()),
        ),
    ]
}
fn named(name: &str, retriever: Retriever) -> NamedRetriever {
    NamedRetriever {
        name: name.into(),
        weight: 1.,
        retriever,
    }
}
fn learned() -> SearchRequest {
    SearchRequest {
        must: vec![],
        retrievers: vec![named(
            "terms",
            Retriever::LearnedSparse {
                column_id: 3,
                query: "red".into(),
                k: 2,
            },
        )],
        fusion: Fusion::WeightedZScore,
        rerank: None,
        limit: 2,
        projection: Some(vec![1]),
    }
}
fn ce(query: &str) -> Rerank {
    Rerank::CrossEncoder {
        text_column: 2,
        query: query.into(),
        provider: identity("logits"),
        candidate_limit: 2,
        weight: 0.25,
    }
}

#[test]
fn complete_union_uses_population_statistics_raw_distances_and_stable_ranks() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", schema()).unwrap();
    register(&db);
    db.bulk_load(
        "docs",
        vec![
            row(1, "red sky", "a"),
            row(2, "blue sea", "a"),
            row(3, "red", "b"),
        ],
    )
    .unwrap();
    let mut req = learned();
    req.must.push(Condition::BitmapEq {
        column_id: 4,
        value: bytes("a").encode_key(),
    });
    req.retrievers = vec![
        named(
            "raw",
            Retriever::Sparse {
                column_id: 6,
                query: vec![(1, 1.)],
                k: 1,
            },
        ),
        named(
            "body",
            Retriever::Bm25 {
                column_id: 2,
                query: "red red".into(),
                k: 1,
            },
        ),
        named(
            "dense",
            Retriever::Ann {
                column_id: 5,
                query: vec![1., 0.],
                k: 1,
            },
        ),
        named(
            "const",
            Retriever::Sparse {
                column_id: 6,
                query: vec![(4, 1.)],
                k: 1,
            },
        ),
    ];
    req.retrievers[2].weight = 2.;
    let hits = db.search_for_current_principal("docs", &req).unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].cells, vec![(1, Value::Int64(1))]);
    assert_eq!(
        hits[0].components[3].raw_score,
        RetrieverScore::SparseDotProduct(1.)
    );
    assert_eq!(hits[0].components[3].rank, 2);
    assert_eq!(hits[1].components[0].raw_score, RetrieverScore::Bm25(0.));
    assert_eq!(
        hits[1].components[2].raw_score,
        RetrieverScore::AnnCosineDistance(1.)
    );
    for (hit, expected) in hits.iter().zip([0.4, -0.4]) {
        assert_eq!(hit.components.len(), 4);
        assert_eq!(hit.components[1].contribution, 0.);
        assert!((hit.fused_score - expected).abs() < 1e-12);
        assert_eq!(
            hit.components
                .iter()
                .map(|part| part.contribution)
                .sum::<f64>(),
            hit.fused_score
        );
    }
    req.retrievers.reverse();
    assert_eq!(hits, db.search_for_current_principal("docs", &req).unwrap());
    let tiny = AiExecutionContext::with_limits(std::time::Duration::from_secs(5), 10000, 1);
    assert!(db
        .search_for_principal_with_context("docs", &req, None, Some(&tiny))
        .is_err());
    let table = db.table("docs").unwrap();
    let t = table.lock();
    assert!(t
        .search_at_with_candidate_authorization_on_generation_after(
            &req,
            t.snapshot(),
            None,
            None,
            Some(SearchAfter {
                final_score: 0.,
                row_id: RowId(1),
                returned_count: 1
            })
        )
        .is_err());
}

#[test]
fn generated_terms_are_atomic_versioned_and_survive_encrypted_reopen() {
    let dir = tempdir().unwrap();
    let key = &[7u8; 32];
    let db = Database::create_with_key(dir.path(), key).unwrap();
    db.create_table("docs", schema()).unwrap();
    db.set_history_retention_epochs(100).unwrap();
    let recorder = register(&db);
    let mut tx = db.begin();
    tx.put("docs", row(1, "red sky", "a")).unwrap();
    let (epoch, ids) = tx.commit_with_row_ids().unwrap();
    let (old, pin) = db.snapshot_at_owned(epoch).unwrap();
    let mut req = learned();
    req.rerank = Some(ce("ok"));
    let current = db.search_for_current_principal("docs", &req).unwrap();
    assert_eq!(
        current[0].components[0].raw_score,
        RetrieverScore::SparseDotProduct(3.)
    );
    assert_eq!(current[0].final_score, 0.);
    let stored = db.table("docs").unwrap().lock().get(ids[0], old).unwrap();
    assert_eq!(
        stored.columns[&3],
        Value::Bytes(encode_sparse_vector(&[(1, 3.), (2, 1.)]).unwrap())
    );
    db.flush_table("docs").unwrap();
    let mut tx = db.begin();
    tx.update_many("docs", vec![(ids[0], vec![(2, bytes("blue sea"))])])
        .unwrap();
    tx.commit().unwrap();
    db.flush_table("docs").unwrap();
    db.compact_table("docs").unwrap();
    let current = db.search_for_current_principal("docs", &req).unwrap();
    assert_eq!(
        current[0].components[0].raw_score,
        RetrieverScore::SparseDotProduct(2.)
    );
    assert_eq!(recorder.0.lock().unwrap().last().unwrap(), &["blue sea"]);
    let historical = db
        .search_for_current_principal_at_snapshot("docs", &req, old)
        .unwrap();
    assert_eq!(
        historical[0].components[0].raw_score,
        RetrieverScore::SparseDotProduct(3.)
    );
    assert_eq!(recorder.0.lock().unwrap().last().unwrap(), &["red sky"]);
    drop(pin);
    db.checkpoint().unwrap();
    drop(db);
    let db = Database::open_with_key(dir.path(), key).unwrap();
    assert!(db.search_for_current_principal("docs", &req).is_err());
    let recorder = register(&db);
    let hits = db.search_for_current_principal("docs", &req).unwrap();
    assert_eq!(hits, current);
    let mut tx = db.begin();
    tx.delete("docs", hits[0].row_id).unwrap();
    tx.commit().unwrap();
    recorder.0.lock().unwrap().clear();
    assert!(db
        .search_for_current_principal("docs", &req)
        .unwrap()
        .is_empty());
    assert_eq!(recorder.0.lock().unwrap().len(), 1);
}

#[test]
fn malformed_providers_and_raw_paths_fail_closed() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut bad = schema();
    bad.indexes.remove(1);
    assert!(bad.validate_ai().is_err());
    db.create_table("docs", schema()).unwrap();
    register(&db);
    assert!(db.unregister_embedding_provider("terms").is_err());
    assert!(db.drop_index("docs", "ix1").is_err());
    for text in ["short", "dup", "nan", "zero", "oob", "empty"] {
        assert!(db
            .bulk_load("docs", vec![row(1, text, "a"), row(2, "ok", "a")])
            .is_err());
        assert!(db.rows_for("docs", None).unwrap().is_empty());
    }
    let mut raw = row(1, "red sky", "a");
    raw.push((3, Value::Bytes(encode_sparse_vector(&[(1, 3.)]).unwrap())));
    assert!(db.bulk_load("docs", vec![raw.clone()]).is_err());
    assert!(db.table("docs").unwrap().lock().put(raw).is_err());
    db.bulk_load(
        "docs",
        vec![row(1, "red sky", "a"), row(2, "blue sea", "a")],
    )
    .unwrap();
    let req = learned();
    for text in ["dup", "nan", "oob", "empty", "zero", "short"] {
        let mut bad = req.clone();
        bad.retrievers[0].retriever = Retriever::LearnedSparse {
            column_id: 3,
            query: text.into(),
            k: 2,
        };
        assert!(db.search_for_current_principal("docs", &bad).is_err());
    }
    let staged = mongreldb_core::database::StagedTxnWrite::Put {
        table_id: db.table_id("docs").unwrap(),
        rows: bincode::serialize(&Vec::<u8>::new()).unwrap(),
    }
    .encode()
    .unwrap();
    assert!(db.validate_staged_txn_writes(&[staged]).is_err());
    let mut fake = req.clone();
    fake.retrievers[0].retriever = Retriever::Sparse {
        column_id: 3,
        query: vec![(1, 1.)],
        k: 2,
    };
    assert!(db.search_for_current_principal("docs", &fake).is_err());
    {
        let table = db.table("docs").unwrap();
        let mut t = table.lock();
        assert!(t.retrieve(&fake.retrievers[0].retriever).is_err());
        assert!(t.retrieve(&req.retrievers[0].retriever).is_err());
        assert!(t
            .query(&Query::new().and(Condition::SparseMatch {
                column_id: 3,
                query: vec![(1, 1.)],
                k: 2
            }))
            .is_err());
    }
    for query in ["short", "nan", "overflow"] {
        let mut bad = req.clone();
        bad.rerank = Some(ce(query));
        assert!(db.search_for_current_principal("docs", &bad).is_err());
    }
    let mut wrong = req.clone();
    wrong.rerank = Some(ce("ok"));
    if let Some(Rerank::CrossEncoder { provider, .. }) = &mut wrong.rerank {
        provider.tokenizer_sha256 = [9; 32];
    }
    assert!(db.search_for_current_principal("docs", &wrong).is_err());
}

#[test]
fn authorized_prefix_is_the_only_population_and_mask_checks_include_sources() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", schema()).unwrap();
    let model = register(&db);
    let mut rows: Vec<_> = (3..60).map(|id| row(id, "red denied", "bob")).collect();
    rows.extend([row(1, "red sky", "alice"), row(2, "blue sea", "alice")]);
    db.bulk_load("docs", rows).unwrap();
    let user = Principal {
        user_id: 0,
        created_epoch: 0,
        username: "alice".into(),
        is_admin: false,
        roles: vec![],
        permissions: vec![Permission::Select {
            table: "docs".into(),
        }],
    };
    let admin = Principal {
        is_admin: true,
        ..user.clone()
    };
    db.set_security_catalog_as(
        SecurityCatalog {
            rls_tables: vec!["docs".into()],
            policies: vec![RowPolicy {
                name: "scope".into(),
                table: "docs".into(),
                command: PolicyCommand::Select,
                subjects: vec!["public".into()],
                permissive: true,
                using: Some(SecurityExpr::ColumnEqCurrentUser { column: 4 }),
                with_check: None,
            }],
            masks: vec![],
        },
        Some(&admin),
    )
    .unwrap();
    model.0.lock().unwrap().clear();
    let mut req = learned();
    req.rerank = Some(ce("ok"));
    let hits = db
        .search_for_principal_with_context("docs", &req, Some(&user), None)
        .unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].fused_score, 1.);
    assert_eq!(hits[1].fused_score, -1.);
    assert_eq!(hits[0].final_score, 0.75);
    assert_eq!(hits[1].final_score, 0.25);
    assert_eq!(
        *model.0.lock().unwrap(),
        vec![vec!["red"], vec!["red sky", "blue sea"]]
    );
    model.0.lock().unwrap().clear();
    let restricted = Principal {
        permissions: vec![Permission::SelectColumns {
            table: "docs".into(),
            columns: vec!["id".into(), "learned".into()],
        }],
        ..user.clone()
    };
    assert!(db
        .search_for_principal_with_context("docs", &learned(), Some(&restricted), None)
        .is_err());
    assert!(model.0.lock().unwrap().is_empty());
    let mask = ColumnMask {
        name: "mask".into(),
        table: "docs".into(),
        column: 2,
        strategy: MaskStrategy::Redact {
            replacement: "hidden".into(),
        },
        exempt_subjects: vec![],
    };
    db.set_security_catalog_as(
        SecurityCatalog {
            masks: vec![mask],
            ..Default::default()
        },
        Some(&admin),
    )
    .unwrap();
    model.0.lock().unwrap().clear();
    req.rerank = None;
    assert!(db
        .search_for_principal_with_context("docs", &req, Some(&user), None)
        .is_err());
    assert!(model.0.lock().unwrap().is_empty());
    req.retrievers = vec![named(
        "raw",
        Retriever::Sparse {
            column_id: 6,
            query: vec![(1, 1.)],
            k: 2,
        },
    )];
    req.rerank = Some(ce("ok"));
    assert!(db
        .search_for_principal_with_context("docs", &req, Some(&user), None)
        .is_err());
    assert!(model.0.lock().unwrap().is_empty());
    req.rerank = None;
    req.projection = Some(vec![2]);
    let hits = db
        .search_for_principal_with_context("docs", &req, Some(&user), None)
        .unwrap();
    assert_eq!(hits[0].cells, vec![(2, bytes("hidden"))]);
}

#[test]
fn lexical_profile_uses_distinct_analyzed_pairs() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", schema()).unwrap();
    register(&db);
    db.bulk_load(
        "docs",
        vec![
            row(1, "boats boats red red", "a"),
            row(2, "red boats red boats", "a"),
        ],
    )
    .unwrap();
    let mut req = learned();
    req.retrievers = vec![named(
        "bm",
        Retriever::Bm25 {
            column_id: 2,
            query: "red the boat".into(),
            k: 2,
        },
    )];
    req.fusion = Fusion::ReciprocalRank { constant: 60 };
    req.rerank = Some(Rerank::AdjacentPairs {
        candidate_limit: 2,
        weight: 0.30,
    });
    let hits = db.search_for_current_principal("docs", &req).unwrap();
    assert_eq!(hits[0].final_score, 1.3);
    assert_eq!(hits[1].final_score, 1.0);
    assert_eq!(hits[0].cells, vec![(1, Value::Int64(2))]);
}

#[test]
fn unrelated_updates_preserve_terms_and_cancelled_queries_do_no_inference() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", schema()).unwrap();
    let recorder = register(&db);
    let mut tx = db.begin();
    tx.put("docs", row(1, "red sky", "a")).unwrap();
    let (_, ids) = tx.commit_with_row_ids().unwrap();
    let mut tx = db.begin();
    tx.update_many("docs", vec![(ids[0], vec![(4, bytes("b"))])])
        .unwrap();
    let (_, ids) = tx.commit_with_row_ids().unwrap();
    let req = learned();
    let ctx = AiExecutionContext::new(None, usize::MAX);
    ctx.cancel();
    assert!(db
        .search_for_principal_with_context("docs", &req, None, Some(&ctx))
        .is_err());
    assert_eq!(recorder.0.lock().unwrap().len(), 1);
    let hits = db.search_for_current_principal("docs", &req).unwrap();
    assert_eq!(
        hits[0].components[0].raw_score,
        RetrieverScore::SparseDotProduct(3.)
    );
    let mut tx = db.begin();
    let copied = Value::Bytes(encode_sparse_vector(&[(1, 3.), (2, 1.)]).unwrap());
    tx.update_many("docs", vec![(ids[0], vec![(3, copied)])])
        .unwrap();
    assert!(tx.commit().is_err());
}

#[test]
fn policy_change_during_inference_discards_the_result() {
    struct Change(std::sync::Weak<Database>);
    impl RerankProvider for Change {
        fn semantic_identity(&self) -> EmbeddingProviderRef {
            identity("logits")
        }
        fn rerank(
            &self,
            _: &str,
            docs: &[&str],
            _: &ExecutionControl,
        ) -> Result<Vec<f64>, EmbeddingError> {
            let db = self.0.upgrade().unwrap();
            let admin = Principal {
                user_id: 0,
                created_epoch: 0,
                username: "owner".into(),
                is_admin: true,
                roles: vec![],
                permissions: vec![],
            };
            db.set_security_catalog_as(
                SecurityCatalog {
                    rls_tables: vec!["docs".into()],
                    ..Default::default()
                },
                Some(&admin),
            )
            .unwrap();
            Ok(vec![1.; docs.len()])
        }
    }
    let dir = tempdir().unwrap();
    let db = Arc::new(Database::create(dir.path()).unwrap());
    db.create_table("docs", schema()).unwrap();
    db.embedding_providers()
        .register_sparse(Arc::new(Recorder::default()))
        .unwrap();
    db.embedding_providers()
        .register_rerank(Arc::new(Change(Arc::downgrade(&db))))
        .unwrap();
    db.bulk_load("docs", vec![row(1, "red sky", "a")]).unwrap();
    let mut req = learned();
    req.rerank = Some(ce("ok"));
    assert!(matches!(
        db.search_for_current_principal("docs", &req),
        Err(mongreldb_core::MongrelError::Conflict(_))
    ));
}

#[test]
fn expired_documents_never_enter_the_scored_prefix() {
    let dir = tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    let mut schema = schema();
    schema.columns.push(ColumnDef {
        id: 7,
        name: "created".into(),
        ty: TypeId::TimestampNanos,
        flags: ColumnFlags::empty(),
        default_value: None,
        embedding_source: None,
    });
    db.create_table("docs", schema).unwrap();
    let model = register(&db);
    let mut old = row(1, "red expired", "a");
    old.push((7, Value::Int64(5)));
    let mut live = row(2, "blue sea", "a");
    live.push((7, Value::Int64(95)));
    db.bulk_load("docs", vec![old, live]).unwrap();
    db.set_table_ttl("docs", "created", 10).unwrap();
    model.0.lock().unwrap().clear();
    let mut req = learned();
    req.retrievers.push(named(
        "body",
        Retriever::Bm25 {
            column_id: 2,
            query: "red blue".into(),
            k: 2,
        },
    ));
    req.rerank = Some(ce("ok"));
    let ctx = AiExecutionContext::new(None, usize::MAX).with_query_time_nanos(100);
    let (hits, trace) = mongreldb_core::QueryTrace::capture(|| {
        db.search_for_principal_with_context("docs", &req, None, Some(&ctx))
            .unwrap()
    });
    assert_eq!(trace.final_hits, 1);
    assert_eq!(
        trace.underfill_reason,
        Some("eligible_candidates_exhausted")
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].fused_score, 0.);
    assert_eq!(
        *model.0.lock().unwrap(),
        vec![vec!["red"], vec!["blue sea"]]
    );
}

#[test]
fn legacy_wire_tags_and_cursor_binding_are_stable() {
    use mongreldb_core::query::canonical_search_cursor_hash;
    let mut req = learned();
    let learned = canonical_search_cursor_hash("docs", &req);
    req.retrievers[0].retriever = Retriever::Bm25 {
        column_id: 3,
        query: "red".into(),
        k: 2,
    };
    assert_ne!(learned, canonical_search_cursor_hash("docs", &req));
    assert_eq!(
        &bincode::serialize(&req.retrievers[0].retriever).unwrap()[..4],
        &3u32.to_le_bytes()
    );
    req.fusion = Fusion::ReciprocalRank { constant: 60 };
    assert_eq!(
        bincode::serialize(&req.fusion).unwrap(),
        vec![0, 0, 0, 0, 60, 0, 0, 0]
    );
    req.rerank = Some(ce("ok"));
    let original = canonical_search_cursor_hash("docs", &req);
    if let Some(Rerank::CrossEncoder { provider, .. }) = &mut req.rerank {
        provider.model_artifact_sha256 = [6; 32];
    }
    assert_ne!(original, canonical_search_cursor_hash("docs", &req));
}
