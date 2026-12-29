#![cfg(feature = "cluster")]
//! P0.2 — public cluster data plane routes INSERT/SELECT through Raft
//! (`write_tablet_rows` / `tablet_rows`), never through standalone AppState.db.

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use mongreldb_cluster::bootstrap::{cluster_init, InitRequest, TrustConfig};
use mongreldb_cluster::meta::{DatabaseDescriptor, DatabaseState, MetaCommand, TableSchemaRecord};
use mongreldb_cluster::node::{Locality, NodeCapacity, NodeIdentity};
use mongreldb_cluster::runtime::NodeRuntime;
use mongreldb_cluster::tablet::{
    ColumnId, ReplicaDescriptor, ReplicaRole, TablePartitioningRecord, TabletDescriptor,
    TabletState,
};
use mongreldb_log::commit_log::ExecutionControl;
use mongreldb_server::cluster_runtime::{ClusterRuntimeHandle, ClusterRuntimeOptions};
use mongreldb_server::{build_app_with_storage, ServerStorageRuntime, SessionStore};
use mongreldb_types::hlc::HlcTimestamp;
use mongreldb_types::ids::{
    DatabaseId, MetadataVersion, RaftGroupId, SchemaVersion, TableId, TabletId,
};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;
use tempfile::tempdir;
use tower::ServiceExt;

const CA_PEM: &str = "-----BEGIN CERTIFICATE-----\nY2E=\n-----END CERTIFICATE-----\n";
const CERT_PEM: &str = "-----BEGIN CERTIFICATE-----\nbm9kZQ==\n-----END CERTIFICATE-----\n";
const KEY_PEM: &str = "-----BEGIN PRIVATE KEY-----\nc2VjcmV0\n-----END PRIVATE KEY-----\n";
const LEADER_TIMEOUT: Duration = Duration::from_secs(15);

fn free_addr() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().to_string()
}

fn bootstrap_cluster(data: &Path, rpc: &str) -> NodeIdentity {
    let mut counter = 0u64;
    let mut csprng = |buf: &mut [u8]| {
        for chunk in buf.chunks_mut(8) {
            counter += 1;
            let bytes = counter.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        Ok(())
    };
    let identity = NodeIdentity::load_or_create(data, &mut csprng).unwrap();
    let request = InitRequest {
        rpc_address: rpc.to_owned(),
        locality: Locality::default(),
        capacity: NodeCapacity::default(),
        trust: TrustConfig::from_pems(
            CA_PEM.to_owned(),
            CERT_PEM.to_owned(),
            KEY_PEM.to_owned(),
            vec![identity.node_id],
        )
        .unwrap(),
    };
    cluster_init(data, &request, &mut csprng).unwrap().identity
}

fn command_id(seq: u8) -> [u8; 16] {
    let mut id = [0u8; 16];
    id[0] = seq;
    id
}

async fn seed_single_replica_tablet(
    handle: &ClusterRuntimeHandle,
    identity: &NodeIdentity,
    table_id: TableId,
    database_id: DatabaseId,
) -> TabletId {
    let mutex = handle.runtime_mutex();
    let mut guard = mutex.lock().await;
    let runtime: &mut NodeRuntime = guard.as_mut().expect("runtime live");
    let meta = runtime.meta_group().expect("meta present");
    meta.group()
        .wait_leader(LEADER_TIMEOUT)
        .await
        .expect("meta leader");
    let control = ExecutionControl::default();

    meta.propose(
        command_id(1),
        MetaCommand::CreateDatabase {
            descriptor: DatabaseDescriptor {
                database_id,
                name: "app".into(),
                created_at: HlcTimestamp::ZERO,
                state: DatabaseState::Online,
                metadata_version: MetadataVersion::ZERO,
            },
        },
        &control,
    )
    .await
    .unwrap();
    meta.propose(
        command_id(2),
        MetaCommand::SetTableSchema {
            record: TableSchemaRecord {
                table_id,
                database_id,
                schema_version: SchemaVersion::new(1),
                schema: serde_json::json!({"columns": [{"name": "id", "type": "u64"}, {"name": "name", "type": "string"}]}),
                metadata_version: MetadataVersion::ZERO,
            },
        },
        &control,
    )
    .await
    .unwrap();

    let raft_ids = meta.allocate_raft_node_ids(1, &control).await.unwrap();
    let tablet_id = TabletId::from_bytes([0xA1; 16]);
    let raft_group_id = RaftGroupId::from_bytes([0xA2; 16]);
    let descriptor = TabletDescriptor {
        tablet_id,
        table_id,
        database_id,
        raft_group_id,
        partition: mongreldb_cluster::tablet::PartitionBounds::unbounded(),
        replicas: vec![ReplicaDescriptor {
            node_id: identity.node_id,
            role: ReplicaRole::Voter,
            raft_node_id: raft_ids[0],
        }],
        leader_hint: Some(identity.node_id),
        generation: 1,
        state: TabletState::Active,
    };
    let address = runtime.rpc_address().to_owned();
    let peers = [(identity.node_id, address)];
    let partitioning =
        TablePartitioningRecord::automatic_default(table_id, vec![ColumnId::new(1)], 16);
    runtime
        .create_tablet(&descriptor, &partitioning, Some(&peers), true, &control)
        .await
        .expect("create single-replica tablet");
    runtime
        .tablet_group(tablet_id)
        .expect("tablet opened")
        .wait_leader(LEADER_TIMEOUT)
        .await
        .expect("tablet leader");
    tablet_id
}

fn authorized(method: &str, uri: &str, body: Value, authorization: &str) -> Request<Body> {
    Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json")
        .header("authorization", authorization)
        .body(Body::from(body.to_string()))
        .unwrap()
}

async fn json_body(response: axum::response::Response) -> Value {
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

async fn sql_json(app: &axum::Router, token: &str, sql: &str) -> (StatusCode, Value) {
    let response = app
        .clone()
        .oneshot(authorized("POST", "/sql", json!({ "sql": sql }), token))
        .await
        .unwrap();
    let status = response.status();
    (status, json_body(response).await)
}

#[tokio::test]
async fn cluster_mode_insert_and_read_via_raft() {
    let directory = tempdir().unwrap();
    let data = directory.path();
    let listen = free_addr();
    let identity = bootstrap_cluster(data, &listen);

    let handle = ClusterRuntimeHandle::start(ClusterRuntimeOptions {
        node_data: data.to_path_buf(),
        rpc_listen: listen,
        plaintext_test: true,
        fast_timing: true,
    })
    .await
    .expect("plaintext runtime starts");

    let table_id = TableId::new(1);
    let database_id = DatabaseId::from_bytes([0x42; 16]);
    let tablet_id = seed_single_replica_tablet(&handle, &identity, table_id, database_id).await;

    // Production-style worker install: public DF SQL must use these workers
    // (FAC-DS-2), not a per-request ephemeral InMemoryTransport.
    let (fragment_endpoint, ai_endpoint) =
        mongreldb_server::fragment_rpc::install_production_cluster_workers(&handle)
            .await
            .expect("install fragment + AI workers");
    let storage =
        ServerStorageRuntime::cluster_with_workers(handle.clone(), fragment_endpoint, ai_endpoint);
    assert!(storage.is_cluster());
    assert!(storage.require_standalone_db().is_err());
    assert!(storage.standalone_db().is_none());
    assert!(
        storage
            .cluster_gateway()
            .is_some_and(|g| g.workers_installed()),
        "gateway must expose installed fragment workers"
    );

    let sessions = Arc::new(SessionStore::new(8, Duration::from_secs(30)));
    let (app, control) = build_app_with_storage(
        storage,
        std::iter::empty(),
        Some("cluster-token".into()),
        None,
        false,
        sessions,
    );
    let token = "Bearer cluster-token";
    assert!(control.storage().require_standalone_db().is_err());
    assert!(control.storage().is_cluster());

    // Unsupported public SQL still fails closed (no standalone bypass).
    let (status, body) = sql_json(&app, token, "SELECT 1").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(
        body["error"]
            .as_str()
            .unwrap_or("")
            .contains("cluster mode refuses"),
        "{body}"
    );

    // INSERT is owned by consensus (typed write_tablet_ops → Raft propose).
    let (status, insert_body) = sql_json(
        &app,
        token,
        "INSERT INTO items (id, name) VALUES (1, 'alice')",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{insert_body}");
    assert_eq!(insert_body["status"], "ok");
    assert_eq!(insert_body["storage_mode"], "cluster");
    assert_eq!(insert_body["rows_affected"], 1);
    assert_eq!(insert_body["tablet_id"], tablet_id.to_string());
    assert_eq!(insert_body["write_path"], "write_tablet_ops");
    // P0.2-X5: public SQL reports the tablet Raft commit index (not a synthetic epoch).
    let commit_index = insert_body["commit_index"]
        .as_u64()
        .expect("commit_index must be a number");
    assert!(
        commit_index >= 1,
        "commit_index must come from a Raft receipt: {insert_body}"
    );
    // P0.2-X6: public write status reports the distributed commit timestamp.
    let commit_ts = insert_body["commit_ts"]
        .as_object()
        .expect("commit_ts object on insert response");
    assert!(
        commit_ts["physical_micros"].as_u64().unwrap_or(0) > 0,
        "commit_ts.physical_micros must be authoritative HLC: {insert_body}"
    );
    assert!(commit_ts["logical"].as_u64().is_some(), "{insert_body}");

    // Cross-check: tablet group applied index is at least the reported commit_index.
    let status = handle.runtime_status_json().await.expect("status");
    let tablets = status["tablets"].as_array().cloned().unwrap_or_default();
    let tablet_status = tablets
        .iter()
        .find(|t| t["tablet_id"].as_str() == Some(tablet_id.to_string().as_str()));
    if let Some(ts) = tablet_status {
        let applied = ts["applied_index"].as_u64().unwrap_or(0);
        assert!(
            applied >= commit_index,
            "tablet applied_index {applied} must cover public commit_index {commit_index}: {ts}"
        );
    }

    // Round-trip read via public SQL (tablet_typed_rows applied view).
    let (status, select_body) = sql_json(&app, token, "SELECT * FROM items").await;
    assert_eq!(status, StatusCode::OK, "{select_body}");
    let rows = select_body.as_array().expect("SELECT returns JSON array");
    assert_eq!(rows.len(), 1, "{select_body}");
    assert_eq!(rows[0]["id"], 1);
    assert_eq!(rows[0]["name"], "alice");

    // Spy: the same row is visible in the typed tablet keyspace after propose.
    let typed = handle
        .tablet_typed_rows(tablet_id)
        .await
        .expect("tablet_typed_rows after insert");
    assert!(
        !typed.is_empty(),
        "write_tablet_ops must leave applied typed rows"
    );
    let binding = handle
        .tablet_table_binding(tablet_id)
        .await
        .unwrap()
        .expect("items bound");
    assert_eq!(binding.local_table_name, "items");
    // row_id 1 from the id column.
    let cells = typed.get(&1).expect("row id 1");
    assert!(
        cells
            .values()
            .any(|v| matches!(v, mongreldb_core::Value::Bytes(b) if b == b"alice")),
        "expected alice bytes cell, have {cells:?}"
    );

    // Filtered SELECT.
    let (status, filtered) = sql_json(&app, token, "SELECT name FROM items WHERE id = 1").await;
    assert_eq!(status, StatusCode::OK, "{filtered}");
    let rows = filtered.as_array().unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["name"], "alice");
    assert!(rows[0].get("id").is_none());

    // P0.4: complex SELECT goes through DataFusion plan + Coordinator execute
    // over the RemoteFragmentEndpoint protocol (FAC-DS-2) with correct values.
    let (status, agg) = sql_json(&app, token, "SELECT COUNT(*) FROM items").await;
    assert_eq!(status, StatusCode::OK, "{agg}");
    assert_eq!(agg["status"], "ok", "{agg}");
    assert_eq!(agg["storage_mode"], "cluster");
    assert_eq!(agg["distributed"], true);
    assert_eq!(agg["planner"], "plan_sql_distributed");
    assert_eq!(agg["executor"], "Coordinator");
    assert_eq!(
        agg["fragment_transport"], "RemoteFragmentEndpoint",
        "public SQL must use remote fragment contract, not bare InMemoryTransport: {agg}"
    );
    assert_eq!(
        agg["fragment_source"], "installed_fragment_endpoint",
        "public SQL must execute via ClusterGatewayRuntime.fragment_endpoint workers: {agg}"
    );
    let rows = agg["rows"]
        .as_array()
        .expect("Coordinator execute must return rows, not plan-only");
    assert!(
        !rows.is_empty(),
        "Coordinator execute must return rows: {agg}"
    );
    // Correct aggregate value after 1 INSERT (AC §7.8).
    let count = rows[0]
        .as_object()
        .and_then(|o| {
            o.values().find_map(|v| {
                v.as_i64()
                    .or_else(|| v.as_u64().map(|u| u as i64))
                    .or_else(|| v.as_f64().map(|f| f as i64))
            })
        })
        .unwrap_or(-1);
    assert_eq!(
        count, 1,
        "COUNT(*) must equal inserted row count, got {count}: {agg}"
    );
    // Must not be the old plan-only response.
    assert_ne!(agg["status"], "planned", "{agg}");

    // Kit put batch also goes through Raft (same bound table).
    let kit_resp = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/txn",
            json!({
                "ops": [{
                    "put": {
                        "table": "items",
                        "cells": [1, 2, 2, "bob"],
                        "returning": true
                    }
                }]
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(kit_resp.status(), StatusCode::OK,);
    let kit_body = json_body(kit_resp).await;
    assert_eq!(kit_body["status"], "ok", "{kit_body}");
    assert_eq!(kit_body["storage_mode"], "cluster");
    assert!(kit_body["commit_index"].as_u64().unwrap_or(0) >= 1);

    // Direct handle write_tablet_ops still works (API surface for gateway).
    use mongreldb_consensus::engine_sink::TabletWriteOperation;
    let receipt = handle
        .write_tablet_ops(
            tablet_id,
            vec![TabletWriteOperation::Put {
                table_id: binding.local_table_id,
                row_id: 99,
                cells: vec![
                    (1, mongreldb_core::Value::Int64(99)),
                    (2, mongreldb_core::Value::Bytes(b"direct".to_vec())),
                ],
            }],
        )
        .await
        .expect("direct write_tablet_ops");
    assert!(receipt.position.index >= 1);

    // ID: P0.2-X9 Public Kit retrieval reads tablet data (not AppState.db).
    let kit_search = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "items",
                "retrievers": [{
                    "name": "scan",
                    "weight": 1.0,
                    "sparse": { "column_id": 2, "query": [[1, 1.0]], "k": 10 }
                }],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 10
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(kit_search.status(), StatusCode::OK,);
    let search_body = json_body(kit_search).await;
    assert_eq!(search_body["status"], "ok", "{search_body}");
    assert_eq!(search_body["storage_mode"], "cluster", "{search_body}");
    assert_eq!(
        search_body["tablet_id"],
        tablet_id.to_string(),
        "{search_body}"
    );
    let hits = search_body["hits"]
        .as_array()
        .expect("kit search returns hits array");
    assert!(
        !hits.is_empty(),
        "public Kit search must read tablet rows: {search_body}"
    );
    let names: Vec<&str> = hits
        .iter()
        .filter_map(|hit| {
            hit.get("row")
                .and_then(|row| row.get("name"))
                .and_then(|v| v.as_str())
                .or_else(|| hit.get("name").and_then(|v| v.as_str()))
        })
        .collect();
    assert!(
        names.iter().any(|n| *n == "alice" || *n == "bob")
            || hits.iter().any(|hit| {
                let s = hit.to_string();
                s.contains("alice") || s.contains("bob")
            }),
        "kit hits must include raft-written tablet rows: {search_body}"
    );

    // Multi-retriever path exercises production hybrid fusion over tablet data.
    let hybrid = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "items",
                "retrievers": [
                    {
                        "name": "dense",
                        "weight": 1.0,
                        "ann": {
                            "column_id": 1,
                            "query": [0.0, 1.0],
                            "k": 10
                        }
                    },
                    {
                        "name": "sparse",
                        "weight": 1.0,
                        "sparse": { "column_id": 2, "query": [[1, 1.0]], "k": 10 }
                    }
                ],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 10
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(hybrid.status(), StatusCode::OK);
    let hybrid_body = json_body(hybrid).await;
    assert_eq!(hybrid_body["status"], "ok", "{hybrid_body}");
    assert_eq!(hybrid_body["storage_mode"], "cluster");
    assert_eq!(
        hybrid_body["production_path"], "fuse_distributed_hits",
        "multi-retriever kit search must use production fusion: {hybrid_body}"
    );
    assert!(
        hybrid_body["hits"]
            .as_array()
            .map(|h| !h.is_empty())
            .unwrap_or(false),
        "hybrid kit search must return tablet hits: {hybrid_body}"
    );

    control.shutdown().await;
}

#[tokio::test]
async fn cluster_mode_sql_without_tablet_is_unavailable() {
    let directory = tempdir().unwrap();
    let data = directory.path();
    let listen = free_addr();
    let _identity = bootstrap_cluster(data, &listen);

    let handle = ClusterRuntimeHandle::start(ClusterRuntimeOptions {
        node_data: data.to_path_buf(),
        rpc_listen: listen,
        plaintext_test: true,
        fast_timing: true,
    })
    .await
    .unwrap();

    let sessions = Arc::new(SessionStore::new(8, Duration::from_secs(30)));
    let (app, control) = build_app_with_storage(
        ServerStorageRuntime::cluster(handle),
        std::iter::empty(),
        Some("cluster-token".into()),
        None,
        false,
        sessions,
    );
    let token = "Bearer cluster-token";

    let (status, body) = sql_json(
        &app,
        token,
        "INSERT INTO items (id, name) VALUES (1, 'alice')",
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["storage_mode"], "cluster");
    assert!(
        body["error"]
            .as_str()
            .unwrap_or("")
            .contains("no hosted tablets"),
        "{body}"
    );

    control.shutdown().await;
}

#[tokio::test]
async fn cluster_mode_kit_bm25_retrieve_and_search_use_tablet_engine() {
    use mongreldb_consensus::engine_sink::{
        TabletPartitionBounds, TabletTableBinding, TabletWriteOperation,
    };
    use mongreldb_core::schema::{
        ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
    };

    let directory = tempdir().unwrap();
    let data = directory.path();
    let listen = free_addr();
    let identity = bootstrap_cluster(data, &listen);

    let handle = ClusterRuntimeHandle::start(ClusterRuntimeOptions {
        node_data: data.to_path_buf(),
        rpc_listen: listen,
        plaintext_test: true,
        fast_timing: true,
    })
    .await
    .expect("plaintext runtime starts");

    let table_id = TableId::new(1);
    let database_id = DatabaseId::from_bytes([0x43; 16]);
    let tablet_id = seed_single_replica_tablet(&handle, &identity, table_id, database_id).await;

    let schema = Schema {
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
                name: "title".into(),
                ty: TypeId::Bytes,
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
        ],
        indexes: vec![
            IndexDef {
                name: "docs_title_bm25".into(),
                column_id: 2,
                kind: IndexKind::Bm25,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "docs_body_bm25".into(),
                column_id: 3,
                kind: IndexKind::Bm25,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: true,
    };
    let binding = handle
        .bind_tablet_user_table(
            tablet_id,
            TabletTableBinding::new(
                tablet_id,
                1,
                1,
                "docs",
                schema,
                TabletPartitionBounds::default(),
            ),
        )
        .await
        .expect("bind bm25 tablet");

    handle
        .write_tablet_ops(
            tablet_id,
            vec![
                TabletWriteOperation::Put {
                    table_id: binding.local_table_id,
                    row_id: 1,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(1)),
                        (
                            2,
                            mongreldb_core::Value::Bytes(b"quarterly review".to_vec()),
                        ),
                        (
                            3,
                            mongreldb_core::Value::Bytes(
                                b"sunny weather and travel plans".to_vec(),
                            ),
                        ),
                    ],
                },
                TabletWriteOperation::Put {
                    table_id: binding.local_table_id,
                    row_id: 2,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(2)),
                        (
                            2,
                            mongreldb_core::Value::Bytes(b"portfolio losses".to_vec()),
                        ),
                        (
                            3,
                            mongreldb_core::Value::Bytes(
                                b"earnings losses hit the portfolio hard".to_vec(),
                            ),
                        ),
                    ],
                },
                TabletWriteOperation::Put {
                    table_id: binding.local_table_id,
                    row_id: 3,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(3)),
                        (2, mongreldb_core::Value::Bytes(b"earnings memo".to_vec())),
                        (
                            3,
                            mongreldb_core::Value::Bytes(
                                b"portfolio recovery after losses".to_vec(),
                            ),
                        ),
                    ],
                },
            ],
        )
        .await
        .expect("write bm25 rows");

    let (fragment_endpoint, ai_endpoint) =
        mongreldb_server::fragment_rpc::install_production_cluster_workers(&handle)
            .await
            .expect("install workers");
    let storage =
        ServerStorageRuntime::cluster_with_workers(handle.clone(), fragment_endpoint, ai_endpoint);
    let sessions = Arc::new(SessionStore::new(8, Duration::from_secs(30)));
    let (app, control) = build_app_with_storage(
        storage,
        std::iter::empty(),
        Some("cluster-token".into()),
        None,
        false,
        sessions,
    );
    let token = "Bearer cluster-token";

    // 1. Cluster /kit/retrieve routes through tablet engine (never panics on AppState::db).
    let retrieve_resp = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/retrieve",
            json!({
                "table": "docs",
                "retriever": {
                    "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                }
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(retrieve_resp.status(), StatusCode::OK);
    let retrieve_body = json_body(retrieve_resp).await;
    assert_eq!(retrieve_body["storage_mode"], "cluster", "{retrieve_body}");
    let retrieve_hits = retrieve_body["hits"].as_array().expect("hits");
    assert_eq!(
        retrieve_hits.len(),
        2,
        "must exclude non-matching row 1: {retrieve_body}"
    );
    for hit in retrieve_hits {
        assert_ne!(hit["row_id"], "1", "{retrieve_body}");
        assert_eq!(hit["score"]["kind"], "bm25", "{retrieve_body}");
        assert!(
            hit["score"]["value"].as_f64().unwrap_or(0.0) > 0.0,
            "{retrieve_body}"
        );
    }

    // 2. Cluster /kit/search single BM25 retriever uses real BM25 scoring.
    let single_resp = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [{
                    "name": "body_bm25",
                    "weight": 1.0,
                    "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                }],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 5
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(single_resp.status(), StatusCode::OK);
    let single_body = json_body(single_resp).await;
    assert_eq!(
        single_body["execution_path"], "tablet_engine",
        "{single_body}"
    );
    let single_hits = single_body["hits"].as_array().expect("hits");
    assert_eq!(
        single_hits.len(),
        2,
        "must exclude non-matching row 1: {single_body}"
    );
    assert_eq!(single_hits[0]["components"][0]["raw_score"]["kind"], "bm25");
    assert_ne!(single_hits[0]["score"].as_f64().unwrap_or(1.0), 1.0);

    // 3. Cluster /kit/search hybrid BM25+BM25 fuses real per-retriever ranks.
    // Row 2 matches both title and body, so it must rank strictly ahead of row 3
    // (which only matches body), and row 1 must be excluded (not ordered first).
    let hybrid_resp = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [
                    {
                        "name": "title_bm25",
                        "weight": 1.0,
                        "bm25": { "column_id": 2, "query": "portfolio", "k": 5 }
                    },
                    {
                        "name": "body_bm25",
                        "weight": 1.0,
                        "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                    }
                ],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 5
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(hybrid_resp.status(), StatusCode::OK);
    let hybrid_body = json_body(hybrid_resp).await;
    assert_eq!(
        hybrid_body["production_path"], "fuse_distributed_hits",
        "{hybrid_body}"
    );
    assert_eq!(
        hybrid_body["execution_path"], "tablet_engine",
        "{hybrid_body}"
    );
    let hybrid_hits = hybrid_body["hits"].as_array().expect("hits");
    assert_eq!(
        hybrid_hits.len(),
        2,
        "must exclude non-matching row 1: {hybrid_body}"
    );
    assert_eq!(
        hybrid_hits[0]["row"]["id"], 2,
        "row 2 must outrank row 3: {hybrid_body}"
    );
    assert_eq!(hybrid_hits[1]["row"]["id"], 3, "{hybrid_body}");
    assert!(
        hybrid_hits[0]["final_score"].as_f64().unwrap()
            > hybrid_hits[1]["final_score"].as_f64().unwrap(),
        "{hybrid_body}"
    );

    // 4. BM25 against an unindexed column fails closed (never falls back to dummy score 1.0).
    let missing_resp = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [{
                    "name": "bad_bm25",
                    "weight": 1.0,
                    "bm25": { "column_id": 1, "query": "portfolio", "k": 5 }
                }],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 5
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(missing_resp.status(), StatusCode::BAD_REQUEST);

    // 5. limit == 0 is rejected (never silently coerced to 1).
    let zero_limit_resp = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [{
                    "name": "body_bm25",
                    "weight": 1.0,
                    "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                }],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 0
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(zero_limit_resp.status(), StatusCode::BAD_REQUEST);

    control.shutdown().await;
}

#[tokio::test]
async fn cluster_mode_kit_bm25_enforces_principal_rls_masking_and_rerank() {
    use mongreldb_consensus::engine_sink::{
        TabletPartitionBounds, TabletTableBinding, TabletWriteOperation,
    };
    use mongreldb_core::schema::{
        AnnOptions, AnnQuantization, ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions,
        Schema, TypeId,
    };
    use mongreldb_core::{
        ColumnMask, MaskStrategy, Permission, PolicyCommand, RowPolicy, SecurityCatalog,
        SecurityExpr,
    };

    let directory = tempdir().unwrap();
    let data = directory.path();
    let listen = free_addr();
    let identity = bootstrap_cluster(data, &listen);

    let handle = ClusterRuntimeHandle::start(ClusterRuntimeOptions {
        node_data: data.to_path_buf(),
        rpc_listen: listen,
        plaintext_test: true,
        fast_timing: true,
    })
    .await
    .expect("plaintext runtime starts");

    let table_id = TableId::new(1);
    let database_id = DatabaseId::from_bytes([0x44; 16]);
    let tablet_id = seed_single_replica_tablet(&handle, &identity, table_id, database_id).await;

    let schema = Schema {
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
                name: "owner".into(),
                ty: TypeId::Bytes,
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
                name: "secret".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "embedding".into(),
                ty: TypeId::Embedding { dim: 2 },
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![
            IndexDef {
                name: "docs_body_bm25".into(),
                column_id: 3,
                kind: IndexKind::Bm25,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "docs_emb_ann".into(),
                column_id: 5,
                kind: IndexKind::Ann,
                predicate: None,
                options: IndexOptions {
                    ann: Some(AnnOptions {
                        quantization: AnnQuantization::Dense,
                        ..AnnOptions::default()
                    }),
                    ..IndexOptions::default()
                },
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: true,
    };
    let binding = handle
        .bind_tablet_user_table(
            tablet_id,
            TabletTableBinding::new(
                tablet_id,
                1,
                1,
                "docs",
                schema,
                TabletPartitionBounds::default(),
            ),
        )
        .await
        .expect("bind secure bm25 tablet");

    handle
        .write_tablet_ops(
            tablet_id,
            vec![
                TabletWriteOperation::Put {
                    table_id: binding.local_table_id,
                    row_id: 1,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(1)),
                        (2, mongreldb_core::Value::Bytes(b"alice".to_vec())),
                        (
                            3,
                            mongreldb_core::Value::Bytes(
                                b"portfolio portfolio earnings report".to_vec(),
                            ),
                        ),
                        (4, mongreldb_core::Value::Bytes(b"alice-secret-1".to_vec())),
                        (5, mongreldb_core::Value::Embedding(vec![0.0, 1.0])),
                    ],
                },
                TabletWriteOperation::Put {
                    table_id: binding.local_table_id,
                    row_id: 2,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(2)),
                        (2, mongreldb_core::Value::Bytes(b"alice".to_vec())),
                        (3, mongreldb_core::Value::Bytes(b"portfolio memo".to_vec())),
                        (4, mongreldb_core::Value::Bytes(b"alice-secret-2".to_vec())),
                        (5, mongreldb_core::Value::Embedding(vec![1.0, 0.0])),
                    ],
                },
                TabletWriteOperation::Put {
                    table_id: binding.local_table_id,
                    row_id: 3,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(3)),
                        (2, mongreldb_core::Value::Bytes(b"bob".to_vec())),
                        (
                            3,
                            mongreldb_core::Value::Bytes(b"portfolio bob confidential".to_vec()),
                        ),
                        (4, mongreldb_core::Value::Bytes(b"bob-secret".to_vec())),
                        (5, mongreldb_core::Value::Embedding(vec![1.0, 0.0])),
                    ],
                },
            ],
        )
        .await
        .expect("write secure bm25 rows");

    let engine = handle.tablet_database_try(tablet_id).expect("tablet db");
    let mut cat_ver = engine.catalog_version();
    let mut apply_cat = |cmd: mongreldb_core::catalog_cmds::CatalogCommand| {
        cat_ver += 1;
        engine
            .apply_replicated_catalog_command(&mongreldb_core::catalog_cmds::CatalogCommandRecord {
                version: mongreldb_core::catalog_cmds::CATALOG_COMMAND_FORMAT_VERSION,
                catalog_version: cat_ver,
                command: cmd,
            })
            .unwrap();
    };
    apply_cat(mongreldb_core::catalog_cmds::CatalogCommand::CreateUser {
        username: "alice".into(),
        password_hash: "test-hash".into(),
        is_admin: false,
        created_epoch: 1,
    });
    apply_cat(mongreldb_core::catalog_cmds::CatalogCommand::CreateRole {
        name: "reader".into(),
        created_epoch: 1,
    });
    apply_cat(
        mongreldb_core::catalog_cmds::CatalogCommand::GrantPermission {
            role: "reader".into(),
            permission: Permission::SelectColumns {
                table: "docs".into(),
                columns: vec!["id".into(), "body".into(), "embedding".into()],
            },
        },
    );
    apply_cat(mongreldb_core::catalog_cmds::CatalogCommand::GrantRole {
        username: "alice".into(),
        role: "reader".into(),
    });
    apply_cat(
        mongreldb_core::catalog_cmds::CatalogCommand::SetSecurityCatalog {
            security: SecurityCatalog {
                rls_tables: vec!["docs".into()],
                policies: vec![RowPolicy {
                    name: "owner_only".into(),
                    table: "docs".into(),
                    command: PolicyCommand::Select,
                    subjects: vec!["public".into()],
                    permissive: true,
                    using: Some(SecurityExpr::ColumnEqCurrentUser { column: 2 }),
                    with_check: None,
                }],
                masks: vec![ColumnMask {
                    name: "mask_body".into(),
                    table: "docs".into(),
                    column: 3,
                    strategy: MaskStrategy::Redact {
                        replacement: "[REDACTED]".into(),
                    },
                    exempt_subjects: vec!["admin".into()],
                }],
            },
        },
    );
    let alice = engine.resolve_principal("alice").unwrap();

    let (fragment_endpoint, ai_endpoint) =
        mongreldb_server::fragment_rpc::install_production_cluster_workers(&handle)
            .await
            .expect("install workers");
    let storage =
        ServerStorageRuntime::cluster_with_workers(handle.clone(), fragment_endpoint, ai_endpoint);
    let sessions = Arc::new(SessionStore::new(8, Duration::from_secs(30)));
    let (app, control) = build_app_with_storage(
        storage,
        std::iter::empty(),
        Some("cluster-token".into()),
        None,
        false,
        sessions,
    );
    let token = "Bearer cluster-token";

    let with_alice = |uri: &str, body: Value| {
        let mut req = authorized("POST", uri, body, token);
        req.extensions_mut().insert(alice.clone());
        req
    };

    // 0. /kit/schema and /kit/schema/docs route through cluster tablets without panicking,
    // and /kit/schema/docs filters ungranted columns for alice.
    let mut alice_schema_req = Request::builder()
        .method("GET")
        .uri("/kit/schema/docs")
        .header("authorization", token)
        .body(Body::empty())
        .unwrap();
    alice_schema_req.extensions_mut().insert(alice.clone());
    let schema_resp = app.clone().oneshot(alice_schema_req).await.unwrap();
    assert_eq!(schema_resp.status(), StatusCode::OK);
    let schema_body = json_body(schema_resp).await;
    let col_names: Vec<&str> = schema_body["columns"]
        .as_array()
        .expect("columns")
        .iter()
        .filter_map(|c| c["name"].as_str())
        .collect();
    assert_eq!(col_names, vec!["id", "body", "embedding"], "{schema_body}");

    let all_schemas_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/kit/schema")
                .header("authorization", token)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(all_schemas_resp.status(), StatusCode::OK);
    let all_schemas_body = json_body(all_schemas_resp).await;
    assert!(all_schemas_body["tables"]["docs"].is_object());

    // 1. /kit/retrieve enforces RLS for alice (row 3 belonging to bob is excluded).
    let retrieve_resp = app
        .clone()
        .oneshot(with_alice(
            "/kit/retrieve",
            json!({
                "table": "docs",
                "retriever": {
                    "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                }
            }),
        ))
        .await
        .unwrap();
    assert_eq!(retrieve_resp.status(), StatusCode::OK);
    let retrieve_body = json_body(retrieve_resp).await;
    let retrieve_hits = retrieve_body["hits"].as_array().expect("hits");
    assert_eq!(retrieve_hits.len(), 2, "{retrieve_body}");
    for hit in retrieve_hits {
        assert_ne!(hit["row_id"], "3", "bob row must be hidden by RLS");
    }

    // 2. /kit/retrieve denies an ungranted column (column 4 `secret`).
    let denied_retrieve = app
        .clone()
        .oneshot(with_alice(
            "/kit/retrieve",
            json!({
                "table": "docs",
                "retriever": {
                    "bm25": { "column_id": 4, "query": "secret", "k": 5 }
                }
            }),
        ))
        .await
        .unwrap();
    assert_eq!(denied_retrieve.status(), StatusCode::FORBIDDEN);

    // 3. Hybrid /kit/search (BM25 + ANN + ExactVector rerank) enforces RLS,
    // column masking, column grants, and applies exact_rerank_score!
    let hybrid_resp = app
        .clone()
        .oneshot(with_alice(
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [
                    {
                        "name": "bm25",
                        "weight": 1.0,
                        "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                    },
                    {
                        "name": "ann",
                        "weight": 1.0,
                        "ann": { "column_id": 5, "query": [1.0, 0.0], "k": 5 }
                    }
                ],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "rerank": {
                    "exact_vector": {
                        "embedding_column": 5,
                        "query": [1.0, 0.0],
                        "metric": "cosine",
                        "candidate_limit": 5,
                        "weight": 5.0
                    }
                },
                "limit": 5,
                "projection": [1, 3]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(hybrid_resp.status(), StatusCode::OK);
    let hybrid_body = json_body(hybrid_resp).await;
    assert_eq!(hybrid_body["production_path"], "fuse_distributed_hits");
    let hybrid_hits = hybrid_body["hits"].as_array().expect("hits");
    assert_eq!(
        hybrid_hits.len(),
        2,
        "bob row must be filtered by RLS: {hybrid_body}"
    );
    // Row 2 has embedding [1.0, 0.0] matching rerank query [1.0, 0.0] (cosine=1.0),
    // so heavy exact rerank weight=5.0 must promote row 2 ahead of row 1 ([0.0, 1.0]).
    assert_eq!(hybrid_hits[0]["row"]["id"], 2, "{hybrid_body}");
    assert_eq!(hybrid_hits[0]["row"]["body"], "[REDACTED]", "{hybrid_body}");
    assert!(
        hybrid_hits[0]["exact_rerank_score"].as_f64().is_some(),
        "hybrid rerank must populate exact_rerank_score: {hybrid_body}"
    );
    assert!(
        hybrid_hits[0]["exact_rerank_score"].as_f64().unwrap()
            > hybrid_hits[1]["exact_rerank_score"].as_f64().unwrap(),
        "{hybrid_body}"
    );
    assert!(
        hybrid_hits[0]["components"][0]["contribution"]
            .as_f64()
            .is_some(),
        "hybrid components must include contribution: {hybrid_body}"
    );

    // 4. Euclidean rerank with limit = 1 and candidate_limit = 5 preserves the
    // full candidate_limit baseline (does not zero out Euclidean adjustment!).
    let euc_resp = app
        .clone()
        .oneshot(with_alice(
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [
                    {
                        "name": "bm25",
                        "weight": 1.0,
                        "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                    },
                    {
                        "name": "ann",
                        "weight": 1.0,
                        "ann": { "column_id": 5, "query": [1.0, 0.0], "k": 5 }
                    }
                ],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "rerank": {
                    "exact_vector": {
                        "embedding_column": 5,
                        "query": [1.0, 0.0],
                        "metric": "euclidean",
                        "candidate_limit": 5,
                        "weight": 5.0
                    }
                },
                "limit": 1,
                "projection": [1, 3]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(euc_resp.status(), StatusCode::OK);
    let euc_body = json_body(euc_resp).await;
    let euc_hits = euc_body["hits"].as_array().expect("hits");
    assert_eq!(euc_hits.len(), 1, "{euc_body}");
    assert_eq!(euc_hits[0]["row"]["id"], 2, "{euc_body}");
    let fused_score = euc_hits[0]["fused_score"].as_f64().unwrap();
    let final_score = euc_hits[0]["final_score"].as_f64().unwrap();
    // Row 2 distance = 0.0, Row 1 distance = sqrt(2), so adjustment = 5.0 * sqrt(2) / 61.0 > 0.1.
    let expected_boost = 5.0 * std::f64::consts::SQRT_2 / 61.0;
    assert!(
        (final_score - (fused_score + expected_boost)).abs() < 1e-4,
        "Euclidean rerank with limit=1 must match full candidate_limit baseline: fused={fused_score}, final={final_score}, expected_boost={expected_boost}, body={euc_body}"
    );

    // 5. Unsupported pagination cursor fails closed (400), and explain requires Admin
    // and returns a populated trace when authorized.
    let cursor_resp = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [{
                    "name": "bm25",
                    "weight": 1.0,
                    "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                }],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 5,
                "cursor": "s2:1:0000000000000000:1:dummy"
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(cursor_resp.status(), StatusCode::BAD_REQUEST);

    let denied_explain = app
        .clone()
        .oneshot(with_alice(
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [{
                    "name": "bm25",
                    "weight": 1.0,
                    "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                }],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 5,
                "explain": true
            }),
        ))
        .await
        .unwrap();
    assert_eq!(denied_explain.status(), StatusCode::FORBIDDEN);

    let admin_explain = app
        .clone()
        .oneshot(authorized(
            "POST",
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [{
                    "name": "bm25",
                    "weight": 1.0,
                    "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                }],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 5,
                "explain": true
            }),
            token,
        ))
        .await
        .unwrap();
    assert_eq!(admin_explain.status(), StatusCode::OK);
    let admin_explain_body = json_body(admin_explain).await;
    assert!(
        admin_explain_body["trace"].is_object(),
        "explain=true must emit search trace: {admin_explain_body}"
    );

    // 6. Hybrid /kit/search denies projecting ungranted column 4 (`secret`).
    let denied_search = app
        .clone()
        .oneshot(with_alice(
            "/kit/search",
            json!({
                "table": "docs",
                "retrievers": [
                    {
                        "name": "bm25",
                        "weight": 1.0,
                        "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
                    },
                    {
                        "name": "ann",
                        "weight": 1.0,
                        "ann": { "column_id": 5, "query": [1.0, 0.0], "k": 5 }
                    }
                ],
                "fusion": { "reciprocal_rank": { "constant": 60 } },
                "limit": 5,
                "projection": [1, 4]
            }),
        ))
        .await
        .unwrap();
    assert_eq!(denied_search.status(), StatusCode::FORBIDDEN);

    control.shutdown().await;
}

#[tokio::test]
async fn cluster_mode_kit_bm25_multi_tablet_and_typed_clients() {
    use mongreldb_client::{
        AsyncMongrelClient, KitRetrieveRequest, KitSearchRequest, MongrelClient,
    };
    use mongreldb_consensus::engine_sink::{
        TabletPartitionBounds, TabletTableBinding, TabletWriteOperation,
    };
    use mongreldb_core::schema::{
        ColumnDef, ColumnFlags, IndexDef, IndexKind, IndexOptions, Schema, TypeId,
    };

    let directory = tempdir().unwrap();
    let data = directory.path();
    let listen = free_addr();
    let identity = bootstrap_cluster(data, &listen);

    let handle = ClusterRuntimeHandle::start(ClusterRuntimeOptions {
        node_data: data.to_path_buf(),
        rpc_listen: listen,
        plaintext_test: true,
        fast_timing: true,
    })
    .await
    .expect("plaintext runtime starts");

    let table_id = TableId::new(1);
    let database_id = DatabaseId::from_bytes([0x45; 16]);
    let tablet_1 = seed_single_replica_tablet(&handle, &identity, table_id, database_id).await;

    // Seed a second hosted tablet for the same partitioned table ("docs").
    let tablet_2 = {
        let mutex = handle.runtime_mutex();
        let mut guard = mutex.lock().await;
        let runtime: &mut NodeRuntime = guard.as_mut().expect("runtime live");
        let meta = runtime.meta_group().expect("meta present");
        let control = ExecutionControl::default();
        let raft_ids = meta.allocate_raft_node_ids(1, &control).await.unwrap();
        let tid = TabletId::from_bytes([0xB1; 16]);
        let gid = RaftGroupId::from_bytes([0xB2; 16]);
        let descriptor = TabletDescriptor {
            tablet_id: tid,
            table_id,
            database_id,
            raft_group_id: gid,
            partition: mongreldb_cluster::tablet::PartitionBounds::unbounded(),
            replicas: vec![ReplicaDescriptor {
                node_id: identity.node_id,
                role: ReplicaRole::Voter,
                raft_node_id: raft_ids[0],
            }],
            leader_hint: Some(identity.node_id),
            generation: 1,
            state: TabletState::Active,
        };
        let address = runtime.rpc_address().to_owned();
        let peers = [(identity.node_id, address)];
        let partitioning =
            TablePartitioningRecord::automatic_default(table_id, vec![ColumnId::new(1)], 16);
        runtime
            .create_tablet(&descriptor, &partitioning, Some(&peers), true, &control)
            .await
            .expect("create second tablet");
        runtime
            .tablet_group(tid)
            .expect("second tablet opened")
            .wait_leader(LEADER_TIMEOUT)
            .await
            .expect("second tablet leader");
        tid
    };

    let schema = Schema {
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
                name: "title".into(),
                ty: TypeId::Bytes,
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
        ],
        indexes: vec![
            IndexDef {
                name: "docs_title_bm25".into(),
                column_id: 2,
                kind: IndexKind::Bm25,
                predicate: None,
                options: IndexOptions::default(),
            },
            IndexDef {
                name: "docs_body_bm25".into(),
                column_id: 3,
                kind: IndexKind::Bm25,
                predicate: None,
                options: IndexOptions::default(),
            },
        ],
        colocation: Vec::new(),
        constraints: Default::default(),
        clustered: true,
    };

    let bind_1 = handle
        .bind_tablet_user_table(
            tablet_1,
            TabletTableBinding::new(
                tablet_1,
                1,
                1,
                "docs",
                schema.clone(),
                TabletPartitionBounds::default(),
            ),
        )
        .await
        .expect("bind tablet 1");
    let bind_2 = handle
        .bind_tablet_user_table(
            tablet_2,
            TabletTableBinding::new(
                tablet_2,
                1,
                1,
                "docs",
                schema,
                TabletPartitionBounds::default(),
            ),
        )
        .await
        .expect("bind tablet 2");

    // Tablet 1 holds a weak match (row 1) and a non-match (row 2).
    handle
        .write_tablet_ops(
            tablet_1,
            vec![
                TabletWriteOperation::Put {
                    table_id: bind_1.local_table_id,
                    row_id: 1,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(1)),
                        (2, mongreldb_core::Value::Bytes(b"general notes".to_vec())),
                        (
                            3,
                            mongreldb_core::Value::Bytes(
                                b"one brief mention of portfolio in a long unrelated travel essay"
                                    .to_vec(),
                            ),
                        ),
                    ],
                },
                TabletWriteOperation::Put {
                    table_id: bind_1.local_table_id,
                    row_id: 2,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(2)),
                        (2, mongreldb_core::Value::Bytes(b"weather log".to_vec())),
                        (
                            3,
                            mongreldb_core::Value::Bytes(b"sunny clear skies".to_vec()),
                        ),
                    ],
                },
            ],
        )
        .await
        .expect("write tablet 1 rows");

    // Tablet 2 holds a strong match (row 3) and a non-match (row 4).
    handle
        .write_tablet_ops(
            tablet_2,
            vec![
                TabletWriteOperation::Put {
                    table_id: bind_2.local_table_id,
                    row_id: 3,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(3)),
                        (
                            2,
                            mongreldb_core::Value::Bytes(b"portfolio review".to_vec()),
                        ),
                        (
                            3,
                            mongreldb_core::Value::Bytes(
                                b"portfolio portfolio portfolio allocation".to_vec(),
                            ),
                        ),
                    ],
                },
                TabletWriteOperation::Put {
                    table_id: bind_2.local_table_id,
                    row_id: 4,
                    cells: vec![
                        (1, mongreldb_core::Value::Int64(4)),
                        (2, mongreldb_core::Value::Bytes(b"cooking".to_vec())),
                        (3, mongreldb_core::Value::Bytes(b"bread recipe".to_vec())),
                    ],
                },
            ],
        )
        .await
        .expect("write tablet 2 rows");

    let (fragment_endpoint, ai_endpoint) =
        mongreldb_server::fragment_rpc::install_production_cluster_workers(&handle)
            .await
            .expect("install workers");
    let storage =
        ServerStorageRuntime::cluster_with_workers(handle.clone(), fragment_endpoint, ai_endpoint);
    let sessions = Arc::new(SessionStore::new(8, Duration::from_secs(30)));
    let (app, control) = build_app_with_storage(
        storage,
        std::iter::empty(),
        Some("cluster-token".into()),
        None,
        false,
        sessions,
    );

    // Serve over real TCP so both blocking and async MongrelClient exercise full serde decoding.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let base_url = format!("http://{addr}");
    let server_task = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let retrieve_req = KitRetrieveRequest {
        table: "docs".into(),
        retriever: json!({ "bm25": { "column_id": 3, "query": "portfolio", "k": 5 } }),
    };
    let empty_retrieve_req = KitRetrieveRequest {
        table: "docs".into(),
        retriever: json!({ "bm25": { "column_id": 3, "query": "nonexistenttokenxyz", "k": 5 } }),
    };
    let single_search_req = KitSearchRequest {
        table: "docs".into(),
        must: vec![],
        retrievers: vec![json!({
            "name": "body_bm25",
            "weight": 1.0,
            "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
        })],
        fusion: json!({ "reciprocal_rank": { "constant": 60 } }),
        rerank: None,
        limit: 5,
        projection: None,
        deadline_ms: None,
        max_work: None,
        explain: true,
        cursor: None,
    };
    let hybrid_search_req = KitSearchRequest {
        table: "docs".into(),
        must: vec![],
        retrievers: vec![
            json!({
                "name": "title_bm25",
                "weight": 1.0,
                "bm25": { "column_id": 2, "query": "portfolio", "k": 5 }
            }),
            json!({
                "name": "body_bm25",
                "weight": 1.0,
                "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
            }),
        ],
        fusion: json!({ "reciprocal_rank": { "constant": 60 } }),
        rerank: None,
        limit: 5,
        projection: None,
        deadline_ms: None,
        max_work: None,
        explain: false,
        cursor: None,
    };
    let empty_search_req = KitSearchRequest {
        table: "docs".into(),
        must: vec![],
        retrievers: vec![json!({
            "name": "body_bm25",
            "weight": 1.0,
            "bm25": { "column_id": 3, "query": "nonexistenttokenxyz", "k": 5 }
        })],
        fusion: json!({ "reciprocal_rank": { "constant": 60 } }),
        rerank: None,
        limit: 5,
        projection: None,
        deadline_ms: None,
        max_work: None,
        explain: false,
        cursor: None,
    };

    // 1. AsyncMongrelClient decodes /kit/schema, /kit/retrieve, and /kit/search across both tablets!
    let async_client = AsyncMongrelClient::builder(base_url.clone())
        .bearer_token("cluster-token")
        .build()
        .unwrap();
    let schema_desc = async_client.kit_schema("docs").await.unwrap();
    assert!(schema_desc.indexes.iter().any(|i| i.kind == "bm25"));

    let ret_resp = async_client.kit_retrieve(&retrieve_req).await.unwrap();
    assert_eq!(ret_resp.hits.len(), 2, "must gather hits from both tablets");
    // Tablet 2's row 3 has higher BM25 score than Tablet 1's row 1.
    assert_eq!(ret_resp.hits[0].row_id, "3");
    assert_eq!(ret_resp.hits[0].rank, 1);
    assert_eq!(ret_resp.hits[1].row_id, "1");
    assert_eq!(ret_resp.hits[1].rank, 2);
    assert!(ret_resp.hits[0].score.value > ret_resp.hits[1].score.value);

    let empty_ret = async_client
        .kit_retrieve(&empty_retrieve_req)
        .await
        .unwrap();
    assert!(empty_ret.hits.is_empty());

    let single_resp = async_client.kit_search(&single_search_req).await.unwrap();
    assert_eq!(single_resp.hits.len(), 2);
    assert_eq!(single_resp.hits[0].row_id, "3");
    assert_eq!(single_resp.hits[1].row_id, "1");
    assert!(single_resp.trace.is_some());
    assert!(single_resp.next_cursor.is_none());

    let hybrid_resp = async_client.kit_search(&hybrid_search_req).await.unwrap();
    assert_eq!(hybrid_resp.hits.len(), 2);
    assert_eq!(hybrid_resp.hits[0].row_id, "3");
    assert_eq!(hybrid_resp.hits[1].row_id, "1");
    assert!(hybrid_resp.hits[0].final_score.unwrap() > hybrid_resp.hits[1].final_score.unwrap());

    let empty_search = async_client.kit_search(&empty_search_req).await.unwrap();
    assert!(empty_search.hits.is_empty());

    // 2. Blocking MongrelClient decodes every cluster response identically!
    let blocking_url = base_url.clone();
    tokio::task::spawn_blocking(move || {
        let client = MongrelClient::builder(blocking_url)
            .bearer_token("cluster-token")
            .build()
            .unwrap();
        let s = client.kit_schema("docs").unwrap();
        assert!(s.indexes.iter().any(|i| i.kind == "bm25"));
        let r = client.kit_retrieve(&retrieve_req).unwrap();
        assert_eq!(r.hits.len(), 2);
        assert_eq!(r.hits[0].row_id, "3");
        let e_r = client.kit_retrieve(&empty_retrieve_req).unwrap();
        assert!(e_r.hits.is_empty());
        let sr = client.kit_search(&single_search_req).unwrap();
        assert_eq!(sr.hits.len(), 2);
        assert_eq!(sr.hits[0].row_id, "3");
        assert!(sr.trace.is_some());
        let hr = client.kit_search(&hybrid_search_req).unwrap();
        assert_eq!(hr.hits.len(), 2);
        assert_eq!(hr.hits[0].row_id, "3");
        let e_s = client.kit_search(&empty_search_req).unwrap();
        assert!(e_s.hits.is_empty());
    })
    .await
    .unwrap();

    // 3. HTTP validation & fail-closed guarantees on multi-tablet cluster:
    //    - `limit > MAX_FINAL_LIMIT` fails closed with 400 (never silently clamped).
    //    - `k = 1` across 2 tablets returns only the global rank-1 winner (row 3).
    //    - Closing tablet 2's engine fails closed with 503 on schema/retrieve/search
    //      instead of returning partial HTTP 200 results from tablet 1.
    let http = reqwest::Client::new();
    let over_limit_resp = http
        .post(format!("{base_url}/kit/search"))
        .bearer_auth("cluster-token")
        .json(&json!({
            "table": "docs",
            "retrievers": [{
                "name": "body_bm25",
                "weight": 1.0,
                "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
            }],
            "fusion": { "reciprocal_rank": { "constant": 60 } },
            "limit": mongreldb_core::query::MAX_FINAL_LIMIT + 1
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(over_limit_resp.status(), reqwest::StatusCode::BAD_REQUEST);

    let k1_resp = async_client
        .kit_search(&KitSearchRequest {
            table: "docs".into(),
            must: vec![],
            retrievers: vec![json!({
                "name": "body_bm25",
                "weight": 1.0,
                "bm25": { "column_id": 3, "query": "portfolio", "k": 1 }
            })],
            fusion: json!({ "reciprocal_rank": { "constant": 60 } }),
            rerank: None,
            limit: 5,
            projection: None,
            deadline_ms: None,
            max_work: None,
            explain: false,
            cursor: None,
        })
        .await
        .unwrap();
    assert_eq!(
        k1_resp.hits.len(),
        1,
        "global k=1 across 2 tablets must drop rank-2 hit: {k1_resp:?}"
    );
    assert_eq!(k1_resp.hits[0].row_id, "3");

    // Simulate tablet 2 engine unavailability (sink closed -> database() == None):
    // schema, retrieve, and search MUST fail closed with 503 SERVICE_UNAVAILABLE.
    {
        let mutex = handle.runtime_mutex();
        let guard = mutex.lock().await;
        let runtime: &NodeRuntime = guard.as_ref().expect("runtime live");
        let sink = runtime.tablet_sink(tablet_2).expect("tablet 2 sink");
        sink.lock().unwrap().close().unwrap();
    }
    let unavail_schema = http
        .get(format!("{base_url}/kit/schema"))
        .bearer_auth("cluster-token")
        .send()
        .await
        .unwrap();
    assert_eq!(
        unavail_schema.status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );
    let unavail_schema_one = http
        .get(format!("{base_url}/kit/schema/docs"))
        .bearer_auth("cluster-token")
        .send()
        .await
        .unwrap();
    assert_eq!(
        unavail_schema_one.status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );
    let unavail_retrieve = http
        .post(format!("{base_url}/kit/retrieve"))
        .bearer_auth("cluster-token")
        .json(&json!({
            "table": "docs",
            "retriever": { "bm25": { "column_id": 3, "query": "portfolio", "k": 5 } }
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        unavail_retrieve.status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );
    let unavail_search = http
        .post(format!("{base_url}/kit/search"))
        .bearer_auth("cluster-token")
        .json(&json!({
            "table": "docs",
            "retrievers": [{
                "name": "body_bm25",
                "weight": 1.0,
                "bm25": { "column_id": 3, "query": "portfolio", "k": 5 }
            }],
            "fusion": { "reciprocal_rank": { "constant": 60 } },
            "limit": 5
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(
        unavail_search.status(),
        reqwest::StatusCode::SERVICE_UNAVAILABLE
    );

    server_task.abort();
    control.shutdown().await;
}
