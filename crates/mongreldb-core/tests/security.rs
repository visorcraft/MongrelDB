use mongreldb_core::{
    ColumnDef, ColumnFlags, ColumnMask, Database, MaskStrategy, Permission, PolicyCommand,
    Principal, RowPolicy, Schema, SecurityCatalog, SecurityExpr, TypeId, Value,
};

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
                name: "owner".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "secret".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "value".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        clustered: true,
        ..Schema::default()
    }
}

fn admin() -> Principal {
    Principal {
        user_id: 0,
        created_epoch: 0,
        username: "admin".into(),
        is_admin: true,
        roles: Vec::new(),
        permissions: Vec::new(),
    }
}

fn user(name: &str) -> Principal {
    Principal {
        user_id: 0,
        created_epoch: 0,
        username: name.into(),
        is_admin: false,
        roles: Vec::new(),
        permissions: vec![
            Permission::SelectColumns {
                table: "docs".into(),
                columns: vec!["id".into(), "owner".into(), "secret".into()],
            },
            Permission::InsertColumns {
                table: "docs".into(),
                columns: vec!["id".into(), "owner".into(), "secret".into(), "value".into()],
            },
            Permission::UpdateColumns {
                table: "docs".into(),
                columns: vec!["value".into()],
            },
            Permission::Delete {
                table: "docs".into(),
            },
        ],
    }
}

fn cells(id: i64, owner: &str, secret: &str, value: i64) -> Vec<(u16, Value)> {
    vec![
        (1, Value::Int64(id)),
        (2, Value::Bytes(owner.as_bytes().to_vec())),
        (3, Value::Bytes(secret.as_bytes().to_vec())),
        (4, Value::Int64(value)),
    ]
}

fn security() -> SecurityCatalog {
    SecurityCatalog {
        rls_tables: vec!["docs".into()],
        policies: vec![RowPolicy {
            name: "owner_only".into(),
            table: "docs".into(),
            command: PolicyCommand::All,
            subjects: vec!["public".into()],
            permissive: true,
            using: Some(SecurityExpr::ColumnEqCurrentUser { column: 2 }),
            with_check: Some(SecurityExpr::ColumnEqCurrentUser { column: 2 }),
        }],
        masks: vec![ColumnMask {
            name: "hide_secret".into(),
            table: "docs".into(),
            column: 3,
            strategy: MaskStrategy::Redact {
                replacement: "***".into(),
            },
            exempt_subjects: vec!["unmasked".into()],
        }],
    }
}

#[test]
fn rls_columns_masks_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();
    db.create_table("docs", schema()).unwrap();
    let admin = admin();
    let mut transaction = db.begin_as(Some(admin.clone()));
    transaction
        .put("docs", cells(1, "alice", "a-secret", 10))
        .unwrap();
    transaction
        .put("docs", cells(2, "bob", "b-secret", 20))
        .unwrap();
    transaction.commit().unwrap();
    db.set_security_catalog_as(security(), Some(&admin))
        .unwrap();

    let alice = user("alice");
    let rows = db.rows_for("docs", Some(&alice)).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].columns.get(&1), Some(&Value::Int64(1)));
    assert_eq!(
        rows[0].columns.get(&3),
        Some(&Value::Bytes(b"***".to_vec()))
    );
    assert!(!rows[0].columns.contains_key(&4));
    assert_eq!(db.count_for("docs", Some(&alice)).unwrap(), 1);

    let alice_row_id = db
        .rows_for("docs", Some(&admin))
        .unwrap()
        .into_iter()
        .find(|row| row.columns.get(&1) == Some(&Value::Int64(1)))
        .unwrap()
        .row_id;
    let mut update = db.begin_as(Some(alice.clone()));
    update
        .update_many("docs", vec![(alice_row_id, vec![(4, Value::Int64(11))])])
        .unwrap();
    update.commit().unwrap();

    let current_alice_row = db
        .rows_for("docs", Some(&admin))
        .unwrap()
        .into_iter()
        .find(|row| row.columns.get(&1) == Some(&Value::Int64(1)))
        .unwrap();
    assert_eq!(current_alice_row.columns.get(&4), Some(&Value::Int64(11)));
    assert_eq!(
        current_alice_row.columns.get(&3),
        Some(&Value::Bytes(b"a-secret".to_vec()))
    );

    let mut owner_editor = alice.clone();
    owner_editor.permissions.push(Permission::UpdateColumns {
        table: "docs".into(),
        columns: vec!["owner".into()],
    });
    let mut rls_denied = db.begin_as(Some(owner_editor));
    rls_denied
        .update_many(
            "docs",
            vec![(
                current_alice_row.row_id,
                vec![(2, Value::Bytes(b"bob".to_vec()))],
            )],
        )
        .unwrap();
    assert!(matches!(
        rls_denied.commit(),
        Err(mongreldb_core::MongrelError::PermissionDenied { .. })
    ));

    let mut allowed = db.begin_as(Some(alice.clone()));
    allowed.put("docs", cells(3, "alice", "new", 30)).unwrap();
    allowed.commit().unwrap();

    let mut denied = db.begin_as(Some(alice.clone()));
    denied.put("docs", cells(4, "bob", "stolen", 40)).unwrap();
    assert!(matches!(
        denied.commit(),
        Err(mongreldb_core::MongrelError::PermissionDenied { .. })
    ));

    let bob_row = db
        .rows_for("docs", Some(&admin))
        .unwrap()
        .into_iter()
        .find(|row| row.columns.get(&1) == Some(&Value::Int64(2)))
        .unwrap();
    let mut denied = db.begin_as(Some(alice));
    denied.delete("docs", bob_row.row_id).unwrap();
    assert!(matches!(
        denied.commit(),
        Err(mongreldb_core::MongrelError::PermissionDenied { .. })
    ));

    drop(db);
    let reopened = Database::open(dir.path()).unwrap();
    assert_eq!(reopened.security_catalog(), security());
    assert_eq!(
        reopened.rows_for("docs", Some(&user("bob"))).unwrap().len(),
        1
    );
}

#[test]
fn rls_null_policies_and_all_null_or_empty_projections_across_all_tiers() {
    use mongreldb_core::query::{
        Condition, Fusion, NamedRetriever, Query, Retriever, SearchRequest,
    };
    use mongreldb_core::schema::{IndexDef, IndexKind, IndexOptions};

    let dir = tempfile::tempdir().unwrap();
    let db = Database::create(dir.path()).unwrap();

    let encode_sparse = |pairs: &[(u32, f32)]| -> Value {
        let mut sorted = pairs.to_vec();
        sorted.sort_by_key(|(t, _)| *t);
        Value::Bytes(bincode::serialize(&sorted).unwrap())
    };

    let initial_schema = Schema {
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
                name: "sparse".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "tag".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "secret".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "always_null".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![IndexDef {
            name: "idx_sparse".into(),
            column_id: 2,
            kind: IndexKind::Sparse,
            predicate: None,
            options: IndexOptions::default(),
        }],
        ..Schema::default()
    };
    db.create_table("items", initial_schema).unwrap();

    let put_row = |cells: Vec<(u16, Value)>| {
        db.transaction(|txn| {
            txn.put("items", cells)?;
            Ok(())
        })
        .unwrap();
    };

    // Tier 1 (sorted run 1): explicit NULL tag, non-null tag, and row to be tombstoned.
    put_row(vec![
        (1, Value::Int64(1)),
        (2, encode_sparse(&[(10, 10.0), (20, 1.0)])),
        (3, Value::Null),
        (4, Value::Bytes(b"s1".to_vec())),
        (5, Value::Null),
    ]);
    put_row(vec![
        (1, Value::Int64(2)),
        (2, encode_sparse(&[(10, 9.0), (20, 1.0)])),
        (3, Value::Bytes(b"ok".to_vec())),
        (4, Value::Bytes(b"s2".to_vec())),
        (5, Value::Null),
    ]);
    put_row(vec![
        (1, Value::Int64(3)),
        (2, encode_sparse(&[(10, 8.0), (20, 1.0)])),
        (3, Value::Bytes(b"ok".to_vec())),
        (4, Value::Bytes(b"s3".to_vec())),
        (5, Value::Null),
    ]);
    db.flush_table("items").unwrap();

    // Schema evolution: add nullable column 6 (`extra`) AFTER run 1 exists so
    // run 1 physically lacks column 6 (must materialize as Value::Null!).
    db.add_column(
        "items",
        "extra",
        TypeId::Bytes,
        ColumnFlags::empty().with(ColumnFlags::NULLABLE),
        None,
    )
    .unwrap();

    // Tier 2 (sorted run 2): omitted nullable policy column 3, non-null extra,
    // and tombstone of row 2 (leaving multi-run state).
    put_row(vec![
        (1, Value::Int64(4)),
        (2, encode_sparse(&[(10, 7.0), (20, 1.0)])),
        // col 3 (`tag`) omitted -> NULL!
        (4, Value::Bytes(b"s4".to_vec())),
    ]);
    put_row(vec![
        (1, Value::Int64(5)),
        (2, encode_sparse(&[(10, 6.0), (20, 1.0)])),
        (3, Value::Bytes(b"ok".to_vec())),
        (4, Value::Bytes(b"s5".to_vec())),
        (6, Value::Bytes(b"blocked".to_vec())),
    ]);
    let row2_rid = db
        .rows_for("items", None)
        .unwrap()
        .into_iter()
        .find(|r| r.columns.get(&1) == Some(&Value::Int64(2)))
        .unwrap()
        .row_id;
    db.transaction(|txn| {
        txn.delete("items", row2_rid)?;
        Ok(())
    })
    .unwrap();
    db.flush_table("items").unwrap();

    // Tier 3 (mutable run): drain memtable into mutable_run without spilling.
    put_row(vec![
        (1, Value::Int64(6)),
        (2, encode_sparse(&[(10, 5.0), (20, 1.0)])),
        (3, Value::Null),
        (4, Value::Bytes(b"s6".to_vec())),
    ]);
    put_row(vec![
        (1, Value::Int64(7)),
        (2, encode_sparse(&[(10, 4.0), (20, 1.0)])),
        (3, Value::Bytes(b"ok".to_vec())),
        (4, Value::Bytes(b"s7".to_vec())),
    ]);
    {
        let h = db.table("items").unwrap();
        let mut t = h.lock();
        t.set_mutable_run_spill_bytes(64 * 1024 * 1024);
        t.flush().unwrap();
        assert!(t.mutable_run_len() > 0);
    }

    // Tier 4 (memtable): omitted col 3 AND non-null col 3.
    put_row(vec![
        (1, Value::Int64(8)),
        (2, encode_sparse(&[(10, 3.0), (20, 1.0)])),
        // col 3 omitted -> NULL!
        (4, Value::Bytes(b"s8".to_vec())),
    ]);
    put_row(vec![
        (1, Value::Int64(9)),
        (2, encode_sparse(&[(10, 2.0), (20, 1.0)])),
        (3, Value::Bytes(b"ok".to_vec())),
        (4, Value::Bytes(b"s9".to_vec())),
    ]);

    // Configure permissive + restrictive RLS policies with NULL comparisons,
    // negation, nested And/Or, schema-evolved column 6, AND a column mask on col 4.
    // Expected allowed rows:
    // - Permissive: NOT(tag == NULL) -> excludes rows 1 (run1 NULL), 4 (run2 omitted),
    //   6 (mutable NULL), 8 (memtable omitted); tombstone row 2 is deleted.
    //   Leaves {3, 5, 7, 9}.
    // - Restrictive: (extra == NULL) OR (tag == "special") -> excludes row 5
    //   (extra == "blocked"), keeps row 3 (run1 lacks col 6 -> NULL!), 7 (mutable omitted),
    //   9 (memtable omitted).
    // Final authorized set across ALL 4 tiers MUST be EXACTLY {3, 7, 9}!
    let catalog = SecurityCatalog {
        rls_tables: vec!["items".into()],
        policies: vec![
            RowPolicy {
                name: "no_null_tag".into(),
                table: "items".into(),
                command: PolicyCommand::Select,
                subjects: vec!["public".into()],
                permissive: true,
                using: Some(SecurityExpr::Not {
                    expression: Box::new(SecurityExpr::ColumnEqValue {
                        column: 3,
                        value: Value::Null,
                    }),
                }),
                with_check: None,
            },
            RowPolicy {
                name: "restrict_extra_null".into(),
                table: "items".into(),
                command: PolicyCommand::Select,
                subjects: vec!["public".into()],
                permissive: false,
                using: Some(SecurityExpr::Or {
                    left: Box::new(SecurityExpr::And {
                        left: Box::new(SecurityExpr::ColumnEqValue {
                            column: 6,
                            value: Value::Null,
                        }),
                        right: Box::new(SecurityExpr::Not {
                            expression: Box::new(SecurityExpr::ColumnEqValue {
                                column: 3,
                                value: Value::Null,
                            }),
                        }),
                    }),
                    right: Box::new(SecurityExpr::ColumnEqValue {
                        column: 3,
                        value: Value::Bytes(b"special".to_vec()),
                    }),
                }),
                with_check: None,
            },
        ],
        masks: vec![ColumnMask {
            name: "mask_secret".into(),
            table: "items".into(),
            column: 4,
            strategy: MaskStrategy::Redact {
                replacement: "REDACTED".into(),
            },
            exempt_subjects: Vec::new(),
        }],
    };
    db.set_security_catalog_as(catalog, Some(&admin())).unwrap();

    let reader = Principal {
        user_id: 0,
        created_epoch: 0,
        username: "reader".into(),
        is_admin: false,
        roles: Vec::new(),
        permissions: vec![Permission::SelectColumns {
            table: "items".into(),
            columns: vec![
                "id".into(),
                "sparse".into(),
                "secret".into(),
                "always_null".into(),
            ],
        }],
    };
    // Note: `tag` (col 3) and `extra` (col 6) are NOT in reader's projection or
    // SelectColumns — policies must still evaluate accurately on omitted policy columns!

    // 1. Single-retriever fast path with duplicate projection [1, 4, 4] (masks BOTH).
    let single_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![NamedRetriever {
            name: "s1".into(),
            weight: 1.0,
            retriever: Retriever::Sparse {
                column_id: 2,
                query: vec![(10, 1.0)],
                k: 20,
            },
        }],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1, 4, 4]),
        limit: 20,
    };
    let fast_hits = db
        .search_for_principal_with_context("items", &single_req, Some(&reader), None)
        .unwrap();
    let fast_ids: Vec<i64> = fast_hits
        .iter()
        .map(|h| match h.cells[0] {
            (1, Value::Int64(v)) => v,
            ref other => panic!("unexpected id cell: {other:?}"),
        })
        .collect();
    assert_eq!(fast_ids, vec![3, 7, 9]);
    for hit in &fast_hits {
        assert_eq!(hit.cells.len(), 3);
        assert_eq!(hit.cells[1], (4, Value::Bytes(b"REDACTED".to_vec())));
        assert_eq!(hit.cells[2], (4, Value::Bytes(b"REDACTED".to_vec())));
    }

    // 2. Multi-retriever generic RRF path must match exact same authorized IDs.
    let multi_req = SearchRequest {
        must: Vec::new(),
        retrievers: vec![
            NamedRetriever {
                name: "s1".into(),
                weight: 1.0,
                retriever: Retriever::Sparse {
                    column_id: 2,
                    query: vec![(10, 1.0)],
                    k: 20,
                },
            },
            NamedRetriever {
                name: "s2".into(),
                weight: 0.5,
                retriever: Retriever::Sparse {
                    column_id: 2,
                    query: vec![(20, 1.0)],
                    k: 20,
                },
            },
        ],
        fusion: Fusion::ReciprocalRank { constant: 60 },
        rerank: None,
        projection: Some(vec![1]),
        limit: 20,
    };
    let multi_hits = db
        .search_for_principal_with_context("items", &multi_req, Some(&reader), None)
        .unwrap();
    let mut multi_ids: Vec<i64> = multi_hits
        .iter()
        .map(|h| match h.cells[0] {
            (1, Value::Int64(v)) => v,
            ref other => panic!("unexpected id cell: {other:?}"),
        })
        .collect();
    multi_ids.sort_unstable();
    assert_eq!(multi_ids, vec![3, 7, 9]);

    // 3. Boolean query path must match exact same authorized IDs across all 4 tiers.
    let bool_rows = db
        .query_as_principal_controlled(
            "items",
            &Query::new().and(Condition::SparseMatch {
                column_id: 2,
                query: vec![(10, 1.0)],
                k: 20,
            }),
            Some(&[1]),
            Some(&reader),
            &mongreldb_core::ExecutionControl::new(None),
        )
        .unwrap();
    let mut bool_ids: Vec<i64> = bool_rows
        .iter()
        .map(|r| match r.columns.get(&1) {
            Some(Value::Int64(v)) => *v,
            other => panic!("unexpected id: {other:?}"),
        })
        .collect();
    bool_ids.sort_unstable();
    assert_eq!(bool_ids, vec![3, 7, 9]);

    // 4. P1-07: All-NULL projection (`always_null` col 5) and empty projection (`[]`)
    //    must preserve ALL 3 authorized live ranked hits (never drop valid rows!).
    let all_null_req = SearchRequest {
        projection: Some(vec![5]),
        ..single_req.clone()
    };
    let all_null_hits = db
        .search_for_principal_with_context("items", &all_null_req, Some(&reader), None)
        .unwrap();
    assert_eq!(all_null_hits.len(), 3);
    for hit in &all_null_hits {
        assert_eq!(hit.cells, vec![(5, Value::Null)]);
    }

    let empty_proj_req = SearchRequest {
        projection: Some(vec![]),
        ..single_req
    };
    let empty_proj_hits = db
        .search_for_principal_with_context("items", &empty_proj_req, Some(&reader), None)
        .unwrap();
    assert_eq!(empty_proj_hits.len(), 3);
    for hit in &empty_proj_hits {
        assert!(hit.cells.is_empty());
    }
}

#[test]
fn multi_run_projected_read_fails_closed_on_corrupted_newer_version_or_tombstone() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::schema::{IndexDef, IndexKind, IndexOptions};
    use mongreldb_core::sorted_run::{ColumnPageHeader, RunHeader, RUN_HEADER_PAD, SYS_DELETED};
    use sha2::{Digest, Sha256};

    let make_schema = || Schema {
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
                name: "bucket".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "payload".into(),
                ty: TypeId::Bytes,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes: vec![IndexDef {
            name: "idx_bucket".into(),
            column_id: 2,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: IndexOptions::default(),
        }],
        ..Schema::default()
    };

    // Corrupt a target column's first page bytes in a plaintext sorted run while
    // re-signing the run's `content_hash` and footer SHA-256 so `RunReader::open`
    // succeeds and the corruption surfaces specifically inside page decoding
    // during `get_version_stamp_columns_at`!
    let corrupt_run_column_preserving_file_checksums =
        |run_path: &std::path::Path, target_col_id: u16| {
            let mut raw = std::fs::read(run_path).unwrap();
            let mut header: RunHeader = bincode::deserialize(&raw[..RUN_HEADER_PAD]).unwrap();
            let dir_end = if header.index_trailer_offset != 0 {
                header.index_trailer_offset as usize
            } else {
                header.footer_offset as usize
            };
            let dir: Vec<ColumnPageHeader> =
                bincode::deserialize(&raw[header.column_dir_offset as usize..dir_end]).unwrap();
            let col = dir
                .iter()
                .find(|c| c.column_id == target_col_id)
                .expect("target column must exist in run directory");
            let page = &col.page_stats[0];
            let start = page.offset as usize;
            let len = page.compressed_len as usize;
            assert!(len >= 2);
            // Flip the algorithm prefix byte to an invalid value (0xFE) + corrupt payload
            // so decoding fails unconditionally regardless of compression codec.
            raw[start] = 0xFE;
            raw[start + 1] ^= 0xFF;

            let new_content_hash: [u8; 32] =
                Sha256::digest(&raw[RUN_HEADER_PAD..header.column_dir_offset as usize]).into();
            header.content_hash = new_content_hash;
            let hdr_bytes = bincode::serialize(&header).unwrap();
            raw[..RUN_HEADER_PAD].fill(0);
            raw[..hdr_bytes.len()].copy_from_slice(&hdr_bytes);

            let foot = header.footer_offset as usize;
            let new_footer_sha: [u8; 32] = Sha256::digest(&raw[..foot]).into();
            raw[foot + 16..foot + 48].copy_from_slice(&new_footer_sha);

            let tmp = run_path.with_extension("corrupt_tmp");
            std::fs::write(&tmp, &raw).unwrap();
            std::fs::rename(&tmp, run_path).unwrap();
        };

    let newest_run_path = |root: &std::path::Path, tid: u64| -> std::path::PathBuf {
        let runs_dir = root.join("tables").join(tid.to_string()).join("_runs");
        let mut runs: Vec<(u64, std::path::PathBuf)> = std::fs::read_dir(&runs_dir)
            .unwrap()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let id = name
                    .strip_prefix("r-")?
                    .strip_suffix(".sr")?
                    .parse::<u64>()
                    .ok()?;
                Some((id, e.path()))
            })
            .collect();
        runs.sort_by_key(|(id, _)| *id);
        runs.pop().expect("at least one sorted run").1
    };

    // Case A: Older live version in Run 1 + corrupted newer live version in Run 2.
    {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        let tid = db.create_table("docs", make_schema()).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Bytes(b"shared".to_vec())),
                    (3, Value::Bytes(b"stale_old_value".to_vec())),
                ],
            )?;
            Ok(())
        })
        .unwrap();
        db.flush_table("docs").unwrap();

        let rid = db.rows_for("docs", None).unwrap()[0].row_id;
        db.transaction(|txn| {
            txn.update_many(
                "docs",
                vec![(rid, vec![(3, Value::Bytes(b"fresh_new_value".to_vec()))])],
            )?;
            Ok(())
        })
        .unwrap();
        db.flush_table("docs").unwrap();

        let run2 = newest_run_path(dir.path(), tid);
        corrupt_run_column_preserving_file_checksums(&run2, 3);

        let q = Query::new().and(Condition::BitmapEq {
            column_id: 2,
            value: b"shared".to_vec(),
        });
        let res = db.query_for_current_principal("docs", &q, Some(&[1, 3]));
        assert!(
            res.is_err(),
            "projected multi-run read MUST fail closed on corrupted newer version, got {res:?}"
        );
    }

    // Case B: Older live version in Run 1 + corrupted newer tombstone in Run 2.
    // Use FmIndex (which intentionally retains tombstoned entries in its frozen
    // segment for MVCC filtering) so row 1 enters `rows_for_rids_projected_at_time`
    // and MUST hit Run 2's corrupted tombstone rather than resurrecting Run 1!
    {
        let mut fm_schema = make_schema();
        fm_schema.indexes = vec![IndexDef {
            name: "idx_bucket_fm".into(),
            column_id: 2,
            kind: IndexKind::FmIndex,
            predicate: None,
            options: IndexOptions::default(),
        }];
        let dir = tempfile::tempdir().unwrap();
        let db = Database::create(dir.path()).unwrap();
        let tid = db.create_table("docs", fm_schema).unwrap();
        db.transaction(|txn| {
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(1)),
                    (2, Value::Bytes(b"shared_token".to_vec())),
                    (3, Value::Bytes(b"deleted_secret".to_vec())),
                ],
            )?;
            Ok(())
        })
        .unwrap();
        db.flush_table("docs").unwrap();

        let rid = db.rows_for("docs", None).unwrap()[0].row_id;
        db.transaction(|txn| {
            txn.delete("docs", rid)?;
            Ok(())
        })
        .unwrap();
        db.flush_table("docs").unwrap();
        let run2 = newest_run_path(dir.path(), tid);
        corrupt_run_column_preserving_file_checksums(&run2, SYS_DELETED);
        // Evict in-memory page/decoded caches (populated during flush_table's
        // run-lookup build) so the projected read actually decodes Run 2's
        // corrupted tombstone page from disk instead of hitting a warm cache.
        db.memory_governor().evict_reclaimable(u64::MAX);

        let q = Query::new().and(Condition::FmContains {
            column_id: 2,
            pattern: b"shared_token".to_vec(),
        });
        let res = db.query_for_current_principal("docs", &q, Some(&[1, 3]));
        assert!(
            res.is_err(),
            "projected multi-run read MUST fail closed on corrupted newer tombstone, got {res:?}"
        );
    }
}

#[test]
fn rls_cache_miss_projects_only_policy_columns_and_warm_cache_hits() {
    use mongreldb_core::query::{Condition, Query};
    use mongreldb_core::trace::QueryTrace;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::create_with_credentials(dir.path(), "admin", "admin-pw").unwrap();
    db.create_table("docs", schema()).unwrap();
    db.create_user("alice", "pw-alice").unwrap();
    db.create_role("reader").unwrap();
    db.grant_permission(
        "reader",
        Permission::Select {
            table: "docs".into(),
        },
    )
    .unwrap();
    db.grant_role("alice", "reader").unwrap();

    let mut security = SecurityCatalog::default();
    security.rls_tables.push("docs".into());
    security.policies.push(RowPolicy {
        name: "owner_select".into(),
        table: "docs".into(),
        command: PolicyCommand::Select,
        subjects: vec!["alice".into()],
        permissive: true,
        using: Some(SecurityExpr::ColumnEqCurrentUser { column: 2 }),
        with_check: None,
    });
    db.set_security_catalog(security).unwrap();

    db.transaction(|txn| {
        for i in 1..=32i64 {
            let owner: &[u8] = if i % 2 == 0 { b"alice" } else { b"bob" };
            txn.put(
                "docs",
                vec![
                    (1, Value::Int64(i)),
                    (2, Value::Bytes(owner.to_vec())),
                    (3, Value::Bytes(vec![b'X'; 4096])),
                    (4, Value::Int64(i)),
                ],
            )?;
        }
        Ok(())
    })
    .unwrap();
    db.flush_table("docs").unwrap();
    drop(db);

    let alice_db = Database::open_with_credentials(dir.path(), "alice", "pw-alice").unwrap();
    let q = Query::new().and(Condition::Pk(Value::Int64(2).encode_key()));

    // Cold RLS miss: evaluates all 32 visible rows, decoding only the 1 policy column.
    let (cold_rows, cold_trace) = QueryTrace::capture(|| {
        alice_db
            .query_for_current_principal("docs", &q, Some(&[1, 2]))
            .unwrap()
    });
    assert_eq!(cold_rows.len(), 1);
    assert!(!cold_trace.rls_cache_hit);
    assert_eq!(cold_trace.rls_rows_evaluated, 32);
    assert_eq!(cold_trace.rls_policy_columns_decoded, 1);
    assert!(cold_trace.authorization_nanos > 0);
    assert!(cold_trace.hot_lookup_hit);

    // Warm RLS hit: skips full-table policy evaluation completely.
    let (warm_rows, warm_trace) = QueryTrace::capture(|| {
        alice_db
            .query_for_current_principal("docs", &q, Some(&[1, 2]))
            .unwrap()
    });
    assert_eq!(warm_rows.len(), 1);
    assert!(warm_trace.rls_cache_hit);
    assert_eq!(warm_trace.rls_rows_evaluated, 0);
    assert_eq!(warm_trace.rls_policy_columns_decoded, 0);
    assert!(warm_trace.hot_lookup_hit);

    // Unauthorized row belonging to bob is denied.
    let bob_q = Query::new().and(Condition::Pk(Value::Int64(1).encode_key()));
    let denied = alice_db
        .query_for_current_principal("docs", &bob_q, Some(&[1, 2]))
        .unwrap();
    assert!(denied.is_empty());
}
