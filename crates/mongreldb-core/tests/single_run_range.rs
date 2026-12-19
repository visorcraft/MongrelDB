//! Single-run Range evaluation must stay columnar and match multi-run results.

use mongreldb_core::query::{Condition, Query};
use mongreldb_core::schema::{ColumnDef, ColumnFlags, IndexDef, IndexKind, Schema, TypeId};
use mongreldb_core::{Table, Value};
use std::time::{Duration, Instant};
use tempfile::tempdir;

fn schema(learned: bool) -> Schema {
    let mut indexes = Vec::new();
    if learned {
        indexes.push(IndexDef {
            name: "valid_from".into(),
            column_id: 2,
            kind: IndexKind::LearnedRange,
            predicate: None,
            options: Default::default(),
        });
        indexes.push(IndexDef {
            name: "valid_to".into(),
            column_id: 3,
            kind: IndexKind::LearnedRange,
            predicate: None,
            options: Default::default(),
        });
        indexes.push(IndexDef {
            name: "valid_from_bitmap".into(),
            column_id: 2,
            kind: IndexKind::Bitmap,
            predicate: None,
            options: Default::default(),
        });
    }
    Schema {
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
                name: "valid_from".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 3,
                name: "valid_to".into(),
                ty: TypeId::Int64,
                flags: ColumnFlags::empty(),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 4,
                name: "score".into(),
                ty: TypeId::Float64,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
            ColumnDef {
                id: 5,
                name: "created_at".into(),
                ty: TypeId::TimestampNanos,
                flags: ColumnFlags::empty().with(ColumnFlags::NULLABLE),
                default_value: None,
                embedding_source: None,
            },
        ],
        indexes,
        colocation: vec![],
        constraints: Default::default(),
        clustered: false,
    }
}

fn load(table: &mut Table, start: i64, count: i64) {
    let batch: Vec<_> = (0..count)
        .map(|offset| {
            let id = start + offset;
            vec![
                (1, Value::Int64(id)),
                (2, Value::Int64(id)),
                (3, Value::Int64(id + 100)),
                (4, Value::Float64(id as f64)),
                (5, Value::Int64(1_700_000_000_000_000_000)),
            ]
        })
        .collect();
    table.bulk_load(batch).unwrap();
}

fn put_range(table: &mut Table, start: i64, count: i64) {
    for offset in 0..count {
        let id = start + offset;
        table
            .put(vec![
                (1, Value::Int64(id)),
                (2, Value::Int64(id)),
                (3, Value::Int64(id + 100)),
                (4, Value::Float64(id as f64)),
                (5, Value::Int64(1_700_000_000_000_000_000)),
            ])
            .unwrap();
    }
    table.commit().unwrap();
}

fn as_of_query(as_of: i64) -> Query {
    Query::new()
        .and(Condition::Range {
            column_id: 2,
            lo: i64::MIN,
            hi: as_of,
        })
        .and(Condition::Range {
            column_id: 3,
            lo: as_of + 1,
            hi: i64::MAX,
        })
}

fn logical_ids(rows: &[mongreldb_core::Row]) -> Vec<i64> {
    let mut ids: Vec<_> = rows
        .iter()
        .map(|row| match row.columns.get(&1) {
            Some(Value::Int64(id)) => *id,
            other => panic!("missing id: {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids
}

#[test]
fn single_run_learned_range_bitemporal_as_of_latency_regression() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), schema(true), 1).unwrap();
    load(&mut table, 1, 50_000);
    table.force_flush().unwrap();
    assert_eq!(table.run_count(), 1);
    let as_of = 25_000;
    let _ = table.query(&as_of_query(as_of)).unwrap();
    let rows = table.query(&as_of_query(as_of)).unwrap();
    let expected = (1..=50_000)
        .filter(|id| *id <= as_of && *id + 100 > as_of)
        .count();
    assert_eq!(rows.len(), expected);
    let conditions = as_of_query(as_of).conditions;
    let snapshot = table.snapshot();
    let _ = table.count_conditions(&conditions, snapshot).unwrap();
    let started = Instant::now();
    let count = table.count_conditions(&conditions, snapshot).unwrap();
    let elapsed = started.elapsed();
    assert_eq!(count, Some(expected as u64));
    assert!(
        elapsed < Duration::from_millis(20),
        "single-run bi-temporal range took {elapsed:?}"
    );
}

#[test]
fn single_run_vs_multi_run_range_equivalence() {
    let one_dir = tempdir().unwrap();
    let two_dir = tempdir().unwrap();
    let mut one = Table::create(one_dir.path(), schema(true), 1).unwrap();
    let mut two = Table::create(two_dir.path(), schema(true), 1).unwrap();
    load(&mut one, 1, 200);
    one.force_flush().unwrap();
    assert_eq!(one.run_count(), 1);
    load(&mut two, 1, 100);
    two.force_flush().unwrap();
    load(&mut two, 101, 100);
    two.force_flush().unwrap();
    assert_eq!(two.run_count(), 2);

    one.put(vec![
        (1, Value::Int64(50)),
        (2, Value::Int64(9_999)),
        (3, Value::Int64(10_050)),
        (4, Value::Float64(50.0)),
        (5, Value::Int64(1_700_000_000_000_000_000)),
    ])
    .unwrap();
    two.put(vec![
        (1, Value::Int64(50)),
        (2, Value::Int64(9_999)),
        (3, Value::Int64(10_050)),
        (4, Value::Float64(50.0)),
        (5, Value::Int64(1_700_000_000_000_000_000)),
    ])
    .unwrap();
    let deleted_one = one
        .query(&Query::pk(Value::Int64(10).encode_key()))
        .unwrap()[0]
        .row_id;
    let deleted_two = two
        .query(&Query::pk(Value::Int64(10).encode_key()))
        .unwrap()[0]
        .row_id;
    one.delete(deleted_one).unwrap();
    two.delete(deleted_two).unwrap();
    one.commit().unwrap();
    two.commit().unwrap();

    let queries = [
        Query::new().and(Condition::Range {
            column_id: 2,
            lo: 40,
            hi: 60,
        }),
        Query::new().and(Condition::Range {
            column_id: 2,
            lo: 50,
            hi: 50,
        }),
        Query::new().and(Condition::RangeF64 {
            column_id: 4,
            lo: 40.0,
            lo_inclusive: true,
            hi: 60.0,
            hi_inclusive: true,
        }),
        Query::new().and(Condition::IsNull { column_id: 4 }),
        Query::new().and(Condition::IsNotNull { column_id: 4 }),
    ];
    for query in queries {
        let left = logical_ids(&one.query(&query).unwrap());
        let right = logical_ids(&two.query(&query).unwrap());
        assert_eq!(left, right, "row mismatch for {query:?}");
    }

    let snap_one = one.snapshot();
    let snap_two = two.snapshot();
    load(&mut one, 201, 20);
    load(&mut two, 201, 20);
    let historical = Query::new().and(Condition::Range {
        column_id: 2,
        lo: 1,
        hi: 250,
    });
    let left = logical_ids(
        &one.query_at_with_allowed(&historical, snap_one, None)
            .unwrap(),
    );
    let right = logical_ids(
        &two.query_at_with_allowed(&historical, snap_two, None)
            .unwrap(),
    );
    assert_eq!(left, right);
    assert!(left.iter().all(|id| *id <= 200 && *id != 10));
}

#[test]
fn single_run_learned_range_historical_snapshot_and_ttl() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), schema(true), 1).unwrap();
    put_range(&mut table, 1, 50);
    table.force_flush().unwrap();
    assert_eq!(table.run_count(), 1);
    let snap1 = table.snapshot();
    put_range(&mut table, 51, 50);
    table.force_flush().unwrap();
    assert_eq!(table.run_count(), 2);
    table.compact().unwrap();
    let historical = table
        .query_at_with_allowed(
            &Query::new().and(Condition::Range {
                column_id: 2,
                lo: 1,
                hi: 100,
            }),
            snap1,
            None,
        )
        .unwrap();
    assert_eq!(logical_ids(&historical), (1..=50).collect::<Vec<_>>());

    let historical_f64 = table
        .query_at_with_allowed(
            &Query::new().and(Condition::RangeF64 {
                column_id: 4,
                lo: 1.0,
                lo_inclusive: true,
                hi: 100.0,
                hi_inclusive: true,
            }),
            snap1,
            None,
        )
        .unwrap();
    assert_eq!(logical_ids(&historical_f64), (1..=50).collect::<Vec<_>>());

    let historical_null = table
        .query_at_with_allowed(
            &Query::new().and(Condition::IsNotNull { column_id: 4 }),
            snap1,
            None,
        )
        .unwrap();
    assert_eq!(logical_ids(&historical_null), (1..=50).collect::<Vec<_>>());

    table
        .put(vec![
            (1, Value::Int64(50)),
            (2, Value::Int64(50)),
            (3, Value::Int64(150)),
            (4, Value::Null),
            (5, Value::Int64(1_700_000_000_000_000_000)),
        ])
        .unwrap();
    table.commit().unwrap();
    let nulls = table
        .query(&Query::new().and(Condition::IsNull { column_id: 4 }))
        .unwrap();
    assert_eq!(logical_ids(&nulls), vec![50]);

    let deleted = table
        .query(&Query::pk(Value::Int64(10).encode_key()))
        .unwrap()[0]
        .row_id;
    table.delete(deleted).unwrap();
    table.commit().unwrap();
    table.set_ttl("created_at", 1).unwrap();
    let live = table
        .query(&Query::new().and(Condition::Range {
            column_id: 2,
            lo: 1,
            hi: 100,
        }))
        .unwrap();
    assert!(live.is_empty(), "TTL and tombstones must hide durable rows");
    let live_f64 = table
        .query(&Query::new().and(Condition::RangeF64 {
            column_id: 4,
            lo: 1.0,
            lo_inclusive: true,
            hi: 100.0,
            hi_inclusive: true,
        }))
        .unwrap();
    assert!(live_f64.is_empty());
    let live_not_null = table
        .query(&Query::new().and(Condition::IsNotNull { column_id: 4 }))
        .unwrap();
    assert!(live_not_null.is_empty());
}

#[test]
fn single_run_bitmap_point_range_does_not_restore_invisible_rows() {
    let dir = tempdir().unwrap();
    let mut table = Table::create(dir.path(), schema(true), 1).unwrap();
    put_range(&mut table, 1, 20);
    table.force_flush().unwrap();
    assert_eq!(table.run_count(), 1);
    let snap = table.snapshot();
    put_range(&mut table, 21, 5);
    table.commit().unwrap();
    let historical = table
        .query_at_with_allowed(
            &Query::new().and(Condition::Range {
                column_id: 2,
                lo: 21,
                hi: 21,
            }),
            snap,
            None,
        )
        .unwrap();
    assert!(historical.is_empty());
    let native = table
        .query_columns_native(
            &[Condition::Range {
                column_id: 2,
                lo: 21,
                hi: 21,
            }],
            Some(&[1, 2]),
            snap,
        )
        .unwrap();
    if let Some(cols) = native {
        let ids = cols
            .iter()
            .find(|(id, _)| *id == 1)
            .map(|(_, col)| col)
            .unwrap();
        assert_eq!(ids.len(), 0);
    }
}
