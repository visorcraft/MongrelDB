# SQL Queries

MongrelDB includes a SQL frontend powered by [DataFusion](https://arrow.apache.org/datafusion/)
(version 54). You write standard SQL, and MongrelDB translates `WHERE` clauses
into index-backed lookups whenever possible.

## Setting Up a SQL Session

You need both `mongreldb-core` and `mongreldb-query`:

```rust
use mongreldb_core::Db;
use mongreldb_query::MongrelSession;

let mut db = Db::create("./mydb", schema, 1)?;
db.bulk_load(rows)?;

let session = MongrelSession::new(db);

// Register the table under a name so SQL can reference it
session.register("users").await?;
```

For joins, register multiple tables:

```rust
session.register_db("orders", orders_db).await?;
```

## Running SQL

```rust
let batches = session.run("SELECT * FROM users WHERE score > 90").await?;
```

`batches` is a `Vec<RecordBatch>` - Arrow's in-memory columnar format. Each
batch holds up to 65,536 rows.

### Historical reads

Use `SELECT id FROM docs AS OF EPOCH 42 WHERE owner = 'alice'` to read a
retained epoch. Current permissions and row policies apply to the row values
at that epoch. Column masks also apply to historical results.

When combining `ann_search` with a historical filter, use one ranked predicate
on one table. An indexed equality or a numeric range can narrow the authorized
candidates before top-k. A filter that requires evaluation after ranking,
such as a modulo expression or a comparison on a masked column, causes a
planning error.

### Query IDs, deadlines, and cancellation

Controlled execution registers the query before it waits for SQL admission or
the session execution permit. The deadline therefore includes queueing,
planning, execution, collection, and managed serialization.

```rust
use mongreldb_query::{QueryId, SqlQueryOptions};
use std::time::Duration;

let query_id = QueryId::random()?;
let session_for_query = session.clone();
let task = tokio::spawn(async move {
    session_for_query.run_with_options(
        "SELECT sum(cost * cost) FROM orders",
        SqlQueryOptions {
            query_id: Some(query_id),
            timeout: Some(Duration::from_secs(30)),
            ..SqlQueryOptions::default()
        },
    ).await
});

session.cancel_query(query_id);
let result = task.await?;
```

`run_stream_with_options` keeps registration alive until the stream ends.
Dropping an unfinished stream cancels it with `ClientDisconnected`.
`run_with_query_for_serialization` is for bindings and servers that serialize
after collection. Its completion guard must remain alive through output
generation.

Cancellation is cooperative. MongrelDB scans, cursors, residual filters,
native aggregates, joins, scored search, Arrow conversion, and cooperating
external modules checkpoint the shared execution control. Command-side row
loops for `INSERT`, `UPDATE`, `DELETE`, `TRUNCATE`, CTAS, materialized-view
refresh, recursive CTE compatibility, and view-trigger routing also checkpoint
at fixed row intervals. View writes execute their internal scan with the same
query ID and DataFusion task context as the outer statement. A non-cooperating
external module can exceed the configured cancellation grace and is reported
as stuck. Shutdown logs only its query ID and phase. The query remains in the
bounded active registry for administrative inspection until its worker exits.

Controlled command scans merge ordered storage tiers without a full-table
row map or row-ID sort. Their source materialization has a hard limit of
1,000,000 stored row versions. Above that bound, the core returns
`ResourceLimitExceeded`; split large `UPDATE`, `DELETE`, foreign-key checks,
or schema rebuilds into smaller operations, or compact the table first.

For autocommit writes, cancellation and the durable commit fence have one
winner. Cancellation before the fence writes nothing. Once commit owns the
fence, cancellation returns `TooLate` and the real committed outcome is
preserved. A failed or cancelled statement inside an explicit transaction
restores its statement checkpoint and aborts the transaction. `ROLLBACK TO`
an existing SQL savepoint discards later staged writes, clears the aborted
state, and lets the transaction continue. A full `ROLLBACK` discards the
transaction.

In a multi-statement request without an explicit transaction, earlier
autocommit statements remain committed. Cancellation errors report the number
of completed statements and the cancelled statement index. Inside an explicit
transaction, each statement has its own rollback checkpoint, so a later
failure does not silently discard earlier successful statements.

### Multi-statement execution

Multiple SQL statements separated by semicolons can be executed in a single
`run()` call. Each statement is executed sequentially; the result of the last
statement is returned. DDL/DML statements return empty result sets.

```sql
-- Execute DDL + DML + SELECT in one call.
CREATE TABLE temp AS SELECT * FROM orders WHERE amount > 100;
INSERT INTO temp (id, amount) VALUES (999, 500.0);
SELECT count(*) FROM temp;
```

## Transactions and Isolation Levels

Statements run in autocommit mode by default. `BEGIN` or `START TRANSACTION`
opens an explicit transaction that stages `INSERT`, `UPDATE`, `DELETE`, and
`TRUNCATE` writes; `COMMIT` replays the staged writes into one core
transaction, and `ROLLBACK` discards them. Savepoints nest inside the block -
see [Operational SQL Commands](12-operational-sql-commands.md).

Three isolation levels are available, matching the core MVCC levels:

```sql
-- Applies to the open transaction; pends for the next BEGIN when none is open.
SET TRANSACTION ISOLATION LEVEL SERIALIZABLE;

-- Sets the session default for later transactions.
SET SESSION CHARACTERISTICS AS TRANSACTION ISOLATION LEVEL READ COMMITTED;

-- Carries the level inline for this one transaction.
START TRANSACTION ISOLATION LEVEL REPEATABLE READ;
```

The level for one transaction resolves in order: an inline `START
TRANSACTION` mode, then a pending `SET TRANSACTION`, then the session
default. The default is `REPEATABLE READ` until `SET SESSION
CHARACTERISTICS` changes it. `COMMIT` or `ROLLBACK` clears the
per-transaction override; the session default survives. Unsupported forms
fail closed and leave session state untouched: `READ UNCOMMITTED` has no
core counterpart, `READ ONLY` / `READ WRITE` access modes would not be
enforced by the staged-commit model, and `SET TRANSACTION SNAPSHOT` and
`COMMIT AND CHAIN` are rejected.

What each level guarantees:

- **READ COMMITTED** - every statement re-pins its read snapshot at the
  latest visible epoch, so a statement observes commits that landed since
  the previous statement. Write-write validation at commit stays
  conservative: first-committer-wins against the begin epoch.
- **REPEATABLE READ** (default) - the transaction reads the fixed snapshot
  pinned at begin. Concurrent transactions with disjoint write sets both
  commit even when each read what the other wrote: write skew is allowed.
  The historical core name `Snapshot` is a deprecated alias with identical
  semantics.
- **SERIALIZABLE** - the repeatable-read snapshot plus SSI-style
  certification at commit. The commit validates the transaction's point
  reads and predicate reads (table granularity: every base table a scan
  touched, plus the matched-row read sides of `UPDATE`/`DELETE`) against
  the conflict index. When a concurrent commit invalidated anything the
  transaction read - the classic write-skew interleaving - the commit
  aborts with `SerializationFailure` (error-taxonomy category 8, retry class
  `RetryTransaction`). The failed commit leaves the
  transaction aborted: issue `ROLLBACK`, then retry from the beginning.

Two limitations follow from the staged-commit model. The core transaction
is built at `COMMIT` from the staged operations, so the certification
window pins at commit time rather than at `BEGIN`: scans during the
transaction record their tables, and that read set is replayed into the
commit transaction and certified there. And because certification begins
the core transaction directly (without the trigger bridge or a principal
override), a serializable SQL commit requires the session principal to be
the database principal, and trigger programs that write external tables
fail closed under it.

### SELECT

```sql
-- columns
SELECT id, email FROM users

-- count
SELECT count(*) FROM users

-- with WHERE
SELECT * FROM users WHERE score >= 90.0 AND score < 100.0

-- GROUP BY
SELECT email_domain, count(*) FROM users GROUP BY email_domain

-- ORDER BY
SELECT * FROM users ORDER BY score DESC

-- LIMIT
SELECT * FROM users LIMIT 10

-- JOIN
SELECT u.name, o.total
FROM users u
JOIN orders o ON u.id = o.user_id
WHERE o.total > 100.0
```

## How WHERE Clauses Are Accelerated

MongrelDB inspects your `WHERE` clause and translates it into index lookups
before any data is scanned. This is called **predicate pushdown**:

| SQL pattern | Index used | Behavior |
|---|---|---|
| `col = 'value'` | Bitmap or PK | Exact - returns only matching rows |
| `col IN ('a', 'b', 'c')` | Bitmap union | Exact |
| `col > 5`, `col BETWEEN 1 AND 10` | PGM learned index / page prune | Exact |
| `col LIKE '%text%'` | FM-index | Returns a superset (DataFusion re-checks) |
| `ann_search(col, '[0.1, 0.2, ...]', 10)` | HNSW | Approximate top-k predicate |
| `sparse_match(col, 'query text', 10)` | Sparse inverted index | Ranked top-k predicate |

Conditions that MongrelDB can't push down (complex expressions, OR logic)
are handled by DataFusion's own filter after the scan. This is always correct
- pushdown only makes things faster, never wrong.

## Special UDFs

MongrelDB registers two SQL user-defined functions for AI-native queries:

These Boolean predicates are for trusted embedded SQL. The daemon rejects them
on `/sql`, including prepared statements. Remote callers must use
`ann_search_scored`, `sparse_search_scored`, or `hybrid_search_scored` so AI
execution limits apply.

### ANN Search (Vector Similarity)

```sql
-- Find the 10 rows whose embedding column is closest to the query vector
SELECT * FROM docs WHERE ann_search(embedding, '[0.12, 0.45, 0.78, ...]', 10)
```

### Sparse Match (Text Relevance)

```sql
-- SPLADE-style sparse retrieval
SELECT * FROM docs WHERE sparse_match(content, 'machine learning database', 10)
```

MongrelDB also registers **Extended SQL Functions** for date/time, JSON,
string, math, and application-defined function hooks. See
[Extended SQL Functions](11-extended-sql-functions.md).

For schema introspection, maintenance commands, and planner inspection through
SQL, see [Operational SQL Commands](12-operational-sql-commands.md).

## Result Caching

Repeated SQL queries return instantly from cache. The cache is keyed by
`(SQL string, epoch)`, so any `commit()` that bumps the epoch invalidates
stale results automatically:

```rust
// First run executes the query.
let r1 = session.run("SELECT count(*) FROM users WHERE score > 90").await?;

// Second run can return the cached result.
let r2 = session.run("SELECT count(*) FROM users WHERE score > 90").await?;

// After a write + commit, cache is invalidated
db.put(new_row).unwrap();
db.commit().unwrap();

// Third run misses because committed data changed.
let r3 = session.run("SELECT count(*) FROM users WHERE score > 90").await?;
```

To force a cold run (bypass cache):

```rust
session.clear_cache();
```

## Views (CREATE VIEW)

Register a named SQL query as a view. `SELECT * FROM <view_name>` is
transparently rewritten to run the view's defining SQL. Views can be created
either through the Rust session API or with standard `CREATE VIEW` / `DROP VIEW`
SQL:

```rust
// Rust API:
session.create_view(
    "active_users",
    "SELECT * FROM users WHERE status = 'active'"
);

// This runs the view's SQL:
let batches = session.run("SELECT count(*) FROM active_users").await?;
```

```sql
-- SQL (works in any client that runs SQL: the daemon, the NAPI addon's
-- db.sql(), the Kit's Database::sql(), etc.):
CREATE VIEW active_users AS SELECT id, email FROM users WHERE status = 'active';
SELECT count(*) FROM active_users;
DROP VIEW IF EXISTS active_users;
```

Views are invalidated on commit just like regular cached queries.

> **Views are session-scoped, not persisted.** A view lives in the `MongrelSession`
> that created it - it is not written to the catalog or WAL. The NAPI addon's
> `Database` and the Kit's `Database` cache one session for the database's
> lifetime, so a view created via `db.sql("CREATE VIEW ...")` persists across
> subsequent `sql()` calls on the same handle. Closing and reopening the database
> starts a fresh session (re-apply any view-defining migrations then). The daemon
> opens a fresh session per `/sql` HTTP request, so views do **not** persist
> across daemon calls - define them in a long-lived application process instead.

### Node.js example

```javascript
import { tableFromIPC } from 'apache-arrow';

// Create the view, then query it in a second sql() call - both hit the same
// cached session on the Database handle.
await db.sql('CREATE VIEW vip AS SELECT id, email FROM users WHERE score >= 90');
const vips = tableFromIPC(await db.sql('SELECT * FROM vip ORDER BY id'));
```

## Materialized Views (CREATE MATERIALIZED VIEW)

A materialized view physically materializes its defining query as a real
table - the data is stored, not computed on read. This is useful for
expensive aggregations or joins that are queried frequently.

```sql
-- Create a materialized view that stores a pre-computed summary.
CREATE MATERIALIZED VIEW daily_totals AS
  SELECT date_trunc('day', created_at) AS day, SUM(amount) AS total
  FROM orders GROUP BY day;

-- Query it like a regular table - no recomputation.
SELECT * FROM daily_totals WHERE day > '2026-01-01';
```

Materialized views are physically stored tables and support indexes. They do
not refresh automatically. Use `REFRESH MATERIALIZED VIEW name` after source
data changes, or `DROP MATERIALIZED VIEW` to remove one. Full and incremental
refreshes prepare with cooperative cancellation, then atomically commit the
view rows and refresh watermark under the SQL commit fence. Cancellation
before that fence leaves the prior view unchanged; cancellation after the
fence returns `TooLate` and query status records a committed write.

**Views vs. Materialized Views:** regular `CREATE VIEW` stores only the SQL
definition and recomputes on every read (session-scoped); `CREATE MATERIALIZED
VIEW` stores the result rows and reads from the materialized table.

## CREATE TABLE AS SELECT

Create a new table and populate it from a query in one statement. The schema
(column names and types) is inferred from the query result.

```sql
CREATE TABLE high_value_orders AS
  SELECT * FROM orders WHERE amount > 1000;

-- The new table is a regular table - add indexes, query it, etc.
SELECT count(*) FROM high_value_orders;
```

The first column of the query becomes the primary key of the new table; all
other columns are nullable. To customize the schema, create the table
explicitly and `INSERT INTO ... SELECT`.

The source query and Arrow conversion remain cancellable. MongrelDB validates
the inferred rows and builds the table under an internal name before entering
the commit fence for one catalog publish. Any failure or accepted cancellation
before publication leaves the requested target name absent. Duplicate or NULL
values in the inferred primary-key column fail validation before publication.

## Column Statistics

For unfiltered scans of insert-only tables, MongrelDB provides exact per-column
min/max/null_count statistics. DataFusion uses these to answer `MIN(col)`,
`MAX(col)`, and `COUNT(*)` without scanning any data.

## Recursive CTEs (`WITH RECURSIVE`)

MongrelDB supports `WITH RECURSIVE` for tree traversal, graph queries, and
hierarchical aggregation - the full DataFusion 56 recursive-CTE engine:

```sql
WITH RECURSIVE tree AS (
    SELECT id, parent, 0 AS depth FROM nodes WHERE parent IS NULL
    UNION ALL
    SELECT n.id, n.parent, t.depth + 1
    FROM nodes n JOIN tree t ON n.parent = t.id
)
SELECT id, depth FROM tree ORDER BY id;
```

## Window Functions (`OVER` / `PARTITION BY`)

Standard SQL window functions are supported natively via DataFusion - `ROW_NUMBER()`,
`RANK()`, `DENSE_RANK()`, `LAG()`, `LEAD()`, `FIRST_VALUE()`, `LAST_VALUE()`,
`NTILE()`, `PERCENT_RANK()`, `CUME_DIST()`, and aggregate windows (`SUM() OVER`,
`AVG() OVER` with optional `ROWS`/`RANGE` frames):

```sql
SELECT id, category, amount,
       ROW_NUMBER() OVER (PARTITION BY category ORDER BY amount DESC) AS rank,
       SUM(amount) OVER (PARTITION BY category) AS category_total
FROM orders ORDER BY category, rank;
```

## `EXPLAIN` / `EXPLAIN QUERY PLAN`

`EXPLAIN <sql>` and `EXPLAIN QUERY PLAN <sql>` return the DataFusion logical +
physical plan, annotated with MongrelDB-specific scan-mode details (direct
dispatch, index pushdown, external module, result-cache hit):
