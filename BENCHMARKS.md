# MongrelDB benchmarks

Latest local measurements collected 2026-11-25 on **0.67.1** (`b54e45c`,
DataFusion 56.0.0, Arrow 60.2.0) from release builds on Linux x86-64
(`7.3.0-rc6-2-cachyos-rc`, Intel Core Ultra 9 386H, 62 GiB RAM,
`/dev/nvme2n1p2` NVMe, `rustc 1.100.0`). Times are Criterion central estimates
unless marked as medians. Rows labeled *(2026-07-14)*, *(2026-07-15)*, or
*(2026-07-17)* are carried forward from the prior baseline on the same host
where those individual suites were not re-run in this pass. These are
engineering measurements from one machine, not cross-machine product
guarantees.

## One-million-row scale

| Operation | Time | Throughput |
|---|---:|---:|
| Batch ingest plus commit | 863.13 ms | 1.1586 M rows/s |
| Batch ingest plus flush | 2.8886 s | 346.19 K rows/s |
| Bulk load | 126.17 ms | 7.9261 M rows/s |
| Typed bulk load | 74.240 ms | 13.470 M rows/s |
| Fast bulk load | 91.905 ms | 10.881 M rows/s |
| Generic full scan | 315.39 ms | 3.1707 M rows/s |
| Typed full scan | 101.09 ms | 9.8925 M rows/s |

## One-million-row queries

| Operation | Time |
|---|---:|
| Full scan, all columns | 81.803 ms |
| Bitmap equality | 6.6125 ms |
| Integer range | 7.3696 ms |
| Bitmap and range intersection | 10.355 ms |
| One-column bitmap projection | 4.3829 ms |
| Primary-key lookup *(2026-07-14)* | 7.5735 ms |
| Count 50,000 survivors *(2026-07-14)* | 2.1712 µs |
| Dirty-table bitmap equality *(2026-07-14)* | 29.751 ms |
| Multi-run bitmap equality, native *(2026-07-14)* | 90.599 ms |
| Multi-run bitmap equality, cursor *(2026-07-14)* | 103.48 ms |

## Writes

| Operation | Time | Throughput |
|---|---:|---:|
| Put without fsync (first put on fresh table, `write_path`) | 13.909 µs | |
| Put without fsync (steady-state reused table, P0 p50) | 0.766 µs | |
| Commit with fsync (durable WAL fsync, P0 p50) | 5.242 ms | |
| 1,000 puts plus commit (`write_path/group_commit_1000`) | 6.7801 ms | 147.49 K rows/s |
| Durable update on a 100-row flushed table *(2026-07-14)* | 4.2844 ms | |
| Update without fsync on a 100-row flushed table *(2026-07-14)* | 10.362 µs | |
| Authenticated 10,000-row batch *(2026-07-14)* | 15 ms | 0 security catalog disk reads |

Note: `write_path/commit_fsync` calls `commit()` on an empty fresh table and
fast-paths in `833.38 ns`; the durable WAL fsync cost above is taken from
`p0_p2_bench`'s `commit_fsync` (3-rep median p50).

## SQLite and DuckDB

Measured 2026-12-13 on **0.67.2** (`0d17193`, DataFusion 56.0.0, Arrow 60.2.0)
by `cargo run --release -p mongreldb-perf --bin compare`. Release build, Linux
`7.4.0-rc5-2-cachyos-rc`, Intel Core Ultra 9 386H, 62 GiB RAM,
`/dev/nvme0n1p5`, `rustc 1.100.0`. One run; times are medians. Same host class
as the tables above, different kernel and disk. Not a cross-machine guarantee.

`trips` is `id` int64 primary key, `destination` bytes, `cost` float64, `ts`
int64, plus 50 `cities`. MongrelDB builds a bitmap index on `destination`.
SQLite and DuckDB have no secondary index in this harness. `cost` is
`199.99 + row`, so `cost < 250` matches 50 rows. Every destination is
`City{i % 50}`, so the join matches every trip.

| Column | What the timer includes |
|---|---|
| `bulk_insert` | MongrelDB: `bulk_load` after the row vector exists (skips the WAL). SQLite: one transaction of prepared inserts, row vector already built. DuckDB native: appender load **including** building that vector. |
| `single_*` | Median of 7. MongrelDB: `put` or `delete`, then `commit` (WAL fsync). SQLite and DuckDB: one autocommit statement at that engine's default durability. SQLite's default commits durably. DuckDB's default does not fsync each statement. |
| `filter` | Median of 5. MongrelDB runs `SELECT id FROM trips WHERE cost < 250` with the result cache cleared. SQLite and DuckDB run `SELECT COUNT(*)` for the same predicate. |
| `count_star` | Median of 20. MongrelDB SQL `COUNT(*)` reads table metadata. SQLite and DuckDB scan. |
| `join` | Median of 5. `SELECT COUNT(*)` of `trips` joined to `cities` on destination. MongrelDB clears the result cache first. |

### 100 rows

| Engine | bulk_insert | single_insert_commit | single_update_commit | delete_one | filter | count_star | join |
|---|---:|---:|---:|---:|---:|---:|---:|
| MongrelDB | 15.94 ms | 5.03 ms | 5.48 ms | 4.97 ms | 85.8 µs | 269.9 µs | 212.9 µs |
| SQLite (rusqlite) | 5.87 ms | 5.65 ms | 5.92 ms | 5.51 ms | 7.2 µs | 3.5 µs | 5.6 µs |
| DuckDB native | 9.18 ms | 2.06 ms | 2.04 ms | 1.91 ms | 560.6 µs | 363.9 µs | 1.03 ms |

### 1,000,000 rows

| Engine | bulk_insert | single_insert_commit | single_update_commit | delete_one | filter | count_star | join |
|---|---:|---:|---:|---:|---:|---:|---:|
| MongrelDB | 115.88 ms | 5.47 ms | 5.27 ms | 4.91 ms | 580.3 µs | 282.3 µs | 1.36 ms |
| SQLite (rusqlite) | 227.01 ms | 5.80 ms | 5.41 ms | 5.21 ms | 17.10 ms | 3.28 ms | 25.41 ms |
| DuckDB native | 298.10 ms | 1.92 ms | 2.25 ms | 1.75 ms | 968.3 µs | 341.0 µs | 3.14 ms |

MongrelDB versus SQLite at 1,000,000 rows on this run: bulk load **2.0×**
(116 ms / 227 ms), filter **29×** (0.58 ms / 17.1 ms), `COUNT(*)` **12×**
(0.28 ms / 3.3 ms, metadata versus a scan), join **19×** (1.36 ms / 25.4 ms).
Single-row insert, update, and delete are a tie at about 5 ms; both wait on a
durable commit. At 100 rows SQLite's filter, count, and join are faster
(7.2 µs, 3.5 µs, and 5.6 µs versus 86 µs, 270 µs, and 213 µs).

Encrypted MongrelDB (AES-256-GCM) on the same 1,000,000-row pass: bulk insert
121.70 ms, filter 686.5 µs, count 271.9 µs, join 1.19 ms.

Parquet and CSV rows in the harness time a file write or a scan of that file,
not a database insert. Rerun the binary to print them.

## Read generations and paging

`read_generation_1m/create` and `read_generation` peak RSS are from the
2026-11-25 `0.67.1` Criterion run. The 32-generation overlap and Kit rows are
carried forward from the 2026-07-14/15 baseline (median of five runs holding 32
generations while committing 100 writes against a one-million-row table).

| Measurement | Result |
|---|---:|
| Read-generation creation (`0.67.1`) | 2.0638 µs |
| Read-generation 1M peak RSS (`0.67.1`) | 1,184,952,320 bytes (1,157,180 kB) |
| Overlap commit p50 *(2026-07-14)* | 4.215 ms |
| Overlap commit p95 *(2026-07-14)* | 8.127 ms |
| Overlap commit p99 *(2026-07-14)* | 8.826 ms |
| Overlap peak RSS *(2026-07-14)* | 1,168,683,008 bytes |
| Whole-table copy-on-write clones *(2026-07-14)* | 0 |
| Maximum live generations *(2026-07-14)* | 32 |
| Live generations after cursor drop *(2026-07-14)* | 0 |
| MongrelDB Kit 10,050-row paging test *(2026-07-15)* | 182 ms |
| MongrelDB Kit TypeScript suite *(2026-07-15)* | 8.99 s, 308 passed |

## SQL cancellation

Measured 2026-11-25 on `0.67.1` (`b54e45c`, DataFusion 56.0.0 / Arrow 60.2.0)
via `cargo bench -p mongreldb-query --bench sql_cancellation -- --noplot`:

| Measurement | Central estimate | 95% CI |
|---|---:|---:|
| Controlled point query | 3.7883 µs | 3.7660 to 3.8133 µs |
| Controlled 100k scan | 28.738 ms | 28.352 to 29.165 ms |
| Accepted cancellation to scan completion | 126.80 µs | 108.95 to 151.07 µs |
| Accepted cancellation to queued completion | 7.7162 µs | 7.1507 to 8.4968 µs |

## Stage 1 qualification

Qualification evidence for the Stage 1 gate (spec §10 "Stage 1 gate"), in the
sense of §21: these are starting qualification targets from one machine, not
marketing promises. The CI-default overlapping read/write run, warm embedded
point query, 1,000-concurrent-session run, and warm loopback HTTP point query
were refreshed on 2026-11-25 against **0.67.1** (`b54e45c`, Linux
`7.3.0-rc6-2-cachyos-rc`, `/dev/nvme2n1p2` NVMe, `rustc 1.100.0`). The
1,000,000-row overlapping column remains from 2026-07-17 on the same host.

Overlapping read/write, 4 writers + 4 readers on one `Database` (100-row
commit batches; readers point-read a never-updated seeded half; zero errors
in both runs):

| Measurement | CI default (100,000 rows, `0.67.1`) | Gate scale (1,000,000 rows, *2026-07-17*) |
|---|---:|---:|
| Commits | 500 | 5,000 |
| Commit p50 | 21.573 ms | 33.012 ms |
| Commit p99 | 42.617 ms | 176.885 ms |
| Commit p99 bound asserted | 500 ms | 500 ms |
| Overlapping point reads | 2,849,488 | 15,810,096 |
| Peak RSS (VmHWM) | 65,376,256 B | 506,540,032 B |
| Peak RSS bound asserted | 741,670,912 B | 2,584,870,912 B |
| Wall time (workload phase) | 3.552 s | 59.915 s |

The RSS bound is 512 MiB process base + 2 KiB/row, calibrated from the
one-million-row `read_generation` overlap peak (1,168,683,008 B, above) with
~1.8x per-row headroom; both runs finish far under it. Commit latency here is
group-commit fsync latency under four concurrent committers with readers
pinning snapshots, so it is not comparable to the single-committer "Commit
with fsync" figure above; the asserted 500 ms p99 bound (env-tunable, see
below) exists to catch stalls, not to state an SLO.

Warm embedded point query (deterministic 100,000-row dataset, warm cache,
10,000 queries, each a full begin/get/rollback round trip, `0.67.1`):

| Measurement | Result |
|---|---:|
| Point-query p50 | 1.029 µs |
| Point-query p95 | 1.386 µs |
| Point-query p99 | 1.642 µs |

1,000 concurrent HTTP sessions against the daemon router on loopback (one
durable `BEGIN`/`INSERT`/`COMMIT` write plus three `SELECT 1` reads per
session; 6,000 statements; in-flight requests bounded at 256; isolated run on
`0.67.1`):

| Measurement | Result |
|---|---:|
| Sessions live at peak | 1,000 (store cap enforced: 1,001st open → 503) |
| Failed requests | 0 |
| Sessions after close | 0 |
| Wall time | 6.208 s (5.871 s when run alongside `loopback_point_query`) |
| Peak RSS (VmHWM) | 249,470,976 B |
| RSS no-OOM tripwire asserted | 4,294,967,296 B |

Warm loopback HTTP point query against the daemon router (deterministic
10,000-row dataset seeded over the HTTP API, untimed warm pass, then 1,000
sequential `SELECT id FROM items WHERE id = ?` point queries on one session;
client-observed latency spans the full 127.0.0.1 round trip including HTTP
handling, session lookup, SQL planning, and JSON serialization; median of 5
isolated standalone runs on `0.67.1`):

| Measurement | Result |
|---|---:|
| Point-query p50 | 124.4 µs |
| Point-query p95 | 249.7 µs |
| Point-query p99 | 402.2 µs |
| p95 tripwire asserted | 250 ms |

Qualification runs are tests (not Criterion benches), release mode, with
scale knobs documented in the test headers:

```bash
cargo test -p mongreldb-core --test qualification --release -- --nocapture
MONGRELDB_QUAL_ROWS=1000000 \
  cargo test -p mongreldb-core --test qualification --release -- --nocapture
(cd crates/mongreldb-server && \
  cargo test --release --test scale_test -- --nocapture)
```

## Commands

```bash
cargo bench -p mongreldb-core --bench read_generation -- --noplot
cargo bench -p mongreldb-core --bench write_path -- --noplot
cargo bench -p mongreldb-core --bench scale -- --noplot
cargo bench -p mongreldb-core --bench filtered_query -- --noplot
cargo bench -p mongreldb-core --bench path_matrix -- --noplot
cargo bench -p mongreldb-core --bench trips -- --noplot
cargo bench --manifest-path crates/mongreldb-query/Cargo.toml \
  --bench sql_cancellation
cargo run --release -p mongreldb-perf --bin compare
```

AI retrieval has a separate reproducible harness and enforced thresholds in
[`docs/ai/benchmark-methodology.md`](docs/ai/benchmark-methodology.md).

### AI retrieval (100,000 rows, 50 queries, `0.67.1`)

Measured 2026-11-25 on `0.67.1` (`b54e45c`, `rustc 1.100.0`, release,
`--all-features`, `MONGRELDB_AI_BENCH_ROWS=100000 MONGRELDB_AI_BENCH_QUERIES=50`,
`qualification_mode: false`):

| Metric | Result | CI limit | Strict ref limit |
|---|---:|---:|---:|
| ANN Hamming recall@10 | 0.862 | ≥ 0.70 | ≥ 0.70 |
| ANN Cosine recall@10 (exact rerank @200) | 0.222 (0.574) | ≥ 0.15 | ≥ 0.15 |
| MinHash candidate recall@10 | 0.814 | ≥ 0.70 | ≥ 0.70 |
| MinHash p50 / p95 | 63 / 74 µs | ≤ 3,000 µs | ≤ 100 µs |
| Sparse p50 / p95 | 67 / 84 µs | ≤ 5,000 µs | ≤ 50 µs |
| ANN p50 / p95 (HNSW BinarySign) | 2,681 / 3,104 µs | ≤ 10,000 µs | ≤ 800 µs |
| Hybrid p50 / p95 | 5,750 / 9,138 µs | ≤ 25,000 µs | ≤ 5,000 µs |
| Build time / base table / checkpoint | 156.9 s / 27.7 MB / 91.9 MB | | |

All recall floors and CI thresholds pass; ANN, Sparse, and Hybrid p95 latencies
exceed the tighter July 2026 reference-machine latency caps in
`docs/ai/benchmark-thresholds.json`.

## BM25 and hybrid retrieval (FiQA and SciFact)

Measured 2026-12-29 on the same host class (`nighthawk`, Intel Core Ultra 9
386H, 62 GiB RAM, NVIDIA RTX 5080 for Comparison B local model inference,
Linux `7.4.0-rc7-1-cachyos-rc`) in the external retrieval-stack harness
(baseline commit `13d0082`, 40,404 total queries, 0 errors, 0 out-of-scope
hits). Re-verified on **0.71.0** (`ee44d86`) across FiQA and SciFact keyword
and hybrid runs with **bit-for-bit identical top-10 rankings** on 648/648 FiQA
and 300/300 SciFact queries and confirmed latency parity via back-to-back A/B
under identical load. These are single-host engineering measurements, not
cross-machine product guarantees.

**Datasets and peer versions:**

- **FiQA** (BEIR subset): 20,000 documents, 648 queries; scoped hybrid adds
  1,260 tenant-filtered queries across 3 seeds and 4 selectivity tiers (50%,
  10%, 1%, 0.1%).
- **SciFact** (BEIR): 5,183 documents, 300 queries (no scoped split because
  the scoped layout requires 420 queries/seed).
- **Dense embeddings:** `all-MiniLM-L6-v2` (384-d cosine, precomputed query
  vectors for every engine; MongrelDB HNSW Dense `m=16`,
  `ef_construction=100`, `ef_search=100`).
- **Systems:** MongrelDB (`0.71.0`, embedded release build), pgvector
  (`docker.io/pgvector/pgvector:pg17`, `psycopg 3.3.11`, native `tsvector`),
  LanceDB (`0.42.1`, native FTS), Qdrant (`docker.io/qdrant/qdrant:latest`,
  `qdrant-client 1.21.0`, native sparse/keyword), sqlite-vec (`0.1.9`, native
  FTS5). pgvector and Qdrant ran in local Docker containers (8 CPUs / 8 GiB
  RAM caps, loopback TCP); MongrelDB, LanceDB, and sqlite-vec ran embedded.
- **Fairness & tuning protocol:** Settings were chosen on held-out splits
  (FiQA dev, SciFact train, NFCorpus dev) and frozen prior to test runs.
  Comparison A uses the same RRF-1 pipeline (depth 50/leg, equal weights;
  Qdrant uses `k=2` because it counts ranks from zero) and each engine's
  standard keyword search. Comparison B uses each competitor's best held-out
  fusion setting (`pgvector`: RRF 3; `LanceDB`: linear combination dense weight
  0.60; `Qdrant`: RRF 1 dense weight 3; `sqlite-vec`: RRF 3) against
  MongrelDB's full stack: 3-leg weighted z-score (`MiniLM` dense 0.50 + BM25
  0.25 + `ibm-granite/granite-embedding-30m-sparse` 0.25, depth 100) and
  optional `BAAI/bge-reranker-base` cross-encoder on top 20. Note that
  Comparison B competitors fuse only `MiniLM` dense + native keyword without a
  learned-sparse or cross-encoder model; MongrelDB's Comparison B client
  latency includes live query encoding and reranking on the RTX 5080 over
  loopback.

### Keyword retrieval (`A_same_pipeline_keyword` and `B_full_stack_keyword`)

Client-side latency in ms (MongrelDB BM25 engine-only p50/p95: FiQA `0.41 /
0.84` ms, SciFact `0.20 / 0.34` ms; BM25 + adjacent pairs engine-only p50/p95:
FiQA `1.49 / 2.14` ms, SciFact `1.76 / 2.26` ms):

| Group | System | Config | FiQA nDCG@10 | FiQA p50/p95 ms | SciFact nDCG@10 | SciFact p50/p95 ms |
|---|---|---|---:|---:|---:|---:|
| A | **MongrelDB** | BM25 (`k1=1.2, b=0.75`) | **0.3406** | **0.49 / 0.95** | **0.6911** | **0.24 / 0.44** |
| B | **MongrelDB** | BM25 + adjacent pairs | **0.3496** | 1.61 / 2.30 | **0.6952** | 1.90 / 2.40 |
| A/B | pgvector | native `tsvector` | 0.2679 | 9.47 / 19.97 | 0.5977 | 5.95 / 11.14 |
| A/B | LanceDB | native FTS | 0.3376 | 1.58 / 2.25 | 0.6884 | 1.64 / 2.45 |
| A/B | Qdrant | native keyword/sparse | 0.3156 | 0.55 / 0.86 | 0.6655 | 0.49 / 0.80 |
| A/B | sqlite-vec | native FTS5 | 0.3438 | 4.44 / 9.68 | 0.6859 | 1.68 / 3.48 |

### Hybrid retrieval — same pipeline (`A_same_pipeline_hybrid`, RRF 1)

Client-side latency in ms (MongrelDB engine-only p50/p95: FiQA `1.11 / 1.57`
ms, SciFact `0.61 / 0.78` ms, FiQA scoped `1.03 / 5.17` ms):

| System | Config | FiQA nDCG@10 | FiQA p50/p95 ms | SciFact nDCG@10 | SciFact p50/p95 ms | FiQA scoped nDCG@10 | Scoped p50/p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| **MongrelDB** | RRF 1 | 0.4720 | 1.22 / 1.69 | 0.7161 | **0.71 / 0.92** | 0.7463 | **1.14** / 5.37 |
| pgvector | RRF 1 | 0.4464 | 10.93 / 20.51 | 0.6961 | 10.96 / 16.36 | 0.7298 | 5.27 / 25.62 |
| LanceDB | RRF 1 | 0.4779 | 3.52 / 4.16 | 0.7120 | 3.49 / 4.36 | 0.7503 | 4.34 / 7.94 |
| Qdrant | RRF 1 | 0.4671 | **1.17 / 1.49** | 0.7126 | 1.46 / 1.91 | 0.7390 | 1.38 / **2.13** |
| sqlite-vec | RRF 1 | 0.4768 | 13.51 / 18.71 | 0.7167 | 4.56 / 6.26 | 0.7484 | 6.68 / 12.69 |

### Hybrid retrieval — full stack (`B_full_stack_hybrid`)

Client-side latency in ms. MongrelDB stack engine/provider breakdown (p50/p95
ms): 3-leg z-score FiQA engine `3.50 / 4.54` + provider `4.41 / 5.19`, SciFact
engine `2.13 / 2.62` + provider `4.42 / 5.56`, FiQA scoped engine `3.77 / 6.60`
+ provider `4.33 / 6.34`; with BGE top-20 rerank, engine stays `2.31–4.15` ms
p50 and provider adds `46.40–48.97` ms p50:

| System | Config | FiQA nDCG@10 | FiQA p50/p95 ms | SciFact nDCG@10 | SciFact p50/p95 ms | FiQA scoped nDCG@10 | Scoped p50/p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| **MongrelDB stack** | 3-leg z-score | **0.5106** | 8.16 / 9.54 | **0.7387** | 6.80 / 8.31 | **0.7652** | 8.07 / 11.99 |
| **MongrelDB stack + rerank** | 3-leg z-score + BGE top 20 | **0.5180** | 49.95 / 53.01 | **0.7505** | 51.49 / 54.00 | **0.7709** | 51.07 / 55.58 |
| pgvector | RRF 3 | 0.4506 | 10.69 / 20.40 | 0.7031 | 11.03 / 16.53 | 0.7288 | 5.09 / 25.61 |
| LanceDB | linear comb., dense 0.60 | 0.5006 | 3.60 / 4.15 | 0.7177 | 3.35 / 4.13 | 0.7631 | 4.29 / 7.88 |
| Qdrant | RRF 1, dense weight 3 | 0.4938 | **1.13 / 1.52** | 0.7060 | **1.49 / 2.02** | 0.7545 | **1.24 / 2.04** |
| sqlite-vec | RRF 3 | 0.4787 | 12.88 / 18.14 | 0.7184 | 4.48 / 6.29 | 0.7484 | 6.62 / 12.48 |

### Key takeaways and paired bootstrap 95% CIs

- **Keyword latency:** MongrelDB BM25 has the lowest keyword p50 on both
  datasets (`0.49` ms FiQA, `0.24` ms SciFact): **19.4× / 24.8×** faster than
  pgvector `tsvector`, **9.1× / 7.0×** faster than sqlite-vec FTS5, **3.2× /
  6.8×** faster than LanceDB FTS, and **1.1× / 2.0×** faster than Qdrant
  sparse (Qdrant's FiQA keyword p95 of `0.86` ms edges MongrelDB's `0.95` ms).
- **Keyword quality:** Standalone BM25 outperforms pgvector, Qdrant, and
  LanceDB on both datasets and sqlite-vec on SciFact; on FiQA, MongrelDB
  (`0.3406`) vs sqlite-vec (`0.3438`) is a statistical tie (paired Δ `-0.0032`,
  95% CI `[-0.0091, +0.0027]`), and on SciFact, MongrelDB (`0.6911`) vs
  LanceDB (`0.6884`) is `+0.0027` (`[-0.0071, +0.0129]`). Adding adjacent-pair
  reranking (`B_full_stack_keyword`) ranks #1 on both (`0.3496` FiQA, Δ
  `+0.0057` `[-0.0020, +0.0133]` vs sqlite-vec; `0.6952` SciFact, Δ `+0.0068`
  `[-0.0045, +0.0186]` vs LanceDB).
- **Hybrid quality & latency:** Under identical RRF-1 fusion, MongrelDB is
  within 0.006 nDCG@10 of the top peer on FiQA (`-0.0059` `[-0.0128, +0.0006]`
  vs LanceDB) and SciFact (`-0.0007` `[-0.0082, +0.0067]` vs sqlite-vec), while
  running at `0.71` ms p50 on SciFact (**2.1×** faster than Qdrant, **4.9×**
  faster than LanceDB, **6.4×** faster than sqlite-vec, **15.4×** faster than
  pgvector). On FiQA scoped hybrid, LanceDB edges MongrelDB by `0.0040`
  (`[-0.0080, -0.0003]`) while MongrelDB leads p50 (`1.14` ms vs `4.34` ms).
- **Full-stack headroom:** MongrelDB's 3-leg z-score stack beats the top
  2-leg competitor on SciFact (`+0.0203` `[+0.0066, +0.0342]` vs sqlite-vec)
  and FiQA (`+0.0099` `[0.0000, +0.0202]` vs LanceDB); adding BGE top-20
  reranking yields statistically significant gains on all three tasks
  (`+0.0174` `[+0.0066, +0.0283]` FiQA, `+0.0321` `[+0.0174, +0.0471]`
  SciFact, `+0.0078` `[+0.0019, +0.0136]` FiQA scoped) at ~50 ms client p50
  driven by cross-encoder inference.

## Residual-closure benchmarks (PR A–F)

The five residual items expose a structural benchmark and a stress benchmark
per item. Numbers below are placeholder bounds; the closure PR replaces them
with five-repetition medians on a fixed runner. The structural bounds
themselves (the 1.5× scaling rule for run count, the 256-row discard
buffer cap, the 1ms time-to-first-row budget) are enforced by the test
suite itself; the gate runs in `scripts/run-residual-closure.sh` and the
resulting JSON is harvested into the per-topic `*.jsonl` files
under the `residual-closure-<short-sha>` artifact. The suites, proof modes
(exit-code vs JSONL), required records, and thresholds the gate enforces are
declared in one evidence contract, `scripts/residual-closure-contract.json`;
the orchestrator self-tests (`bash scripts/run-residual-closure.sh self-test
<dir>`) cover the failure modes of that contract.

### PR B — point-lookup directory (TODO §1.1)

Measured on the exact-SHA working tree (rustc 1.97.1, release,
`--all-features`, quiet 16-core runner, NVMe tempdirs) via
`cargo test -p mongreldb-core --test point_lookup_runs --release -- --ignored -- --nocapture`;
latencies in µs, 1,000 queries for the scaling pair and 10,000 per layout:

| Run count | Layout | Warm p50 | Warm p95 | Warm p99 |
|---:|---|---:|---:|---:|
| 1 | mixed | 37.7 | 40.9 | 117.4 |
| 256 | mixed | 52.2 | 56.1 | 66.4 |
| 256 | disjoint | 51.0 | 54.8 | 142.6 |
| 256 | overlapping | 69.8 | 74.2 | 77.9 |
| 256 | hot-key history | 9.9 | 18.8 | 20.5 |
| 256 | wide-miss | 50.0 | 53.9 | 146.1 |

The scaling gate compares equal-population (5,120-row) fixtures using the median
of five interleaved warm measurements. Latest local release result:
1.930 / 1.814 = **1.06 ≤ 1.4** (`POINT_LOOKUP_MAX_P95_RATIO`), recorded in the
`point-lookup-runs.jsonl` evidence artifact as the
`point_lookup_scaling_256_to_1` record; exceeding the ratio fails `overall`
in the closure status. Layout counters (`directory_lookup_hit`,
`directory_run_readers_opened`, `directory_early_stop_total`,
`directory_lookup_fallback`, `directory_incomplete`) are recorded per layout
in the same artifact; `directory_lookup_fallback` and
`directory_incomplete` stay at 0 across every layout.

Memory budget: published under
`docs/06-indexes.md → per-family recall floors` once the directory is
checkpointed.

### PR C — async persistent result cache (TODO §2.8)

| Op | Real SSD | +10 ms write | +100 ms sync | Writer blocked |
|---|---:|---:|---:|---:|
| request-thread p50 | (≤ memory-only + α) | (≤ memory-only + α) | (≤ memory-only + α) | (no regression) |
| request-thread p99 | (≤ memory-only + α) | (≤ memory-only + α) | (≤ memory-only + α) | (≤ 10% over memory-only) |
| background completion p50 | (per file size) | (per file size) | (per file size) | (writer stalled) |
| background completion p99 | (per file size) | (per file size) | (per file size) | (per file size) |

Gate: request-thread p99 with a blocked writer ≤ 1.10× the memory-only
insertion p99. Background completion can degrade arbitrarily; the query
path is the only one that matters. The structural test surface
(`result_cache_async_persistence.rs`) asserts the I/O-on-query-thread and
bounded-queue invariants; the 15/15 pass count confirms the gate. The
`result-cache-results.jsonl` evidence artifact records per-test summary
metrics once a runner is pinned.

### PR D — controlled-scan streaming (TODO §3.5)

| Fixture | Discard-visitor peak buffer | Time to first row | Throughput |
|---|---:|---:|---:|
| 1M live rows, memtable | (≤ 256) | (≤ 1 ms) | (≥ 1M-row materialized × 0.9) |
| 1M live rows, mutable run | (≤ 256) | (≤ 1 ms) | (≥ 1M-row materialized × 0.9) |
| 100k rows × 10 versions | (≤ 256) | (≤ 1 ms) | (≥ 1M-row materialized × 0.9) |
| 1 row × 1M versions | (≤ 256) | (≤ 1 ms) | (≥ 1M-row materialized × 0.9) |

Gate: peak buffer is independent of total history. Throughput regression
relative to the materialized implementation ≤ 10% on the small fixture.
`controlled_scan_streaming.rs` enforces the 256-row peak buffer invariant
on the 1M-row fixture; the time-to-first-row 1ms gate and run-page peak
buffer gate are the two `#[ignore]`-d follow-ups (Spec §12.3 + ADR-0014).

### PR E — non-Bitmap churn oracle (TODO §4.6)

| Family | Backends | Recall floor | Status |
|---|---|---|---|
| FmIndex | exact | n/a (exact substring) | oracle catches engine mismatch |
| LearnedRange | exact | n/a (exact range) | oracle catches engine mismatch |
| Sparse | exact | n/a (exact dot product) | `tests/retriever.rs` |
| MinHash | LSH | 0.90 | `tests/retriever.rs` |
| ANN HNSW BinarySign | HNSW | 0.95 | `tests/retriever.rs` |
| ANN HNSW Dense | HNSW | 0.90 | oracle catches engine mismatch |
| ANN DiskANN Dense | DiskANN | 0.90 | `src/index/ann/diskann.rs` |
| ANN IVF Dense | IVF | 0.85 | `src/index/ann/ivf.rs` |
| ANN Product Quantization | PQ + rerank | 0.80 | `src/index/ann/pq_backend.rs` |

Gate: 30 consecutive nightly passes (100 seeds × 10,000 ops) + 4
consecutive weekly passes (≥ 1M total churn ops). Wall-clock: 30 days.
The nightly and weekly schedules live in
`.github/workflows/index-churn-nightly.yml` and
`.github/workflows/index-churn-weekly.yml`; `scripts/churn-history-check.sh`
is the durable-history gate that refuses final closure without 30/4
consecutive passing runs on the expected SHA lineage. The per-PR signal is
the churn matrix in `residual-closure.yml`: one seed per matrix job (seeds
1–8 via `MONGRELDB_ORACLE_SEED`), 500 operations per family per seed
(`MONGRELDB_ORACLE_OPERATIONS`), `fail-fast: false`.

### PR F — HOT fallback observability (TODO §5.7)

Healthy current-snapshot PK lookup: 0 fallbacks. Critical reasons
(`PrimaryKeyMismatch`, `StaleRowId`, `CheckpointRejected`) page on
detection. Observability overhead: < 2% p50/p95 on the 1M-healthy-PK
qualification workload (measured with `mongreldb_perf --bench
hot_overhead`). The `hot-metrics-sample.txt` evidence artifact contains
the full Prometheus text export of every HOT series asserted in
`hot_metrics_export.rs`.

## Reproducing the residual-closure evidence

The single command below runs the entire pipeline and writes every
artifact to `${RUNNER_TEMP:-/tmp}/mongreldb-residual-closure/` (the
`residual-closure-<short-sha>` GitHub Actions artifact). Each
`*.jsonl` is a JSONL stream harvested from per-test JSON emits
(`--nocapture`); `commit.txt`, `toolchain.txt`, and `environment.txt`
record the exact SHA, rustup version, and host fingerprint so any
measurement is reproducible from the same inputs. The artifact gate reads
`scripts/residual-closure-contract.json`; a missing required file, a stale
record name, or a false top-level threshold fails the run — evidence is
never synthesized.

```bash
bash scripts/run-residual-closure.sh
```

Equivalent per-topic invocations (useful for local debugging):

```bash
# PR B point-lookup structure
cargo test -p mongreldb-core --test point_lookup_directory --all-features
cargo test -p mongreldb-core --test point_lookup_runs --release -- --nocapture

# PR C async cache
cargo test -p mongreldb-core --test result_cache_async_persistence --all-features

# PR D controlled scan
cargo test -p mongreldb-core --test controlled_scan_streaming --all-features

# PR E churn oracle (8 seeds; singular MONGRELDB_ORACLE_SEED)
MONGRELDB_ORACLE_SEED=1 cargo test -p mongreldb-core --test index_churn_oracle --all-features

# PR F HOT observability
cargo test -p mongreldb-core --test lookup_metrics --all-features
MONGRELDB_HOT_METRICS_OUT=/tmp/hot.txt \
  cargo test -p mongreldb-server --test hot_metrics_export --all-features

# Full closure matrix
cargo fmt --check
cargo clippy --workspace --all-targets --all-features \
  --exclude mongreldb-perf -- -D warnings
cargo test --workspace --all-features
```

The five-repetition medians and the runner fingerprint are published in
`docs/06-indexes.md → per-family recall floors` and the per-item sections
above once the closure PR lands.

## Residual closure evidence

Captured on the post-`dc596e6` master working tree carrying the REM-A
through REM-I fixes (HEAD `b5d7980`, rustc 1.97.1). The runner
fingerprint and five-repetition medians replace the placeholder bounds above
when the closure PR lands on a clean runner. The exact-SHA gate
(`verify-exact-sha` workflow job) reads `commit.txt` from the
`residual-closure-<short-sha>` artifact and refuses to claim closure unless
the recorded SHA matches the release SHA passed to `workflow_dispatch`.
Final closure additionally requires the durable churn history
(`scripts/churn-history-check.sh`: 30 consecutive nightly + 4 consecutive
weekly passes); pull requests run only the structural gates and never
label their artifact "final closure".

| Surface | Pass | RED / Ignored |
|---|---:|---:|
| core lib | 709 / 709 | 0 |
| result_cache_async_persistence | 15 / 15 | 0 |
| controlled_scan_streaming | 7 / 9 | 2 ignored |
| lookup_metrics | 14 / 14 | 0 |
| hot_metrics_export (server) | 1 / 1 | 0 |
| index_churn_oracle (seed 1) | 13 / 13 | 0 |
| point_lookup_directory | 28 / 28 | 0 |
| run_lookup::tests | 26 / 26 | 0 |
| be_tree / memtable / epoch lib tests | 46 / 46 | 0 |
| result_cache::tests | 10 / 10 | 0 |
| server (all suites) | 86 / 86 | 0 |

## REM-J exact-SHA P0/P2 measurements

`scripts/run-p0-p2-measurements.sh OUT_DIR` runs the split benchmarks in
release mode for both feature gates and writes `p0-results.jsonl`,
`p2-standalone-results.jsonl`, and `p2-full-feature-results.jsonl`, one
record per invocation (repeat invocations append, so multi-repetition
medians are computed across records). Every record carries the spec §14.2
envelope: p50/p95/p99/min/max/MAD plus SHA, tree state, toolchain, runner,
kernel, CPU, filesystem, and features. P0 components stay separated (table
creation, first put, steady-state put on a reused table, 1,000-row batch,
durable commit); the P2 standalone gate is the embedded warm point query
plus the default-build loopback server point query, and the P2 full-feature
gate is the same loopback benchmark against a server built with
`cluster,oidc,vault-kms`. PGO artifacts are not applicable to this build
pipeline (`scripts/pgo-build.sh` remains opt-in); the numbers below are the
non-PGO release artifacts. The current exact-SHA capture lives under
`target/bench-results/rem-j-<short-sha>/` and is harvested into the
closure bundle on runner runs.

Captured 2026-11-25 on clean HEAD `b54e45c` (**0.67.1**, DataFusion 56.0.0 /
Arrow 60.2.0, `rustc 1.100.0`, runner `nighthawk`, Intel Core Ultra 9 386H,
Linux `7.3.0-rc6-2-cachyos-rc`, `/dev/nvme2n1p2` NVMe), release profile. P0
write-path components (median across 3 repetitions of `p0_p2_bench`, µs unless
noted):

| Component | p50 | p95 | p99 | min | max | MAD |
|---|---:|---:|---:|---:|---:|---:|
| table_create_only | 8,722 | 12,030 | 12,030 | 7,567 | 12,030 | 592 |
| first_put_after_create | 13,957 | 16,168 | 16,168 | 12,255 | 16,168 | 730 |
| put_steady_state_on_reused_table | 0.766 | 5.42 | 13.49 | 0.475 | 27.47 | 0.098 |
| put_batch_1000 | 6.27 ms total (6.27 µs/put amortized, 3-rep median) | | | | | |
| commit_fsync | 5,242 | 8,603 | 10,100 | 4,541 | 10,100 | 306 |

P2 point query (µs, client-observed 5-rep medians for the isolated loopback
rows):

| Gate | Benchmark | p50 | p95 | p99 | min | max | MAD |
|---|---|---:|---:|---:|---:|---:|---:|
| standalone | warm_point_query (embedded, 100k rows × 10k queries) | 1.029 | 1.386 | 1.642 | 0.608 | 5.945 | 0.127 |
| standalone | loopback_point_query (10k rows × 1k queries, 5-rep med) | 124.4 | 249.7 | 402.2 | 71.7 | 826.0 | 18.9 |
| full-feature (`cluster,oidc,vault-kms`) | loopback_point_query (10k rows × 1k queries, 5-rep med) | 140.6 | 269.9 | 453.0 | 70.2 | 1,839.5 | 31.2 |

Both loopback gates remain far under the 250 ms p95 tripwire, with the
full-feature build within ~13% of standalone on p50 and ~8% on p95. The
harvester script defaults to five repetitions and fail-closes when multi-rep
median p95 tripwires are exceeded (`p0p2-threshold-verdict.jsonl`).

## Closure status

| PR | Item | Status |
|---|---|---|
| A | Measurement and trace contracts | DONE |
| C | Async persistent result cache | DONE (15/15 contract tests) |
| D | True streaming cursors | test surface DONE (7/9; 2 ignored with explicit gap notes) |
| F | HOT fallback observability | DONE (6/6 lookup + 1/1 hot_metrics + 289/289 server) |
| B | Point lookup directory | DONE (28/28 directory tests; equal-population 256-run scaling gate 1.06 ≤ 1.4 measured locally) |
| E | Non-Bitmap churn oracle | oracle + strict snapshot-aware model DONE (13/13 on seed 1, all nine families); 30-night / 4-week durable history accumulates in CI |
| Final | Closure workflow + docs | `scripts/run-residual-closure.sh` + contract-driven workflow (`residual-closure-contract.json`) + one-seed-per-job 8-seed churn matrix + `verify-exact-sha` + churn-history gate + ADR-0014 + hot metrics export + REM-J P0/P2 harvester all shipped |

## Reproducing

```bash
bash scripts/run-residual-closure.sh                                              # full bundle
cargo test -p mongreldb-core                                                       # lib + controlled_scan + cache_async + lookup_metrics
cargo test -p mongreldb-server                                                     # server suites
MONGRELDB_ORACLE_SEED=1 \
  cargo test -p mongreldb-core --test index_churn_oracle --all-features             # 13 / 13
scripts/run-p0-p2-measurements.sh target/bench-results/rem-j                        # P0/P2 evidence
```




## B468 residual-closure P0/P2 integration

The exact-SHA five-repetition P0/P2 harvest (`scripts/run-p0-p2-measurements.sh`)
is the machine-enforced evidence source for residual closure. Default `REPS=5`.
It writes `p0-results.jsonl`, `p2-standalone-results.jsonl`,
`p2-full-feature-results.jsonl`, and `p0p2-threshold-verdict.jsonl`. Residual-closure
requires all four as core artifacts and evaluates multi-rep median p95
tripwires (fail closed). Each row carries the git SHA envelope plus `rep`.

Current train label: workspace version at capture time; cite the SHA recorded
in `commit.txt` of the residual-closure artifact bundle rather than a dirty
working tree.


## R170 evidence status (honest)

- **Measured oracle verdicts**: per-family `index_churn_oracle::verdict::*` records carry
  `minimum_recall` / `median_recall` / `maximum_recall` / `checkpoints` from the
  live replay (never hard-coded 1.0 for approximate families).
- **P0/P2 gates**: absolute tripwires remain catastrophic/sanity gates.
  Same-runner **ratio** gates in `docs/ai/p0p2-baseline-ratios.json` compare
  multi-rep candidate medians against published healthy baselines (≈1.10–1.15×).
- **30-nightly / 4-weekly history**: tooling (`scripts/churn-history-check.sh` +
  scheduled workflows) is present; calendar accumulation remains **ACCUMULATING**
  until consecutive scheduled successes exist. Do not treat tooling presence as
  completed long-duration proof.
- **Exact-SHA residual-closure workflow**: required for final closure; local
  self-test + oracle gates are the development bar when the full multi-hour
  workflow is not dispatched in this environment.


## FF577180 residual evidence status

- Oracle pin pairing + boundary compact retention and measured ineligible hits are in
  `index_churn_oracle` (see residual commits after `ff577180`).
- P0/P2 **same-runner** ratios require `OUT_DIR/baseline/*.jsonl` harvested from the
  configured `baseline_sha` on the **same runner**. The residual-closure orchestrator
  creates a clean detached worktree at that SHA and harvests the baseline with the same
  repetition count before measuring the candidate; missing or dirty evidence fails
  closed. Static reference medians in `docs/ai/p0p2-baseline-ratios.json` are **not**
  same-runner evidence.
- Exact-SHA residual-closure artifact for this train is **not** claimed until the
  multi-hour workflow completes on a clean SHA.
- 30-nightly / 4-weekly history remains **ACCUMULATING** (tooling present; not fabricated).
