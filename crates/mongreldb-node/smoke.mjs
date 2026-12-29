import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const {
  AnnQuantizationSpec,
  Database,
  ConditionKind,
  ColumnType,
  ConflictError,
  IndexKindSpec,
  minhashMemberHashV1,
} = require('./index.js');
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import assert from 'node:assert';

function makeTempDir() {
  return mkdtempSync(join(tmpdir(), 'mongreldb-smoke-'));
}

const golden = JSON.parse(
  readFileSync(new URL('../../docs/ai/minhash-v1-golden.json', import.meta.url), 'utf8'),
);
for (const fixture of golden) {
  assert.equal(minhashMemberHashV1(JSON.stringify(fixture.member)), fixture.expected);
}

{
  const dir = makeTempDir();
  const database = Database.withPath(dir);
  database.createTable('specialized', {
    columns: [
      { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
      { id: 2, name: 'sparse', ty: 8, primaryKey: false, nullable: false },
    ],
    indexes: [{ name: 'sparse_idx', columnId: 2, kind: 3 }],
  });
  const table = database.getTable('specialized');
  assert.throws(
    () => table.put([{ columnId: 1, int64: 1n }, { columnId: 2, bytes: Buffer.from('bad') }]),
    /requires an encoded sparse vector/,
  );
  assert.equal(table.count(), 0n);
  database.close();
  rmSync(dir, { recursive: true });
}

// ── Multi-table API ───────────────────────────────────────────────────────

const dir1 = makeTempDir();
const db = Database.withPath(dir1);

// Create two tables.
const schemaA = {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [],
};
const schemaB = {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'tag', ty: 8, primaryKey: false, nullable: false },
  ],
  indexes: [{ name: 'tag_idx', columnId: 2, kind: 0 }],
};
db.createTable('a', schemaA);
db.createTable('b', schemaB);

assert(db.tableNames().length === 2, 'two tables');

// Write to each table.
const tableA = db.getTable('a');
const tableB = db.getTable('b');

for (let i = 0; i < 100; i++) {
  tableA.put([
    { columnId: 1, int64: BigInt(i) },
    { columnId: 2, int64: BigInt(i * 10) },
  ]);
}
for (let i = 0; i < 50; i++) {
  const tag = i % 2 === 0 ? 'even' : 'odd';
  tableB.put([
    { columnId: 1, int64: BigInt(i) },
    { columnId: 2, bytes: Buffer.from(tag) },
  ]);
}

tableA.commit();
tableB.commit();

assert(tableA.count() === 100n, `tableA count ${tableA.count()}`);
assert(tableB.count() === 50n, `tableB count ${tableB.count()}`);

// Point read.
const row = tableA.get(5n);
assert(row !== undefined, 'get returns a row');
assert(row.cells[0].int64 === 5n, `row id is 5, got ${row.cells[0].int64}`);

// Hybrid query on tableB.
const results = tableB.query([
  { kind: ConditionKind.BitmapEq, columnId: 2, text: 'even' },
]);
assert(results.length === 25, `25 even rows, got ${results.length}`);

// SQL query (cross-table).
const arrowBuf = await db.sql('SELECT COUNT(*) FROM a');
assert(arrowBuf.length > 0, 'SQL returns Arrow IPC bytes');

db.close();
rmSync(dir1, { recursive: true });
console.log('smoke: multi-table API ✓');

// ── Async variants ────────────────────────────────────────────────────────

const dir2 = makeTempDir();
const db2 = Database.withPath(dir2);
db2.createTable('t', schemaA);
const t = db2.getTable('t');

for (let i = 0; i < 50; i++) {
  await t.putAsync([
    { columnId: 1, int64: BigInt(i) },
    { columnId: 2, int64: BigInt(i) },
  ]);
}
await t.commitAsync();
const cnt = await t.countAsync();
assert(cnt === 50n, `async count ${cnt}`);

db2.close();
rmSync(dir2, { recursive: true });
console.log('smoke: async API ✓');

// ── Cross-table Transaction + ConflictError ───────────────────────────────

const dir3 = makeTempDir();
const db3 = Database.withPath(dir3);
db3.createTable('orders', {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'amount', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [],
});
db3.createTable('customers', {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'orders', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [],
});

// Atomic cross-table transaction.
const { Transaction } = require('./index.js');
const tx = new Transaction(db3);
tx.put('orders', [
  { columnId: 1, int64: 1n },
  { columnId: 2, int64: 100n },
]);
tx.put('customers', [
  { columnId: 1, int64: 1n },
  { columnId: 2, int64: 1n },
]);
const epoch = tx.commit();
assert(typeof epoch === 'bigint', `epoch is bigint, got ${typeof epoch}`);

assert(db3.getTable('orders').count() === 1n, 'order committed');
assert(db3.getTable('customers').count() === 1n, 'customer committed');

// Rollback test.
const tx2 = new Transaction(db3);
tx2.put('orders', [
  { columnId: 1, int64: 2n },
  { columnId: 2, int64: 200n },
]);
tx2.rollback();
assert(db3.getTable('orders').count() === 1n, 'rollback leaves 1 row');

db3.createTable('packed', {
  columns: [{ id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false }],
  indexes: [],
});
const packIntRows = (values) => {
  const buffer = Buffer.alloc(4 + values.length * 13);
  let offset = 0;
  buffer.writeUInt32LE(values.length, offset);
  offset += 4;
  for (const value of values) {
    buffer.writeUInt16LE(1, offset);
    buffer.writeUInt16LE(1, offset + 2);
    buffer.writeUInt8(1, offset + 4);
    buffer.writeBigInt64LE(value, offset + 5);
    offset += 13;
  }
  return buffer;
};
const packIds = (ids) => {
  const buffer = Buffer.alloc(4 + ids.length * 8);
  buffer.writeUInt32LE(ids.length, 0);
  ids.forEach((id, index) => buffer.writeBigUInt64LE(id, 4 + index * 8));
  return buffer;
};
const packedPut = db3.begin();
packedPut.putPacked('packed', packIntRows([10n, 11n]));
packedPut.put('packed', [{ columnId: 1, int64: 12n }]);
const packedPutResult = packedPut.commitReturning();
assert.deepEqual(packedPutResult.results.map((result) => result.kind), ['none', 'put']);
const packedRows = db3.getTable('packed').query([]);
const packedDelete = db3.begin();
packedDelete.deletePacked('packed', packIds(packedRows.slice(0, 2).map((row) => row.rowId)));
assert.deepEqual(packedDelete.commitReturning().results.map((result) => result.kind), ['none']);
assert(db3.getTable('packed').count() === 1n, 'packed batch operations commit');
const duplicateDelete = db3.begin();
const remainingPackedId = db3.getTable('packed').query([])[0].rowId;
duplicateDelete.deletePacked('packed', packIds([remainingPackedId, remainingPackedId]));
duplicateDelete.commit();
assert(db3.getTable('packed').count() === 0n, 'duplicate packed row ids retain delete semantics');
const emptyPacked = db3.begin();
emptyPacked.putPacked('packed', packIntRows([]));
emptyPacked.deletePacked('packed', packIds([]));
assert(emptyPacked.commitReturning().results.length === 0, 'empty packed batches stage nothing');
const malformedPacked = db3.begin();
assert.throws(() => malformedPacked.putPacked('packed', Buffer.from([1, 0, 0, 0])));
assert.throws(() => malformedPacked.deletePacked('packed', Buffer.from([1, 0, 0, 0])));
assert(malformedPacked.commitReturning().results.length === 0, 'malformed packed batch stages nothing');

db3.close();
rmSync(dir3, { recursive: true });
console.log('smoke: cross-table Transaction + packed batches ✓');

// ── WriteBuffer from Table + atomic visibility ─────────────────────────────

const dir4 = makeTempDir();
const db4 = Database.withPath(dir4);
db4.createTable('w', {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [],
});

const wTable = db4.getTable('w');
const { WriteBuffer } = require('./index.js');
const wb = new WriteBuffer(wTable, 10);
for (let i = 0; i < 25; i++) {
  wb.put([
    { columnId: 1, int64: BigInt(i) },
    { columnId: 2, int64: BigInt(i * 2) },
  ]);
}
wb.flush();
assert(wTable.count() === 25n, `writebuffer count ${wTable.count()}`);

// Atomic cross-table visibility: a transaction's writes are not visible until commit.
db4.createTable('vis', {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [],
});
const tx3 = new Transaction(db4);
tx3.put('vis', [{ columnId: 1, int64: 1n }, { columnId: 2, int64: 42n }]);
// Before commit: vis table has 0 rows.
assert(db4.getTable('vis').count() === 0n, 'pre-commit: 0 rows');
tx3.commit();
// After commit: vis table has 1 row.
assert(db4.getTable('vis').count() === 1n, 'post-commit: 1 row');

db4.close();
rmSync(dir4, { recursive: true });
console.log('smoke: WriteBuffer + atomic visibility ✓');

// ── New surface: putBatch / bulkLoadTyped / queryArrow / begin / async ──────

const dir5 = makeTempDir();
const db5 = Database.withPath(dir5);
db5.createTable('nums', {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [{ name: 'v_idx', columnId: 2, kind: 0 }],
});

const nums = db5.table('nums'); // table() alias for getTable()
const epoch0 = db5.snapshotEpoch();
assert(typeof epoch0 === 'bigint', 'snapshotEpoch is bigint');

// putBatch: three rows in one call → three row ids.
const batchIds = nums.putBatch([
  [{ columnId: 1, int64: 1n }, { columnId: 2, int64: 7n }],
  [{ columnId: 1, int64: 2n }, { columnId: 2, int64: 7n }],
  [{ columnId: 1, int64: 3n }, { columnId: 2, int64: 9n }],
]);
assert(batchIds.length === 3, `putBatch returns 3 ids, got ${batchIds.length}`);
await nums.flushAsync(); // flush to a sorted run (also exercises flushAsync)
assert(nums.count() === 3n, `putBatch count ${nums.count()}`);

// queryArrow: matching rows as Arrow IPC bytes — verify the IPC file magic.
const arrow = nums.queryArrow([
  { kind: ConditionKind.RangeInt, columnId: 2, int64Lo: 7n, int64Hi: 7n },
]);
assert(arrow.length > 0, 'queryArrow returns bytes');
assert(arrow.subarray(0, 6).toString('ascii') === 'ARROW1', 'queryArrow emits Arrow IPC');

// bulkLoadTyped: typed Int64 columns straight from JS BigInt64Array buffers.
db5.createTable('bulk', {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [],
});
const bulk = db5.table('bulk');
const toBuf = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength);
const bulkEpoch = bulk.bulkLoadTyped([
  { columnId: 1, ty: ColumnType.Int64, data: toBuf(new BigInt64Array([10n, 11n, 12n])) },
  { columnId: 2, ty: ColumnType.Int64, data: toBuf(new BigInt64Array([100n, 110n, 120n])) },
]);
assert(typeof bulkEpoch === 'bigint', 'bulkLoadTyped returns an epoch');
assert(bulk.count() === 3n, `bulkLoadTyped count ${bulk.count()}`);

// db.begin() factory + commitAsync().
const tx5 = db5.begin();
tx5.put('nums', [{ columnId: 1, int64: 99n }, { columnId: 2, int64: 5n }]);
const txEpoch = await tx5.commitAsync();
assert(typeof txEpoch === 'bigint', 'commitAsync returns an epoch');
assert(nums.count() === 4n, `after txn count ${nums.count()}`);
assert(db5.snapshotEpoch() >= epoch0, 'snapshotEpoch advances');

db5.close();
rmSync(dir5, { recursive: true });
console.log('smoke: putBatch / bulkLoadTyped / queryArrow / begin / async ✓');

// ── Encrypted database round-trip (encryption ships on by default) ──────────

const dir6 = makeTempDir();
const PASS = 'qa-verify-passphrase';
const secretSchema = {
  columns: [
    { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
    { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
  ],
  indexes: [],
};
{
  const edb = Database.createEncrypted(dir6, PASS);
  edb.createTable('secret', secretSchema);
  const st = edb.getTable('secret');
  st.put([{ columnId: 1, int64: 7n }, { columnId: 2, int64: 42n }]);
  st.flush();
  edb.close();
}
// Reopen with the correct passphrase → data is readable.
{
  const edb = Database.openEncrypted(dir6, PASS);
  assert(edb.getTable('secret').count() === 1n, 'encrypted reopen sees the row');
  const r = edb.getTable('secret').get(0n);
  assert(r !== undefined && r.cells[1].int64 === 42n, 'encrypted value round-trips');
  edb.close();
}
// Wrong passphrase is rejected.
assert.throws(() => Database.openEncrypted(dir6, 'wrong-passphrase'), 'wrong passphrase rejected');
rmSync(dir6, { recursive: true });
console.log('smoke: encrypted round-trip ✓');

// ── TxnTable sub-API: tx.table(name).put/delete — additive, backwards compatible ──
{
  const dir7 = makeTempDir();
  const db7 = Database.withPath(dir7);
  const sch = {
    columns: [
      { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
      { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
    ],
    indexes: [],
  };
  db7.createTable('a', sch);
  db7.createTable('b', sch);

  // Scope ops to a table once; put/putBatch stage into ONE transaction.
  const tx = db7.begin();
  const ta = tx.table('a');
  ta.put([{ columnId: 1, int64: 1n }, { columnId: 2, int64: 10n }]);
  ta.putBatch([
    [{ columnId: 1, int64: 2n }, { columnId: 2, int64: 20n }],
    [{ columnId: 1, int64: 3n }, { columnId: 2, int64: 30n }],
  ]);
  tx.table('b').put([{ columnId: 1, int64: 1n }, { columnId: 2, int64: 99n }]);
  // Atomic: nothing visible until the parent transaction commits.
  assert(db7.getTable('a').count() === 0n, 'pre-commit a: 0');
  tx.commit();
  assert(db7.getTable('a').count() === 3n, `a after commit: ${db7.getTable('a').count()}`);
  assert(db7.getTable('b').count() === 1n, `b after commit: ${db7.getTable('b').count()}`);

  // Flat API still works alongside the sub-API (backwards compatible).
  const tx2 = db7.begin();
  tx2.put('a', [{ columnId: 1, int64: 4n }, { columnId: 2, int64: 40n }]); // flat
  tx2.table('b').put([{ columnId: 1, int64: 2n }, { columnId: 2, int64: 88n }]); // sub-API
  tx2.commit();
  assert(db7.getTable('a').count() === 4n, `flat add: ${db7.getTable('a').count()}`);
  assert(db7.getTable('b').count() === 2n, `sub add: ${db7.getTable('b').count()}`);

  // Sub-API delete: capture a real row id via a direct put, then delete it.
  const rid = db7.getTable('a').put([{ columnId: 1, int64: 100n }, { columnId: 2, int64: 1n }]).rowId;
  db7.getTable('a').commit();
  const before = db7.getTable('a').count();
  const txDel = db7.begin();
  txDel.table('a').delete(rid);
  txDel.commit();
  assert(db7.getTable('a').count() === before - 1n, 'sub-API delete removed the row');

  db7.close();
  rmSync(dir7, { recursive: true });
}
console.log('smoke: TxnTable sub-API ✓');

// ── Full-range Int64 / BigInt round-trip ───────────────────────────────────
{
  const dir8 = makeTempDir();
  const db8 = Database.withPath(dir8);
  const i64Schema = {
    columns: [
      { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
      { id: 2, name: 'value', ty: 1, primaryKey: false, nullable: false },
    ],
    indexes: [{ name: 'value_idx', columnId: 2, kind: 0 }],
  };
  db8.createTable('i64', i64Schema);
  const i64 = db8.getTable('i64');

  const max = 9_223_372_036_854_775_807n;
  const min = -9_223_372_036_854_775_808n;
  const ridMax = i64.put([
    { columnId: 1, int64: 1n },
    { columnId: 2, int64: max },
  ]).rowId;
  const ridMin = i64.put([
    { columnId: 1, int64: 2n },
    { columnId: 2, int64: min },
  ]).rowId;
  i64.commit();

  const rMax = i64.get(ridMax);
  const rMin = i64.get(ridMin);
  assert(rMax !== undefined, 'max row read');
  assert(rMin !== undefined, 'min row read');
  assert(rMax.cells[1].int64 === max, `max round-trip: ${rMax.cells[1].int64}`);
  assert(rMin.cells[1].int64 === min, `min round-trip: ${rMin.cells[1].int64}`);

  // RangeInt query with BigInt bounds.
  const range = i64.query([
    { kind: ConditionKind.RangeInt, columnId: 2, int64Lo: min, int64Hi: 0n },
  ]);
  assert(range.length === 1, `one row in negative range, got ${range.length}`);
  assert(range[0].cells[1].int64 === min, 'RangeInt returns the negative min');

  const all = i64.query([
    { kind: ConditionKind.RangeInt, columnId: 2, int64Lo: min, int64Hi: max },
  ]);
  assert(all.length === 2, `both rows in full int64 range, got ${all.length}`);

  db8.close();
  rmSync(dir8, { recursive: true });
}
console.log('smoke: full-range Int64 / BigInt ✓');

// ── Credentialed native reads honor RLS and masks ─────────────────────────
{
  const dir = makeTempDir();
  const admin = Database.createWithCredentials(dir, 'admin', 'admin-pw');
  admin.createTable('docs', {
    columns: [
      { id: 1, name: 'id', ty: ColumnType.Int64, primaryKey: true, nullable: false },
      { id: 2, name: 'owner', ty: ColumnType.Bytes, primaryKey: false, nullable: false },
      { id: 3, name: 'secret', ty: ColumnType.Bytes, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });
  const docs = admin.getTable('docs');
  docs.put([
    { columnId: 1, int64: 1n },
    { columnId: 2, text: 'alice' },
    { columnId: 3, text: 'alice-secret' },
  ]);
  const bobPut = docs.put([
    { columnId: 1, int64: 2n },
    { columnId: 2, text: 'bob' },
    { columnId: 3, text: 'bob-secret' },
  ]);
  docs.commit();
  admin.createUser('alice', 'alice-pw');
  admin.createRole('reader');
  admin.grantPermission('reader', 'select:docs');
  admin.grantPermission('reader', 'insert:docs');
  admin.grantPermission('reader', 'update:docs');
  admin.grantPermission('reader', 'delete:docs');
  admin.grantRole('alice', 'reader');
  await admin.sql('ALTER TABLE docs ENABLE ROW LEVEL SECURITY');
  await admin.sql('CREATE POLICY owner_only ON docs FOR ALL TO PUBLIC USING (owner = CURRENT_USER) WITH CHECK (owner = CURRENT_USER)');
  await admin.sql("CREATE MASK hide_secret ON docs(secret) USING REDACT '***'");
  assert.equal(docs.query([]).length, 2);
  admin.close();

  const alice = Database.openWithCredentials(dir, 'alice', 'alice-pw');
  const aliceDocs = alice.getTable('docs');
  const rows = aliceDocs.query([]);
  assert.equal(rows.length, 1);
  assert.equal(rows[0].cells.find((cell) => cell.columnId === 1).int64, 1n);
  assert.equal(rows[0].cells.find((cell) => cell.columnId === 3).text, '***');
  assert.equal(await aliceDocs.countWhereAsync([]), 1n);
  const exact = JSON.parse(aliceDocs.aggregateExact('count', null, []));
  assert.equal(exact.mode, 'exact');
  assert.equal(exact.value, 1);
  const approximate = JSON.parse(aliceDocs.approxAggregate('count', null, 1.96));
  assert.equal(approximate.point, 1);
  assert.equal(approximate.mode, 'approximate');
  assert.equal('ci_low' in approximate, true);
  assert.equal('ci_high' in approximate, true);
  assert.throws(
    () => aliceDocs.incrementalAggregate('count', null, []),
    /unsupported while RLS or column masks are active/,
  );
  assert.equal(aliceDocs.rowsAtEpoch(alice.snapshotEpoch()).length, 1);
  assert.throws(() => aliceDocs.bulkLoadTyped([]), /PermissionDenied|permission denied/);
  assert.throws(() => aliceDocs.truncate(), /PermissionDenied|permission denied/);
  assert.throws(() => aliceDocs.delete(bobPut.rowId), /PermissionDenied|permission denied/);
  assert.throws(() => aliceDocs.put([
    { columnId: 1, int64: 3n },
    { columnId: 2, text: 'bob' },
    { columnId: 3, text: 'forbidden' },
  ]), /PermissionDenied|permission denied/);
  aliceDocs.put([
    { columnId: 1, int64: 3n },
    { columnId: 2, text: 'alice' },
    { columnId: 3, text: 'allowed' },
  ]);
  assert.equal(await aliceDocs.countWhereAsync([]), 2n);

  const forbiddenUpdate = alice.begin();
  forbiddenUpdate.upsert('docs', [
    { columnId: 1, int64: 2n },
    { columnId: 2, text: 'bob' },
    { columnId: 3, text: 'bob-secret' },
  ], [{ columnId: 3, text: 'stolen' }]);
  assert.throws(() => forbiddenUpdate.commit(), /PermissionDenied|permission denied/);

  alice.close();
  const reopenedAdmin = Database.openWithCredentials(dir, 'admin', 'admin-pw');
  reopenedAdmin.revokeRole('alice', 'reader');
  reopenedAdmin.close();
  const revokedAlice = Database.openWithCredentials(dir, 'alice', 'alice-pw');
  const revokedAliceDocs = revokedAlice.getTable('docs');
  assert.throws(() => revokedAliceDocs.query([]), /PermissionDenied|permission denied/);
  assert.throws(() => revokedAliceDocs.put([
    { columnId: 1, int64: 4n },
    { columnId: 2, text: 'alice' },
    { columnId: 3, text: 'revoked' },
  ]), /PermissionDenied|permission denied/);
  revokedAlice.close();
  rmSync(dir, { recursive: true });
}
console.log('smoke: credentialed native RLS ✓');

// ── Native approximate and incremental aggregate modes ───────────────────
{
  const dir = makeTempDir();
  const db = Database.withPath(dir);
  db.createTable('items', {
    columns: [
      { id: 1, name: 'id', ty: ColumnType.Int64, primaryKey: true, nullable: false },
      { id: 2, name: 'value', ty: ColumnType.Int64, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });
  db.setTableMutableRunSpillBytes('items', 1);
  const items = db.getTable('items');
  items.putBatch(Array.from({ length: 10 }, (_, id) => [
    { columnId: 1, int64: BigInt(id) },
    { columnId: 2, int64: BigInt(id * 2 + 1) },
  ]));
  items.flush();
  const approximate = JSON.parse(items.approxAggregate('sum', 2, 1.96));
  assert.equal(approximate.mode, 'approximate');
  assert.equal(approximate.point, 100);
  const cold = JSON.parse(items.incrementalAggregate('sum', 2, []));
  assert.equal(cold.mode, 'incremental');
  assert.equal(cold.incremental, false);
  items.putBatch(Array.from({ length: 5 }, (_, offset) => {
    const id = offset + 10;
    return [
      { columnId: 1, int64: BigInt(id) },
      { columnId: 2, int64: BigInt(id * 2 + 1) },
    ];
  }));
  items.flush();
  const warm = JSON.parse(items.incrementalAggregate('sum', 2, []));
  assert.equal(warm.incremental, true);
  assert.equal(warm.delta_rows, 5);
  assert.equal(warm.value, 225);
  db.close();
  rmSync(dir, { recursive: true });
}
console.log('smoke: native aggregate modes ✓');

// ── Typed primary-key get/delete ───────────────────────────────────────────
{
  const dir9 = makeTempDir();
  const db9 = Database.withPath(dir9);

  // Text primary-key table.
  db9.createTable('text_pk', {
    columns: [
      { id: 1, name: 'id', ty: 8, primaryKey: true, nullable: false },
      { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });
  const textPk = db9.getTable('text_pk');
  textPk.put([
    { columnId: 1, text: 'alpha' },
    { columnId: 2, int64: 100n },
  ]);
  textPk.put([
    { columnId: 1, text: 'beta' },
    { columnId: 2, int64: 200n },
  ]);
  textPk.commit();

  const gotAlpha = textPk.getByPkText('alpha');
  assert(gotAlpha !== null, 'getByPkText finds alpha');
  assert(gotAlpha.cells[1].int64 === 100n, 'alpha value round-trips');

  textPk.deleteByPkText('alpha');
  textPk.commit();
  assert(textPk.getByPkText('alpha') === null, 'alpha deleted');
  assert(textPk.getByPkText('beta') !== null, 'beta remains');

  // Int64 primary-key table.
  db9.createTable('int64_pk', {
    columns: [
      { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
      { id: 2, name: 'v', ty: 8, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });
  const int64Pk = db9.getTable('int64_pk');
  int64Pk.put([
    { columnId: 1, int64: 42n },
    { columnId: 2, text: 'forty-two' },
  ]);
  int64Pk.put([
    { columnId: 1, int64: -7n },
    { columnId: 2, text: 'negative-seven' },
  ]);
  int64Pk.commit();

  const got42 = int64Pk.getByPkInt64(42n);
  assert(got42 !== null, 'getByPkInt64 finds 42');
  assert(got42.cells[1].text === 'forty-two', '42 value round-trips');

  const gotNeg = int64Pk.getByPkInt64(-7n);
  assert(gotNeg !== null, 'getByPkInt64 finds -7');

  int64Pk.deleteByPkInt64(42n);
  int64Pk.commit();
  assert(int64Pk.getByPkInt64(42n) === null, '42 deleted');
  assert(int64Pk.getByPkInt64(-7n) !== null, '-7 remains');

  // Direct row-id delete via TableHandle.delete.
  const rid = textPk.put([
    { columnId: 1, text: 'gamma' },
    { columnId: 2, int64: 300n },
  ]).rowId;
  textPk.commit();
  assert(textPk.get(rid) !== null, 'gamma inserted');
  textPk.delete(rid);
  textPk.commit();
  assert(textPk.get(rid) === null, 'gamma deleted by row id');

  db9.close();
  rmSync(dir9, { recursive: true });
}
console.log('smoke: typed primary-key get/delete ✓');

// ── A3: catalog-aware addColumn ────────────────────────────────────────────
{
  const dirA3 = makeTempDir();
  const dbA3 = Database.withPath(dirA3);
  dbA3.createTable('evolve', {
    columns: [
      { id: 1, name: 'id', ty: ColumnType.Int64, primaryKey: true, nullable: false },
      { id: 2, name: 'v', ty: ColumnType.Int64, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });
  const evolve = dbA3.getTable('evolve');
  evolve.put([
    { columnId: 1, int64: 1n },
    { columnId: 2, int64: 100n },
  ]);
  evolve.commit();

  // Adding a non-null column without a default must be rejected.
  assert.throws(
    () =>
      dbA3.addColumn('evolve', {
        id: 3,
        name: 'missing_default',
        ty: ColumnType.Int64,
        primaryKey: false,
        nullable: false,
      }),
    /non-null column added without default/
  );

  // Add a nullable Int64 column.
  const newColId = dbA3.addColumn('evolve', {
    id: 3,
    name: 'extra',
    ty: ColumnType.Int64,
    primaryKey: false,
    nullable: true,
  });
  assert(typeof newColId === 'bigint', 'addColumn returns a column id');

  // Existing row reads back with null in the new column.
  const oldRow = evolve.get(0n);
  assert(oldRow !== null, 'old row still readable');
  const extraCell = oldRow.cells.find((c) => c.columnId === 3);
  assert(extraCell !== undefined, 'new column present in row');
  assert(extraCell.int64 === undefined || extraCell.int64 === null, 'new column is null');

  // Rename the column through native ALTER COLUMN while preserving the stable id.
  const alteredColId = dbA3.alterColumn('evolve', 'extra', {
    id: 3,
    name: 'renamed_extra',
    ty: ColumnType.Int64,
    primaryKey: false,
    nullable: true,
  });
  assert(alteredColId === newColId, 'alterColumn returns the stable column id');
  const evolvedColumns = dbA3.tableColumns('evolve');
  assert(evolvedColumns.includes('renamed_extra'), 'alterColumn renamed the column');
  assert(!evolvedColumns.includes('extra'), 'old column name removed after alterColumn');

  dbA3.close();
  rmSync(dirA3, { recursive: true });
}
console.log('smoke: A3 catalog-aware addColumn/alterColumn ✓');

// ── A4: backup and integrity primitives ────────────────────────────────────
{
  const dirA4 = makeTempDir();
  const dbA4 = Database.withPath(dirA4);
  dbA4.createTable('check_t', {
    columns: [
      { id: 1, name: 'id', ty: ColumnType.Int64, primaryKey: true, nullable: false },
    ],
    indexes: [],
  });
  dbA4.getTable('check_t').put([{ columnId: 1, int64: 1n }]);
  dbA4.getTable('check_t').commit();

  const checkJson = dbA4.check();
  const checkReport = JSON.parse(checkJson);
  assert(checkReport.ok === true, 'check reports ok on fresh db');
  assert(Array.isArray(checkReport.tables), 'check report has tables array');

  const doctorJson = dbA4.doctor();
  const doctorReport = JSON.parse(doctorJson);
  assert(doctorReport.ok === true, 'doctor reports ok on fresh db');
  assert(Array.isArray(doctorReport.quarantined), 'doctor report has quarantined array');

  assert(dbA4.directory() === dirA4, 'directory returns the creation path');

  dbA4.close();
  rmSync(dirA4, { recursive: true });
}
console.log('smoke: A4 check / doctor / directory ✓');

// ── A5: ConflictError + transaction(fn) retry wrapper ──────────────────────
{
  const dirA5 = makeTempDir();
  const dbA5 = Database.withPath(dirA5);
  dbA5.createTable('retry', {
    columns: [
      { id: 1, name: 'id', ty: ColumnType.Int64, primaryKey: true, nullable: false },
      { id: 2, name: 'v', ty: ColumnType.Int64, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });

  // Successful transaction helper run commits the staged write.
  const epoch = await dbA5.transaction((txn) => {
    txn.put('retry', [
      { columnId: 1, int64: 1n },
      { columnId: 2, int64: 42n },
    ]);
  });
  assert(typeof epoch === 'bigint', 'transaction helper returns epoch');
  assert(dbA5.getTable('retry').count() === 1n, 'transaction helper committed the write');

  // Non-conflict errors are re-thrown immediately.
  let threw = false;
  try {
    await dbA5.transaction(() => {
      throw new Error('boom');
    });
  } catch (e) {
    threw = true;
    assert(e.message === 'boom', 'non-conflict error is re-thrown');
  }
  assert(threw, 'non-conflict error propagated');

  // ConflictError class is exported.
  assert(new ConflictError('x') instanceof Error, 'ConflictError extends Error');

  dbA5.close();
  rmSync(dirA5, { recursive: true });
}
console.log('smoke: A5 ConflictError + transaction wrapper ✓');

// ── BigInt range validation ────────────────────────────────────────────────
{
  const dirRange = makeTempDir();
  const dbRange = Database.withPath(dirRange);
  dbRange.createTable('range', {
    columns: [
      { id: 1, name: 'id', ty: ColumnType.Int64, primaryKey: true, nullable: false },
      { id: 2, name: 'v', ty: ColumnType.Int64, primaryKey: false, nullable: false },
    ],
    indexes: [{ name: 'v_idx', columnId: 2, kind: 0 }],
  });
  const range = dbRange.getTable('range');
  range.put([
    { columnId: 1, int64: 1n },
    { columnId: 2, int64: 1n },
  ]);
  range.commit();
  const rid = range.get(0n).rowId;

  const i64Max = 9_223_372_036_854_775_807n;
  const i64Over = i64Max + 1n;
  const u64Max = 18_446_744_073_709_551_615n;

  // Cell value out of i64 range.
  assert.throws(
    () => range.put([{ columnId: 1, int64: i64Over }]),
    /BigInt out of i64 range/,
    'put rejects out-of-range i64 cell'
  );

  // RangeInt bounds out of i64 range.
  assert.throws(
    () =>
      range.query([
        { kind: ConditionKind.RangeInt, columnId: 2, int64Lo: i64Over, int64Hi: i64Over },
      ]),
    /BigInt out of i64 range/,
    'RangeInt rejects out-of-range bound'
  );

  // Int64 primary-key lookup out of i64 range.
  assert.throws(
    () => range.getByPkInt64(i64Over),
    /BigInt out of i64 range/,
    'getByPkInt64 rejects out-of-range pk'
  );
  assert.throws(
    () => range.deleteByPkInt64(i64Over),
    /BigInt out of i64 range/,
    'deleteByPkInt64 rejects out-of-range pk'
  );

  // Row ids are u64; negative or too-large values are rejected.
  assert.throws(() => range.get(-1n), /BigInt out of u64 range/, 'get rejects negative row id');
  assert.throws(() => range.delete(-1n), /BigInt out of u64 range/, 'delete rejects negative row id');
  assert.throws(
    () => range.get(u64Max + 1n),
    /BigInt out of u64 range/,
    'get rejects too-large row id'
  );

  // Transaction delete also validates the row id.
  const txRange = dbRange.begin();
  assert.throws(
    () => txRange.delete('range', -1n),
    /BigInt out of u64 range/,
    'transaction delete rejects negative row id'
  );
  txRange.rollback();

  dbRange.close();
  rmSync(dirRange, { recursive: true });
}
console.log('smoke: BigInt range validation ✓');

// ── Engine-native AUTO_INCREMENT ──────────────────────────────────────────
{
  const dirAi = makeTempDir();
  const ai = Database.withPath(dirAi);
  ai.createTable('things', {
    columns: [
      { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false, autoIncrement: true },
      { id: 2, name: 'label', ty: 8, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });
  const t = ai.getTable('things');

  // Omit the PK cell → engine assigns 1, 2, 3.
  const r1 = t.put([{ columnId: 2, bytes: Buffer.from('a') }]);
  const r2 = t.put([{ columnId: 2, bytes: Buffer.from('b') }]);
  const r3 = t.put([{ columnId: 2, bytes: Buffer.from('c') }]);
  assert(typeof r1.rowId === 'bigint', 'put returns rowId bigint');
  assert(r1.autoInc === 1n, `omit pk → engine assigns 1 (got ${r1.autoInc})`);
  assert(r2.autoInc === 2n, `omit pk → engine assigns 2`);
  assert(r3.autoInc === 3n, `omit pk → engine assigns 3`);
  assert(r1.rowId !== r2.rowId && r2.rowId !== r3.rowId, 'distinct row ids');

  // Explicit id advances the counter past it.
  const r4 = t.put([
    { columnId: 1, int64: 50n },
    { columnId: 2, bytes: Buffer.from('big') },
  ]);
  assert(r4.autoInc == null, 'explicit id → autoInc null/undefined');
  const r5 = t.put([{ columnId: 2, bytes: Buffer.from('n') }]);
  assert(r5.autoInc === 51n, `omit after explicit 50 → 51 (got ${r5.autoInc})`);
  t.commit();

  // The assigned value is materialized in the row: each PK is retrievable.
  for (const id of [1n, 2n, 3n, 50n, 51n]) {
    const got = t.getByPkInt64(id);
    assert(got !== null, `materialized pk ${id} retrievable`);
  }
  assert(t.getByPkInt64(4n) === null, 'id 4 was never assigned');

  // Batch assigns per-row and returns each.
  const batch = t.putBatch([
    [{ columnId: 2, bytes: Buffer.from('x') }],
    [{ columnId: 2, bytes: Buffer.from('y') }],
  ]);
  assert.deepEqual(batch.map((b) => b.autoInc), [52n, 53n], 'batch per-row ids');
  t.commit();
  ai.close();

  // Reopen: the manifest-checkpointed counter continues.
  const ai2 = Database.open(dirAi);
  const t2 = ai2.getTable('things');
  const r6 = t2.put([{ columnId: 2, bytes: Buffer.from('d') }]);
  assert(r6.autoInc === 54n, `reopen continues counter (got ${r6.autoInc})`);
  ai2.close();

  // Seed-from-max: bulk-load explicit ids, reopen, first omitted allocation
  // seeds to max(existing)+1 (no collision at 1).
  const dirSeed = makeTempDir();
  const seed = Database.withPath(dirSeed);
  seed.createTable('legacy', {
    columns: [
      { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false, autoIncrement: true },
      { id: 2, name: 'v', ty: 1, primaryKey: false, nullable: false },
    ],
    indexes: [],
  });
  const sl = seed.getTable('legacy');
  for (let i = 1; i <= 40; i++) {
    sl.put([
      { columnId: 1, int64: BigInt(i) },
      { columnId: 2, int64: BigInt(i) },
    ]);
  }
  sl.commit();
  sl.flush();
  seed.close();

  const seed2 = Database.open(dirSeed);
  const sl2 = seed2.getTable('legacy');
  const rs = sl2.put([{ columnId: 2, int64: 999n }]);
  assert(rs.autoInc === 41n, `seed-from-max → 41 (got ${rs.autoInc})`);
  seed2.close();
  rmSync(dirAi, { recursive: true });
  rmSync(dirSeed, { recursive: true });
}
console.log('smoke: AUTO_INCREMENT ✓');

// ── rename_table ──────────────────────────────────────────────────────────
{
  const dir = mkdtempSync(join(tmpdir(), 'mc-rename-'));
  const db = Database.withPath(dir);
  db.createTable('a', schemaA);
  db.createTable('b', schemaA);

  // Basic rename: 'a' → 'c'.
  db.renameTable('a', 'c');
  const names = db.tableNames().sort();
  assert(
    JSON.stringify(names) === JSON.stringify(['b', 'c']),
    `rename a→c: names=${JSON.stringify(names)}`
  );

  // Old name no longer resolves; new name does.
  let oldGone = false;
  try {
    db.getTable('a');
  } catch {
    oldGone = true;
  }
  assert(oldGone, 'old name should not resolve after rename');
  db.getTable('c'); // resolves without throwing

  // Conflict: renaming onto an existing name must throw.
  let conflict = false;
  try {
    db.renameTable('c', 'b');
  } catch {
    conflict = true;
  }
  assert(conflict, 'rename onto an existing name must fail');

  // No-op rename (same name) succeeds.
  db.renameTable('b', 'b');

  // Empty new name is rejected.
  let empty = false;
  try {
    db.renameTable('b', '');
  } catch {
    empty = true;
  }
  assert(empty, 'empty new name must be rejected');

  // Durability: reopen keeps the new name.
  db.close();
  const db2 = Database.open(dir);
  const reopened = db2.tableNames().sort();
  assert(
    JSON.stringify(reopened) === JSON.stringify(['b', 'c']),
    `reopen after rename: ${JSON.stringify(reopened)}`
  );
  db2.close();
  rmSync(dir, { recursive: true, force: true });
}
console.log('smoke: rename_table ✓');

// ── Online ANN create/replace jobs ───────────────────────────────────────
{
  const dir = makeTempDir();
  const db = Database.withPath(dir);
  db.createTable('vectors', {
    columns: [
      { id: 1, name: 'id', ty: ColumnType.Int64, primaryKey: true, nullable: false },
      {
        id: 2,
        name: 'embedding',
        ty: ColumnType.Embedding,
        primaryKey: false,
        nullable: false,
        embeddingDim: 2,
      },
    ],
    indexes: [],
  });
  const table = db.getTable('vectors');
  table.put([
    { columnId: 1, int64: 1n },
    { columnId: 2, embedding: [1, 0] },
  ]);
  table.put([
    { columnId: 1, int64: 2n },
    { columnId: 2, embedding: [0, 1] },
  ]);
  table.commit();

  const createJob = db.startCreateIndex('vectors', {
    name: 'idx_embedding',
    columnId: 2,
    kind: IndexKindSpec.Ann,
    annQuantization: AnnQuantizationSpec.BinarySign,
  });
  assert.equal((await db.waitIndexJob(createJob, 60_000)).state, 'succeeded');

  const replaceJob = db.startReplaceIndex('vectors', 'idx_embedding', {
    name: 'idx_embedding',
    columnId: 2,
    kind: IndexKindSpec.Ann,
    annQuantization: AnnQuantizationSpec.Dense,
  });
  assert.equal((await db.waitIndexJob(replaceJob, 60_000)).state, 'succeeded');
  assert.equal(
    table.query([
      { kind: ConditionKind.Ann, columnId: 2, embedding: [1, 0], k: 2 },
    ]).length,
    2,
  );
  db.close();
  rmSync(dir, { recursive: true, force: true });
}
console.log('smoke: online Dense ANN replacement ✓');

{
  const dir = makeTempDir();
  const database = Database.withPath(dir);
  database.createTable('docs', {
    columns: [
      { id: 1, name: 'id', ty: 1, primaryKey: true, nullable: false },
      { id: 2, name: 'body', ty: ColumnType.Bytes, primaryKey: false, nullable: false },
    ],
    indexes: [{ name: 'body_bm25', columnId: 2, kind: IndexKindSpec.Bm25 }],
  });
  const table = database.getTable('docs');
  table.put([
    { columnId: 1, int64: 1n },
    { columnId: 2, bytes: Buffer.from('portfolio losses after earnings report') },
  ]);
  table.put([
    { columnId: 1, int64: 2n },
    { columnId: 2, bytes: Buffer.from('sunny weather and travel plans') },
  ]);
  table.put([
    { columnId: 1, int64: 3n },
    { columnId: 2, bytes: Buffer.from('earnings losses hit the portfolio hard') },
  ]);
  table.commit();
  const hits = table.search({
    retrievers: [
      { kind: 'bm25', columnId: 2, name: 'bm25', weight: 1, k: 2, query: 'portfolio loss' },
    ],
    limit: 2,
  });
  assert.equal(hits.length, 2);
  const ids = hits.map((hit) => Number(hit.cells.cells.find((cell) => cell.columnId === 1)?.int64));
  assert.ok(ids.includes(1) || ids.includes(3), `BM25 hits ${ids} missed portfolio docs`);
  assert.ok(!ids.includes(2), `BM25 hits ${ids} included weather doc`);
  assert.equal(hits[0].components[0].rawScoreKind, 'bm25');
  database.close();
  rmSync(dir, { recursive: true, force: true });
}
console.log('smoke: BM25 index and retriever ✓');

console.log('All smoke tests passed.');
