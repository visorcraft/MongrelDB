/*
 * C smoke test for the mongreldb-ffi C ABI.
 *
 * Compiled by tests/c_smoke_test.rs and linked against libmongreldb.
 * Exercises the full create → schema → put → query → transaction → auth
 * lifecycle through pure C.
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "mongreldb.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static void remove_tree(const char *path) {
#ifdef _WIN32
    DWORD attrs = GetFileAttributesA(path);
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        return;
    }
    if (attrs & FILE_ATTRIBUTE_DIRECTORY) {
        char pattern[MAX_PATH];
        WIN32_FIND_DATAA entry;
        HANDLE find;
        snprintf(pattern, sizeof(pattern), "%s\\*", path);
        find = FindFirstFileA(pattern, &entry);
        if (find != INVALID_HANDLE_VALUE) {
            do {
                if (strcmp(entry.cFileName, ".") == 0 || strcmp(entry.cFileName, "..") == 0) {
                    continue;
                }
                size_t len = strlen(path) + 1 + strlen(entry.cFileName) + 1;
                char *child = (char *)malloc(len);
                if (child) {
                    snprintf(child, len, "%s\\%s", path, entry.cFileName);
                    remove_tree(child);
                    free(child);
                }
            } while (FindNextFileA(find, &entry));
            FindClose(find);
        }
        RemoveDirectoryA(path);
    } else {
        SetFileAttributesA(path, FILE_ATTRIBUTE_NORMAL);
        DeleteFileA(path);
    }
#else
    struct stat st;
    if (lstat(path, &st) != 0) {
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        DIR *d = opendir(path);
        if (d) {
            struct dirent *ent;
            while ((ent = readdir(d)) != NULL) {
                if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) {
                    continue;
                }
                size_t len = strlen(path) + 1 + strlen(ent->d_name) + 1;
                char *child = (char *)malloc(len);
                if (child) {
                    snprintf(child, len, "%s/%s", path, ent->d_name);
                    remove_tree(child);
                    free(child);
                }
            }
            closedir(d);
        }
        rmdir(path);
    } else {
        unlink(path);
    }
#endif
}

static int make_temp_dir(char *out, size_t out_len, const char *prefix) {
#ifdef _WIN32
    char temp[MAX_PATH];
    DWORD n = GetTempPathA(MAX_PATH, temp);
    if (n == 0 || n >= MAX_PATH) {
        return -1;
    }
    for (int attempt = 0; attempt < 64; attempt++) {
        int written = snprintf(
            out,
            out_len,
            "%s%s_%lu_%d",
            temp,
            prefix,
            (unsigned long)GetCurrentProcessId(),
            attempt);
        if (written < 0 || (size_t)written >= out_len) {
            return -1;
        }
        if (CreateDirectoryA(out, NULL)) {
            return 0;
        }
        if (GetLastError() != ERROR_ALREADY_EXISTS) {
            return -1;
        }
    }
    return -1;
#else
    int written = snprintf(out, out_len, "/tmp/%s_XXXXXX", prefix);
    if (written < 0 || (size_t)written >= out_len) {
        return -1;
    }
    return mkdtemp(out) ? 0 : -1;
#endif
}

#define CHECK(call) do { \
    int32_t _rc = (call); \
    if (_rc != MDB_OK) { \
        fprintf(stderr, "FAIL: %s returned %d: %s\n", #call, _rc, mongreldb_last_error()); \
        exit(1); \
    } \
} while(0)

static char test_db_dir[512];

static mongreldb_database_t *create_test_db(void) {
    if (make_temp_dir(test_db_dir, sizeof(test_db_dir), "mdb_c_test") != 0) {
        perror("make_temp_dir");
        exit(1);
    }
    mongreldb_database_t *db = mongreldb_create(test_db_dir);
    if (!db) {
        fprintf(stderr, "create failed: %s\n", mongreldb_last_error());
        exit(1);
    }
    return db;
}

static void make_simple_table(mongreldb_database_t *db, const char *name) {
    mongreldb_schema_builder_t *builder = mongreldb_schema_begin();

    mongreldb_column_def col1 = {
        .id = 1, .name = "id", .ty = MDB_TYPE_INT64,
        .flags = MDB_COL_PRIMARY_KEY, .embedding_dim = 0,
        .decimal_precision = 0, .decimal_scale = 0,
    };
    mongreldb_string_array empty_strings = {0};
    col1.enum_variants = empty_strings;
    CHECK(mongreldb_schema_add_column(builder, &col1));

    mongreldb_column_def col2 = {
        .id = 2, .name = "name", .ty = MDB_TYPE_BYTES,
        .flags = 0, .embedding_dim = 0,
        .decimal_precision = 0, .decimal_scale = 0,
    };
    col2.enum_variants = empty_strings;
    CHECK(mongreldb_schema_add_column(builder, &col2));

    mongreldb_schema_t *schema = mongreldb_schema_build(builder);
    assert(schema);
    mongreldb_schema_builder_free(builder);

    uint64_t table_id;
    CHECK(mongreldb_create_table(db, name, schema, &table_id));
    /* create_table consumes the schema handle — do NOT free it. */
}

static void expect_invalid(int32_t rc, const char *message) {
    assert(rc == MDB_ERR_INVALID_ARGUMENT);
    assert(mongreldb_last_error_code() == MDB_ERR_INVALID_ARGUMENT);
    assert(strcmp(mongreldb_last_error(), message) == 0);
    mongreldb_error_details_v1 details = {0};
    assert(mongreldb_last_error_details_v1(&details) == MDB_OK);
    assert(details.struct_size == sizeof(details));
    assert(details.version == 1);
    assert(details.code == MDB_ERR_INVALID_ARGUMENT);
    assert(details.outcome_known == 1);
    assert(details.committed == 0);
    /* FND-007: InvalidArgument → ClusterVersionMismatch (code 17). */
    assert(mongreldb_last_error_category_code() == 17);
    assert(details.category_code == 17);
    assert(strcmp(mongreldb_last_error_category(), "cluster version mismatch") == 0);
}

static void test_invalid_discriminants(mongreldb_database_t *db) {
    mongreldb_schema_builder_t *builder = mongreldb_schema_begin();
    mongreldb_column_def bad_column = {
        .id = 9, .name = "bad", .ty = 99,
    };
    expect_invalid(
        mongreldb_schema_add_column(builder, &bad_column),
        "invalid type id 99");

    mongreldb_index_def bad_index = {
        .name = "bad_idx", .column_id = 1, .kind = 99,
    };
    expect_invalid(
        mongreldb_schema_add_index(builder, &bad_index),
        "invalid index kind 99");

    mongreldb_foreign_key bad_fk = {
        .id = 1, .name = "bad_fk", .ref_table = "items",
        .on_delete = 99, .on_update = MDB_FK_RESTRICT,
    };
    expect_invalid(
        mongreldb_schema_add_foreign_key(builder, &bad_fk),
        "invalid foreign key action 99");
    mongreldb_schema_builder_free(builder);

    mongreldb_table_t *table = mongreldb_database_table(db, "items");
    assert(table);
    mongreldb_cell_input bad_cell = { .column_id = 1 };
    bad_cell.value.tag = 99;
    mongreldb_cell_input_array bad_cells = { .data = &bad_cell, .len = 1 };
    expect_invalid(
        mongreldb_table_put(table, &bad_cells, NULL),
        "invalid value tag 99");

    mongreldb_query_t *query = mongreldb_query_begin();
    mongreldb_condition bad_condition = { .kind = 99 };
    expect_invalid(
        mongreldb_query_add(query, &bad_condition),
        "invalid condition kind 99");
    mongreldb_query_free(query);
    mongreldb_table_free(table);
}

static int32_t put_secure_row(
    mongreldb_table_t *table,
    int64_t id,
    const char *owner,
    const char *secret,
    const float embedding[2],
    uint64_t *row_id) {
    mongreldb_cell_input cells[4] = {0};
    cells[0].column_id = 1;
    cells[0].value.tag = MDB_VALUE_INT64;
    cells[0].value.v.i64 = id;
    cells[1].column_id = 2;
    cells[1].value.tag = MDB_VALUE_BYTES;
    cells[1].value.v.bytes.data = (const uint8_t *)owner;
    cells[1].value.v.bytes.len = strlen(owner);
    cells[2].column_id = 3;
    cells[2].value.tag = MDB_VALUE_BYTES;
    cells[2].value.v.bytes.data = (const uint8_t *)secret;
    cells[2].value.v.bytes.len = strlen(secret);
    cells[3].column_id = 4;
    cells[3].value.tag = MDB_VALUE_EMBEDDING;
    cells[3].value.v.embedding.data = embedding;
    cells[3].value.v.embedding.len = 2;
    mongreldb_cell_input_array input = { .data = cells, .len = 4 };
    return mongreldb_table_put(table, &input, row_id);
}

static mongreldb_result_t *ann_query(mongreldb_table_t *table, const float embedding[2]) {
    mongreldb_query_t *query = mongreldb_query_begin();
    mongreldb_condition condition = {0};
    condition.kind = MDB_COND_ANN;
    condition.column_id = 4;
    condition.k = 2;
    condition.embedding.data = embedding;
    condition.embedding.len = 2;
    CHECK(mongreldb_query_add(query, &condition));
    mongreldb_result_t *result = mongreldb_table_query(table, query);
    mongreldb_query_free(query);
    return result;
}

static void test_authenticated_native_reads(void) {
    char dir[512];
    if (make_temp_dir(dir, sizeof(dir), "mdb_c_auth_test") != 0) {
        perror("make_temp_dir");
        exit(1);
    }

    mongreldb_database_t *admin =
        mongreldb_create_with_credentials(dir, "admin", "admin-pw");
    assert(admin);

    mongreldb_schema_builder_t *builder = mongreldb_schema_begin();
    mongreldb_string_array no_variants = {0};
    mongreldb_column_def columns[] = {
        { .id = 1, .name = "id", .ty = MDB_TYPE_INT64,
          .flags = MDB_COL_PRIMARY_KEY, .enum_variants = no_variants },
        { .id = 2, .name = "owner", .ty = MDB_TYPE_BYTES,
          .enum_variants = no_variants },
        { .id = 3, .name = "secret", .ty = MDB_TYPE_BYTES,
          .enum_variants = no_variants },
        { .id = 4, .name = "embedding", .ty = MDB_TYPE_EMBEDDING,
          .flags = MDB_COL_EMBEDDING_BINARY_QUANTIZED,
          .embedding_dim = 2, .enum_variants = no_variants },
    };
    for (size_t i = 0; i < sizeof(columns) / sizeof(columns[0]); i++) {
        CHECK(mongreldb_schema_add_column(builder, &columns[i]));
    }
    CHECK(mongreldb_schema_set_embedding_source_json(
        builder, 4, "{\"kind\":\"supplied_by_application\"}"));
    mongreldb_index_def index = {
        .name = "ann_idx", .column_id = 4, .kind = MDB_INDEX_ANN,
    };
    mongreldb_index_options_v1 index_options = {
        .struct_size = sizeof(mongreldb_index_options_v1),
        .version = 1,
        .ann_m = 24,
        .ann_ef_construction = 96,
        .ann_ef_search = 48,
        .ann_quantization = MDB_ANN_QUANTIZATION_DENSE,
    };
    CHECK(mongreldb_schema_add_index_v2(builder, &index, &index_options));
    mongreldb_schema_t *schema = mongreldb_schema_build(builder);
    assert(schema);
    mongreldb_schema_builder_free(builder);
    uint64_t table_id = 0;
    CHECK(mongreldb_create_table(admin, "docs", schema, &table_id));

    mongreldb_table_t *admin_table = mongreldb_database_table(admin, "docs");
    assert(admin_table);
    const float alice_embedding[2] = {0.0f, 1.0f};
    const float bob_embedding[2] = {1.0f, 0.0f};
    uint64_t alice_row_id = 0;
    uint64_t bob_row_id = 0;
    CHECK(put_secure_row(admin_table, 1, "alice", "alice-secret", alice_embedding, &alice_row_id));
    CHECK(put_secure_row(admin_table, 2, "bob", "bob-secret", bob_embedding, &bob_row_id));
    assert(alice_row_id != bob_row_id);

    CHECK(mongreldb_create_user(admin, "alice", "alice-pw"));
    CHECK(mongreldb_create_role(admin, "reader"));
    CHECK(mongreldb_grant_permission(admin, "reader", "select:docs"));
    CHECK(mongreldb_grant_permission(admin, "reader", "insert:docs"));
    CHECK(mongreldb_grant_permission(admin, "reader", "delete:docs"));
    CHECK(mongreldb_grant_role(admin, "alice", "reader"));
    CHECK(mongreldb_database_sql_refresh(admin));
    uint8_t *sql_buf = NULL;
    size_t sql_len = 0;
    CHECK(mongreldb_database_sql(admin,
        "ALTER TABLE docs ENABLE ROW LEVEL SECURITY", &sql_buf, &sql_len));
    mongreldb_free_sql_result(sql_buf, sql_len);
    CHECK(mongreldb_database_sql(admin,
        "CREATE POLICY owner_only ON docs FOR ALL TO PUBLIC USING (owner = CURRENT_USER) WITH CHECK (owner = CURRENT_USER)",
        &sql_buf, &sql_len));
    mongreldb_free_sql_result(sql_buf, sql_len);
    CHECK(mongreldb_database_sql(admin,
        "CREATE MASK hide_secret ON docs(secret) USING REDACT '***'",
        &sql_buf, &sql_len));
    mongreldb_free_sql_result(sql_buf, sql_len);
    mongreldb_table_free(admin_table);
    mongreldb_database_free(admin);

    mongreldb_database_t *alice =
        mongreldb_open_with_credentials(dir, "alice", "alice-pw");
    assert(alice);
    mongreldb_table_t *alice_table = mongreldb_database_table(alice, "docs");
    assert(alice_table);

    mongreldb_result_t *result = ann_query(alice_table, bob_embedding);
    assert(result);
    assert(mongreldb_result_count(result) == 1);
    mongreldb_row row = {0};
    CHECK(mongreldb_result_row(result, 0, &row));
    int saw_owner = 0;
    int saw_mask = 0;
    for (size_t i = 0; i < mongreldb_row_cell_count(&row); i++) {
        mongreldb_cell cell = {0};
        CHECK(mongreldb_row_cell(&row, i, &cell));
        if (cell.column_id == 2) {
            saw_owner = cell.value.tag == MDB_VALUE_BYTES &&
                cell.value.v.bytes.len == 5 &&
                memcmp(cell.value.v.bytes.data, "alice", 5) == 0;
        }
        if (cell.column_id == 3) {
            saw_mask = cell.value.tag == MDB_VALUE_BYTES &&
                cell.value.v.bytes.len == 3 &&
                memcmp(cell.value.v.bytes.data, "***", 3) == 0;
        }
    }
    assert(saw_owner && saw_mask);
    mongreldb_result_free(result);

    mongreldb_ann_rerank_result_t *reranked = mongreldb_table_ann_rerank(
        alice_table, 4,
        (mongreldb_embedding_view){ .data = bob_embedding, .len = 2 },
        2, 1, MDB_VECTOR_COSINE);
    assert(reranked);
    assert(mongreldb_ann_rerank_result_count(reranked) == 1);
    mongreldb_ann_rerank_result_free(reranked);

    reranked = mongreldb_table_ann_rerank(
        alice_table, 4,
        (mongreldb_embedding_view){ .data = bob_embedding, .len = 2 },
        2, 1, 99);
    assert(reranked == NULL);
    assert(mongreldb_last_error_code() == MDB_ERR_INVALID_ARGUMENT);
    assert(strcmp(mongreldb_last_error(),
        "invalid vector metric 99; expected 0, 1, or 2") == 0);

    assert(mongreldb_table_delete(alice_table, bob_row_id) == MDB_ERR_UNAUTHORIZED);
    mongreldb_transaction_t *forbidden_update = mongreldb_begin(alice);
    assert(forbidden_update);
    mongreldb_cell_input bob_cells[4] = {0};
    bob_cells[0].column_id = 1;
    bob_cells[0].value.tag = MDB_VALUE_INT64;
    bob_cells[0].value.v.i64 = 2;
    bob_cells[1].column_id = 2;
    bob_cells[1].value.tag = MDB_VALUE_BYTES;
    bob_cells[1].value.v.bytes.data = (const uint8_t *)"bob";
    bob_cells[1].value.v.bytes.len = 3;
    bob_cells[2].column_id = 3;
    bob_cells[2].value.tag = MDB_VALUE_BYTES;
    bob_cells[2].value.v.bytes.data = (const uint8_t *)"bob-secret";
    bob_cells[2].value.v.bytes.len = 10;
    bob_cells[3].column_id = 4;
    bob_cells[3].value.tag = MDB_VALUE_EMBEDDING;
    bob_cells[3].value.v.embedding.data = bob_embedding;
    bob_cells[3].value.v.embedding.len = 2;
    mongreldb_cell_input update_cell = {0};
    update_cell.column_id = 3;
    update_cell.value.tag = MDB_VALUE_BYTES;
    update_cell.value.v.bytes.data = (const uint8_t *)"stolen";
    update_cell.value.v.bytes.len = 6;
    mongreldb_cell_input_array bob_input = { .data = bob_cells, .len = 4 };
    mongreldb_cell_input_array update_input = { .data = &update_cell, .len = 1 };
    CHECK(mongreldb_txn_upsert(forbidden_update, "docs", &bob_input, &update_input));
    uint64_t forbidden_epoch = 0;
    assert(mongreldb_txn_commit(forbidden_update, &forbidden_epoch) == MDB_ERR_UNAUTHORIZED);
    mongreldb_txn_free(forbidden_update);
    assert(put_secure_row(alice_table, 3, "bob", "forbidden", bob_embedding, NULL) ==
        MDB_ERR_UNAUTHORIZED);
    CHECK(put_secure_row(alice_table, 3, "alice", "allowed", alice_embedding, NULL));
    mongreldb_table_free(alice_table);
    mongreldb_database_free(alice);

    admin = mongreldb_open_with_credentials(dir, "admin", "admin-pw");
    assert(admin);
    admin_table = mongreldb_database_table(admin, "docs");
    assert(admin_table);
    result = ann_query(admin_table, bob_embedding);
    assert(result && mongreldb_result_count(result) == 2);
    mongreldb_result_free(result);

    CHECK(mongreldb_revoke_role(admin, "alice", "reader"));
    mongreldb_table_free(admin_table);
    mongreldb_database_free(admin);

    alice = mongreldb_open_with_credentials(dir, "alice", "alice-pw");
    assert(alice);
    alice_table = mongreldb_database_table(alice, "docs");
    assert(alice_table);
    result = ann_query(alice_table, bob_embedding);
    assert(result == NULL);
    assert(mongreldb_last_error_code() == MDB_ERR_UNAUTHORIZED);
    assert(put_secure_row(alice_table, 4, "alice", "revoked", alice_embedding, NULL) ==
        MDB_ERR_UNAUTHORIZED);

    mongreldb_table_free(alice_table);
    mongreldb_database_free(alice);
}

int main(void) {
    char *build_info = mongreldb_build_info();
    assert(build_info != NULL);
    /* Version is checked against CARGO_PKG_VERSION of the linked library
     * after bump-version; print the payload so CI mismatches are obvious. */
    if (strstr(build_info, "\"engine_version\":\"0.72.0\"") == NULL ||
        strstr(build_info, "\"query_version\":\"0.72.0\"") == NULL) {
        fprintf(stderr, "unexpected mongreldb_build_info: %s\n", build_info);
        mongreldb_free_string(build_info);
        return 1;
    }
    mongreldb_free_string(build_info);

    /* ── Database lifecycle ──────────────────────────────────────────── */
    mongreldb_database_t *db = create_test_db();
    printf("1. database created\n");

    /* ── Schema + table ──────────────────────────────────────────────── */
    make_simple_table(db, "items");
    printf("2. table created\n");
    test_invalid_discriminants(db);
    printf("2a. invalid discriminants rejected\n");

    /* ── Table put ───────────────────────────────────────────────────── */
    mongreldb_table_t *table = mongreldb_database_table(db, "items");
    assert(table);

    mongreldb_cell_input cells[2] = {0};
    cells[0].column_id = 1;
    cells[0].value.tag = MDB_VALUE_INT64;
    cells[0].value.v.i64 = 42;

    cells[1].column_id = 2;
    cells[1].value.tag = MDB_VALUE_BYTES;
    cells[1].value.v.bytes.data = (const uint8_t *)"hello";
    cells[1].value.v.bytes.len = 5;

    mongreldb_cell_input_array cell_arr = {
        .data = cells, .len = 2,
    };

    uint64_t row_id;
    CHECK(mongreldb_table_put(table, &cell_arr, &row_id));
    assert(row_id != 42);
    cells[0].value.v.i64 = 43;
    cells[1].value.v.bytes.data = (const uint8_t *)"world";
    uint64_t second_row_id;
    CHECK(mongreldb_table_put(table, &cell_arr, &second_row_id));
    assert(second_row_id != row_id);
    printf("3. put row (id=42, name=hello)\n");

    /* ── Count ───────────────────────────────────────────────────────── */
    uint64_t count;
    CHECK(mongreldb_table_count(table, &count));
    assert(count == 2);
    printf("4. count = %llu\n", (unsigned long long)count);

    /* ── Query ───────────────────────────────────────────────────────── */
    mongreldb_query_t *query = mongreldb_query_begin();
    mongreldb_result_t *result = mongreldb_table_query(table, query);
    assert(result);

    size_t n = mongreldb_result_count(result);
    assert(n == 2);
    printf("5. query returned %zu rows\n", n);

    /* Read the row (out-parameter pattern) */
    mongreldb_row row;
    CHECK(mongreldb_result_row(result, 0, &row));
    assert(row.row_id == row_id);
    assert(mongreldb_row_cell_count(&row) >= 1);

    mongreldb_cell c0 = {0};
    CHECK(mongreldb_row_cell(&row, 0, &c0));
    printf("6. row 0: col_id=%u, tag=%d, i64=%lld\n", c0.column_id, c0.value.tag, (long long)c0.value.v.i64);

    mongreldb_result_free(result);
    mongreldb_query_free(query);
    CHECK(mongreldb_table_delete(table, row_id));
    CHECK(mongreldb_table_count(table, &count));
    assert(count == 1);
    mongreldb_table_free(table);

    /* ── Transaction ─────────────────────────────────────────────────── */
    mongreldb_transaction_t *txn = mongreldb_begin(db);
    assert(txn);

    for (int64_t i = 100; i < 103; i++) {
        mongreldb_cell_input tcells_buf[2] = {0};
        tcells_buf[0].column_id = 1;
        tcells_buf[0].value.tag = MDB_VALUE_INT64;
        tcells_buf[0].value.v.i64 = i;

        tcells_buf[1].column_id = 2;
        tcells_buf[1].value.tag = MDB_VALUE_BYTES;
        tcells_buf[1].value.v.bytes.data = (const uint8_t *)"row";
        tcells_buf[1].value.v.bytes.len = 3;

        mongreldb_cell_input_array tcells = { .data = tcells_buf, .len = 2 };
        CHECK(mongreldb_txn_put(txn, "items", &tcells));
    }

    uint64_t epoch;
    CHECK(mongreldb_txn_commit(txn, &epoch));
    mongreldb_txn_free(txn);
    printf("7. transaction committed 3 rows (epoch=%llu)\n", (unsigned long long)epoch);

    /* Verify count */
    table = mongreldb_database_table(db, "items");
    CHECK(mongreldb_table_count(table, &count));
    assert(count == 4);
    printf("8. count after txn = %llu\n", (unsigned long long)count);
    mongreldb_table_free(table);

    /* ── Auth ────────────────────────────────────────────────────────── */
    CHECK(mongreldb_create_user(db, "alice", "s3cret"));
    printf("9. user created\n");

    uint8_t ok;
    CHECK(mongreldb_verify_user(db, "alice", "s3cret", &ok));
    assert(ok == 1);
    printf("10. user verified\n");

    CHECK(mongreldb_verify_user(db, "alice", "wrong", &ok));
    assert(ok == 0);
    printf("11. wrong password rejected\n");

    /* ── SQL execution ──────────────────────────────────────────────── */

    /* Create a table via SQL DDL. DDL produces no result rows (empty IPC). */
    uint8_t *sql_buf = NULL;
    size_t sql_len = 0;
    CHECK(mongreldb_database_sql(db,
        "CREATE TABLE sql_items (id INT64 PRIMARY KEY, label VARCHAR, price FLOAT64)",
        &sql_buf, &sql_len));
    assert(sql_len == 0);
    mongreldb_free_sql_result(sql_buf, sql_len);
    printf("12. SQL CREATE TABLE\n");

    /* Insert rows via SQL DML. Also produces no result rows. */
    CHECK(mongreldb_database_sql(db,
        "INSERT INTO sql_items (id, label, price) VALUES (1, 'widget', 9.99)",
        &sql_buf, &sql_len));
    assert(sql_len == 0);
    mongreldb_free_sql_result(sql_buf, sql_len);

    CHECK(mongreldb_database_sql(db,
        "INSERT INTO sql_items (id, label, price) VALUES (2, 'gadget', 19.99)",
        &sql_buf, &sql_len));
    assert(sql_len == 0);
    mongreldb_free_sql_result(sql_buf, sql_len);
    printf("13. SQL INSERT 2 rows\n");

    /* SELECT returns Arrow IPC file bytes (starts with "ARROW1" magic). */
    CHECK(mongreldb_database_sql(db,
        "SELECT id, label, price FROM sql_items ORDER BY id",
        &sql_buf, &sql_len));
    assert(sql_len >= 6);
    assert(memcmp(sql_buf, "ARROW1", 6) == 0);
    mongreldb_free_sql_result(sql_buf, sql_len);
    printf("14. SQL SELECT returned %zu bytes of Arrow IPC\n", sql_len);

    /* SQL error: querying a nonexistent table should fail with a message. */
    int32_t sql_rc = mongreldb_database_sql(db,
        "SELECT * FROM no_such_table", &sql_buf, &sql_len);
    assert(sql_rc < 0);
    assert(strlen(mongreldb_last_error()) > 0);
    mongreldb_free_sql_result(sql_buf, sql_len);
    printf("15. SQL error handled correctly\n");

    /* ── Migration planning ─────────────────────────────────────────── */

    /* Compute checksum for a single create_table migration. */
    const char *ops_json = "[{\"create_table\":{\"name\":\"users\"}}]";
    const char *checksum = NULL;
    CHECK(mongreldb_migration_checksum_json(1, "initial", ops_json, &checksum));
    assert(checksum != NULL);
    assert(strlen(checksum) == 64); /* SHA-256 hex */
    mongreldb_free_migrate_string((char *)checksum);
    printf("16. migration checksum computed\n");

    /* Plan: no applied → all desired are pending. */
    const char *applied = "[]";
    const char *desired =
        "[{\"version\":1,\"name\":\"initial\",\"ops\":[{\"create_table\":{\"name\":\"users\"}}]},"
        "{\"version\":2,\"name\":\"add_idx\",\"ops\":[{\"add_index\":{\"table\":\"users\",\"index\":\"idx\"}}]}]";
    const char *plan_json = NULL;
    CHECK(mongreldb_plan_migrations_json(applied, desired, &plan_json));
    assert(plan_json != NULL);
    assert(strstr(plan_json, "\"version\":1") != NULL);
    assert(strstr(plan_json, "\"version\":2") != NULL);
    mongreldb_free_migrate_string((char *)plan_json);
    printf("17. migration plan: both pending\n");

    /* Plan: version 1 applied → only version 2 pending. */
    applied = "[{\"version\":1,\"name\":\"initial\",\"ops\":[]}]";
    CHECK(mongreldb_plan_migrations_json(applied, desired, &plan_json));
    assert(strstr(plan_json, "\"version\":1") == NULL);
    assert(strstr(plan_json, "\"version\":2") != NULL);
    mongreldb_free_migrate_string((char *)plan_json);
    printf("18. migration plan: only v2 pending\n");

    /* ── Cleanup + RowId reopen identity ────────────────────────────── */
    mongreldb_database_free(db);
    db = mongreldb_open(test_db_dir);
    assert(db);
    table = mongreldb_database_table(db, "items");
    assert(table);
    query = mongreldb_query_begin();
    result = mongreldb_table_query(table, query);
    assert(result);
    int found_second = 0;
    for (size_t i = 0; i < mongreldb_result_count(result); i++) {
        mongreldb_row reopened_row = {0};
        CHECK(mongreldb_result_row(result, i, &reopened_row));
        assert(reopened_row.row_id != row_id);
        found_second |= reopened_row.row_id == second_row_id;
    }
    assert(found_second);
    mongreldb_result_free(result);
    mongreldb_query_free(query);
    mongreldb_table_free(table);
    mongreldb_database_free(db);
    test_authenticated_native_reads();
    printf("19. authenticated native reads enforced\n");

    /* ── 20. v0.68.0 checkpoint, gc, retention, flush, txn_put_batch,
     *        bulk_load, and sparse_encode_text_v1 ───────────────────────── */
    {
        char dir[512];
        assert(make_temp_dir(dir, sizeof(dir), "mdb_c_v68") == 0);
        mongreldb_database_t *vdb = mongreldb_create(dir);
        assert(vdb != NULL);

        /* Encode sparse text natively in Rust and verify non-empty bincode. */
        const char *doc1 = "Cortex_A520 fast sparse_index v1";
        const char *doc2 = "Another chunk_2 with FM_search";
        uint8_t *sp1 = NULL;
        size_t sp1_len = 0;
        CHECK(mongreldb_sparse_encode_text_v1(
            (const uint8_t *)doc1, strlen(doc1), 4096, &sp1, &sp1_len));
        assert(sp1 != NULL && sp1_len > 8);

        uint8_t *sp2 = NULL;
        size_t sp2_len = 0;
        CHECK(mongreldb_sparse_encode_text_v1(
            (const uint8_t *)doc2, strlen(doc2), 4096, &sp2, &sp2_len));
        assert(sp2 != NULL && sp2_len > 8);

        /* Schema with PK + FM text + Sparse + Dense ANN (4-dim). */
        mongreldb_schema_builder_t *sb = mongreldb_schema_begin();
        assert(sb != NULL);
        mongreldb_string_array no_enums = {0};
        mongreldb_column_def c1 = {
            .id = 1, .name = "id", .ty = MDB_TYPE_INT64,
            .flags = MDB_COL_PRIMARY_KEY, .enum_variants = no_enums,
        };
        mongreldb_column_def c2 = {
            .id = 2, .name = "text", .ty = MDB_TYPE_BYTES,
            .flags = 0, .enum_variants = no_enums,
        };
        mongreldb_column_def c3 = {
            .id = 3, .name = "sparse", .ty = MDB_TYPE_BYTES,
            .flags = 0, .enum_variants = no_enums,
        };
        mongreldb_column_def c4 = {
            .id = 4, .name = "emb", .ty = MDB_TYPE_EMBEDDING,
            .flags = 0, .embedding_dim = 4, .enum_variants = no_enums,
        };
        CHECK(mongreldb_schema_add_column(sb, &c1));
        CHECK(mongreldb_schema_add_column(sb, &c2));
        CHECK(mongreldb_schema_add_column(sb, &c3));
        CHECK(mongreldb_schema_add_column(sb, &c4));

        mongreldb_index_def idx_fm = { .name = "idx_fm", .column_id = 2, .kind = MDB_INDEX_FM };
        mongreldb_index_def idx_sp = { .name = "idx_sp", .column_id = 3, .kind = MDB_INDEX_SPARSE };
        mongreldb_index_def idx_ann = { .name = "idx_ann", .column_id = 4, .kind = MDB_INDEX_ANN };
        mongreldb_index_options_v1 ann_opts = {
            .struct_size = sizeof(mongreldb_index_options_v1),
            .version = 1,
            .ann_m = 8,
            .ann_ef_construction = 32,
            .ann_ef_search = 32,
            .ann_quantization = MDB_ANN_QUANTIZATION_DENSE,
        };
        CHECK(mongreldb_schema_add_index(sb, &idx_fm));
        CHECK(mongreldb_schema_add_index(sb, &idx_sp));
        CHECK(mongreldb_schema_add_index_v2(sb, &idx_ann, &ann_opts));

        mongreldb_schema_t *sch = mongreldb_schema_build(sb);
        assert(sch != NULL);
        mongreldb_schema_builder_free(sb);
        uint64_t tbl_id = 0;
        CHECK(mongreldb_create_table(vdb, "chunks", sch, &tbl_id));

        mongreldb_table_t *vt = mongreldb_database_table(vdb, "chunks");
        assert(vt != NULL);

        float e1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float e2[4] = {0.0f, 1.0f, 0.0f, 0.0f};
        mongreldb_cell_input r1[4] = {
            { .column_id = 1, .value = { .tag = MDB_VALUE_INT64, .v = { .i64 = 101 } } },
            { .column_id = 2, .value = { .tag = MDB_VALUE_BYTES, .v = { .bytes = { (const uint8_t *)doc1, strlen(doc1) } } } },
            { .column_id = 3, .value = { .tag = MDB_VALUE_BYTES, .v = { .bytes = { sp1, sp1_len } } } },
            { .column_id = 4, .value = { .tag = MDB_VALUE_EMBEDDING, .v = { .embedding = { e1, 4 } } } },
        };
        mongreldb_cell_input_array bulk_rows_arr[1] = { { .data = r1, .len = 4 } };
        mongreldb_row_input_array bulk_batch = { .data = bulk_rows_arr, .len = 1 };
        CHECK(mongreldb_table_bulk_load(vt, &bulk_batch));

        mongreldb_cell_input r2[4] = {
            { .column_id = 1, .value = { .tag = MDB_VALUE_INT64, .v = { .i64 = 102 } } },
            { .column_id = 2, .value = { .tag = MDB_VALUE_BYTES, .v = { .bytes = { (const uint8_t *)doc2, strlen(doc2) } } } },
            { .column_id = 3, .value = { .tag = MDB_VALUE_BYTES, .v = { .bytes = { sp2, sp2_len } } } },
            { .column_id = 4, .value = { .tag = MDB_VALUE_EMBEDDING, .v = { .embedding = { e2, 4 } } } },
        };
        mongreldb_cell_input_array txn_rows_arr[1] = { { .data = r2, .len = 4 } };
        mongreldb_row_input_array txn_batch = { .data = txn_rows_arr, .len = 1 };
        mongreldb_transaction_t *vtx = mongreldb_begin(vdb);
        assert(vtx != NULL);
        CHECK(mongreldb_txn_put_batch(vtx, "chunks", &txn_batch));
        uint64_t vepoch = 0;
        CHECK(mongreldb_txn_commit(vtx, &vepoch));
        assert(vepoch > 0);
        mongreldb_txn_free(vtx);

        CHECK(mongreldb_table_flush_ex(vt, MDB_COMPRESSION_LZ4, 0));
        /* Non-Zstd modes ignore extreme zstd_level values cleanly. */
        CHECK(mongreldb_table_flush_ex(vt, MDB_COMPRESSION_PLAIN, INT32_MIN));
        CHECK(mongreldb_table_flush_ex(vt, MDB_COMPRESSION_DEFAULT, INT32_MAX));
        /* Null handle and extreme-integer validation checks. */
        assert(mongreldb_table_flush_ex(NULL, MDB_COMPRESSION_PLAIN, 0) == MDB_ERR_INVALID_ARGUMENT);
        assert(mongreldb_database_checkpoint_ex(NULL, MDB_COMPRESSION_PLAIN, 0) == MDB_ERR_INVALID_ARGUMENT);
        expect_invalid(
            mongreldb_table_flush_ex(vt, 99, 0),
            "unknown compression mode 99");
        expect_invalid(
            mongreldb_table_flush_ex(vt, UINT32_MAX, 0),
            "unknown compression mode 4294967295");
        expect_invalid(
            mongreldb_table_flush_ex(vt, MDB_COMPRESSION_ZSTD, 0),
            "invalid argument: zstd compression level 0 out of supported range 1..=22");
        expect_invalid(
            mongreldb_table_flush_ex(vt, MDB_COMPRESSION_ZSTD, INT32_MIN),
            "invalid argument: zstd compression level -2147483648 out of supported range 1..=22");
        expect_invalid(
            mongreldb_table_flush_ex(vt, MDB_COMPRESSION_ZSTD, 23),
            "invalid argument: zstd compression level 23 out of supported range 1..=22");
        CHECK(mongreldb_database_set_history_retention_epochs(vdb, 0));
        CHECK(mongreldb_database_gc(vdb));
        CHECK(mongreldb_database_checkpoint_ex(vdb, MDB_COMPRESSION_ZSTD, 1));
        CHECK(mongreldb_database_checkpoint_ex(vdb, MDB_COMPRESSION_ZSTD, 22));
        CHECK(mongreldb_database_checkpoint_ex(vdb, MDB_COMPRESSION_PLAIN, INT32_MAX));
        expect_invalid(
            mongreldb_database_checkpoint_ex(vdb, UINT32_MAX, 0),
            "unknown compression mode 4294967295");
        expect_invalid(
            mongreldb_database_checkpoint_ex(vdb, MDB_COMPRESSION_ZSTD, 99),
            "invalid argument: zstd compression level 99 out of supported range 1..=22");
        expect_invalid(
            mongreldb_database_checkpoint_ex(vdb, MDB_COMPRESSION_ZSTD, INT32_MAX),
            "invalid argument: zstd compression level 2147483647 out of supported range 1..=22");
        CHECK(mongreldb_database_checkpoint(vdb));

        uint64_t cnt = 0;
        CHECK(mongreldb_table_count(vt, &cnt));
        assert(cnt == 2);

        mongreldb_free_bytes(sp1, sp1_len);
        mongreldb_free_bytes(sp2, sp2_len);
        mongreldb_free_bytes(NULL, 0);
        mongreldb_table_free(vt);
        mongreldb_database_free(vdb);

        /* Reopen and verify count + FM query after checkpoint. */
        vdb = mongreldb_open(dir);
        assert(vdb != NULL);
        vt = mongreldb_database_table(vdb, "chunks");
        assert(vt != NULL);
        CHECK(mongreldb_table_count(vt, &cnt));
        assert(cnt == 2);
        mongreldb_query_t *vq = mongreldb_query_begin();
        mongreldb_condition vcond = {0};
        vcond.kind = MDB_COND_FM_CONTAINS;
        vcond.column_id = 2;
        vcond.bytes.data = (const uint8_t *)"Cortex_A520";
        vcond.bytes.len = strlen("Cortex_A520");
        CHECK(mongreldb_query_add(vq, &vcond));
        mongreldb_query_t *vq_built = mongreldb_query_build(vq);
        mongreldb_result_t *vres = mongreldb_table_query(vt, vq_built);
        assert(vres != NULL);
        assert(mongreldb_result_count(vres) == 1);
        mongreldb_result_free(vres);
        mongreldb_query_free(vq_built);
        mongreldb_table_free(vt);
        mongreldb_database_free(vdb);
        remove_tree(dir);
    }
    printf("20. checkpoint, gc, retention, flush, txn_put_batch, bulk_load, sparse_encode_text_v1\n");

    /* 21. In-engine BM25 index (v4 options) + versioned v2 BM25 hybrid search. */
    {
        char dir[512];
        assert(make_temp_dir(dir, sizeof(dir), "mongreldb_c_bm25") == 0);

        mongreldb_database_t *bdb = mongreldb_create(dir);
        assert(bdb != NULL);

        mongreldb_schema_builder_t *bsb = mongreldb_schema_begin();
        mongreldb_column_def c_id = {
            .id = 1, .name = "id", .ty = MDB_TYPE_INT64, .flags = MDB_COL_PRIMARY_KEY
        };
        mongreldb_column_def c_title = {
            .id = 2, .name = "title", .ty = MDB_TYPE_BYTES, .flags = 0
        };
        mongreldb_column_def c_body = {
            .id = 3, .name = "body", .ty = MDB_TYPE_BYTES, .flags = 0
        };
        CHECK(mongreldb_schema_add_column(bsb, &c_id));
        CHECK(mongreldb_schema_add_column(bsb, &c_title));
        CHECK(mongreldb_schema_add_column(bsb, &c_body));

        mongreldb_index_def idx_title = {
            .name = "docs_title_bm25", .column_id = 2, .kind = MDB_INDEX_BM25
        };
        mongreldb_index_def idx_body = {
            .name = "docs_body_bm25", .column_id = 3, .kind = MDB_INDEX_BM25
        };
        mongreldb_index_options_v3 opts = {0};
        opts.struct_size = sizeof(opts);
        opts.version = 3;
        opts.bm25_has_k1 = 1;
        opts.bm25_k1 = 1.5f;
        opts.bm25_has_b = 1;
        opts.bm25_b = 0.6f;
        opts.bm25_has_lowercase = 1;
        opts.bm25_lowercase = 0;
        opts.bm25_has_stemming = 1;
        opts.bm25_stemming = 1;
        CHECK(mongreldb_schema_add_index_v4(bsb, &idx_title, &opts));
        CHECK(mongreldb_schema_add_index_v4(bsb, &idx_body, &opts));

        mongreldb_schema_t *bsch = mongreldb_schema_build(bsb);
        assert(bsch != NULL);
        mongreldb_schema_builder_free(bsb);
        uint64_t bm25_tid = 0;
        CHECK(mongreldb_create_table(bdb, "docs", bsch, &bm25_tid));

        mongreldb_table_t *bt = mongreldb_database_table(bdb, "docs");
        assert(bt != NULL);

        const char *titles[3] = {
            "Portfolio Report",
            "Daily Notes",
            "Travel Guide"
        };
        const char *bodies[3] = {
            "Portfolio losses after earnings",
            "portfolio gains in lowercase and Portfolio update",
            "sunny weather and travel plans"
        };
        for (int i = 0; i < 3; i++) {
            mongreldb_cell_input cells[3] = {
                { .column_id = 1, .value = { .tag = MDB_VALUE_INT64, .v.i64 = i + 1 } },
                { .column_id = 2, .value = { .tag = MDB_VALUE_BYTES, .v.bytes = {
                    .data = (const uint8_t *)titles[i], .len = strlen(titles[i])
                } } },
                { .column_id = 3, .value = { .tag = MDB_VALUE_BYTES, .v.bytes = {
                    .data = (const uint8_t *)bodies[i], .len = strlen(bodies[i])
                } } },
            };
            mongreldb_cell_input_array arr = { .data = cells, .len = 3 };
            uint64_t row_id = 0;
            CHECK(mongreldb_table_put(bt, &arr, &row_id));
        }

        /* Frozen v1 mongreldb_table_search rejects MDB_RETRIEVER_BM25 cleanly. */
        mongreldb_retriever v1_ret = {0};
        v1_ret.kind = MDB_RETRIEVER_BM25;
        v1_ret.column_id = 3;
        v1_ret.name = "bm25";
        v1_ret.weight = 1.0;
        v1_ret.k = 2;
        mongreldb_search_request v1_req = {0};
        v1_req.retrievers.data = &v1_ret;
        v1_req.retrievers.len = 1;
        v1_req.fusion.kind = MDB_FUSION_RECIPROCAL_RANK;
        v1_req.fusion.reciprocal_rank_constant = 60;
        v1_req.limit = 2;
        assert(mongreldb_table_search(bt, &v1_req) == NULL);

        /* Versioned v2 multi-retriever array exercises element stride across both entries. */
        mongreldb_retriever_v2 rets[2] = {0};
        rets[0].struct_size = sizeof(rets[0]);
        rets[0].version = 2;
        rets[0].kind = MDB_RETRIEVER_BM25;
        rets[0].column_id = 2;
        rets[0].name = "title_bm25";
        rets[0].weight = 1.0;
        rets[0].k = 3;
        rets[0].bm25_query = "Portfolio";

        rets[1].struct_size = sizeof(rets[1]);
        rets[1].version = 2;
        rets[1].kind = MDB_RETRIEVER_BM25;
        rets[1].column_id = 3;
        rets[1].name = "body_bm25";
        rets[1].weight = 1.0;
        rets[1].k = 3;
        rets[1].bm25_query = "Portfolio";

        mongreldb_search_request_v2 req = {0};
        req.struct_size = sizeof(req);
        req.version = 2;
        req.retrievers.data = rets;
        req.retrievers.len = 2;
        req.fusion.kind = MDB_FUSION_RECIPROCAL_RANK;
        req.fusion.reciprocal_rank_constant = 60;
        req.limit = 3;

        mongreldb_result_t *res = mongreldb_table_search_v2(bt, &req);
        assert(res != NULL);
        assert(mongreldb_result_count(res) == 2);
        mongreldb_row hit_row = {0};
        CHECK(mongreldb_result_row(res, 0, &hit_row));
        mongreldb_cell id_cell = {0};
        CHECK(mongreldb_row_cell(&hit_row, 0, &id_cell));
        assert(id_cell.value.tag == MDB_VALUE_INT64);
        /* Row 1 matches both title and body, so it must rank strictly ahead of row 2. */
        assert(id_cell.value.v.i64 == 1);
        mongreldb_result_free(res);

        mongreldb_table_free(bt);
        mongreldb_database_free(bdb);
        remove_tree(dir);
    }
    printf("21. BM25 index (v4 options) + mongreldb_table_search_v2 multi-retriever BM25\n");
    printf("\nAll C smoke tests passed!\n");
    return 0;
}
