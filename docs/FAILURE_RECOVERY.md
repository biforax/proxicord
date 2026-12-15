# Proxicord Failure Recovery

This document states what the current code does after supported failures. It
does not claim transactions, crash consistency, or automatic recovery.

## 1. Load Failures

| Failure | Behavior | Evidence |
|---|---|---|
| Missing index file | Named `StorageError::Io`; legacy open returns `NULL`; no handle. | `storage::load_index`, `reliability_ffi` |
| Bad magic / truncated header | `StorageError::Corrupt("bad magic")`. | `reliability_malformed_index` |
| Unsupported version | `StorageError::BadVersion(v)`. | `reliability_malformed_index` |
| Checksum mismatch | `StorageError::Corrupt("checksum mismatch ...")` before payload parse. | `reliability_malformed_index` |
| Truncated or malformed payload | Named `IndexError::InvalidConfig`; parser never returns a partially built index. | `reliability_malformed_index`, `failure_modes` |
| Forged huge counts | Refused by checked arithmetic or payload-bound checks before allocation. | `reliability_malformed_index` |
| Missing `.calib` sidecar | Verified lane refuses at `magic`; legacy lane still loads the parseable index. | `failure_modes`, `reliability_ffi` |
| Failed verification check | `VerifyError::Failed { check, detail }`; no `Index<Verified>` returned. | `load.rs`, `failure_modes` |
| Wrong artifact / geometry / header hash | Refused at the named check. | `failure_modes` |

A failed load does not replace an existing valid index in
`ProxicordEngine::load_index`; the error is returned before the active index is
swapped. Failed opens return no handle.

## 2. Query Failures

- Empty or wrong-dimension queries return a named error; no panic.
- NaN, +Inf, and -Inf queries return a named error on both API and execution
  paths.
- `k = 0` returns an empty answer; negative `k` through bindings returns
  `-4` or raises a binding error.
- A failed query does not mutate index state. Per-query buffers are local.
- `proxicord_search*` returns `-3` for an internal search error; no output is
  promised as valid in that case.

## 3. Mutation Failures

- `add_vectors` / `add_vectors_with_ids` validate all vectors and IDs before
  pushing shadow entries. A failed call leaves the shadow length unchanged
  (tested in `reliability_invalid_input`).
- `remove_vectors` records tombstones. Removing an unknown ID is a no-op for
  that ID; it does not remove a different vector.
- Mutations are in memory. They become durable only after a successful
  `save_index` (plus `save_tombstones` where the caller uses the lower-level
  path).
- Shadow and tombstone state is not transactional across a crash. There is no
  write-ahead log and no recovery replay.

## 4. Save Semantics

`StorageEngine::write_atomic` writes the complete bytes to a sibling file
named `<name>.tmp-<pid>`, then renames it over the target. On rename failure
it removes the temporary file and returns the error.

What this gives:

- A failed write does not leave a half-written target file at the final path
  in the normal rename-failure case.
- A crash before rename leaves a temporary file; it is not cleaned up on the
  next start automatically.

What this does **not** give:

- No `fsync` of the file or directory. Sudden power loss can lose data that
  the OS has not flushed.
- No backup of the previous target; a successful rename replaces it.
- No multi-file transaction across `.index`, `.rerank`, `.tomb`, and `.calib`.
  A crash between files can leave a mismatched set; verified loading will
  refuse a mismatched `.calib`/index pair.
- No automatic repair or rollback.

Callers that need durable replacement should keep a backup copy, flush with
OS tools, and verify the saved set before switching traffic.

## 5. Dataset / Benchmark Failures

- Missing or malformed dataset files are named refusals in validation stages.
- A run directory deleted during a pipeline run is handled without a panic in
  the normal path, but the summary stage list can be short; see the known
  test failure recorded in the Phase 07 report.
- Interrupted downloads use a staging directory; the phase report records
  which failure cases were exercised and which were not.

## 6. Recovery Matrix

| Scenario | Recover by retry? | Automatic recovery? |
|---|---|---|
| Missing file / bad path | Yes, after fixing path | No |
| Corrupt index | Reload a valid artifact | No |
| Failed verified check | Fix artifact or sidecar | No |
| Failed query | Reissue a valid query | Not applicable |
| Failed add/remove call | Fix input and retry | No partial apply for validation failure |
| Failed save (rename error) | Retry save | Temp file removed on rename error |
| Process crash mid-save | Restore from backup | **Not supported** |
| Crash after mutation before save | Reapply mutation after reload | **Not supported** |

## 7. Not Claimed

No ACID transaction, no crash consistency, no durable persistence guarantee,
no automatic compaction, and no upsert are claimed.
