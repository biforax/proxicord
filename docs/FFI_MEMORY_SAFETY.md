# Proxicord FFI Memory Safety and Ownership

This document covers the seven exported C functions in `src/ffi.rs` and
`include/proxicord.h`. The ABI is unchanged in Phase 07.

## 1. Exported Functions

| Function | Purpose | Returns |
|---|---|---|
| `proxicord_open` | Legacy load | Owned handle or `NULL` |
| `proxicord_search` | One query, legacy lane | Result count, or `-1`/`-2`/`-3`/`-4` |
| `proxicord_close` | Free legacy handle | void |
| `proxicord_open_verified` | 12-check verified load | Owned handle or `NULL` |
| `proxicord_search_verified` | One query, verified lane | Result count, or negative code |
| `proxicord_close_verified` | Free verified handle | void |
| `proxicord_cli_run` | Run CLI in process | Exit code (`0`, `1`, `130`, `101`, `-1`, `-2`) |

## 2. Allocation and Ownership

| Resource | Allocated by | Freed by | Notes |
|---|---|---|---|
| Handle | Rust `Box::into_raw` in `proxicord_open*` | Caller calls matching `proxicord_close*` | Never free with `free()`; never call `drop` from another language. |
| Path string | Caller | Caller | Borrowed for the open call only; must be NUL-terminated UTF-8. Rust copies it with `to_string_lossy`. |
| Query buffer | Caller (`const float *`) | Caller | Borrowed for the search call only; must contain `dim` readable f32 values. Rust does not retain it. |
| Output ids/distances | Caller | Caller | Rust writes at most `min(k, n)` entries; caller must provide capacity for `k` entries. |
| CLI argv | Caller | Caller | Borrowed for the call; Rust copies each string. Strings are never freed or retained. |
| Error text | Not exposed by the ABI | — | The ABI returns NULL/negative codes; use the Rust API for named errors. |

The Rust side never calls `free()` on caller memory. The caller must not call
`proxicord_close*` on memory not returned by the matching open function.

## 3. Pointer and Capacity Contract

The ABI performs these defensive checks:

- Null handle, query, `out_ids`, or `out_dists` returns `-1`.
- `k <= 0` returns `-4`.
- `dim` is converted from `i32` after a `max(0)` clamp and compared with the
  loaded index dimension; mismatch returns `-2`.
- Negative `argc`, null `argv` with `argc > 0`, a null entry, or invalid UTF-8
  returns `-1` / `-2` from `proxicord_cli_run`.
- A load failure returns `NULL`; no partially initialized handle is returned.
- A Rust panic in open, search, close, or the verified lane is caught at the
  ABI boundary in Phase 07 and mapped to `NULL` or `-3`/`-1`. A panic in
  `proxicord_cli_run` is mapped to `101`.

The ABI **cannot** validate arbitrary non-null pointers, dangling pointers,
buffer alignment, or actual buffer capacity. These are caller obligations:

1. `path` is a valid NUL-terminated string.
2. `argv` entries are valid NUL-terminated UTF-8 strings.
3. `query` points at `dim` readable floats.
4. `out_ids` and `out_dists` point at at least `k` writable slots when the
   call can succeed.
5. The handle is live and no close is concurrent with a search.
6. A handle is closed once, with the matching close function.

Passing an invalid non-null pointer or a closed handle is undefined behavior;
no C ABI can safely reject every such pointer.

## 4. Integer and Capacity Limits

- `dim` and `k` are `i32` on the ABI. Values larger than `i32::MAX` cannot be
  expressed. `dim` is checked against the index dimension; `k` is converted
  to `usize` only after `k > 0`.
- `out_ids` is `uint32_t`; `out_dists` is `float` (squared L2).
- `proxicord_cli_run` uses `const uint8_t *const *argv` so the signature is
  stable across platforms where C `char` is signed or unsigned.

## 5. Thread and Close Rules

- One handle may be shared by reader threads for concurrent searches.
- Close during a search is unsupported. There is no refcount and no close
  wait. The caller must join readers before close.
- Search after close is unsupported.
- The ABI does not retain pointers after a call returns.

## 6. Verification Performed

- `tests/ffi_smoke.rs` loads the real shared library, opens a saved index,
  searches, checks exact self-hit, and closes.
- `tests/reliability_ffi.rs` checks valid open/search/close, null arguments,
  dimension mismatch, `k <= 0`, malformed file, verified-lane refusal, and
  null close.
- The dynamic-library test requires `cargo build --release --lib` first.
- Deliberate invalid-pointer and use-after-close tests were **NOT RUN**: they
  trigger undefined behavior and must not run in the normal test process.
- AddressSanitizer/Valgrind were not available on this Windows host; see
  `docs/RELIABILITY_TESTING.md`.
