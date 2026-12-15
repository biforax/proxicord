# Proxicord — Cross-Language Feature Matrix

This table lists every developer-facing capability and where it is exposed.
Source of truth: the actual bindings in `C:/proxicord-packages` and the
Rust API in `src/api/mod.rs`.

Legend: Y = exposed and verified, N = not exposed, P = partial.

| Capability | Rust | Python | Node.js | C ABI | WASM | Status |
|---|---|---|---|---|---|---|
| Open index (legacy lane) | Y (load_index) | Y (open) | Y (open) | Y (proxicord_open) | Y (openWasm) | PUBLIC STABLE |
| Open index (verified lane) | Y (load::load_verified) | Y (open_verified) | Y (openVerified) | Y (proxicord_open_verified) | N | PUBLIC STABLE |
| Single-vector search | Y (search) | Y (search) | Y (search) | Y (proxicord_search*) | Y (search) | PUBLIC STABLE |
| Batch search | N (caller loop) | Y (search_batch, sequential) | Y (searchBatch, sequential) | N | Y (searchBatch) | PUBLIC STABLE (binding-level) |
| Text search (embed + search) | Y (search_text via CLI) | Y (search_text) | Y (searchText) | N (CLI only) | Y | PUBLIC STABLE (needs embedder) |
| Index construction (build) | Y (build, build_with_ids) | N | N | N | N | Rust only |
| Save index | Y (save_index) | N | N | N | N | Rust only |
| Add vectors (shadow) | Y (add_vectors*) | N | N | N | N | Rust only |
| Remove vectors (tombstone) | Y (remove_vectors) | N | N | N | N | Rust only |
| Merge shadow | Y (merge_shadow) | N | N | N | N | Rust only |
| Exact search | Y (exact_search) | N | N | N | N | Rust only |
| Verified loading (12 checks) | Y | Y | Y | Y | N | PUBLIC STABLE |
| Resource cleanup (close) | Y (Drop) | Y (close, context manager) | Y (close) | Y (proxicord_close*) | Y (close) | PUBLIC STABLE |
| Version string | Y (version field) | Y (version()) | Y (version()) | Y (CLI --version) | N | PUBLIC STABLE |
| Stats | Y (metrics) | Y (stats()) | Y (stats()) | Y (CLI --stats) | N | PUBLIC STABLE |
| Embedded CLI | N (binary) | Y (cli_run) | Y (cliRun) | Y (proxicord_cli_run) | N | PUBLIC STABLE |
| Thread-safe shared handle | Y | N (GIL) | N (single thread) | Y (documented) | N | Rust/C only |

## Notes

- Python `search_batch` and Node `searchBatch` are sequential loops over
  single-vector search. They are not native batched retrieval.
- The C ABI exposes 7 symbols only. Build, mutation, and configuration are
  not in the ABI.
- WASM is available in the npm package (`openWasm`) and runs in browsers.
  It is not a separate published package.
- Rust `build`/`build_with_ids` require the `proxicord` crate (not the
  published cdylib). Published bindings cannot construct indexes.
- `open_verified` requires a `.calib` sidecar next to the index file.
  Without it, `open_verified` returns NULL / raises a load error.
