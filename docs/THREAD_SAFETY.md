# Proxicord Thread-Safety Guarantees

These statements come from the current source and the tests listed below.
Successful concurrent execution alone is not treated as proof of data-race
freedom.

## Rust API (`ProxicordEngine`)

- **Shared state:** active index, shadow buffer, and tombstones live behind
  `RwLock<IndexManagerImpl>`. Observability counters use mutexes; the query id
  is an atomic; routing failure state uses atomics.
- **Concurrent searches:** supported. `search`, `search_path`, and
  `exact_search` take a read lock. Per-query candidate buffers and result
  vectors are owned by the call. Search does not mutate the index.
- **Search + mutation:** supported on one engine only by serialization.
  `build`, `add_vectors`, `add_vectors_with_ids`, `remove_vectors`,
  `merge_shadow`, and `load_index` take the write lock. They cannot run in
  parallel with a search on the same engine.
- **Separate engines:** independent. They share no index state.
- **Configuration:** fixed at construction (`ProxicordEngine::new`). Changing
  `config` requires exclusive ownership of the engine value.
- **Index drop:** dropping the engine while another thread searches is not
  possible through safe Rust references; it requires unsafe code.
- **Result ownership:** each call returns owned `SearchResult`/`Vec` values.
- **Index cache:** `IvfIndex` contains `OnceLock` and `Mutex` caches for
  derived values. These are internal synchronization; they do not expose
  mutable index state.

## C ABI (`src/ffi.rs`, `include/proxicord.h`)

- **Concurrent searches:** one handle may be shared by reader threads. The
  search entry points take an immutable borrow of the handle and use
  per-call buffers.
- **Close:** `proxicord_close` / `proxicord_close_verified` free the handle.
  The caller must ensure no search is in flight and must close at most once.
  There is no reference count. Close during search is **unsupported** and is
  a caller use-after-free hazard.
- **Search after close:** unsupported; the handle is dangling.
- **Independent handles:** supported; each owns its index.
- **Panic containment:** Phase 07 wraps open, search, close, and the verified
  lane in `catch_unwind` so a Rust panic does not unwind into C. This does not
  make invalid pointers or use-after-close safe.
- **Caller obligations:** valid NUL-terminated path; `query` readable for
  `dim` floats; `out_ids`/`out_dists` writable for `k` slots on success;
  matching `dim`; `k > 0`.

## Python (`proxicord-pip`)

- The binding uses `ctypes` to call the native ABI. Python's GIL serializes
  ordinary Python calls, but the native search releases no lock and the
  binding has no handle lock.
- One wrapper owns one native handle. `close()` is idempotent for that wrapper
  and sets `_handle` to `None`; `search()` after close raises
  `ProxicordSearchError(-1)`.
- Sharing one wrapper across Python threads is **UNVERIFIED** as a
  thread-safety guarantee. Use one wrapper per thread, or external locking.
- Close while another thread is inside `search` is unsupported; the wrapper
  does not wait for in-flight calls.

## Node.js (`proxicord-npm`)

- The binding calls the native ABI synchronously through `koffi` on the
  JavaScript thread. JavaScript's single-threaded event loop serializes calls
  on one handle.
- `close()` frees the handle and sets `_handle` to `null`; later `search()`
  throws `ProxicordSearchError(-1)`. `close()` is idempotent for the wrapper.
- Sharing one native handle across `worker_threads` is **UNVERIFIED** and not
  supported by the wrapper.
- WASM lifecycle is not verified in Phase 07.

## Not Claimed

- No data-race freedom claim is made for unsafe user code that sends raw
  handles across threads or closes a handle during a search.
- No deadlock-freedom proof is claimed for the whole crate. The tested paths
  use a single index lock and per-call state. Existing stress tests and the
  Phase 07 concurrency test completed without deadlock.
- Miri was used only on selected safe modules (see
  `docs/RELIABILITY_TESTING.md`); it does not execute SIMD, mmap, sockets, or
  the full FFI surface.

## Evidence

- `tests/reliability_concurrency.rs`: 8 threads x 50 searches on one shared
  engine, plus two independent engines.
- `tests/stress_concurrency.rs`, `tests/stress_suite.rs` existing concurrency
  tests.
- `tests/ffi_smoke.rs`, `tests/reliability_ffi.rs`.
- `artifacts/production-reliability/test-results/`.
