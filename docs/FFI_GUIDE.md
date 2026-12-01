# Proxicord C ABI & FFI Guide

Proxicord exports a minimal, dependency-free **7-function C ABI** defined in `include/proxicord.h` and implemented in `src/ffi.rs`. It supports embedding into C, C++, Python (`ctypes`), or any FFI-capable runtime.

---

## 1. Export Compile Scope (`--no-default-features`)

Shared-library distribution artifacts are compiled with the `benchmark-pipeline` Cargo feature disabled:

```bash
cargo build --release --lib --no-default-features --target <target>
```

| Included in Shared Libraries (`--no-default-features --lib`) | Excluded from Shared Libraries |
|---|---|
| `src/engines/` (IVF-PQ8, OPQ, `RerankStore`, SIMD kernels, storage) | `src/pipeline/benchmark/*` (10-stage benchmark runner) |
| `src/ffi.rs` + `include/proxicord.h` (7 exported C ABI symbols) | `src/bin/` (standalone executable `main`) |
| `src/cli/` (`proxicord_cli_run` embedded CLI) | `tests/*`, `benches/*` |
| `src/pipeline/{lane_guard,policies,cascade,gap_diagnostics,stages}.rs` | `datasets/`, `proxicord-results/` (per-machine run data) |
| `src/calibration/`, `src/load.rs`, `src/header.rs`, `src/index_state.rs` | |
| `src/utils/`, `src/runtime/`, `src/render/`, `src/report/` | |

Calling `proxicord_cli_run` with `--benchmark` in an export library build cleanly refuses with exit code `1` and `"the benchmark pipeline is not included in this library build"`.

---

## 2. C ABI Reference (`include/proxicord.h`)

### Legacy Lane (Fast Load, Default Operating Point)
```c
void *proxicord_open(const char *path);
int   proxicord_search(void *handle, const float *query, int dim, int k,
                       uint32_t *out_ids, float *out_dists);
void  proxicord_close(void *handle);
```
- `proxicord_open(path)`: Loads an index file from a UTF-8 C string path and configures `L2Config::default()` (`ExecutionPath::Balanced`). Returns `NULL` on missing file, corrupt payload, unsupported version, or non-UTF-8 path.

### Verified Lane (12-Check Provably Safe Load)
```c
void *proxicord_open_verified(const char *path);
int   proxicord_search_verified(void *handle, const float *query, int dim, int k,
                                uint32_t *out_ids, float *out_dists);
void  proxicord_close_verified(void *handle);
```
- `proxicord_open_verified(path)`: Requires a `.calib` (`PRXCAL02`) sidecar alongside the index and enforces all 12 verification checks (`magic`, `schema`, `semver`, `header_hash`, `hmac`, `index_hash`, `shape`, `geometry`, `floor_recorded`, `sample_gate`, `re_measure`, `latency_budget`). Returns `NULL` if any check fails.

### Embedded CLI Entry Point
```c
int proxicord_cli_run(int argc, const uint8_t *const *argv);
```
Runs the full `proxicord` CLI (`--stats`, `--search`, `--search-vector`, `--version`, `--help`) in-process and returns an integer exit code.

---

## 3. Return Codes, Memory Ownership & Thread Safety

### Search Return Values
- **`>= 1`:** Number of results written (`min(k, index_len)`). `out_ids` (`uint32_t[k]`) and `out_dists` (`float[k]`, squared-L2 distances) are sorted ascending by distance.
- **`-1`:** Null pointer passed (`handle`, `query`, `out_ids`, or `out_dists`).
- **`-2`:** Dimension mismatch (`dim != index_dim`).
- **`-3`:** Internal search failure.
- **`-4`:** Invalid `k <= 0`.

### Memory Lifecycle & Concurrency Rules
1. **Opaque Handle Ownership:** `proxicord_open` / `proxicord_open_verified` heap-allocate a `ProxicordHandle` (`Box::into_raw`). You **must** free it via `proxicord_close` / `proxicord_close_verified`.
2. **Close Semantics:** Close each handle **at most once**, and only when no `proxicord_search*` calls are in flight on that handle. Passing `NULL` to `proxicord_close*` is a documented no-op.
3. **Caller-Owned Output Buffers:** `out_ids` and `out_dists` must be allocated by the caller with capacity for at least `k` elements (`uint32_t` and `float` respectively). Proxicord never retains pointers to `query`, `out_ids`, or `out_dists` after returning.
4. **Thread Safety:** A single `ProxicordHandle*` may be shared safely across concurrent reader threads; every search acquires only an immutable borrow and is stateless per query.

---

## 4. Building & Verifying Export Artifacts

### Build All Targets
```powershell
powershell -File scripts/build_exports.ps1
```
Produces the five platform shared libraries under `exports/` (the macOS slice is built by CI on every push to `main`):
- `product_x86_64.dll` (Windows x64)
- `product_arm64.dll` (Windows ARM64)
- `product_x86_64.so` (Linux x64)
- `product_aarch64.so` (Linux ARM64)
- `product.dylib` (macOS universal x64 + ARM64, built via `.github/workflows/build.yml`)

### Verify Exported Symbols & Run Smoke Test
1. **ELF symbol verification (Linux `.so`, pure stdlib):**
   ```bash
   python scripts/verify_elf_symbols.py exports/product_x86_64.so
   ```
2. **End-to-end `ctypes` smoke proof** (verifies CLI `--version`, `--stats --json`, `--benchmark` refusal, `proxicord_open`, `proxicord_search`, error codes `-1`/`-2`/`-4`, and `proxicord_close`):
   ```bash
   python scripts/ffi_smoke_ctypes.py exports/product_x86_64.dll exports/fixture
   ```

---

## 5. Complete Python `ctypes` Example

```python
import ctypes
import numpy as np

# Load platform shared library (.dll on Windows, .so on Linux, .dylib on macOS)
lib = ctypes.CDLL("exports/product_x86_64.dll")

# Declare signatures matching include/proxicord.h
lib.proxicord_open.argtypes = [ctypes.c_char_p]
lib.proxicord_open.restype = ctypes.c_void_p

lib.proxicord_search.argtypes = [
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_float),
]
lib.proxicord_search.restype = ctypes.c_int

lib.proxicord_close.argtypes = [ctypes.c_void_p]
lib.proxicord_close.restype = None

handle = lib.proxicord_open(b"path/to/sift1m_spill2.index")
if not handle:
    raise RuntimeError("proxicord_open returned NULL")

try:
    dim, k = 128, 10
    query = np.ascontiguousarray(np.random.randn(dim), dtype=np.float32)
    out_ids = (ctypes.c_uint32 * k)()
    out_dists = (ctypes.c_float * k)()

    n = lib.proxicord_search(
        handle,
        query.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        dim,
        k,
        out_ids,
        out_dists,
    )
    if n < 0:
        raise RuntimeError(f"proxicord_search failed with error code {n}")

    for rank in range(n):
        print(f"rank={rank}: id={out_ids[rank]} dist_l2_sqr={out_dists[rank]:.6f}")
finally:
    # Safe even if handle were NULL; call once with no searches in flight
    lib.proxicord_close(handle)
```
