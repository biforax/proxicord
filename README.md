<div align="center">

# proxicord

**A CPU-first vector search engine — IVF-PQ8 + OPQ + F16 exact rerank.**

Million-scale nearest-neighbor search at 99%+ recall, in under 200 MB of RAM,
on plain CPU SIMD — no GPU, no NPU, no driver dependencies.

[![CI](https://github.com/abhis-byte/proxicord/actions/workflows/build.yml/badge.svg)](https://github.com/abhis-byte/proxicord/actions/workflows/build.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)
![Rust](https://img.shields.io/badge/rust-1.85%2B-orange)

</div>

---

## Why proxicord

Every vector database promises recall; almost none publish the conditions
that produced their numbers. proxicord is built measurement-first:

- **The number and the conditions travel together.** Every board carries its
  protocol (1,000-query bursts × 3 passes, idle settle gaps), its worker
  pool, its clock regime, and its coefficient of variation.
- **Recall is deterministic.** The same index + queries reproduce the recall
  triple bit-identically across sessions — verified by the regression gate.
- **Walls are reported, not hidden.** Angular-embedding data hits a measured
  structural quantization ceiling; high-dim corpora exceed memory budgets at
  F16 store widths — each disclosed per board, with receipts.

## Measured results

Intel Core Ultra 7 255H · 14 workers · 1,000 queries · burst protocol ·
16 W pinned regime · recall exact vs ground truth.

| Dataset | dim | Operating point | recall@1 | recall@10 | recall@100 | QPS | p99 |
|---|---:|---|---:|---:|---:|---:|---:|
| SIFT1M | 128 | np96 · rr2000 · spill 2 | 0.99000 | 0.99830 | 0.99213 | 13,599 | 1.9 ms |
| DBPEDIA (OpenAI) | 1536 | np320 · rr5000 | 0.99500 | 0.99570 | 0.99196 | 11,306 | 2.9 ms |
| GIST1M | 960 | np192 · rr3000 · subdim 16 | 0.99400 | 0.99360 | 0.99110 | 1,412 | — |
| GLOVE-NORM | 100 | np128 · rr2000 | 0.94000 | 0.92400 | 0.86400 | 14,213 | — |

QPS is machine state — it moves with the clock regime (sustained multi-core
load clamps a 45 W mobile part ~2.1× below boost). The harness measures the
regime and prints it beside the number; it never averages across regimes.

## What's inside

```text
src/
  engines/       IVF-PQ8 + OPQ + F16 rerank, SIMD kernels, adaptive lanes
  pipeline/      the 10-stage benchmark pipeline (discovery → results)
  cli/           the frozen CLI: boards, console profile, dataset registry
  calibration/   Wilson-CI grid search, cost model, operating-point scaling
  ffi.rs         the 7-function C ABI (include/proxicord.h)
vendor/
  acceleration_engine/  the CPU SIMD kernel core (ISA detect + hot kernels)
  failsafe_engine/      failure detection + containment wiring
tests/
  checklist/     the 310-item adversarial regression gate (one file per item)
exports/         prebuilt shared libraries for 5 platform targets
```

## Install

```bash
git clone https://github.com/abhis-byte/proxicord
cd proxicord
cargo install --path . --locked --force
```

The `proxicord` binary lands on your `PATH`. First contact creates the app
home `~/.proxicord/` (its `results/` folder holds every benchmark board).

## Usage

### Benchmark

```bash
proxicord --benchmark --sift       # SIFT1M  — auto-staged, checksum-pinned
proxicord --benchmark --dbpedia    # DBpedia-OpenAI 1M (1536-d) — same
proxicord --benchmark --path D:/datasets/my_corpus
                                   # any folder: roles from record content,
                                   # operating point auto-scaled from shape
```

- Named tails download their corpora automatically (md5/sha256-pinned rungs,
  parallel shard fetches, one-time) and are recorded in the app home's
  dataset registry — reinstalls never re-download.
- A folder with only a base corpus works as-is: the pipeline **derives the
  rest from the source of truth** — held-out queries, exact ground-truth
  `.ivecs`, and the 1-bit `.bvecs` binary twin — all receipted.
- The run ends with the full console profile (26 metrics: indexing,
  per-pass latency with kernel-time splits, system & memory) and writes
  `benchmark_result.{md,json,csv}` to `~/.proxicord/results/<dataset>/`.
  Zero gates, zero verdicts — pure measurements.

### Search

```bash
proxicord --stats --json                    # registered datasets, artifacts, store
proxicord --search-vector "<1536 floats>"   # pre-embedded query → ranked ids
proxicord --search "some text"              # text → embedding → search
```

### Embed (C ABI, 7 functions, 5 prebuilt libraries)

| Library | Platform |
|---|---|
| `exports/product_x86_64.dll` | Windows x64 |
| `exports/product_arm64.dll` | Windows ARM64 |
| `exports/product_x86_64.so` | Linux x64 |
| `exports/product_aarch64.so` | Linux ARM64 |
| `exports/product.dylib` | macOS universal (CI-built) |

```c
#include "proxicord.h"

proxicord_handle *h = proxicord_open("sift1m");
proxicord_result *r = proxicord_search(h, query_vec, dim, k);
proxicord_result_free(r);
proxicord_close(h);
```

The exports compile with the benchmark pipeline **out** — the engine, the
SIMD kernels and an embedded CLI ride in; nothing else. Full API and
per-OS loading: [include/proxicord.h](include/proxicord.h) ·
[docs/FFI_GUIDE.md](docs/FFI_GUIDE.md).

## The measurement protocol

- **Burst (default):** 1,000-query passes × 3 with 2,000 ms idle settle gaps.
  Every pass is kept; the board's median row is the true across-pass median
  (nearest-rank). Search determinism means every pass returns identical hits.
- **Sustained** (`--protocol sustained`): the full workload in one stream —
  the harder, regime-sensitive metric, labeled on the board.
- **Derivation**: missing companions are synthesized from the base corpus
  (held-out tail rows, exact brute-force top-k ground truth) with a
  derivation receipt in the run's audit directory. A shipped GT that cannot
  describe the base is refused by name before any results can publish.

## Testing

```bash
cargo test --no-fail-fast     # ~900 tests
```

The 310-item adversarial checklist (corruption, cancellation, resource
exhaustion, concurrent abuse, type-state compile-fails), stress and
concurrency suites, failure-mode refusals, and the pipeline failure
scenarios. CI builds the macOS universal dylib on every push and verifies
all 7 C ABI symbols in both slices.

## Documentation

| Doc | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the engine's internals and the governing law |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | the protocol, the ladders, the board schema |
| [docs/TUNING.md](docs/TUNING.md) | every knob and its measured effect |
| [docs/FFI_GUIDE.md](docs/FFI_GUIDE.md) | exports, C ABI, ctypes end-to-end |

## License

Licensed under the [GNU Affero General Public License v3.0](LICENSE).
