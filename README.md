<div align="center">

<img src="public/proxicord-logo.png" alt="Proxicord" width="550" />

# Proxicord

**CPU-first semantic retrieval engine — Rust core, C ABI, Python, Node.js, and CLI.**

> **Open-source, CPU-first vector retrieval engine in Rust — high recall and memory-efficient similarity search on commodity hardware.**

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square)](LICENSE)
[![crates.io](https://img.shields.io/crates/v/proxicord?style=flat-square&logo=rust&color=orange)](https://crates.io/crates/proxicord)
[![PyPI](https://img.shields.io/pypi/v/proxicord?style=flat-square&logo=python&logoColor=white&color=3776AB)](https://pypi.org/project/proxicord/)
[![npm](https://img.shields.io/npm/v/proxicord?style=flat-square&logo=npm&color=CB3837)](https://www.npmjs.com/package/proxicord)
[![CI](https://img.shields.io/github/actions/workflow/status/biforax/proxicord/build.yml?branch=main&style=flat-square&logo=github&label=CI)](https://github.com/biforax/proxicord/actions/workflows/build.yml)
[![Website](https://img.shields.io/badge/web-proxicord.biforax.com-111827?style=flat-square)](https://proxicord.biforax.com)

[Overview](#overview) · [Highlights](#highlights) · [Installation](#installation) · [Quick Start](#quick-start) · [CLI](#cli) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [C ABI](#c-abi) · [License](#license)

</div>

---

## Overview

Proxicord is an open-source, CPU-first vector retrieval engine written in Rust, designed for high recall and memory-efficient similarity search on commodity hardware. It is a retrieval engine (library and CLI), not a complete database server: it does not include a query server, replication, or storage engine beyond index persistence. Its Rust core compiles into a native binary, a C ABI shared library (`include/proxicord.h`), and prebuilt bindings for Python (`pip`) and Node.js (`npm`) — so every language executes the exact same SIMD-dispatched retrieval path.

The current source version is **0.2.0** (`publish = false` in `Cargo.toml`); published packages on crates.io, PyPI, and npm are version **0.2.3**. See [VERSIONS.md](VERSIONS.md) for the compatibility matrix. The engine ships a multi-stage guarded retrieval pipeline (IVF-PQ8 + OPQ rotation, dynamic precision quantization, predictive routing, exact reranking), a 12-check tamper-evident index loader, and a 10-stage reproducible benchmark harness.

---

## Highlights

| | |
| :--- | :--- |
| **Multi-Stage Guarded Retrieval** | IVF-PQ8 + OPQ rotation, dynamic precision quantization (F16 / INT8), predictive routing, and exact reranking — tuned for `> 0.99` Recall@10, not just fast approximations. |
| **Hardware-Aware SIMD Dispatch** | Runtime ISA detection selects AVX-512, AVX2+FMA, SSE4.2, NEON, or scalar fallback kernels. Zero manual tuning on any machine. |
| **12-Check Verified Loading** | `proxicord_open_verified` validates framing, schema, engine semver pin, SHA-256 header/index hashes, an optional HMAC-SHA256 seal (`PROXICORD_HMAC_KEY`), Wilson-gated calibration, and live on-machine recall/latency before serving a single query. |
| **One Core, Four Ecosystems** | The same Rust core behind crates.io, PyPI, npm, and a frozen 7-symbol C ABI — prebuilt for Windows x86_64/ARM64, Linux x86_64/AArch64, and macOS Universal. |
| **Built-In Embeddings** | OpenAI-compatible `/v1/embeddings` client (`Embedder` / `configure_embedding` / `search_text`) with custom endpoints, extra headers, and pluggable `embed_fn` — or bring your own pre-computed vectors. |
| **Reproducible Benchmarks** | A 10-stage pipeline with dataset auto-staging (`--sift`, `--dbpedia`, or any `--path <folder>`), burst and sustained protocols, and JSON / CSV / Markdown audit artifacts. |

---

## Installation

Install the full `proxicord` CLI (including the 10-stage benchmark pipeline) directly from GitHub:

```bash
cargo install --git https://github.com/biforax/proxicord --locked
```

`--locked` pins the exact dependency versions from `Cargo.lock` for a reproducible release build and places `proxicord` directly on your `PATH`.

| Ecosystem | Package | Install Command |
| :--- | :--- | :--- |
| Rust (crates.io) | `proxicord` | `cargo add proxicord` (CLI: `cargo install proxicord --locked`) |
| Python (PyPI) | `proxicord` | `pip install proxicord` (Python ≥ 3.9) |
| Node.js (npm) | `proxicord` | `npm install proxicord` (Node ≥ 18, TypeScript defs included) |

Or clone and build locally:

```bash
git clone https://github.com/biforax/proxicord.git
cd proxicord
cargo install --path . --locked
```

---

## Quick Start

### Rust

```rust
use proxicord::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let embedder = Embedder::new(std::env::var("OPENAI_API_KEY")?)?
        .with_model("text-embedding-3-small");
    let query_vec = embedder.embed("CPU-first semantic retrieval")?;

    let mut engine = ProxicordEngine::new(L2Config::default());
    engine.load_index(Some("path/to/index.bin"))?;
    let results = engine.search(&query_vec, 10)?;
    println!("Top hit: {:?}", results.candidates.first());
    Ok(())
}
```

### Python (`pip install proxicord`)

```python
import proxicord

proxicord.configure_embedding(api_key="...", model="text-embedding-3-small")

with proxicord.open("path/to/index.bin") as idx:
    # Vector search -> [(row_id, squared_l2_distance), ...]
    hits = idx.search([0.1, 0.2, 0.3], k=10)

    # Concurrent fan-out for a batch of queries
    batch_hits = idx.search_batch([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], k=10)

    # Or embed text and search in one call
    text_hits = idx.search_text("CPU-first semantic retrieval", k=10)

# Tamper-evident serving: 12-check verified loader (requires the .calib sidecar)
vidx = proxicord.open_verified("path/to/index.bin")
try:
    verified_hits = vidx.search([0.1, 0.2, 0.3], k=10)
finally:
    vidx.close()
```

Typed errors (`ProxicordLoadError`, `ProxicordSearchError`, `ProxicordEmbedError`) carry stable codes for clean error handling; `proxicord.version()`, `proxicord.stats()`, and `proxicord.cli_run(args)` expose the CLI surface from Python.

### Node.js (`npm install proxicord`)

```js
const proxicord = require("proxicord");

proxicord.configureEmbedding({ apiKey: "...", model: "text-embedding-3-small" });

const idx = proxicord.open("path/to/index.bin");
try {
  const hits = idx.search([0.1, 0.2, 0.3], 10);
  const batchHits = idx.searchBatch([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], 10);

  // Embed text and search in one call
  const textHits = await idx.searchText("CPU-first semantic retrieval", 10);
  console.log(hits);
} finally {
  idx.close();
}

// Tamper-evident serving (requires the .calib sidecar)
const vidx = proxicord.openVerified("path/to/index.bin");
```

---

## Verified Loading

Production indexes can be sealed and verified end-to-end with `open_verified` / `openVerified` / `proxicord_open_verified`. Before an index is allowed to serve queries, the loader runs **12 independent checks**: container framing, schema compatibility, engine semver pinning, SHA-256 header and index hashes, an optional HMAC-SHA256 seal (`PROXICORD_HMAC_KEY`), Wilson-gated calibration samples, and a live on-machine recall/latency verification against the attached `.calib` sidecar. If any check fails, the index never opens.

---

## CLI

<div align="center">
  <img src="public/cli-demo.png" alt="Proxicord CLI Reference" width="640" />
</div>

### Command Reference

| Command | Description |
| :--- | :--- |
| `proxicord --help` | Show CLI usage, options, and environment variables |
| `proxicord --version` | Print version, git revision, target, and build profile |
| `proxicord --benchmark` | Interactive dataset selector (`sift`, `dbpedia`, `custom`) |
| `proxicord --benchmark --sift` | Run the 10-stage benchmark pipeline on SIFT-1M |
| `proxicord --benchmark --dbpedia` | Run the 10-stage benchmark pipeline on DBpedia-114k |
| `proxicord --benchmark --path <DIR>` | Benchmark any dataset folder (quoted or unquoted path) |
| `proxicord --benchmark --protocol burst/sustained` | Choose the load protocol |
| `proxicord --benchmark --no-download` | Skip dataset download and use locally staged data |
| `proxicord --stats [--json]` | Print vector and index statistics for registered datasets |
| `proxicord --search <QUERY>` | Embed text via the configured provider and search (`--top-k <N>`) |
| `proxicord --search-vector <VEC>` | Search with comma-separated pre-computed floats (`--top-k <N>`) |

### Environment Variables

| Variable | Purpose |
| :--- | :--- |
| `OPENAI_API_KEY` | API key for the OpenAI-compatible embedding provider |
| `L2_EMBED_MODEL` | Embedding model (default: `text-embedding-3-small`) |
| `L2_EMBED_ENDPOINT` | Embeddings endpoint (default: `https://api.openai.com/v1/embeddings`) |
| `L2_SEARCH_INDEX` | Default index used by `--search` |
| `L2_BENCH_DATASET` | Default benchmark dataset |
| `L2_BENCH_QUERIES` | Number of benchmark queries |
| `L2_BENCH_WORKERS` | Benchmark worker count |
| `L2_BENCH_RESULTS_DIR` | Output directory for benchmark audit artifacts |
| `L2_BENCH_REUSE_INDEX` | Reuse a staged index between benchmark runs |
| `PROXICORD_HMAC_KEY` | HMAC-SHA256 seal key for verified index loading |

---

## Benchmarks

All results are **maintainer-run** measurements. They are single-host measurements, not independently reproduced results and not independent validation.

### Current SIFT-1M Result — Five Repetitions (2026-12-14)

**Proxicord achieved 99.83% Recall@10, approximately 10,000 QPS, 0.949 ms median query latency, 5.790 ms p99 latency and approximately 204 MiB final process RSS on SIFT-1M across five maintainer-run benchmark repetitions using 14 workers.**

- **Host:** Intel Core Ultra 7 255H, Windows 11, 32 GB RAM, 16 logical CPUs (14 usable benchmark workers; LP tier excluded).
- **Build:** Rust 1.94.0, `cargo build --release`.
- **Configuration:** `nprobe=96 rerank=2000 spill=2 nlist=2048 subdim=8`.
- **Protocol:** burst = 1,000 queries × 3 passes, 2,000 ms settle gaps, fresh index build per repetition, per-cell median across passes.
- **Dataset:** SIFT-1M, 1,000,000 base vectors, 128-d, squared L2.
- **Verification:** all five runs reported `fully_verified`. That label is an internal pipeline check, not independent validation or production certification.

| Rep | QPS | p50 (µs) | p95 (µs) | p99 (µs) | Max (µs) | RSS final (MiB) | RSS peak (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10,670 | 949 | 2,562 | 5,790 | 23,947 | 205.52 | 779.53 |
| 2 | 10,010 | 849 | 1,810 | 4,086 | 11,987 | 205.52 | 779.85 |
| 3 | 10,949 | 905 | 2,137 | 4,875 | 12,303 | 203.59 | 778.79 |
| 4 | 8,254 | 1,011 | 5,065 | 10,223 | 23,989 | 202.72 | 779.91 |
| 5 | 9,525 | 987 | 3,639 | 8,227 | 10,262 | 202.89 | 779.73 |
| **Median** | **10,010** | **949** | **2,562** | **5,790** | **12,303** | **203.59** | **779.73** |

Recall is identical in all five runs: Recall@1 `0.9900`, Recall@10 `0.9983`, Recall@100 `0.9921`. Variation (sample SD / mean, n=5): QPS 10.79%, p50 6.90%, p95 43.53%, p99 38.19%, final RSS 0.68%, peak RSS 0.06%. The p99 range is 4,086–10,223 µs. Raw JSON/CSV files, logs and SHA-256 receipts are under [`artifacts/benchmark-credibility/`](artifacts/benchmark-credibility/) (see `receipts/` and `raw/reps-20261214/`).

### Historical Snapshot — HISTORICAL UNVERIFIED

The tables below are earlier maintainer-run single-host snapshot results. Their original raw receipts are unavailable, so they cannot currently be re-audited or presented as reproduced results. In particular, the earlier SIFT-1M figure of 13,599 QPS / 1.87 ms p99 is **HISTORICAL UNVERIFIED** and is not directly comparable to the current 14-worker five-run median above (different run, host state and worker configuration). Later sections keep these numbers only as a clearly labeled historical record.

| Metric | SIFT-1M (historical) | DEEP-1M (historical) | DBpedia-114k (historical) |
| :--- | ---: | ---: | ---: |
| **Recall@1** | `0.9900` | `0.9960` | `0.9950` |
| **Recall@10** | `0.9983` | `0.9963` | `0.9957` |
| **Recall@100** | `0.9921` | `0.9932` | `0.9920` |
| **Throughput** | `13,599 QPS` (CV 3.1%) | `11,306 QPS` (11,012–11,544) | `1,849 QPS` (CV 8.2%) |
| **Latency p50** | `830 µs` | `1,122 µs` | `6,395 µs` |
| **Latency p99** | `1,870 µs` | `2,886 µs` | `18,679 µs` |
| **Max query** | `27,100 µs` | `10,265 µs` | — |
| **Index resident** | `162.4 MiB` | `201.4 MiB` | — |
| **RSS** | `206 MiB` | `276.2 MiB` | `474 MiB` |

*Historical snapshot: SIFT-1M / DEEP-1M 16 workers, 1,000 queries. DBpedia-114k: 14 workers, 10 consecutive runs, operating point `nprobe=320 · rerank=5000`; worst per-run p99 across the 10 runs: 35.7 ms. The DBpedia-114k indexed base count is 114,386 vectors (directory name `dbpedia-openai-100k` retained for compatibility).*

### Cross-Engine Comparison — SIFT-1M (Historical Snapshot, 16 Workers)

Highest-recall configuration found for each engine, same queries, same ground truth:

| Engine | Configuration | Recall@10 | Recall@100 | QPS | p99 (ms) | RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| FAISS HNSW | `M=32 efC=256 efSearch=400` | `0.9994` | `0.9986` | `6,922` | `12.44` | `2,019` |
| Redis Vector | `HNSW M=32 ef_runtime=400` | `0.9994` | `0.9985` | `686` | `28.47` | `1,967` |
| FAISS IVF-PQ+Refine | `nlist=2048 m=16 nprobe=224 kf=16` | `0.9993` | `0.9978` | `4,009` | `16.84` | `1,264` |
| Milvus | `HNSW M=16 efC=256 ef=400` | `0.9991` | `0.9971` | `716` | `53.89` | `3,171` |
| usearch | `HNSW conn=32 expansion_search=400` | `0.9990` | `0.9985` | `273` | `147.92` | `2,621` |
| Qdrant | `HNSW m=16 efC=256 hnsw_ef=200` | `0.9988` | `0.9990` | `932` | `34.76` | `436` |
| **Proxicord** | **`nprobe=96 rerank=2000 spill=2`** | **`0.9983`** | **`0.9921`** | **`13,599`** | **`1.87`** | **`206`** |
| FAISS HNSW *(matched recall)* | `M=32 efC=256 efSearch=200` | `0.9983` | `0.9909` | `11,185` | `3.35` | `2,014` |
| FAISS IVF-PQ (raw) | `nlist=2048 m=16 nprobe=224` | `0.5752` | `0.6411` | `6,621` | `11.59` | `708` |

> **Historical snapshot claim (HISTORICAL UNVERIFIED; conditions differ from the current five-run result):** in the original single-host snapshot, at matched recall (0.9983), Proxicord was recorded at 1.22× the throughput of FAISS HNSW with a 1.8× lower p99 (1.87 ms vs 3.35 ms) and roughly 9.8× less resident memory (206 MiB vs 2,014 MiB). Do not compare these historical numbers directly with the current 14-worker five-run median or treat them as reproduced.

### Cross-Engine Comparison — DEEP-1M (Historical Snapshot, 16 Workers)

| Engine | Configuration | Recall@10 | Recall@100 | QPS | p99 (ms) | RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Qdrant | `HNSW m=16 efC=256 hnsw_ef=400` | `0.9999` | `0.9997` | `531` | `54.98` | `459` |
| Redis Vector | `HNSW M=32 ef_runtime=400` | `0.9994` | `0.9965` | `888` | `23.83` | `1,662` |
| FAISS HNSW | `M=32 efC=256 efSearch=400` | `0.9989` | `0.9967` | `5,703` | `15.47` | `4,089` |
| Milvus | `HNSW M=16 efC=256 ef=400` | `0.9987` | `0.9951` | `1,021` | `49.68` | `2,631` |
| FAISS IVF-PQ+Refine | `nlist=2048 m=12 nprobe=224 kf=16` | `0.9980` | `0.9900` | `3,244` | `21.99` | `3,464` |
| **Proxicord** | **`nprobe=192 rerank=4000`** | **`0.9963`** | **`0.9932`** | **`11,306`** | **`2.89`** | **`276`** |
| FAISS HNSW *(matched recall)* | `M=32 efC=256 efSearch=200` | `0.9961` | `0.9872` | `11,336` | `3.87` | `4,088` |
| usearch | `HNSW conn=32 expansion_search=400` | `0.9947` | `0.9932` | `304` | `105.81` | `4,635` |
| FAISS IVF-PQ (raw) | `nlist=2048 m=12 nprobe=224` | `0.4608` | `0.5507` | `4,731` | `18.68` | `3,045` |

> **Historical snapshot claim (HISTORICAL UNVERIFIED):** in the original single-host snapshot, at matched recall (≈ 0.996), throughput was on parity with FAISS HNSW (11,306 vs 11,336 QPS), p99 was 25% lower (2.89 ms vs 3.87 ms), and resident memory was 14.8× smaller (276 MiB vs 4,088 MiB). Raw receipts for these rows are unavailable; they are not independently verified or currently reproduced.

### Concurrency Stress — Readers Under Live Writers (SIFT-1M)

8 concurrent readers + 2 writers, 100 queries per phase. This is where guarded retrieval separates itself: Proxicord's search path holds recall and throughput while writers are active.

| Engine | Idle | + Low writes | + Medium writes | + High writes | Recall@10 | Write errors |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **Proxicord** | **`6,533`** | **`6,461`** | **`8,737`** | **`7,434`** | **`1.0000` (all phases)** | **`0`** |
| FAISS IVF-PQ | `14,961` | `56` | `47` | `41` | `0.042 – 0.116` | `0` |
| usearch | `1,130` | `977` | `543` | `452` | `0.148` | `1 / 14 / 14` |

*QPS in searches per second. Recall and errors as measured by the stress protocol (separate query set and co-located write load; not comparable to the tables above). usearch column shows cumulative write errors at low / medium / high intensity.*

### Index Build & Kernel Profile

From the earlier pinned SIFT-1M run (historical snapshot; timestamp `20261130-102619`, raw receipt no longer available — HISTORICAL UNVERIFIED):

| Stage | Measured |
| :--- | :--- |
| Index build (1M × 128-d) | `42.35 s` — `23,612.5 vec/s` ingest |
| OPQ rotation | `0.29 s` |
| Clustering | `2,048` centroids · `12` k-means iterations · quantization MSE `117.72` |
| Compression | `516 MB` raw → `162.4 MiB` resident index (**3.03×**) |
| Memory | peak RSS `746.1 MB` → steady-state `204.33 MB` |
| CPU utilization | `91.4%` peak across 16 cores |
| Per-query kernel (median) | distance kernel `987 µs` · routing `85 µs` · rerank `142 µs` · `96` IVF cells visited per query |

### Benchmark Plots (Historical Snapshot)

The charts below come from the historical cross-engine snapshot and are not updated to the current five-run SIFT-1M result.

<div align="center">

| SIFT-1M Overview | Deep-1M Overview |
| :---: | :---: |
| ![SIFT-1M Overview](public/charts/overview_dashboard_sift1m.png) | ![Deep-1M Overview](public/charts/overview_dashboard_deep1m.png) |

| Recall vs. QPS (SIFT-1M, 16w) | Recall vs. QPS (Deep-1M, 16w) |
| :---: | :---: |
| ![SIFT-1M Recall vs QPS](public/charts/recall_vs_qps_sift1m_16w.png) | ![Deep-1M Recall vs QPS](public/charts/recall_vs_qps_deep1m_16w.png) |

| Memory Footprint (SIFT-1M, 16w) | Memory Footprint (Deep-1M, 16w) |
| :---: | :---: |
| ![SIFT-1M Memory](public/charts/memory_sift1m_16w.png) | ![Deep-1M Memory](public/charts/memory_deep1m_16w.png) |

| Worker Scaling (SIFT-1M) | Worker Scaling (Deep-1M) |
| :---: | :---: |
| ![SIFT-1M Scaling](public/charts/scaling_sift1m.png) | ![Deep-1M Scaling](public/charts/scaling_deep1m.png) |

</div>

### Test on Your Own Hardware (10-Stage Benchmark Pipeline)

You are free to reproduce every number or benchmark Proxicord on your own CPU hardware and datasets using the built-in 10-stage pipeline (`discovery → inspection → validation → preparation → planning → construction → search evaluation → recall evaluation → verification → results`):

```bash
# Interactive selector (choose sift, dbpedia, or a custom folder)
proxicord --benchmark

# Calibrated datasets (auto-downloaded and checksum-verified on first run)
proxicord --benchmark --sift
proxicord --benchmark --dbpedia

# Any local dataset folder (auto-discovers roles by content and scales parameters)
proxicord --benchmark --path "path/to/dataset_folder"

# Sustained single-stream workload instead of default 3-pass burst mode
proxicord --benchmark --sift --protocol sustained
```

- **Where results are written:** Each run writes `benchmark_result.md`, `benchmark_result.json`, and `benchmark_result.csv` to `./results/<dataset>/` (overridable via `L2_BENCH_RESULTS_DIR`), alongside full execution logs, event streams, and stage manifests in `./results/<dataset>/audit_dir/<timestamp>/`.
- **Protocols:** `--protocol burst` (default) runs 1,000 queries × 3 passes with 2,000 ms settle gaps and reports the per-cell median; `--protocol sustained` runs the full query workload in a single continuous stream.
- **Full guide:** See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for environment overrides, dataset preparation, and metric definitions.

---

## Architecture

```text
proxicord/
├── src/
│   ├── core/          Core types and engine trait interfaces
│   ├── engines/       IVF-PQ index, retrieval, routing, quantization, memory, storage
│   ├── pipeline/      Multi-stage retrieval + 10-stage benchmark pipeline
│   ├── runtime/       Hardware discovery, backend registry, execution planner
│   ├── calibration/   Wilson-gated calibration, ground truth, sidecar verification
│   ├── ffi.rs         7-symbol C ABI (legacy, verified, embedded CLI)
│   └── cli/           Frozen CLI surface + embedding client
├── include/           proxicord.h C header
└── docs/              Architecture, Benchmarks, FFI Guide, Tuning
```

**Documentation:**

- [Getting Started](docs/GETTING_STARTED.md)
- [Index Creation](docs/INDEX_CREATION.md)
- [Index Loading](docs/INDEX_LOADING.md)
- [Distance Metrics](docs/DISTANCE_METRICS.md)
- [Vector Requirements](docs/VECTOR_REQUIREMENTS.md)
- [Search](docs/SEARCH.md)
- [Batch Search](docs/BATCH_SEARCH.md)
- [Mutations](docs/MUTATIONS.md)
- [Configuration](docs/CONFIGURATION.md)
- [Error Reference](docs/ERROR_REFERENCE.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [API Compatibility](docs/API_COMPATIBILITY.md)
- [Known Limitations](docs/KNOWN_LIMITATIONS.md)
- [Architecture Guide](docs/ARCHITECTURE.md)
- [Benchmark Methodology](docs/BENCHMARKS.md)
- [C ABI / FFI Guide](docs/FFI_GUIDE.md)
- [Tuning Guide](docs/TUNING.md)

---

## C ABI

The entire engine is exposed through a frozen seven-symbol surface (`include/proxicord.h`):

| Symbol | Purpose |
| :--- | :--- |
| `proxicord_open` | Open an index for querying |
| `proxicord_search` | k-NN search (`out_ids`, `out_dists`) |
| `proxicord_close` | Release a legacy handle |
| `proxicord_open_verified` | Open with the 12-check verified loader |
| `proxicord_search_verified` | k-NN search on a verified handle |
| `proxicord_close_verified` | Release a verified handle |
| `proxicord_cli_run` | Run the embedded CLI from any host process |

**Build the C ABI shared library from source:**

```bash
cargo build --release --lib --no-default-features
```

See [docs/FFI_GUIDE.md](docs/FFI_GUIDE.md) for linking instructions on Windows (`proxicord.dll`), Linux (`libproxicord.so`), and macOS (`libproxicord.dylib`).

---

## Supported Platforms

- Windows x86_64 / ARM64 (MSVC; ARM64 via gnullvm fallback).
- Linux x86_64 / AArch64 (glibc).
- macOS x86_64 / ARM64 (universal binary).

See [exports/MANIFEST.md](exports/MANIFEST.md) for the verified artifact list.

## Known Limitations

- Retrieval engine only: no query server, replication, or storage engine beyond index persistence.
- `publish = false` in the root `Cargo.toml`: the crate cannot be published directly to crates.io because the vendored engines are path dependencies without registry versions. Published packages use a separate (undocumented in this repository) packaging process.
- Published package versions (0.2.3) differ from the source version (0.2.0). See [VERSIONS.md](VERSIONS.md).
- Index construction from arbitrary user vectors is not exposed as a public API in this version; the benchmark pipeline builds indexes internally.
- Benchmarks are maintainer-run on a single host (Intel Core Ultra 7 255H). No independent reproduction has been published.
- Cargo audit reports advisories (unmaintained `bincode`, `chrono`; yanked `serde` 1.0.229). See THIRD_PARTY_NOTICES.md.

## Documentation

- [Architecture Guide](docs/ARCHITECTURE.md)
- [Benchmark Methodology](docs/BENCHMARKS.md)
- [C ABI / FFI Guide](docs/FFI_GUIDE.md)
- [Tuning Guide](docs/TUNING.md)
- [Contributing](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Roadmap](ROADMAP.md)
- [Changelog](CHANGELOG.md)

## Commercial Support

Commercial support, licensing inquiries, and pilot programs: https://biforax.com and https://proxicord.biforax.com.

## License

Copyright (C) 2026 **Biforax**. Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0`)** — see [LICENSE](LICENSE) for full terms and commercial licensing details.
