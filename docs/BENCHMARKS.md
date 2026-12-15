# Proxicord Benchmarks

This guide documents how to reproduce Proxicord's benchmark boards on the named dataset tails (**SIFT1M**, **DBpedia-114k**, derived from the first 3 of 26 shards of the upstream `KShivendu/dbpedia-entities-openai-1M` corpus) and any corpus via `--path`, how the measurement protocol works, and what the result boards measure.

---

## 1. Prerequisites

1. **Build the release binary:**
   ```bash
   cargo build --release
   ```
   For host-specific SIMD tuning (e.g., AVX2/AVX-512):
   ```bash
   RUSTFLAGS="-C target-cpu=native" cargo build --release
   ```
2. **Install Python dependencies** (for the competition harness, report generator, and Matplotlib charts):
   ```bash
   pip install -r scripts/requirements-bench.txt
   ```
3. **Docker (optional):** Required only when benchmarking containerized server engines (`redis`, `qdrant`, `milvus`). Library engines (`proxicord`, `faiss_hnsw`, `faiss_ivfpq`, `faiss_ivfpq_refine`, `usearch`) run in-process.

---

## 2. Dataset Preparation

Datasets live under `datasets/` (gitignored):

| Dataset | Vectors | Dim | Metric | Expected Files |
|---|---|---|---|---|
| **SIFT-1M** | 1,000,000 base / 10,000 query | 128 | L2 | `datasets/sift1m/{sift_base.fvecs,sift_query.fvecs,sift_groundtruth.ivecs}` |
| **Deep-1M** | 1,000,000 base / 10,000 query | 96 | L2 | `datasets/deep1m/{deep_base.fvecs,deep_query.fvecs,deep_groundtruth.ivecs}` |
| **DBpedia-114k** | 114,386 base / 1,000 query | 1536 | Cosine / L2 | `datasets/dbpedia-openai-100k/{dbpedia_openai_base.fvecs,dbpedia_openai_query.fvecs,dbpedia_openai_gt.ivecs}` |

*The dataset is named DBpedia-114k (actual indexed count). The directory keeps its historical name `dbpedia-openai-100k`; it holds 114,386 base vectors, not 100,000 or 1,000,000.*

### Converting DBpedia-114k & Generating Ground Truth
Place the 3 parquet shards (`train-00000.parquet`, `train-00001.parquet`, `train-00002.parquet`) in `datasets/dbpedia-openai-100k/`, then run:

```bash
python scripts/dbpedia_convert.py
python scripts/dbpedia_gt.py
```

- `scripts/dbpedia_convert.py`: Holds out 1,000 query vectors (`SEED=42`) from the base corpus so queries are never in the index, casts embeddings verbatim to `float32`, and writes `dbpedia_openai_base.fvecs`, `dbpedia_openai_query.fvecs`, `dbpedia_docs.jsonl`, `dbpedia_query_texts.json`, and `conversion_receipt.json`.
- `scripts/dbpedia_gt.py`: Verifies vector norms and computes exact brute-force top-100 cosine ground truth (`dbpedia_openai_gt.ivecs`, `1000 x 100 int32`).

---

## 3. Running the 10-Stage Benchmark Pipeline

The `proxicord` binary includes a built-in 10-stage benchmark pipeline
(`discovery → inspection → validation → preparation → planning → construction
→ search evaluation → recall evaluation → verification → results`):

```powershell
# Registered dataset tails (auto-stage + checksum-pin their corpora)
proxicord --benchmark --sift          # SIFT1M  (TEXMEX, md5-pinned, ~168 MB, one-time)
proxicord --benchmark --dbpedia       # DBpedia-114k (1536-d, 114,386 base + 1,000 held-out queries, 3 of 26 parquet shards, sha256-pinned)

# Arbitrary dataset folder (auto-discovers roles from file contents & auto-scales params)
proxicord --benchmark --path "path/to/dataset_folder"

# The harder single-stream metric (full query workload, one stream — labeled on the board)
proxicord --benchmark --sift --protocol sustained
```

### The measurement protocol

- **Burst (default):** the query workload capped at 1,000 queries × 3 passes,
  2,000 ms idle settle gaps between passes — each pass starts from a shed
  boost/thermal state, so passes are comparable. Every pass row is kept; the
  board's median row is the true across-pass per-cell median (nearest-rank),
  and search determinism means every pass returns identical hits.
- **Sustained:** the FULL query workload in one stream — the harder
  regime-sensitive metric (sustained 14-core load clamps clocks ~2.1× below
  boost on a 45 W mobile part). The board labels which protocol produced it.

### Auto-install ladders (the named tails)

`--sift` and `--dbpedia` never require manual downloads. Each dataset has a
rung ladder — ordered transport attempts with independent failure reasons,
every byte checksum-pinned (md5 for the tar.gz rungs, sha256 for the parquet
shards), fetched in parallel where the source allows:

| Dataset | Rungs (in order) | Pins |
|---|---|---|
| SIFT1M | TEXMEX http → TEXMEX ftp → ann-benchmarks HDF5 → HF mirror | md5 `b23d1b3b…` |
| DBpedia | HF main CDN parquet (3 of 26 shards, parallel) → HF mirror | sha256 per shard (LFS OIDs) |

Every successful install is recorded in the app home's dataset registry
(`~/.proxicord/datasets_registry.json`) — a later run (or a reinstalled
binary anywhere on the machine) finds the staging with zero network. A stale
registry entry (the staging vanished) self-heals into a fresh download.

### Useful environment overrides
- `L2_BENCH_QUERIES=<n>`: Cap query count
- `L2_BENCH_WORKERS=<n>`: Override worker thread count
- `L2_BENCH_RESULTS_DIR=<path>`: Override the results root directory (default: `./results`)
- `L2_BENCH_REUSE_INDEX=1`: Reuse an existing index artifact instead of rebuilding
- `L2_BALANCED_NPROBE=<n>` / `L2_BALANCED_RERANK=<n>`: Override search budgets

---

## 4. The result boards (zero gates)

A completed run prints its **console profile** (with clickable blue terminal links) and writes three board files
to `./results/<dataset>/` (`benchmark_result.md`, `.json`, `.csv`). There are no pass/fail gates, no targets, no reference
columns — the boards are pure measurements. Each run overwrites the latest
board files for that dataset, but every run gets a unique run directory under
`./results/<dataset>/audit_dir/<timestamp>/` (execution log, event stream,
`summary.json`, `manifest.json`, the index artifact) and a `run_id` field in
its summary/manifest. For permanent evidence, `scripts/benchmark_receipt.py`
writes one append-only receipt per run (SHA-256 hashes, source revision,
working-tree status, compiler version, dataset fingerprint and measured values)
and refuses to overwrite an existing receipt. The Phase 06 five-repetition
receipts are under `artifacts/benchmark-credibility/receipts/`.

### The measured profile (26 metrics)

**Environment:** build profile, worker threads, measurement protocol.

**Indexing & graph construction**
- `index_build_time_sec` — wall-clock build time (clustering + encoding + stores)
- `vectors_processed_per_sec` — base vectors ÷ build time
- `kmeans_training_iterations` — the executed centroid-recalculation budget
- `opq_rotation_time_sec` — OPQ matrix training + data rotation wall time
- `quantization_error_mse` — sampled encode→decode reconstruction MSE through the engine's own encode path (all four lane combinations: residual/shared-LUT × OPQ/identity)
- `total_centroids_created` — the IVF inverted lists generated

**Search & retrieval latency (per pass + median)**
- `throughput_qps`, `p50/p95/p99_latency_us`, `min/max_latency_us`
- `average_distance_kernel_time_us` — the PQ distance math (cascade stages `pq_refined` + `residual_refine`)
- `average_routing_time_us` — coarse quantization routing (`pq_coarse`)
- `average_reranking_time_us` — the final high-precision scoring (`exact_rerank`)
- `mean_visited_elements_per_query` — IVF list elements actually scanned (`cells_searched` mean — the scan work performed, not the probe depth requested)
- `recall@1` / `recall@10` / `recall@100` — exact intersection against ground truth

**System & memory (schema `benchmark-artifact/2`)**
- Canonical fields: `rss_peak_bytes`, `rss_peak_mib`, `rss_final_bytes`,
  `rss_final_mib` (plus `rss_bytes` / `rss_mib` for the search reading).
  Bytes are authoritative; MiB is bytes / 1,048,576.
- Legacy fields retained for compatibility: `rss_peak_mb` / `rss_final_mb` /
  `rss_mb` hold **MiB** values (bytes / 1,048,576), not decimal MB, even
  though the suffix is `_mb`. The legacy `metrics.csv` row named `rss_mb`
  keeps its `MB` label for schema compatibility; read it as MiB. Decimal MB
  is `MiB × 1.048576`. Historical artifacts are not reinterpreted.
- `raw_dataset_bytes` / `resident_index_bytes` — the ANN table + rerank arrays,
  in bytes (the canonical unit for every byte field).
- `effective_compression_ratio` — raw bytes ÷ resident index bytes
- `cpu_utilization_pct_peak` — peak aggregate process CPU across the pool
- `schema_version` = `benchmark-artifact/2` is recorded in summary.json,
  manifest.json and benchmark_result.json.

---

## 5. Measurement methodology & historical cross-engine snapshot

- **Warmup:** every engine executes a warmup query pass before timed measurement.
- **Recall:** exact intersection against shared `.ivecs` ground truth
  (`|returned[:k] ∩ gt[:k]| / k`).
- **Latency:** per-query wall-clock percentiles.
- **Memory:** process RSS during search.

### Current SIFT-1M result — five maintainer-run repetitions (2026-12-14)

Proxicord achieved 99.83% Recall@10, approximately 10,000 QPS, 0.949 ms
median query latency, 5.790 ms p99 latency and approximately 204 MiB final
process RSS on SIFT-1M across five maintainer-run benchmark repetitions using
14 workers.

- Host: Intel Core Ultra 7 255H, Windows 11, 32 GB RAM, 14 usable workers
  (16 requested, LP tier excluded).
- Build: Rust 1.94.0 release build (`cargo build --release`).
- Point: `nprobe=96 rerank=2000 spill=2 nlist=2048 subdim=8`.
- Protocol: burst, 1,000 queries × 3 passes, 2,000 ms settle gaps, fresh index
  build per repetition. All five runs reported `fully_verified` (internal
  pipeline verification, not independent validation).

| Rep | QPS | p50 (µs) | p95 (µs) | p99 (µs) | Max (µs) | RSS final (MiB) | RSS peak (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10,670 | 949 | 2,562 | 5,790 | 23,947 | 205.52 | 779.53 |
| 2 | 10,010 | 849 | 1,810 | 4,086 | 11,987 | 205.52 | 779.85 |
| 3 | 10,949 | 905 | 2,137 | 4,875 | 12,303 | 203.59 | 778.79 |
| 4 | 8,254 | 1,011 | 5,065 | 10,223 | 23,989 | 202.72 | 779.91 |
| 5 | 9,525 | 987 | 3,639 | 8,227 | 10,262 | 202.89 | 779.73 |
| **Median** | **10,010** | **949** | **2,562** | **5,790** | **12,303** | **203.59** | **779.73** |

Recall identical in all five runs: 0.9900 / 0.9983 / 0.9921. CV (n=5): QPS
10.79%, p50 6.90%, p95 43.53%, p99 38.19%, final RSS 0.68%, peak RSS 0.06%.
Raw files and receipts: `artifacts/benchmark-credibility/raw/reps-20261214/`
and `artifacts/benchmark-credibility/receipts/`.

### Historical snapshot — HISTORICAL UNVERIFIED

The tables below are an earlier historical measured snapshot (1,000 queries,
16 workers, single host) that motivated the engine's operating points. Their
original raw receipts are unavailable, so they are not currently reproduced
results and must not be directly compared with the five-run 14-worker result
above. The earlier 13,599 QPS / 1.87 ms p99 figure is HISTORICAL UNVERIFIED.

### Reference snapshot (16 workers, 1,000 queries, historical single-host run)

#### SIFT-1M (`128-d`, 1M vectors)
| Engine | Config | Recall@10 | Recall@100 | QPS | p99 (ms) | RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| **Proxicord** | `nprobe=96 rerank=2000 spill=2` | `0.9983` | `0.9921` | `13,599.0` | `1.87` | `206.0` |
| **FAISS HNSW** | `M=32 efConstruction=256 efSearch=100` | `0.9917` | `0.9598` | `14,143.7` | `2.51` | `2,013.0` |
| **FAISS IVF-PQ+Refine** | `nlist=2048 m=16 nprobe=64 kf=16` | `0.9861` | `0.9655` | `8,297.1` | `9.73` | `1,263.4` |
| **FAISS IVF-PQ** | `nlist=2048 m=16 nprobe=64` | `0.5741` | `0.6369` | `14,489.1` | `5.18` | `706.6` |
| **Redis Vector** | `HNSW M=32 ef_runtime=100` | `0.9921` | `0.9593` | `1,836.1` | `11.99` | `1,967.1` |
| **Qdrant** | `HNSW m=16 hnsw_ef=100` | `0.9984` | `0.9936` | `1,358.9` | `22.05` | `444.8` |
| **USearch** | `HNSW connectivity=32 es=100` | `0.9915` | `0.9580` | `826.3` | `38.58` | `2,620.0` |
| **Milvus** | `HNSW M=16 ef=400` | `0.9991` | `0.9971` | `716.4` | `53.89` | `3,171.3` |

#### Deep-1M (`96-d`, 1M vectors)
| Engine | Config | Recall@10 | Recall@100 | QPS | p99 (ms) | RSS (MB) |
|---|---|---:|---:|---:|---:|---:|
| **Proxicord** | `nprobe=192 rerank=4000` | `0.9963` | `0.9932` | `11,306.0` | `2.89` | `276.2` |
| **FAISS HNSW** | `M=32 efConstruction=256 efSearch=100` | `0.9884` | `0.9572` | `13,240.6` | `2.81` | `4,096.9` |
| **FAISS IVF-PQ+Refine** | `nlist=2048 m=12 nprobe=64 kf=16` | `0.9856` | `0.9676` | `5,872.1` | `31.07` | `3,463.6` |
| **FAISS IVF-PQ** | `nlist=2048 m=12 nprobe=64` | `0.4602` | `0.5490` | `15,652.2` | `3.59` | `3,044.6` |
| **Redis Vector** | `HNSW M=32 ef_runtime=200` | `0.9972` | `0.9870` | `1,453.8` | `15.47` | `1,662.0` |
| **Milvus** | `HNSW M=16 ef=400` | `0.9987` | `0.9951` | `1,021.1` | `49.68` | `2,630.7` |
| **Qdrant** | `HNSW m=16 hnsw_ef=200` | `0.9993` | `0.9981` | `1,000.0` | `40.37` | `454.8` |
| **USearch** | `HNSW connectivity=32 es=100` | `0.9843` | `0.9565` | `800.5` | `36.17` | `4,634.5` |

*(For the high-recall Deep-1M OPQ operating points reaching `0.9990` Recall@10 / `0.9956` Recall@100, see [TUNING.md](TUNING.md).)*

---

## 6. Reproducible competitor harness and ANN-Benchmarks candidate

- **Competitor harness:** `scripts/competitor_harness.py` runs Proxicord (real
  Rust `ExecutionEngine` via `target/release/proxicord_ann_helper`), FAISS HNSW,
  FAISS IVF-PQ, and FAISS IVF-PQ+Refine on the same base, held-out queries and
  exact L2 ground truth. It supports a bounded screening subset
  (`--max-base`, `--max-queries`) and records configuration, timing boundary,
  memory, recall and blockers in JSON. A small screening run (50,000 base
  vectors, 200 queries, single-threaded) is preserved at
  `artifacts/benchmark-credibility/competitor-screening-20261215.json`; it is a
  screening comparison, not a certified matched-recall benchmark.
- **ANN-Benchmarks candidate:** `integrations/ann-benchmarks/` contains a real
  `BaseANN` adapter, Rust helper source, Dockerfile, config, smoke test and PR
  description. Status: ADAPTER CREATED; local smoke test passed against an
  upstream checkout; not submitted. See that directory's README.
- **Certified artifact bootstrap:** `scripts/bootstrap_certified_artifacts.ps1`
  builds and copies the certified indexes into `artifacts/pitch/` without
  overwriting existing files. `artifacts/pitch/sift1m_spill2.index` was
  restored from the verified rep-1 spill-2 build; `deep1m.index` remains
  missing because `datasets/deep1m` is not staged in this checkout.
