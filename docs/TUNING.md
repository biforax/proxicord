# Proxicord Tuning Guide

Proxicord exposes build-time index parameters and query-time search budgets in `L2Config` (`src/engines/config.rs`) along with environment overrides for benchmarking and runtime control. Tuning balances **throughput (QPS)**, **tail latency (`p95`/`p99`)**, **accuracy (`Recall@10` / `Recall@100`)**, and **memory footprint (`rss_final_mib` / `rss_final_bytes`; legacy `rss_mb` holds MiB values)**.

---

## 1. Build-Time & Search-Time Parameters

| Parameter | Phase | Default (`L2Config`) | Env Override | Effect |
|---|---|---|---|---|
| `nlist` | Build | `2048` | — | Number of IVF Voronoi centroids. Larger `nlist` reduces vectors per list (higher QPS per `nprobe`), at higher k-means build time. |
| `subdim` | Build | `8` | `L2_SUBDIM` | Dimensions per PQ8 subquantizer (`M = dim / subdim` bytes per code). Smaller `subdim` improves PQ accuracy at slightly higher code memory and scan cost. |
| `spill` | Build | `1` | `L2_SPILL` | Multi-assignment factor at build time. `spill = 2` assigns boundary vectors to 2 lists, raising recall at fixed `nprobe` while increasing index size. |
| `opq` | Build | `false` *(dataset-tuned)* | — | Enables `OpqRotation` before residual PQ8 encoding; strongly recommended for correlated float embeddings (Deep-1M). |
| `rerank_precision` | Build | `RerankPrecision::Auto` | `L2_RESIDUAL` / config | `Auto` picks `U8` (1 B/dim, lossless) for `[0, 255]` integer data and `F16` (2 B/dim) for floats; `P4K`–`P10K` provide sub-byte/byte Lloyd codebooks. |
| `balanced_nprobe` | Search | `144` | `L2_BALANCED_NPROBE` | Number of coarse IVF lists scanned per query on `ExecutionPath::Balanced`. Primary lever for `Recall@100`. |
| `balanced_rerank` | Search | `1200` | `L2_BALANCED_RERANK` | Number of top PQ8 candidates passed to exact `RerankStore` scoring. Primary lever for `Recall@1` / `Recall@10` ordering. |
| `workers` | Search | auto (`num_cpus`) | `L2_BENCH_WORKERS` | Concurrent worker threads for batch/multi-client search. |

---

## 2. How Each Knob Affects QPS, Recall@10, & RAM

### A. `nprobe` vs. `rerank` (Throughput vs. Recall)
1. **`nprobe` controls candidate coverage (`Recall@100`):**
   - Scan work scales linearly as `nprobe * (N / nlist)` vectors per query.
   - If `Recall@100` is below your target, true neighbors are missing from the scanned lists — increase `nprobe` (or build with `spill = 2` / `OPQ`).
2. **`rerank` controls top-`k` ranking accuracy (`Recall@1` / `Recall@10`):**
   - PQ8 quantization introduces small distance ordering errors among close candidates. Exact `RerankStore` scoring eliminates those errors within the top-`rerank` pool.
   - If `Recall@100` is already high (`>= 0.99`) but `Recall@1` or `Recall@10` lags, increase `rerank` before increasing `nprobe` — exact scoring on 1,200–2,400 vectors is much cheaper than scanning additional IVF lists.

#### Measured `nprobe` / `rerank` sweep (16 workers, historical single-host sweep)

| Dataset | Config | Recall@1 | Recall@10 | Recall@100 | QPS | p99 (ms) | RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **SIFT-1M** | `nprobe=144 rerank=1200` | `0.9890` | `0.9970` | `0.9910` | `6,466.9` | `6.24` | `162.8` |
| **SIFT-1M** | `nprobe=144 rerank=2400` | `0.9890` | `0.9983` | `0.9963` | `5,957.0` | `6.43` | `162.9` |
| **SIFT-1M** | `nprobe=224 rerank=1200` | `0.9900` | `0.9985` | `0.9935` | `4,782.4` | `8.59` | `162.9` |
| **SIFT-1M** | `nprobe=320 rerank=2400` | `0.9900` | `0.9993` | `0.9984` | `3,581.5` | `10.17` | `162.9` |
| **Deep-1M** | `nprobe=144 rerank=1200` | `0.9940` | `0.9880` | `0.9365` | `10,211.9` | `5.33` | `219.1` |
| **Deep-1M** | `OPQ nprobe=128 rerank=2000` | `0.9970` | `0.9953` | `0.9806` | `5,876.9` | `6.37` | `219.4` |
| **Deep-1M** | `OPQ nprobe=192 rerank=4000` | `0.9990` | `0.9981` | `0.9921` | `4,167.2` | `7.93` | `219.3` |
| **Deep-1M** | `OPQ nprobe=256 rerank=4000` | `0.9990` | `0.9990` | `0.9956` | `3,519.6` | `9.86` | `219.5` |

### B. Memory Footprint (`RerankPrecision` & `nlist`)
- **`RerankStore` dominates RAM:** At 1M vectors, `U8` uses `~163 MB` total process RSS on SIFT-1M (`128-d`), and `F16` uses `~219 MB` total process RSS on Deep-1M (`96-d`).
- **Tighter RAM budgets:** Use `P4K` (`0.5 B/dim`), `P6K` (`0.75 B/dim`), `P8K` (`1.0 B/dim`), or `P10K` (`1.25 B/dim`) when `F16` exceeds your memory ceiling on high-dimensional float corpora (e.g., `960-d` or `1536-d`).

### C. Adaptive Rerank Budget (`L2_ADAPT_RERANK`)
Enable `L2_ADAPT_RERANK=1` (`src/engines/retrieval.rs`) to dynamically trim the exact-rerank pool on queries with a decisive PQ score margin:
- `L2_RERANK_MIN` (default `256`): Minimum exact candidates evaluated on easy queries.
- `L2_RERANK_MAX`: Optional hard ceiling on adaptive rerank candidates.

### D. Worker Thread Scaling (`workers`)
Measured `proxicord` scaling across `1 → 8 → 16` workers (`nprobe=144 rerank=1200`, historical single-host sweep):

| Dataset | 1 Worker QPS (p99) | 8 Workers QPS (p99) | 16 Workers QPS (p99) |
|---|---|---|---|
| **SIFT-1M** | `1,591.9 QPS` (`1.43 ms`) | `7,648.9 QPS` (`1.73 ms`) | `6,466.9 QPS` (`6.24 ms`) |
| **Deep-1M** | `1,724.2 QPS` (`1.23 ms`) | `10,516.8 QPS` (`1.27 ms`) | `10,211.9 QPS` (`5.33 ms`) |

- **Latency-sensitive workloads:** Pin `workers` to physical performance cores (`8` on a 16-logical-core hybrid CPU) to keep `p99` under `2 ms` with minimal contention.
- **High-concurrency throughput:** Scale up to logical core count; monitor `p99_ms` and thermal/power throttling on mobile/laptop parts.
