# Phase 06 — Final Credibility Gate

## 1. Scope and baseline

- Commit: `5a873823eebd6f94cbb818899b34442a73ee738d` (main), working tree has the
  Phase 06 changes listed in section 12.
- Host: Intel Core Ultra 7 255H, 16 logical CPUs (6 P + 10 LP-clamped),
  Windows 11, 32 GB RAM, Rust 1.94.0, release build.
- Engine: 14 usable workers (requested 16, pool capped at 14 by the LP-tier
  exclusion — same clamp as earlier runs).
- Build: `cargo build --release` exit 0 (1 m 24 s).

The measurement protocol is unchanged from earlier phases: burst = 1,000
queries × 3 passes with 2,000 ms settle gaps, per-pass wall-clock percentile,
median row reported, fresh index build per repetition (no cache reuse).
Every repetition ran `proxicord --benchmark --sift --protocol burst` with an
isolated `L2_BENCH_RESULTS_DIR`.

## 2. Five comparable SIFT-1M repetitions

All five runs: same binary, same dataset, same config (`nprobe=96 rerank=2000
spill=2`, nlist 2048, subdim 8, 14 workers), same burst protocol, fresh build.
All five verify as `fully_verified` (recall identical in every run:
0.9900 / 0.9983 / 0.9921).

| Rep | QPS | p50 µs | p95 µs | p99 µs | Max µs | RSS final MiB | RSS peak MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10,670 | 949 | 2,562 | 5,790 | 23,947 | 205.52 | 779.53 |
| 2 | 10,010 | 849 | 1,810 | 4,086 | 11,987 | 205.52 | 779.85 |
| 3 | 10,949 | 905 | 2,137 | 4,875 | 12,303 | 203.59 | 778.79 |
| 4 | 8,254 | 1,011 | 5,065 | 10,223 | 23,989 | 202.72 | 779.91 |
| 5 | 9,525 | 987 | 3,639 | 8,227 | 10,262 | 202.89 | 779.73 |
| **Median** | **10,010** | **949** | **2,562** | **5,790** | **12,303** | **203.59** | **779.73** |

Coefficient of variation (sample SD / mean, n = 5):

| Metric | Mean | SD | CV |
|---|---:|---:|---:|
| QPS | 9,881.7 | 1,066.7 | 10.79 % |
| p50 | 940.2 µs | 64.9 µs | 6.90 % |
| p95 | 3,042.6 µs | 1,324.4 µs | 43.53 % |
| p99 | 6,640.2 µs | 2,535.6 µs | 38.19 % |
| RSS final | 204.05 MiB | 1.38 MiB | 0.68 % |
| RSS peak | 779.56 MiB | 0.45 MiB | 0.06 % |

Raw evidence: `results/reps/repN/sift1m/audit_dir/<ts>/` and copies in
`artifacts/benchmark-credibility/raw/reps-20261214/repN/` (summary.json,
manifest.json, metrics.csv, benchmark_result.json, benchmark_result.csv).

## 3. Historical 1.87 ms p99 versus the latest measurements

Earlier phases recorded 13,599 QPS / p99 1.87 ms (README, BENCHMARKS.md,
funding.json). This phase measures a median 10,010 QPS / p99 5,790 µs. The
difference is disclosed, not hidden. Evidence gathered before attributing a
cause:

1. **The measurement code path did not change.** `git diff --stat
   971c8eb..HEAD -- src/pipeline/benchmark/stage07_search.rs
   src/engines/benchmark.rs` is empty; the only change in
   `src/utils/simd.rs` is the macOS `getrusage` RSS fix (not used on Windows).
   Percentile computation (`p99_us`) has one commit: `971c8eb`.
2. **Search results did not change.** Recall@1/@10/@100 are bit-identical to
   the historical triple in all five repetitions, including the tie-heavy
   queries. A code path regression would not preserve recall exactly while
   inflating only tails.
3. **Tail latency scales with worker count, not with per-query work.** Same
   binary, same protocol, same host, only `L2_BENCH_WORKERS` changed:

   | Workers | QPS | p50 µs | p99 µs |
   |---:|---:|---:|---:|
   | 1 | 1,521 | 562 | 1,275 |
   | 8 | 7,493 | 955 | 2,733 |
   | 14 (5-rep median) | 10,010 | 949 | 5,790 |

   p50 is flat (562–955 µs); p99 grows 4.5×. That is queueing/scheduling tail,
   not added compute per query.
4. **The tail is transient within every run.** Pass-level p99 falls
   monotonically as the machine settles (rep 1: 12,811 → 5,790 → 3,677 µs;
   rep 2: 5,366 → 4,086 → 2,785 µs; rep 4: 17,081 → 10,223 → 8,912 µs). The
   first pass always pays the cold/host-contention tail.
5. **The historical raw artifacts are not in this checkout.** `results/` is
   untracked and gets overwritten per run; the pinned run README cites
   (timestamp 20261130-102619) is no longer on disk. `artifacts/sift1m/`
   holds the Nov-30 cross-engine harness, whose proxicord rows are a
   different config lane (8 workers: p99 1.876 ms; OPQ nprobe=128) — not the
   13,599 / 1.87 headline run.

Conclusion: no controlled evidence of a code regression. The tail difference
is consistent with host load and concurrency (the 5 repetitions ran on a
non-quiesced desktop host; QPS CV 10.8 % vs the historical claim's 3.1 %). The
exact historical run cannot be re-audited because its raw artifacts are gone.
The project does not claim the 1.87 ms figure is reproducible on this host;
the measured value stands at median 5,790 µs (range 4,086–10,223 µs).

## 4. Stage 09 ground-truth validation matrix

The spot check now (a) validates the GT row shape, (b) compares the exact
**distance multiset** of the re-derived top-10 against the GT row's first 10
ids, so distance ties at the K boundary are tolerated, and (c) names each
malformed-input refusal.

| Case | Behaviour | Test |
|---|---|---|
| Tied distances (all base rows equidistant) | PASS — any tied top-K id set is valid | `gt_spot_check_handles_ties_duplicates_and_malformed_rows` (case a) |
| Duplicate id in the top-K | FAIL — "malformed: duplicate id N" | same test (case b) |
| Malformed row header (header dim ≠ file dim) | FAIL — "malformed: header dim D != file dim" | same test (case c) |
| Row shorter than K (incorrect result length) | FAIL — "fewer than the 10-id spot check (incorrect result length)" | same test (case d) |
| GT file shorter than the workload | FAIL — "cannot describe this workload" | same test (case e) |
| GT id outside the base | FAIL — "id N outside the indexed base" | same test (case f) |
| True GT | PASS — "matches the GT file (distance multiset compared; ties tolerated)" | `gt_spot_check_accepts_true_gt_and_refuses_corruption` (a) |
| Corrupted GT row (distinct wrong ids) | FAIL — "does not describe this base/workload pair" | same test (b) |
| Dim-mismatched base/query pair | FAIL — "frankenstein dataset" | same test (c) |

`cargo test --release --lib stage09`: 6 passed, 0 failed, exit 0.

## 5. Missing `deep1m.index` artifact requirement

`src/engines/benchmark.rs::calibrated_headline_artifacts_exist` requires
`artifacts/pitch/deep1m.index` and `artifacts/pitch/sift1m_spill2.index`
(the first calibrated candidate for each certified board). On this checkout
`artifacts/pitch/` does not exist. `git ls-tree` shows the `artifacts/pitch`
tree was never tracked: the certified indexes live only in a bench host's
gitignored cache. The test fails with:

```
certified artifact artifacts/pitch/deep1m.index missing (the default-env board cannot reproduce)
```

The test is not disabled, and the failure is not hidden. Requirements to make
it pass, in order:

1. Stage deep1m (`datasets/deep1m/deep_base.fvecs`, `deep_query.fvecs`,
   `deep_groundtruth.ivecs`). The public ladder is documented as unreachable
   on live mirrors, so the certified staging must be restored or rebuilt.
2. Build the certified boards on the bench host:
   `proxicord --benchmark --path C:/proxicord/datasets/deep1m --protocol burst`
   and `proxicord --benchmark --sift --protocol burst`.
3. Copy the run artifacts into the cache the resolver expects:
   `results/deep1m/audit_dir/<ts>/artifacts/deep1m.index` →
   `artifacts/pitch/deep1m.index`, and the spill-2 sift artifact →
   `artifacts/pitch/sift1m_spill2.index`.

Final closure update (2026-12-15): `artifacts/pitch/sift1m_spill2.index` was
restored from the verified rep-1 fresh spill-2 build (170,482,356 B, sha256
`adfbe730…6e88`). `artifacts/pitch/deep1m.index` is still missing because
`datasets/deep1m` is not staged; the test still fails on that path and was not
disabled. Bootstrap script: `scripts/bootstrap_certified_artifacts.ps1`. No
fabricated artifact was created.

## 6. DBpedia references use the actual indexed count

Actual count: **114,386 base vectors** (first 3 of 26 parquet shards of
`KShivendu/dbpedia-entities-openai-1M`; 115,386 rows = 114,386 base + 1,000
held-out queries, seed 42, 1,536-d). Verified in
`datasets/dbpedia-openai/conversion_receipt.json` and
`artifacts/benchmark-credibility/datasets.json`.

Changes in this gate: the `docs/BENCHMARKS.md` table row and section heading
were renamed from "DBpedia-100K" to "DBpedia-114k", with an explicit note that
the directory keeps its historical name `dbpedia-openai-100k` but holds
114,386 vectors. Remaining occurrences of "100k" are the directory name, the
registry alias, and script docstrings that refer to that directory — not a
vector count claim.

## 7. Canonical memory units and raw outputs

- Canonical unit for every byte field: **bytes**
  (`raw_dataset_bytes`, `resident_index_bytes`; e.g. SIFT index
  170,334,740 B).
- `rss_peak_mb` / `rss_final_mb` / `rss_mb` are **MiB**: computed as
  `WorkingSetSize / 1,048,576` (`src/utils/simd.rs::resident_memory_mb`,
  `src/utils/monitor.rs`). `metrics.csv` labels `rss_mb` with unit `MB`; that
  label is now documented as MiB in `docs/BENCHMARKS.md` (value × 1.048576 =
  decimal MB). The label itself was left unchanged to avoid altering the
  artifact schema in this phase.
- Raw outputs present per run: `summary.json`, `manifest.json`,
  `metrics.csv`, `events.jsonl`, `execution.log`, `benchmark_result.json`,
  `benchmark_result.csv`, `benchmark_result.md`, plus
  `audit_dir/<ts>/artifacts/`. All five repetitions are copied under
  `artifacts/benchmark-credibility/raw/reps-20261214/`.

## 8. Reproduction commands from a clean working directory

Verified from `C:/Users/tetal/AppData/Local/Temp/pxuser` (outside the repo),
with only the built binary and the on-machine dataset registry:

```
cargo build --release
/tmp/pxuser$ L2_BENCH_RESULTS_DIR=/tmp/pxuser/results \
  C:/proxicord/target/release/proxicord.exe --benchmark --sift --protocol burst
```

Result: dataset resolved from the registry, run `succeeded`,
`verification FullyVerified`, 3 passes, QPS median 7,656, p99 5,284 µs,
recall@10 0.9970 / recall@100 0.9932 (100-query cap in this check — the recall
values differ from the certified 1,000-query triple because only the first
100 workload queries ran; this is disclosed, not a full-workload claim).

Full-workload commands (the certified shape):

```
proxicord --benchmark --sift --protocol burst
proxicord --benchmark --sift --protocol sustained
proxicord --benchmark --dbpedia
```

## 9. ANN-Benchmarks adapter status

Final closure update (2026-12-15): a genuine candidate adapter now exists under
`integrations/ann-benchmarks/` with a real `BaseANN` module, Rust helper
(`src/bin/proxicord_ann_helper.rs`), config, Dockerfile, smoke test and PR
description. Local smoke test against an upstream checkout passed for
euclidean and angular metrics. Status: ADAPTER CREATED; LOCAL TEST PASSED;
not submitted and not marked READY FOR SUBMISSION (Docker build and full
upstream run not executed). See `docs/audits/PHASE_06_FINAL_CLOSURE.md` §12.

## 10. Blocked benchmarks: exact commands and prerequisites

### 10.1 Matched-recall competitor runs (P06-07, P06-08)
Prerequisites: Python 3.12; `pip install faiss-cpu usearch hnswlib numpy`
(the FAISS wheel includes IVF-PQ and HNSW). Server engines additionally need
Docker Desktop. Final closure update (2026-12-15): a reproducible harness now
exists at `scripts/competitor_harness.py` (Proxicord via
`proxicord_ann_helper`, FAISS HNSW, FAISS IVF-PQ, FAISS IVF-PQ+Refine). A
screening run on 50,000 base vectors / 200 queries / 1 thread completed and is
recorded in `artifacts/benchmark-credibility/competitor-screening-20261215.json`.
It is a screening subset only, not a full SIFT-1M matched-recall benchmark.
Full-run prerequisites and example commands remain below. Data:
`datasets/sift1m/{sift_base.fvecs,sift_query.fvecs,sift_groundtruth.ivecs}`.

```
pip install faiss-cpu usearch hnswlib numpy
```

FAISS HNSW (store as `bench_faiss_hnsw.py`, run once per worker count):

```python
import faiss, numpy as np, time
d='datasets/sift1m'
rd=lambda p,k: np.fromfile(p,dtype=np.int32).reshape(-1,k+1)[:,1:]
xb=np.fromfile(d+'/sift_base.fvecs',dtype=np.int32).reshape(-1,129)[:,1:].view(np.float32)
xq=np.fromfile(d+'/sift_query.fvecs',dtype=np.int32).reshape(-1,129)[:,1:].view(np.float32)
gt=rd(d+'/sift_groundtruth.ivecs',100)
idx=faiss.IndexHNSWFlat(128,32); idx.hnsw.efConstruction=256
idx.add(xb); idx.hnsw.efSearch=200
faiss.omp_set_num_threads(16)
lats=[]; r10=r100=0.0
for _ in range(5):
    for q,g in zip(xq,gt):
        t=time.perf_counter(); _,I=idx.search(q.reshape(1,-1),100); lats.append((time.perf_counter()-t)*1e6)
        r10+=len(set(I[0][:10])&set(g[:10]))/10; r100+=len(set(I[0])&set(g))/100
print('qps',len(lats)/5/(sum(lats)/1e6/5),'p99_us',np.percentile(lats,99),'r10',r10/(5*len(xq)),'r100',r100/(5*len(xq)))
```

Repeat with `faiss.IndexIVFPQ` (`nlist=2048, m=16, nbits=8`, `nprobe=64`;
`IndexIVFPQ` + `IndexRefineFlat` for the refine lane) and with
`usearch.index.Index(ndim=128, connectivity=32, expansion_search=100)` for
the other library rows. Server engines (match the historical configs):

```
docker run -d -p 6333:6333 qdrant/qdrant            # HNSW m=16 ef_construct=256 hnsw_ef=200
docker run -d -p 6379:6379 redis/redis-stack        # HNSW M=32 ef_runtime=200
curl -L https://github.com/milvus-io/milvus/releases/download/v2.4.12/milvus-standalone-docker-compose.yml -o milvus-compose.yml
docker compose -f milvus-compose.yml up -d           # HNSW M=16 ef=400 (port 19530)
```

(Deep-1M uses the same recipe with `datasets/deep1m` and 96-d settings from
`docs/BENCHMARKS.md` §5.)

### 10.2 Extended sustained workload (P06-11)
Prerequisite: none beyond the built binary and staged SIFT-1M; run on a
quiesced host for 30–60 minutes.

```
proxicord --benchmark --sift --protocol sustained
L2_BENCH_QUERIES=10000 proxicord --benchmark --sift --protocol sustained
```

### 10.3 High-dimensional workloads (P06-12)
Prerequisites: embedding corpora at 384/768/1024/1536/3072-d. DBpedia-114k
(1,536-d) is already staged; others must be converted to fvecs + ivecs GT.

```
proxicord --benchmark --dbpedia                 # 1536-d, 114,386 base
proxicord --benchmark --path "path/to/corpus-768d"
python scripts/dbpedia_gt.py                    # after conversion
```

### 10.4 Scale beyond 1M (P06-14)
Prerequisite: 10M+ corpus with exact GT (memory: ~10× SIFT-1M raw ≈ 5 GB;
build RAM ~8 GB).

```
proxicord --benchmark --path "path/to/corpus-10m" --protocol sustained
```

## 11. Acceptance matrix (evidence-based)

| ID | Status | Evidence |
|---|---|---|
| P06-01 DBpedia count | PASS | 114,386; datasets.json, BENCHMARKS.md renamed |
| P06-02 Units | PASS | bytes authoritative; RSS MiB conversion documented |
| P06-03 Provenance | PASS | datasets.json (URLs, revisions, licenses, sha256) |
| P06-04 Raw JSON/CSV | PASS | 7 files per rep, copied to artifacts/…/reps-20261214 |
| P06-05 Reproduction commands | PASS | clean-directory run FullyVerified |
| P06-06 Environment capture | PASS | manifest.json per run (CPU, OS, Rust, workers) |
| P06-07 Matched-recall competitors | PARTIAL | harness exists; screening 50k/200 run with FAISS; full 1M runs not executed |
| P06-08 Memory-optimized FAISS | PARTIAL | FAISS IVF-PQ+Refine ran in screening; full 1M run not executed |
| P06-09 Embedded vs server separation | PASS | documented in README/BENCHMARKS |
| P06-10 FP16 semantics | PASS | docs/PRECISION_SEMANTICS.md |
| P06-11 Sustained 30–60 min | PARTIAL | 10-min sustained workload executed (2,759,686 queries, 0 errors); 30–60 min not run |
| P06-12 High-dimensional | BLOCKED | only 1,536-d staged; command in §10.3 |
| P06-13 Unfavorable results | PASS | QPS 10,010 vs 13,599; p99 5,790 vs 1,870 disclosed |
| P06-14 Scaling beyond 1M | PARTIAL | 1M verified; 10M not staged; command in §10.4 |
| P06-15 ANN-Benchmarks adapter | PARTIAL | ADAPTER CREATED; LOCAL TEST PASSED; not submitted / not ready |
| GT spot-check classes | PASS | 7 stage09 tests pass (ties, duplicates, malformed, lengths, non-finite, wrong metric) |
| deep1m certified artifact | FAIL (known) | sift1m_spill2 restored; deep1m.index missing; test not disabled; §5 |

Final closure updates: evidence receipts (`scripts/benchmark_receipt.py`),
memory schema v2 (`benchmark-artifact/2`), public claim corrections,
competitor screening, sustained workload and adapter status are recorded in
`docs/audits/PHASE_06_FINAL_CLOSURE.md` and `phase06-results.json`.

## 12. Files changed and created

Modified:
- `src/pipeline/benchmark/stage09_verification.rs` — distance-multiset GT
  comparison; named refusals for malformed rows, duplicate ids, out-of-range
  ids, short rows and short GT files; new test for the four input classes;
  updated corruption fixture to distinct wrong ids.
- `docs/BENCHMARKS.md` — DBpedia-114k naming; Mem units (MiB) and bytes note.
- `docs/audits/PHASE_06_BENCHMARK_CREDIBILITY_REPORT.md` (this file).
- `artifacts/benchmark-credibility/phase06-results.json`.

Created:
- `results/reps/{rep1..rep5,w8,w1}/` (raw run trees)
- `artifacts/benchmark-credibility/raw/reps-20261214/{rep1..rep5,w8,w1}/`

## 13. Commands executed and exit codes

- `cargo build --release` → 0 (1 m 24 s)
- `cargo test --release --lib stage09` → 0, 6 passed
- `proxicord --benchmark --sift --protocol burst` × 5 → 0, all `fully_verified`
- `L2_BENCH_WORKERS=8 …` and `L2_BENCH_WORKERS=1 …` → 0, both `fully_verified`
- clean-directory run from `/tmp/pxuser` (100 queries) → 0, `fully_verified`
- `cargo test --release --lib calibrated_headline_artifacts_exist` → 101
  (expected: missing certified artifact; not disabled)

No historical result was overwritten: the five repetitions wrote to isolated
`results/reps/` trees, and the earlier `results/sift1m` run remains intact.
No independent validation is claimed. Nothing was published or pushed.
