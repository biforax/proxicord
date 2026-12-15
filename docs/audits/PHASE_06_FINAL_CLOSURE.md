# Phase 06 — Final Closure

**Date:** 2026-12-15
**Baseline commit:** `5a873823eebd6f94cbb818899b34442a73ee738d` (working tree contains uncommitted Phase 06 changes; nothing was committed or pushed)
**Decision:** Phase 06 is closed as an **internal credibility milestone** (PASS with documented limitations). Independent benchmark acceptance remains **PENDING**. No independent validation is claimed.

---

## 1. Final benchmark evidence inventory

| Evidence | Location | Integrity |
|---|---|---|
| Five SIFT-1M burst repetitions, raw JSON/CSV/log copies | `artifacts/benchmark-credibility/raw/reps-20261214/rep1..rep5/` | 9 files per rep, SHA-256 recorded in receipts |
| Worker diagnostics (1, 8 workers) | `artifacts/benchmark-credibility/raw/reps-20261214/{w1,w8}/` | Raw files preserved |
| Full audit trees (live run dirs) | `results/reps/{rep1..rep5,w1,w8}/sift1m/audit_dir/<ts>/` | Includes `events.jsonl`, `execution.log`, index artifact |
| Append-only receipts | `artifacts/benchmark-credibility/receipts/rep1..rep5.json`, `SHA256SUMS` | `python scripts/benchmark_receipt.py verify` → all 5 verified, 15 files each |
| Receipt contents | `repN.json` | Source revision, working-tree dirty flag, compiler (`rustc 1.94.0`), config, dataset fingerprint, measured summary, raw/audit file hashes, index artifact hash |
| Rep-1 generated index artifact | `artifacts/pitch/sift1m_spill2.index` | 170,482,356 B, copied unchanged from the verified rep-1 fresh spill-2 build |
| Competitor screening record | `artifacts/benchmark-credibility/competitor-screening-20261215.json` | Screening only (50k base, 200 queries) |
| Sustained workload record | `artifacts/benchmark-credibility/sustained-10min-20261215.json` | 10-minute run, real engine/index |
| Historical claims audit | `artifacts/benchmark-credibility/historical-claims.json` | Historical figures classified |

`scripts/benchmark_receipt.py` enforces append-only behaviour: an existing receipt is never overwritten (`open(..., "x")`), and `create` cross-checks the raw summary against the reported results before issuing a receipt. New pipeline runs also record `run_id` (the unique audit directory name) in summary, manifest, board JSON and `RunSummary.search`.

The earlier SIFT-1M run (`results/sift1m/audit_dir/20261214-182458`) was not overwritten. The historical 13,599 QPS / 1.87 ms p99 raw receipts remain absent from this checkout.

## 2. Verified five-run summary

Five repetitions, 14 usable workers (16 requested, clamped by LP-tier exclusion), SIFT-1M, burst protocol (1,000 queries × 3 passes, 2,000 ms settle), fresh index build each run, config `nprobe=96 rerank=2000 spill=2 nlist=2048 subdim=8`.

| Metric | Median | CV (n=5) |
|---|---:|---:|
| Recall@1 / @10 / @100 | 0.9900 / 0.9983 / 0.9921 (identical all runs) | — |
| QPS | 10,010 | 10.79% |
| p50 | 949 µs | 6.90% |
| p95 | 2,562 µs | 43.53% |
| p99 | 5,790 µs (range 4,086–10,223 µs) | 38.19% |
| Max query (median rep) | 12,303 µs | — |
| Final RSS | 203.59 MiB | 0.68% |
| Peak RSS | 779.73 MiB | 0.06% |

All five runs reported `fully_verified`. This is the pipeline's internal verification label, not independent validation or production certification. Receipt cross-checks against `artifacts/benchmark-credibility/phase06-results.json` passed for all five reps.

## 3. Historical claim corrections

- Public SIFT-1M claim changed from 13,599 QPS / 1.87 ms p99 / 206 MB to the five-run median wording: *"Proxicord achieved 99.83% Recall@10, approximately 10,000 QPS, 0.949 ms median query latency, 5.790 ms p99 latency and approximately 204 MiB final process RSS on SIFT-1M across five maintainer-run benchmark repetitions using 14 workers."*
- All earlier cross-engine, DEEP-1M and DBpedia tables are now explicitly under a **Historical Snapshot — HISTORICAL UNVERIFIED** heading. Old comparison claims were reworded as historical-snapshot claims and are not compared with the current 14-worker five-run result.
- `funding.json`, `README.md`, `docs/BENCHMARKS.md`, `docs/ARCHITECTURE.md`, `docs/TUNING.md`, `docs/KNOWN_LIMITATIONS.md`, `ROADMAP.md`, `docs/VECTOR_REQUIREMENTS.md` and CLI help text were audited and corrected. No claim of independent validation is made.
- Public charts remain the historical snapshot and are now labeled as such in README.
- Website repository (`C:/frontend-2`) was not modified; it was not confirmed as an authorized Proxicord property in this session. External website content remains to be synced by its owner.

## 4. Public documentation changes

- `README.md`: current five-run SIFT-1M result table with host/compiler/config/protocol; historical snapshot clearly labeled; comparison blockquotes marked historical; DBpedia naming updated; command reference updated.
- `docs/BENCHMARKS.md`: current five-run table; memory schema (`benchmark-artifact/2`, byte/MiB fields, legacy MiB semantics); receipt workflow; competitor harness and ANN-Benchmarks candidate status; DBpedia-114k naming.
- `docs/ARCHITECTURE.md`: historical labels for certified boards and QPS; DBpedia-114k note; current memory result.
- `docs/KNOWN_LIMITATIONS.md`: adds historical-unverified note, certified artifact bootstrap limitation, ANN-Benchmarks candidate status.
- `docs/TUNING.md`: `rss_mb` legacy MiB clarification.
- `docs/VECTOR_REQUIREMENTS.md`, `ROADMAP.md`: DBpedia-114k naming.
- `funding.json`: replaced old headline paragraph with current five-run median and historical classification.
- `src/cli/mod.rs`: CLI dataset label DBpedia-114k.
- `.gitignore`: lightweight `artifacts/benchmark-credibility/` receipts/raw JSON/CSV/logs re-included for public distribution; large indexes/datasets remain ignored.

## 5. Tail latency diagnostic results

Controlled runs used the same binary, dataset, query selection, config and protocol; only worker count changed. CPU peak is the pipeline's sampled aggregate value.

| Workers (requested → created) | QPS | p50 µs | p95 µs | p99 µs | Max µs | CPU peak % | RSS final MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 → 1 | 1,521 | 562 | 1,123 | 1,275 | 1,429 | 63.25 | 199.31 |
| 8 → 8 | 7,493 | 955 | 2,271 | 2,733 | 2,919 | 56.50 | 201.60 |
| 14 (5-run median; 16 requested → 14 created) | 10,010 | 949 | 2,562 | 5,790 | 12,303 | 59.29–76.82 | 203.59 |

Findings:
- Higher concurrency raises throughput (1,521 → 7,493 → 10,010 QPS) and raises tail latency (p99 1,275 → 2,733 → 5,790 µs) while p50 stays nearly flat (562–955 µs). This is queueing/scheduling tail behaviour, not added per-query compute.
- A 16-worker run is not distinct on this host: the engine clamps requested 16 to 14 usable cores (LP tier excluded); all five repetitions requested 16 and ran 14.
- Within-run pass-level p99 falls in most reps (cold first pass pays the largest tail). Host load/concurrency varies between runs (p99 CV 38.19%).
- No implementation defect was demonstrated by the controlled runs. The exact historical 1.87 ms run cannot be re-audited (raw artifacts absent).
- **Root cause: ROOT CAUSE UNCONFIRMED.**
- **Alternative operating point (documented, not made default):** 8 workers gives 7,493 QPS with p99 2,733 µs vs 14 workers at 10,010 QPS with p99 5,790 µs — a lower-tail option for latency-sensitive use. Default operating point unchanged.

## 6. Ground-truth verification findings

`src/pipeline/benchmark/stage09_verification.rs` now:
- Compares the exact **distance multiset** of the re-derived top-10 (streaming squared-L2 over the actual base) against the GT row's first 10 ids, with tolerance `|a-b| <= 1e-4 * (1+|a|)`; ties at the K boundary are tolerated without accepting materially wrong neighbors.
- Names refusals for duplicate ids, out-of-range ids, malformed row headers, GT rows shorter than K, GT files shorter than the workload, dimension mismatches, and (new) non-finite query/base values or distances. The previous `partial_cmp().unwrap()` panic path on non-finite distances is removed.
- GT integrity verification is separate from approximate recall evaluation in stage 08.

Test matrix (all in `cargo test --release --lib stage09`: **7 passed, 0 failed, exit 0**):
- true GT (PASS), tied distances (PASS), duplicate id (FAIL named), out-of-range id (FAIL named), malformed header (FAIL named), row shorter than K (FAIL named), GT file shorter than workload (FAIL named), corrupted ids (FAIL named), dim mismatch (FAIL named), non-finite query (FAIL named), non-finite base (FAIL named), wrong metric (dot-product GT on L2 corpus) (FAIL named).

## 7. Certified index artifact status

- Required paths: `artifacts/pitch/deep1m.index`, `artifacts/pitch/sift1m_spill2.index`.
- Current state: `sift1m_spill2.index` restored from the verified rep-1 fresh spill-2 build (170,482,356 B). `deep1m.index` is **missing** because `datasets/deep1m` is not staged in this checkout.
- Test `engines::benchmark::tests::calibrated_headline_artifacts_exist` remains enabled and **FAILS** with `certified artifact artifacts/pitch/deep1m.index missing (the default-env board cannot reproduce)`. It was not disabled or weakened. (On a fresh clone with no `artifacts/` directory the test's existing skip-honest branch prints a skip; that behavior was not changed.)
- Bootstrap script: `scripts/bootstrap_certified_artifacts.ps1` builds deep1m/sift through the real pipeline and copies artifacts without overwriting. Prerequisite: staged `datasets/deep1m` and `target/release/proxicord.exe`.
- Provisioning should stay separate from a lightweight CI profile, while the certified-artifact validation gate remains armed on bench-equipped hosts.

## 8. DBpedia correction status

- Direct check: `datasets/dbpedia-openai/conversion_receipt.json` gives `base_docs: 114386`; base fvecs size 703,245,128 B / 6,148 B per record = 114,386 records (1,536-d). `dbpedia_openai_query.fvecs` has 1,000 rows. Index metadata for staged runs reports 114,386 base vectors.
- Display name: **DBpedia-114k** (directory name `dbpedia-openai-100k` kept for compatibility and documented).
- Public references updated in README, BENCHMARKS, ARCHITECTURE, ROADMAP, VECTOR_REQUIREMENTS, CLI label. Historical audit documents retain old names only in historical context. No million-vector DBpedia benchmark is claimed.

## 9. Memory unit schema changes

- Schema version `benchmark-artifact/2` added to `summary.json`, `manifest.json`, and `benchmark_result.json`.
- Canonical fields added: `rss_peak_bytes`, `rss_peak_mib`, `rss_final_bytes`, `rss_final_mib`, plus search-level `rss_bytes`, `rss_mib`; `metrics.csv` adds `rss_final_mib`, `rss_final_bytes`, `rss_peak_mib`, `rss_peak_bytes`.
- Legacy fields `rss_mb`, `rss_peak_mb`, `rss_final_mb` are retained unchanged with MiB values; the legacy `metrics.csv` `rss_mb` row keeps its historical `MB` label and is documented as MiB. Historical artifacts are not reinterpreted.
- Conversion helpers: `src/utils/units.rs` (`mib_to_bytes`, `bytes_to_mib`, `mib_to_mb_decimal`), with regression tests (`utils::units` 2 passed).
- Board rendering and console output print legacy fields with explicit "(value in MiB)" labels and the new MiB/bytes fields; `cli::results` board test asserts schema version and byte/MiB fields (2 passed).

## 10. Competitor harness status

- Harness: `scripts/competitor_harness.py` (real Proxicord engine via `proxicord_ann_helper`, FAISS HNSW, FAISS IVF-PQ, FAISS IVF-PQ+Refine). Controls base, query subset, exact L2 ground truth, recall intersection definition, single-thread timing, configs and memory reporting.
- Runtime dependency check: `faiss-cpu 1.13.2` was installed; all four engines ran.
- Executed screening run (50,000 base vectors of SIFT-1M, 200 held-out queries, k=100, 1 thread, exact L2 GT recomputed over the subset) → `artifacts/benchmark-credibility/competitor-screening-20261215.json`:

| Engine | Config | Recall@10 | Recall@100 | QPS | p50 µs | p99 µs | RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| Proxicord | nprobe=96 rerank=2000 spill=2 nlist=447 subdim=8 | 1.0000 | 1.0000 | 3,802 | 281 | 381 | 13.62 |
| FAISS HNSW | M=32 efC=256 efSearch=200 | 1.0000 | 0.9993 | 4,646 | 200 | 322 | 76.54 |
| FAISS IVF-PQ | nlist=447 m=16 nbits=8 nprobe=64 | 0.6765 | 0.7511 | 8,454 | 105 | 156 | 81.45 |
| FAISS IVF-PQ+Refine | nlist=447 m=16 nprobe=64 k_factor=16 | 0.9995 | 0.9946 | 2,226 | 436 | 512 | 82.41 |

- **Status: PARTIAL.** This is a screening subset, single-threaded, with a disclosed timing-boundary difference (Proxicord timed inside Rust around `ExecutionEngine::execute`; FAISS timed in Python around `Index.search`). It is **not** a full SIFT-1M matched-recall benchmark and must not be presented as one. Full 1M runs and server engines remain unexecuted.

## 11. Sustained workload results

Executed one real 10-minute sustained workload on the restored SIFT-1M spill-2 index (`artifacts/pitch/sift1m_spill2.index`) using `proxicord_ann_helper sustain` (real `ExecutionEngine`, forced Balanced path, nprobe=96, rerank=2000, k=100, 14 workers, 10,000-query SIFT workload looped). Result JSON: `artifacts/benchmark-credibility/sustained-10min-20261215.json`.

| Metric | Measured |
|---|---:|
| Elapsed wall time | 600.3 s (10.0 min) |
| Completed queries | 2,759,686 |
| Errors | 0 |
| Throughput (overall) | 4,597 QPS |
| p50 / p95 / p99 / max | 1,875 / 7,354 / 21,072 / 132,512 µs |
| Recall@10 mean (sampled every query vs SIFT GT) | 0.99880 |
| RSS during run | 185.93 → 205.75 MiB (peak 207.88 MiB) |
| RSS final (after percentile sort buffer) | 222.99 MiB |
| Process CPU utilization (average) | 63.60% |
| Temperature / frequency | not available without external OS sensor tooling |

Observations:
- No query errors. Throughput declined gradually from ~5,050 QPS in the first minute to ~4,537 QPS in the last minute (first-quarter 4,776 QPS vs last-quarter 4,514 QPS, about −5.5%). Tail latency was higher than the burst board (p99 21.1 ms vs 5.79 ms) under continuous 14-worker load.
- RSS rose slowly during the run (~186 → ~206 MiB) and did not grow without bound; the 222.99 MiB final reading is after allocating the 2.76M-sample latency sort buffer, not during steady state.
- This is a separate sustained-load diagnostic with a forced Balanced path; it is not a 30–60 minute reliability test (that remains Phase 07 work) and its recall value differs slightly from the routed burst board's 0.9983.
- **Status: PASS for the ≥10-minute requirement; 30–60 minute run NOT RUN.**

## 12. ANN-Benchmarks adapter status

- Files created under `integrations/ann-benchmarks/`: `ann_benchmarks/algorithms/proxicord/{__init__.py,module.py,config.yml}`, `install/Dockerfile.proxicord`, `smoke_test.py`, `README.md`, `PR_DESCRIPTION.md`, `algos_entry.yaml`.
- Implementation is genuine: `fit(X)` writes framework-provided vectors to a temporary fvecs and builds a fresh index through `src/bin/proxicord_ann_helper.rs` (`IvfIndex::build` + `StorageEngine`); queries run through the real `ExecutionEngine` over a persistent helper pipe; `set_query_arguments(nprobe, rerank)` is applied per query; `done()` releases the process and temp files. No prebuilt dataset-specific index is used.
- Metric support: euclidean (squared L2) and angular (normalize base and queries; squared-L2 order equals cosine order on unit vectors; Proxicord has no native cosine metric).
- Local integration test executed against a shallow clone of upstream `erikbern/ann-benchmarks`: **ADAPTER SMOKE TEST PASSED** — euclidean and angular, two query-argument settings, synthetic 2,000 × 32 vectors, recall@10 = 1.000, valid IDs, cleanup verified.
- **Status: ADAPTER CREATED; LOCAL TEST PASSED.** It is **not** marked READY FOR SUBMISSION: the Dockerfile was not built, a full ANN-Benchmarks `run.py` experiment was not executed, and no upstream submission was made.

## 13. Actual test results

| Command | Exit | Result |
|---|---:|---|
| `cargo check --locked --all-targets` | 0 | Passed (2 pre-existing warnings in tests) |
| `cargo test --release --lib stage09` | 0 | 7 passed, 0 failed |
| `cargo test --release --lib units::` | 0 | 2 passed, 0 failed |
| `cargo test --release --lib cli::results` | 0 | 2 passed, 0 failed |
| `cargo test --locked --release` | 101 | Lib: 461 passed, **1 failed**, 1 ignored. Failing: `engines::benchmark::tests::calibrated_headline_artifacts_exist` (missing `artifacts/pitch/deep1m.index`, known). Ignored: `engines::retrieval::tests::two_tier_filter_loss_audit_synthetic` (pre-existing). Cargo stopped after the lib-test failure; remaining integration targets did not run in this command. |
| `cargo build --release` | 0 | Passed (1 m 38 s final rebuild) |
| `python scripts/benchmark_receipt.py verify` | 0 | 5 receipts, 15 files each verified |
| Competitor screening harness | 0 | All 4 engines ran (screening 50k/200) |
| ANN adapter smoke test | 0 | ADAPTER SMOKE TEST PASSED |
| `cargo test --release --lib calibrated_headline_artifacts_exist` | 101 | Expected known failure (missing deep1m certified artifact; test not disabled) |

## 14. Files created and modified

Modified (Phase 06 closure):
- `.gitignore` — lightweight benchmark evidence exceptions.
- `README.md` — five-run result, historical labeling, DBpedia naming.
- `docs/BENCHMARKS.md` — current result, schema/memory, receipts, harness/adapter status, DBpedia-114k.
- `docs/ARCHITECTURE.md` — historical labels, DBpedia-114k, current memory.
- `docs/TUNING.md` — memory field clarification.
- `docs/KNOWN_LIMITATIONS.md` — historical/artifact/adapter limitations.
- `docs/VECTOR_REQUIREMENTS.md`, `ROADMAP.md` — DBpedia-114k naming.
- `funding.json` — updated public performance description.
- `src/cli/mod.rs` — DBpedia-114k label.
- `src/cli/results.rs` — schema version/run_id, MiB/bytes labels, tests.
- `src/pipeline/benchmark/stage09_verification.rs` — GT distance-multiset validation, non-finite refusals, new tests.
- `src/pipeline/benchmark/stage10_results.rs` — schema version, run_id, canonical byte/MiB fields, legacy preservation.
- `src/utils/mod.rs` — registers `units`.
- `docs/audits/PHASE_06_BENCHMARK_CREDIBILITY_REPORT.md` — final closure addendum/updates.
- `artifacts/benchmark-credibility/phase06-results.json` — final closure record.
- `artifacts/benchmark-credibility/historical-claims.json` (existing) — reviewed.

Created:
- `src/utils/units.rs` — memory-unit helpers + regression tests.
- `src/bin/proxicord_ann_helper.rs` — ANN-Benchmarks build/serve/bench/sustain helper.
- `scripts/benchmark_receipt.py` — append-only receipt create/verify tool.
- `scripts/bootstrap_certified_artifacts.ps1` — certified index bootstrap script.
- `scripts/competitor_harness.py` — reproducible competitor harness.
- `integrations/ann-benchmarks/` — adapter, config, Dockerfile, smoke test, README, PR description, algos entry.
- `docs/audits/PHASE_06_FINAL_CLOSURE.md` — this document.
- `artifacts/benchmark-credibility/receipts/rep1..rep5.json`, `SHA256SUMS`.
- `artifacts/benchmark-credibility/raw/reps-20261214/rep{1..5,w1,w8}/{events.jsonl,execution.log,artifact.json}` (copied into raw evidence; originals remain in `results/reps/`).
- `artifacts/benchmark-credibility/competitor-screening-20261215.json`.
- `artifacts/benchmark-credibility/sustained-10min-20261215.json`.
- `artifacts/pitch/sift1m_spill2.index` (generated index artifact, gitignored).

## 15. Remaining blockers

1. `artifacts/pitch/deep1m.index` missing because `datasets/deep1m` is not staged; certified-artifact test remains red by design.
2. Full SIFT-1M competitor matched-recall runs and server engines were not executed; only the 50k/200 single-thread screening ran.
3. High-dimensional workloads beyond 1536-d and 10M+ scale corpora are not staged.
4. ANN-Benchmarks Docker image and full `run.py` experiment were not run; adapter not submitted.
5. External website content (`C:/frontend-2`) not modified; owner must sync the corrected claims.
6. Independent reproduction/acceptance remains pending; no external party has validated these results.
7. 30–60 minute sustained run not executed; the 10-minute run was executed.

## 16. Required external actions

- Stage DEEP-1M and run `scripts/bootstrap_certified_artifacts.ps1`, then re-run `cargo test --release --lib calibrated_headline_artifacts_exist`.
- Run the full 1M competitor harness on a quiesced host and optionally install/server engine comparisons separately.
- Build the ANN-Benchmarks Docker image and run an upstream `run.py` experiment before requesting submission review; submit only with maintainer approval.
- Sync public website claims with the five-run median wording and historical labels.
- Remove the `working_tree_dirty` condition by committing approved Phase 06 changes (not done in this task).

## 17. Final git diff summary

Tracked files modified by this closure (uncommitted): `.gitignore` (+15 lines), `README.md` (+~100 lines), `docs/ARCHITECTURE.md`, `docs/BENCHMARKS.md`, `docs/TUNING.md`, `funding.json`, `src/cli/mod.rs`, `src/cli/results.rs`, `src/pipeline/benchmark/stage09_verification.rs`, `src/pipeline/benchmark/stage10_results.rs`, `src/utils/mod.rs`. New files: `src/utils/units.rs`, `src/bin/proxicord_ann_helper.rs`, `scripts/benchmark_receipt.py`, `scripts/bootstrap_certified_artifacts.ps1`, `scripts/competitor_harness.py`, `integrations/ann-benchmarks/**`, `docs/audits/PHASE_06_FINAL_CLOSURE.md`, plus lightweight `artifacts/benchmark-credibility/` evidence (receipts, raw copies, results JSONs).

The working tree also contains pre-existing uncommitted changes from earlier Phase 06 / documentation work (`.github/*`, `Cargo.toml`, `CONTRIBUTING.md`, `SECURITY.md`, several untracked docs/examples). They were preserved and not reverted. No commit, push, publish, package release or external pull request was performed. No retrieval algorithm or ANN architecture was changed.

## 18. Explicit Phase 06 closure decision

**CLOSED as an internal credibility milestone — PASS with documented limitations.**

- Benchmark evidence is permanently preserved with append-only SHA-256 receipts.
- Public claims now match available evidence; historical figures are clearly classified HISTORICAL UNVERIFIED.
- Ground-truth verification is hardened and tested; all stage09 tests pass.
- DBpedia naming and memory units are accurate and unambiguous for new artifacts; legacy fields are documented and preserved.
- Actual failures and blockers are disclosed (deep1m certified artifact, full competitor runs, high-d/10M datasets, external validation).
- No retrieval architecture or new ANN algorithm was introduced. No historical result was overwritten. Nothing was committed, pushed, published or submitted. No independent validation is claimed.
- **Independent benchmark acceptance: PENDING.**
