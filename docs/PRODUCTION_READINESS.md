# Proxicord Production Readiness (Phase 07)

This is a workload-specific assessment. There is no blanket
"production-ready" claim.

## Classification

| Area | Classification | Scope and caveats |
|---|---|---|
| Functional correctness | SUITABLE FOR CONTROLLED EVALUATION | Rust API/CLI: build, load, search, exact search, batch loop, and supported mutations are covered by the existing test suite and the Phase 07 tests. One pre-existing benchmark-pipeline test mismatch and one pipeline test failure remain. |
| Reliability (invalid input) | SUITABLE FOR CONTROLLED EVALUATION | Wrong dimensions, empty queries, NaN/Inf, invalid k, invalid builds, and failed adds are named refusals without panics in tested paths. |
| Reliability (corrupt index) | SUITABLE FOR CONTROLLED EVALUATION | Envelope, checksum, version, forged-count, and single-byte mutation tests reject cleanly. A bounded campaign is not a proof for all inputs. |
| Reliability (concurrent search) | SUITABLE FOR LIMITED PILOTS (read-only) | One shared `ProxicordEngine` and C handle support concurrent searches; mutation takes exclusive lock. Close during search is unsupported. Python/Node shared-handle threading is UNVERIFIED. |
| Reliability (sustained) | SUITABLE FOR LIMITED PILOTS (read-only SIFT-1M) | 10-minute Phase 06 run and 30-minute Phase 07 run completed with zero errors. No unbounded memory growth observed in the measured workload. 60-minute and other datasets not run. |
| Security (index integrity) | SUITABLE FOR CONTROLLED EVALUATION | Checksum plus optional 12-check verified lane. Legacy lane deliberately skips calibration. Legacy lane is not an integrity gate. |
| Security (dependencies) | SUITABLE FOR CONTROLLED EVALUATION | `serde_json` updated to 1.0.157; `cargo audit` reports 0 vulnerabilities. Two unmaintained crates and four yanked crates remain as warnings. |
| Security (native memory) | DEVELOPER PREVIEW | FFI tests cover the supported contract; panic containment added. No ASan/Valgrind/TSan run. Invalid caller pointers remain caller responsibility. |
| Distribution | CANDIDATE PASS (local) | Local source and tests pass. Published Python 0.2.1 / Node 0.2.3 packages do **not** contain the Phase 07 repairs. A new release is required before claiming repaired package behavior. |
| Operational | DEVELOPER PREVIEW | Index format, thread-safety, FFI ownership, and failure recovery are documented. No crash recovery, fsync durability, or automatic repair. |

## Validated Workloads

- SIFT-1M, 14 workers, read-only, forced Balanced path, nprobe 96, rerank 2000,
  k 100: Phase 06 five-run burst and 10-minute sustained; Phase 07 30-minute
  sustained.
- Small synthetic indexes (64-512 vectors, dim 8-16) for malformed input,
  concurrency, mutation, FFI, and binding lifecycle tests.

## Not Validated

- 10M+ vector corpora; dimensions above 1536 for production paths.
- Concurrent search with concurrent mutation (serialized by design, not
  benchmarked under load).
- Multi-process crash recovery; disk-full and power-loss behavior.
- Linux/macOS native packages in this phase (Windows host only).
- WASM lifecycle.
- Full competitor matched-recall runs or ANN-Benchmarks upstream submission.

## Release Blockers and Required Future Releases

- No unresolved confirmed P0 memory-corruption defect was found after the
  Phase 07 repairs.
- The forged-count allocation defect and FFI panic containment are fixed in
  source, but published packages do not contain them. Release a new patch
  version for Python, npm, and crates distribution only after review.
- `artifacts/pitch/deep1m.index` remains missing; the certified-artifact test
  stays red by design until the dataset is staged and the artifact is built.
- Pre-existing failing tests listed in the Phase 07 report must be resolved
  or explicitly accepted before claiming a clean CI signal.
