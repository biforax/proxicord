# Proxicord Reliability Testing

This document lists the commands run in Phase 07 and where their evidence
lives. Every command was run from `C:/proxicord` unless stated otherwise.

## 1. Environment

- Windows 11, Intel Core Ultra 7 255H, 32 GB RAM.
- `rustc 1.94.0`, `cargo 1.94.0`, `clippy 0.1.94`, `rustfmt 1.8.0`.
- Python 3.12.10, Node v24.14.0, npm 11.9.0.
- `cargo-audit 0.23.0`; `cargo-deny`, `pip-audit`, and `cargo-miri` component
  availability recorded in the report. Miri was available through nightly.

## 2. Full Rust Test Matrix

| Command | Exit | Result |
|---|---:|---|
| `cargo test --locked --release --no-fail-fast` | 101 | Lib: 460 passed, 2 failed, 1 ignored. Later targets ran; 4 targets failed in total. |
| `cargo test --locked --release --lib load::tests::an_impossible_load_floor_refuses -- --exact` | 0 | Passed after test-env serialization fix. |
| `cargo test --locked --release --test reliability_malformed_index --test reliability_ffi --test reliability_invalid_input --test reliability_concurrency --no-fail-fast` | 0 | 9 passed. |
| `cargo test --locked --doc` (included in full run) | — | 6 doc tests ignored; see report. |
| `cargo check --locked --all-targets` (Phase 06 baseline) | 0 | Passed with 2 existing test warnings. |
| `cargo check --locked --no-default-features` | 0 | Passed. |

Known failures in the baseline full run:

1. `calibrated_headline_artifacts_exist`: `artifacts/pitch/deep1m.index`
   missing (dataset not staged). Not disabled.
2. `load::tests::an_impossible_load_floor_refuses`: failed only because the
   parallel strict-HMAC test set the process-global key. Fixed by serializing
   the two tests with a mutex; targeted rerun passed.
3. `benchmark_pipeline_failures::huge_dim_header_is_not_a_record_and_bad_geometry_is_named`:
   run ended `Partial` instead of `Succeeded` (9 stages). Pre-existing; not
   changed in Phase 07.
4. `gates::gate_pipeline_stages_are_monotonic`: default lane now records
   `pq_refined` scan time, contradicting the old assertion. Pre-existing test
   expectation mismatch; not changed in Phase 07.
5. `stress_suite::run_dir_deleted_midrun_returns_without_panic` and
   `dataset_mutated_between_fingerprint_and_read_is_refused_by_name`:
   timing-sensitive integration tests. Both failed in the full run; see the
   report for details.

Ignored test: `engines::retrieval::tests::two_tier_filter_loss_audit_synthetic`
is `#[ignore]` with a documented reason (slow diagnostic audit, run explicitly
with `cargo test two_tier_filter_loss_audit -- --ignored --nocapture`). It was
not silently un-ignored. Its status is recorded in the report.

## 3. Formatting and Lint

| Command | Exit | Result |
|---|---:|---|
| `cargo fmt --all -- --check` | 1 | Diffs in many pre-existing files. New test files were formatted individually. |
| `cargo clippy --locked --all-targets` | 101 | Two deny-level errors in `tests/checklist_cat1.rs` and `tests/checklist_cat3.rs`; warnings across lib/tests. See `clippy.log`. |
| `cargo clippy --locked --all-targets -- -D warnings` | not run | The non-`-D` run already fails on deny-by-default lints. |

## 4. Dependency Audits

| Tool | Command | Result |
|---|---|---|
| cargo-audit | `cargo audit --json` | Before: 3 vulnerabilities in `serde_json 1.0.154` (RUSTSEC-2026-0649, -0650, -0659). After updating to `1.0.157`: 0 vulnerabilities; 2 unmaintained warnings (`bincode 1.3.3`, `chrono 0.4.45`) and 4 yanked-crate warnings. |
| cargo-deny | `cargo deny --version` | BLOCKED: not installed. |
| npm audit | `npm audit --json` in `proxicord-npm` | Exit 0; 0 vulnerabilities. |
| pip-audit | `pip-audit --version` | BLOCKED: not installed. `pip check` reports unrelated global-environment conflicts. |

## 5. Malformed Index and Fuzzing

- `tests/reliability_malformed_index.rs` runs 3 tests:
  envelope failures, forged huge counts, and a deterministic single-byte
  mutation campaign over a tiny v5 index (header bytes every byte; later
  bytes at stride 13). It catches panics and asserts a clean error. No crash
  or panic was found in the campaign.
- This is a bounded deterministic campaign, not a proof that all possible
  inputs are safe. No coverage-guided fuzzer (`cargo-fuzz`) was run.
- Minimized regression: the forged `n * spill` overflow case is covered in
  `forged_huge_counts_are_refused_without_allocation`.

## 6. Dynamic Memory Analysis

- Miri (`cargo +nightly miri test`) was attempted on safe, non-FFI modules
  only. SIMD, mmap, sockets, and the full FFI surface are outside Miri's
  supported scope. See the report for the exact command and result.
- AddressSanitizer / ThreadSanitizer / Valgrind: **NOT RUN** on this Windows
  host; no suitable toolchain/runtime was available for the full engine.

## 7. Concurrency and Mutations

- `tests/reliability_concurrency.rs`: 8 threads x 50 searches on one shared
  engine and two independent engines.
- Existing `tests/stress_concurrency.rs` and `tests/stress_suite.rs` ran in the
  full suite with the failures listed above.
- Mutation/API coverage comes from existing checklist tests plus
  `tests/reliability_invalid_input.rs`.

## 8. Sustained Workload

- Phase 06 10-minute SIFT-1M result preserved at
  `artifacts/benchmark-credibility/sustained-10min-20261215.json`.
- Phase 07 30-minute SIFT-1M run: `artifacts/production-reliability/sustained/`.
  Same helper, real `ExecutionEngine`, forced Balanced path, 14 workers,
  nprobe 96, rerank 2000, k 100. Results are in the Phase 07 report and JSON.
- 60-minute run was not executed.

## 9. CI

Local changes extend `.github/workflows/ci.yml` with formatting, clippy,
all-target test, doc test, and no-default-features check steps. These were
not executed on a remote runner in Phase 07.
