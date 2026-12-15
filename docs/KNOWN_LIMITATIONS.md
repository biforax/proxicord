# Proxicord — Known Limitations

- Retrieval engine only: no query server, replication, or storage engine
  beyond index persistence.
- `publish = false` in the root `Cargo.toml`: the crate cannot be published
  directly to crates.io because the vendored engines are path dependencies
  without registry versions. Published packages use a separate packaging
  process.
- Published package versions (0.2.3) differ from the source version (0.2.0).
  See VERSIONS.md.
- Index construction from arbitrary user vectors is not exposed in the
  published Python/Node bindings; it is available only through the Rust API.
- No native cosine / inner-product metric. Use normalized vectors + squared L2.
- No upsert, compaction, or crash recovery for mutations.
- Batch search in Python/Node is a sequential loop, not native batched
  retrieval.
- Benchmarks are maintainer-run on a single host (Intel Core Ultra 7 255H).
  No independent reproduction has been published.
- Earlier benchmark claims without raw receipts (for example 13,599 QPS /
  1.87 ms p99 on SIFT-1M) are HISTORICAL UNVERIFIED. The current five-run
  SIFT-1M median is 10,010 QPS, p50 949 µs, p99 5,790 µs, final RSS 203.59 MiB.
- Certified index artifacts (`artifacts/pitch/deep1m.index`,
  `artifacts/pitch/sift1m_spill2.index`) are not tracked in Git. The
  `calibrated_headline_artifacts_exist` test fails until they are bootstrapped
  (see `scripts/bootstrap_certified_artifacts.ps1`); the test is not disabled.
- The ANN-Benchmarks adapter is a candidate integration under
  `integrations/ann-benchmarks/` and has not been submitted upstream.
- Cargo audit reports advisories (unmaintained bincode, chrono; yanked serde
  1.0.229). See THIRD_PARTY_NOTICES.md.
- Verified loading requires a `.calib` sidecar; the legacy lane does not
  check calibration.
- The verified lane refuses plain (non-verified) indexes by design.
- **Crash consistency is not implemented.** Saves use a temporary sibling file
  and rename, but there is no fsync, multi-file transaction, or recovery log.
  See `docs/FAILURE_RECOVERY.md`.
- **Close-during-search and use-after-close are unsupported.** The C ABI has no
  reference count; Python/Node wrappers serialize on one thread but do not
  protect a handle shared across threads. See `docs/THREAD_SAFETY.md`.
- **Mutable index operations are in memory until saved.** No upsert, ACID
  transaction, compaction, or automatic crash recovery.
- **Published bindings lag the source repairs.** Python 0.2.1 and npm 0.2.3 do
  not contain the Phase 07 malformed-count and FFI panic-containment fixes.
- **Dependency warnings remain.** `cargo audit` reports no vulnerabilities
  after the `serde_json` 1.0.157 update, but `bincode 1.3.3` and `chrono
  0.4.45` are flagged unmaintained, and four yanked-crate warnings remain.
- **Unresolved test failures.** The full suite still has pre-existing failures:
  the missing `deep1m.index` certified artifact, one benchmark-pipeline stage
  expectation mismatch, one `gates` stage-name assertion mismatch, and two
  timing-sensitive `stress_suite` tests. See
  `docs/audits/PHASE_07_PRODUCTION_RELIABILITY_REPORT.md`.
- **Dynamic memory tools are incomplete.** Miri covers only selected safe
  modules; ASan/TSan/Valgrind were not run on this Windows host.
