//! Retrieval pipeline (blueprint §8.1 `pipeline/`): stages + orchestration.
//!
//! The audited architecture's first-class pipeline components live here:
//! `cascade` (candidate cascades), `lane_guard` (execution protection),
//! `policies` (runtime policies + the three retrieval modes), and
//! `gap_diagnostics` (oracle gap analysis).
//! `stages`/`orchestrator` hold the stage ladder the components compose.
//! `benchmark` is the locked 10-stage benchmark pipeline (orchestrates RC;
//! see docs/BENCHMARKS.md) — gated behind the `benchmark-pipeline`
//! feature (on by default). The EXPORT builds compile with
//! `--no-default-features`: the reliability triad below stays unconditional
//! (the ENGINE itself runs through orchestrator/stages/policies/lane_guard —
//! see src/engines/retrieval.rs), only the benchmark pipeline is compiled
//! out, and the CLI's --benchmark dispatch refuses with a named error.

#[cfg(feature = "benchmark-pipeline")]
pub mod benchmark;
pub mod cascade;
pub mod gap_diagnostics;
pub mod lane_guard;
pub mod orchestrator;
pub mod policies;
pub mod stages;
