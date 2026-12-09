//! The Proxicord benchmark pipeline.
//!
//! This pipeline ORCHESTRATES Proxicord Core (RC) — it is not a second
//! vector-search engine. Every actual vector operation (loading, building,
//! searching, scoring) goes through RC's audited APIs
//! (`IvfIndex::build`, `GateRunner::search_pass`, the fvecs/ivecs readers);
//! see docs/BENCHMARK_GUIDE.md §1 for the audit of record. The pipeline adds:
//!
//! 1. the 10-stage execution sequence (discovery → inspection → validation →
//!    preparation → planning → construction → search evaluation → recall
//!    evaluation → verification → results),
//! 2. the transparency event system ([`event::BenchmarkEvent`] + hub +
//!    subscribers; the pipeline never depends on any particular one),
//! 3. the production-reliability contract: bounded scans, bounds-checked
//!    parsing, original data preserved, no fabricated ground truth or
//!    progress, safe cancellation, unique run dirs, dataset fingerprints,
//!    stage-specific errors, and a pre-publication verification gate.
//!
//! Run layout (stage 10):
//!
//! ```text
//! proxicord-results/<timestamp>/
//! ├── summary.json      the final measured results
//! ├── manifest.json     versions, fingerprint, config, methodology, status
//! ├── metrics.csv       the metric rows (name,value,unit,kind)
//! ├── execution.log     the live event log (written during the run)
//! ├── events.jsonl      the JSON event stream (automation contract)
//! ├── dataset/          fingerprint + inspection + validation records
//! └── artifacts/        the index artifact + its integrity hash
//! ```

pub mod derive;
pub mod download;
pub mod event;
pub mod renderer;
pub mod stage01_discovery;
pub mod stage02_inspection;
pub mod stage03_validation;
pub mod stage04_preparation;
pub mod stage05_planning;
pub mod stage06_construction;
pub mod stage07_search;
pub mod stage08_recall;
pub mod stage09_verification;
pub mod stage10_results;

use crate::core::types::Candidate;
use crate::engines::benchmark::{PassMeta, ResolvedPoint};
use crate::engines::config::L2Config;
use crate::engines::index::IvfIndex;
use crate::events::{CheckStatus, StageStatus};
use event::{BenchmarkEvent, EventHub, RunStatus};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ---------------------------------------------------------------------------
// The 10 stages
// ---------------------------------------------------------------------------

/// The locked 10-stage execution sequence, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineStage {
    Discovery,
    Inspection,
    Validation,
    Preparation,
    Planning,
    Construction,
    SearchEval,
    RecallEval,
    Verification,
    Results,
}

/// The full ordered stage list (the execution sequence is this exact order).
pub const ALL_STAGES: [PipelineStage; 10] = [
    PipelineStage::Discovery,
    PipelineStage::Inspection,
    PipelineStage::Validation,
    PipelineStage::Preparation,
    PipelineStage::Planning,
    PipelineStage::Construction,
    PipelineStage::SearchEval,
    PipelineStage::RecallEval,
    PipelineStage::Verification,
    PipelineStage::Results,
];

impl PipelineStage {
    /// Stable stage id (events, logs, verification records).
    pub fn id(self) -> &'static str {
        match self {
            PipelineStage::Discovery => "01-discovery",
            PipelineStage::Inspection => "02-inspection",
            PipelineStage::Validation => "03-validation",
            PipelineStage::Preparation => "04-preparation",
            PipelineStage::Planning => "05-planning",
            PipelineStage::Construction => "06-construction",
            PipelineStage::SearchEval => "07-search",
            PipelineStage::RecallEval => "08-recall",
            PipelineStage::Verification => "09-verification",
            PipelineStage::Results => "10-results",
        }
    }

    pub fn ordinal(self) -> u8 {
        ALL_STAGES
            .iter()
            .position(|s| *s == self)
            .map(|p| p as u8 + 1)
            .unwrap_or(0)
    }

    /// Human label (events).
    pub fn label(self) -> &'static str {
        match self {
            PipelineStage::Discovery => "Dataset discovery",
            PipelineStage::Inspection => "Dataset structure analysis",
            PipelineStage::Validation => "Dataset validation",
            PipelineStage::Preparation => "Adaptive data preparation",
            PipelineStage::Planning => "Adaptive benchmark planning",
            PipelineStage::Construction => "Index construction",
            PipelineStage::SearchEval => "Search evaluation",
            PipelineStage::RecallEval => "Recall evaluation",
            PipelineStage::Verification => "Benchmark verification",
            PipelineStage::Results => "Results and artifacts",
        }
    }

    #[allow(dead_code)]
    pub(crate) fn from_id(id: &str) -> Option<PipelineStage> {
        ALL_STAGES.iter().copied().find(|s| s.id() == id)
    }
}

/// One stage's completion record (the stage-ran marker; verification reads
/// these to detect failed/incomplete stages).
#[derive(Debug, Clone, serde::Serialize)]
pub struct StageRecord {
    pub stage: &'static str,
    pub ordinal: u8,
    pub status: StageStatus,
    pub duration_ms: u64,
    pub error: Option<String>,
}

// ---------------------------------------------------------------------------
// Errors (stage-specific by construction)
// ---------------------------------------------------------------------------

/// What class of failure a stage hit. Names the failure scenarios the owner's
/// reliability list requires tests for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// The dataset directory or required file is missing.
    DatasetMissing,
    /// A file could not be parsed (bad header, truncated record, corrupt GT).
    MalformedFile,
    /// Base/query/GT dimensions disagree, or a query vector mismatches.
    DimensionMismatch,
    /// The plan cannot fit in the available RAM (honest refusal, no silent
    /// precision downgrade).
    InsufficientMemory,
    /// A required provider/backend is unavailable (embedding key, backend).
    BackendUnavailable,
    /// Filesystem/allocation failure (run dir, artifact write, disk full).
    Io,
    /// A cancellation was requested; the stage stopped at a safe point.
    Cancelled,
    /// The pre-publication verification refused the results.
    VerificationFailed,
    /// Anything else (a bug — never expected).
    Internal,
}

/// A stage-scoped pipeline error.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PipelineError {
    pub stage: &'static str,
    pub kind: ErrorKind,
    pub message: String,
}

impl PipelineError {
    pub fn new(stage: PipelineStage, kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            stage: stage.id(),
            kind,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {:?}: {}", self.stage, self.kind, self.message)
    }
}

impl std::error::Error for PipelineError {}

// ---------------------------------------------------------------------------
// Stage I/O types (the typed contracts between stages)
// ---------------------------------------------------------------------------

/// One file found by discovery (a bounded, single-directory listing).
#[derive(Debug, Clone, serde::Serialize)]
pub struct FileCandidate {
    pub path: PathBuf,
    pub name: String,
    pub size_bytes: u64,
    pub ext: String,
}

/// Stage 01 output: where the dataset lives and what is in its directory.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Discovery {
    pub dataset: String,
    pub dir: PathBuf,
    pub files: Vec<FileCandidate>,
}

/// Stage 02 output: content-derived structure (roles from records, not names).
#[derive(Debug, Clone, serde::Serialize)]
pub struct Inspection {
    pub base: event::RoleReport,
    pub query: Option<event::RoleReport>,
    pub gt: Option<event::RoleReport>,
    /// Everything else in the directory (docs, receipts, raw shards).
    pub aux: Vec<event::RoleReport>,
    pub dim: Option<usize>,
    pub base_n: Option<u64>,
    pub query_n: Option<u64>,
    pub gt_topk: Option<usize>,
    pub element_type: String,
    /// Present when stage 02 had to synthesize missing companions (queries
    /// and/or exact ground truth). Derived files live in the run's prepared
    /// workspace; the source dataset tree is never modified.
    pub derived: Option<DerivedInfo>,
}

/// What stage 02 synthesized, where it lives, and the honesty record for it.
#[derive(Debug, Clone, serde::Serialize)]
pub struct DerivedInfo {
    pub queries_derived: bool,
    pub ground_truth_derived: bool,
    pub query_count: usize,
    pub gt_topk: usize,
    pub method: String,
    pub receipt: PathBuf,
    /// The derivation-semantics version (v2 = held-out tail rows + the GT
    /// over the reduced base; v1 boards sampled in-corpus queries with only
    /// self-id GT exclusion — identifiable by the absent field).
    pub derivation_version: Option<u32>,
    /// The corpus size and the REDUCED base size (v2 held-out semantics).
    pub corpus_rows: Option<u64>,
    pub base_rows: Option<u64>,
    /// The prepared REDUCED base file the index must be built over (the
    /// held-out rows are excluded from it; the original is never modified).
    pub prepared_base: Option<PathBuf>,
}

/// One validation check outcome (the 7 checks are individually reported).
#[derive(Debug, Clone, serde::Serialize)]
pub struct CheckOutcome {
    pub name: &'static str,
    pub status: CheckStatus,
    pub detail: String,
}

/// Stage 03 output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ValidationReport {
    pub checks: Vec<CheckOutcome>,
    /// True when every hard check passed (the pipeline may proceed).
    pub ok: bool,
    /// True when ground truth exists AND validates (recall is measurable).
    pub gt_usable: bool,
}

/// Content fingerprint of one prepared file (size + FNV-1a head/tail hash —
/// `report::dataset_fingerprint`'s scheme; recorded for reproducibility).
#[derive(Debug, Clone, serde::Serialize)]
pub struct FileFingerprint {
    pub path: PathBuf,
    pub size_bytes: u64,
    pub hash: String,
}

/// Stage 04 output: the engine-format files the pipeline will actually use.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Prepared {
    pub base_path: PathBuf,
    pub query_path: Option<PathBuf>,
    pub gt_path: Option<PathBuf>,
    pub base_fp: FileFingerprint,
    pub query_fp: Option<FileFingerprint>,
    pub gt_fp: Option<FileFingerprint>,
    /// True when preparation had to convert/relocate data (never the
    /// original: originals are read-only inputs).
    pub converted: bool,
    pub notes: Vec<String>,
}

/// Stage 05 output: the three distinct configurations, never secretly
/// conflated. `recommended` is what the planner proposes, `executed` is what
/// the run actually uses (may differ via explicit env override — the override
/// is named in `override_note`), `official` is the certified board's point
/// used in official comparisons (when the executed point is not it).
#[derive(Debug, Clone)]
pub struct Plan {
    pub recommended: ResolvedPoint,
    pub executed: ResolvedPoint,
    pub official: Option<ResolvedPoint>,
    /// The full effective engine config the executed point produced.
    pub config: L2Config,
    pub workers: usize,
    pub available_ram_mb: f64,
    pub backend: String,
    pub backend_reason: String,
    pub machine: serde_json::Value,
    pub override_note: Option<String>,
    /// The build geometry actually derivable for this (D, config): m ≤ MAX_M.
    pub build_mode: &'static str,
}

/// Stage 06 output: the RC index + the artifact it was persisted to.
#[derive(Clone)]
pub struct BuiltIndex {
    pub index: IvfIndex,
    pub build_ms: f64,
    pub artifact_path: PathBuf,
    pub artifact_bytes: u64,
    pub artifact_hash: String,
    /// "fresh" (built this run) or "reused" (L2_BENCH_REUSE_INDEX=1 loaded
    /// the canonical artifact — always disclosed in the manifest).
    pub provenance: &'static str,
    /// The k-means training-iteration budget the build executed (the index
    /// geometry config's `index.kmeans_iters`).
    pub kmeans_iters: u64,
    /// Wall time spent on the OPQ rotation training + data rotation (ms).
    pub opq_ms: f64,
    /// Sampled encode→decode reconstruction MSE over the training corpus
    /// (the quantizer's data distortion, measured not assumed).
    pub quant_mse: f64,
}

/// One burst-pass measurement row (the bench_export per-run row shape).
#[derive(Debug, Clone, serde::Serialize)]
pub struct PassRow {
    pub pass: usize,
    pub queries: usize,
    pub qps: f64,
    /// RA-001: the MEDIAN percentile cells across passes (burst) or the
    /// pass's own percentiles (sustained) — carried explicitly so stage10
    /// emits exactly these (never a last-pass recompute mixed into a median
    /// row).
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    /// The pass's measured latency range (fastest / slowest single query).
    pub min_us: u64,
    pub max_us: u64,
    pub rss_mb: f64,
    pub wall_sec: f64,
}

/// Stage 07 output: the measured search workload.
#[derive(Debug, Clone)]
pub struct SearchEval {
    /// The protocol the stage measured (burst = the median of the pass rows
    /// below; sustained = the single full-set stream).
    pub protocol: Protocol,
    /// Per-pass rows (one for sustained; N for burst).
    pub passes: Vec<PassRow>,
    pub qps: f64,
    /// RA-001: the MEDIAN percentile cells across passes (burst) or the
    /// pass's own percentiles (sustained) — carried explicitly so stage10
    /// emits exactly these (never a last-pass recompute mixed into a median
    /// row).
    /// RA-001: the MEDIAN percentile cells across passes (burst) or the
    /// pass's own percentiles (sustained) — carried explicitly so stage10
    /// emits exactly these (never a last-pass recompute mixed into a median
    /// row).
    pub p50_us: u64,
    pub p95_us: u64,
    pub p99_us: u64,
    pub lats_us: Vec<u64>,
    pub results: Vec<Vec<Candidate>>,
    pub fallbacks: usize,
    pub scored_sum: usize,
    pub rss_mb: f64,
    pub wall_sec: f64,
    pub queries_processed: usize,
    pub errors: Vec<(usize, String)>,
    pub k: usize,
    pub meta: PassMeta,
    /// The measured latency range of the carried (median) pass's samples.
    pub min_us: u64,
    pub max_us: u64,
    /// Per-query stage-cost means summed across ALL measured queries (µs):
    /// the PQ distance-kernel math, the coarse routing, and the exact rerank.
    /// Mapped from the engine's cascade stage names (pq_refined +
    /// residual_refine → distance; pq_coarse → routing; exact_rerank →
    /// rerank); stages absent on a path report 0.0.
    pub distance_kernel_us: f64,
    pub routing_us: f64,
    pub rerank_us: f64,
    /// Mean IVF list elements actually scanned per measured query
    /// (`cells_searched` mean — the scan work performed, not the probe depth
    /// requested).
    pub visited_mean: f64,
}

/// Stage 08 output: recall against exact ground truth — or the explicit
/// "not measured" state. Never invented.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RecallEval {
    pub measured: bool,
    pub recall1: f64,
    pub recall10: f64,
    pub recall20: f64,
    pub recall50: f64,
    pub recall100: f64,
    /// The exact methodology string recorded in the manifest.
    pub methodology: String,
    pub gt_path: Option<PathBuf>,
}

impl RecallEval {
    pub fn not_measured(reason: &str) -> Self {
        Self {
            measured: false,
            recall1: 0.0,
            recall10: 0.0,
            recall20: 0.0,
            recall50: 0.0,
            recall100: 0.0,
            methodology: format!("not measured: {reason}"),
            gt_path: None,
        }
    }
}

/// Pre-publication verification verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    /// Every verification check passed.
    FullyVerified,
    /// The run produced results but at least one check could not assert
    /// (e.g. no GT → recall unverifiable) or a warning-level gap exists.
    Partial,
    /// At least one hard check failed — the results must not be published.
    Failed,
}

/// Stage 09 output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Verification {
    pub status: VerificationStatus,
    pub checks: Vec<CheckOutcome>,
}

// ---------------------------------------------------------------------------
// Pipeline configuration + context
// ---------------------------------------------------------------------------

/// Everything the pipeline needs before it starts. Environment knobs (read in
/// [`PipelineConfig::from_env`], all documented in the help text):
/// `L2_BENCH_DATASET` (default `dbpedia-openai`), `L2_BENCH_QUERIES` (cap),
/// `L2_BENCH_WORKERS`, `L2_BENCH_RESULTS_DIR`, `L2_BENCH_REUSE_INDEX`.
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// The dataset to run (the registered benchmark selection).
    pub dataset: String,
    /// Where datasets live (the engine's canonical tree).
    pub dataset_root: PathBuf,
    /// Where run directories are created.
    pub results_root: PathBuf,
    /// Optional query cap (subset runs must say so — never silently fewer).
    pub query_cap: Option<usize>,
    /// Worker override (None = the engine's auto sizing).
    pub workers: Option<usize>,
    /// Load the canonical certified artifact instead of building fresh
    /// (honest reuse — `BuiltIndex::provenance` and the manifest disclose it).
    pub reuse_index: bool,
    /// Attach the default subscribers (terminal lines + execution.log +
    /// events.jsonl) inside run(). Tests pass false; other consumers
    /// subscribe their own sinks and may also disable the terminal echo.
    pub default_subscribers: bool,
    /// Derive missing companions from the base corpus: a query workload when
    /// none exists, and exact brute-force L2 ground truth when GT is absent.
    /// Derived files are written under the run's prepared workspace and the
    /// run discloses them (never fabricated silently, never written into the
    /// source dataset tree).
    pub derive_missing: bool,
    /// How many queries to synthesize when a dataset has no query file.
    pub derive_queries: usize,
    /// Ground-truth depth to synthesize (recall@k is measurable for k ≤ this).
    pub derive_topk: usize,
    /// Which terminal subscriber the default set attaches (plain lines or the
    /// professional TUI renderer). Only consulted when the CLI has NOT already
    /// attached the terminal surface itself (the downloader must feed the SAME
    /// renderer the pipeline uses).
    pub terminal_renderer: TerminalRenderer,
    /// True when the caller (the CLI) pre-attached the terminal subscriber —
    /// run() then attaches only the log + JSON-Lines surfaces.
    pub terminal_pre_attached: bool,
    /// Download provenance (RA-002): when the CLI auto-installed the dataset
    /// before the run, this carries `{receipt_path, rung_used,
    /// bytes_downloaded, seconds, sha_verdicts, receipt}` — emitted as
    /// disclosed warnings (execution.log + events.jsonl + manifest warnings)
    /// and embedded verbatim under `manifest.dataset.download`.
    pub download_provenance: Option<serde_json::Value>,
    /// The measurement protocol (FIX: the certified burst shape for the named
    /// shortcuts). `Burst` = the query set capped (default 1,000) measured N
    /// times with idle settle gaps between passes — the certified tables'
    /// shape. `Sustained` = the full query set, one stream — the harder
    /// sustained-throughput metric (the historical behavior, unchanged for
    /// --path / env datasets).
    pub protocol: Protocol,
    /// Burst passes (default 3, the certified protocol).
    pub burst_passes: usize,
    /// True when the query cap came from L2_BENCH_QUERIES (the user's
    /// explicit cap) — false when it is the burst protocol's own default.
    /// The stage07 warning attributes the cap honestly (RA-005).
    pub query_cap_from_env: bool,
    /// Idle settle gap between burst passes (ms; default 2,000).
    pub settle_ms: u64,
}

/// The measurement protocol (see the field docs above).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
    /// The full query set, one stream — sustained throughput under any clock
    /// clamp. The historical behavior; the default for --path / env datasets.
    #[default]
    Sustained,
    /// 1,000-query bursts x N passes with settle gaps — the certified
    /// measurement shape; the named shortcuts default to this.
    Burst,
}

/// The terminal presentation the default subscriber set uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TerminalRenderer {
    /// One plain line per stage boundary / warning (the historical surface).
    #[default]
    Plain,
    /// The professional renderer: numbered stage step lines + live
    /// download/build/query progress bars (consumes the same events).
    Tui,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            dataset: "dbpedia-openai".into(),
            dataset_root: PathBuf::from("datasets"),
            results_root: PathBuf::from("results"),
            query_cap: None,
            workers: None,
            reuse_index: false,
            default_subscribers: true,
            derive_missing: true,
            derive_queries: 100,
            derive_topk: 100,
            terminal_renderer: TerminalRenderer::Plain,
            terminal_pre_attached: false,
            download_provenance: None,
            protocol: Protocol::Sustained,
            burst_passes: 3,
            settle_ms: 2_000,
            query_cap_from_env: false,
        }
    }
}

impl PipelineConfig {
    pub fn from_env() -> Self {
        let mut c = Self::default();
        if let Ok(d) = std::env::var("L2_BENCH_DATASET") {
            if !d.trim().is_empty() {
                c.dataset = d.trim().to_string();
            }
        }
        if let Ok(q) = std::env::var("L2_BENCH_QUERIES") {
            if let Ok(n) = q.trim().parse::<usize>() {
                if n >= 1 {
                    c.query_cap = Some(n);
                    c.query_cap_from_env = true;
                }
            }
        }
        if let Ok(w) = std::env::var("L2_BENCH_WORKERS") {
            if let Ok(n) = w.trim().parse::<usize>() {
                if n >= 1 {
                    c.workers = Some(n);
                }
            }
        }
        if let Ok(r) = std::env::var("L2_BENCH_RESULTS_DIR") {
            if !r.trim().is_empty() {
                c.results_root = PathBuf::from(r.trim());
            }
        }
        if let Ok(v) = std::env::var("L2_BENCH_REUSE_INDEX") {
            c.reuse_index = v.trim() == "1";
        }
        if let Ok(v) = std::env::var("L2_BENCH_DERIVE") {
            let v = v.trim().to_ascii_lowercase();
            c.derive_missing = !(v == "0" || v == "false" || v == "no");
        }
        if let Ok(v) = std::env::var("L2_BENCH_DERIVE_QUERIES") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 1 {
                    c.derive_queries = n;
                }
            }
        }
        if let Ok(v) = std::env::var("L2_BENCH_DERIVE_TOPK") {
            if let Ok(n) = v.trim().parse::<usize>() {
                if n >= 1 {
                    c.derive_topk = n;
                }
            }
        }
        c
    }
}

/// The per-run context: config, event hub, run dir, stage log, warnings.
pub struct PipelineCtx {
    pub cfg: PipelineConfig,
    pub hub: Arc<EventHub>,
    pub run_dir: PathBuf,
    t0: Instant,
    stages: Mutex<Vec<StageRecord>>,
    warnings: Mutex<Vec<String>>,
    /// Kept alive for the run; drops (unsubscribes) when the pipeline ends.
    _rc_bridge: crate::events::sink::Subscription,
}

impl PipelineCtx {
    /// Emit an event to every subscriber.
    pub fn emit(&self, e: BenchmarkEvent) {
        self.hub.emit(e);
    }

    /// Record + emit a warning (the run's warning list feeds the manifest).
    pub fn warn(&self, message: impl Into<String>) {
        let message = message.into();
        if let Ok(mut w) = self.warnings.lock() {
            w.push(message.clone());
        }
        self.hub.emit(BenchmarkEvent::Warning { message });
    }

    pub fn cancelled(&self) -> bool {
        crate::events::check_cancel()
    }

    /// The ordered stage log (finished stages only; the driver appends).
    pub fn stage_log(&self) -> Vec<StageRecord> {
        self.stages.lock().map(|s| s.clone()).unwrap_or_default()
    }

    fn record_stage(&self, rec: StageRecord) {
        if let Ok(mut s) = self.stages.lock() {
            s.push(rec);
        }
    }

    /// Status of a stage from the log (None = never ran).
    pub fn stage_status(&self, stage: PipelineStage) -> Option<StageStatus> {
        self.stage_log()
            .into_iter()
            .find(|r| r.stage == stage.id())
            .map(|r| r.status)
    }

    /// Test-only: record a stage outcome directly (verification tests seed a
    /// stage log without driving real stages).
    #[cfg(test)]
    pub fn record_stage_test(&self, stage: &PipelineStage, status: StageStatus) {
        self.record_stage(StageRecord {
            stage: stage.id(),
            ordinal: stage.ordinal(),
            status,
            duration_ms: 1,
            error: None,
        });
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }

    pub fn warnings(&self) -> Vec<String> {
        self.warnings.lock().map(|w| w.clone()).unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------

/// Run the full 10-stage pipeline. Returns the run summary (a cancelled or
/// partially-failed run STILL returns its summary — the artifacts on disk
/// must be describable); `Err` only for pre-run setup failures (the run dir
/// could not be created).
pub fn run(cfg: PipelineConfig, hub: Arc<EventHub>) -> Result<RunSummary, PipelineError> {
    // Unique audit run directory under results/<dataset>/audit_dir/<ts>/
    let dataset_sub = crate::cli::results::dataset_key(&cfg.dataset);
    let audit_parent = cfg.results_root.join(&dataset_sub).join("audit_dir");
    let run_dir = unique_run_dir(&audit_parent).map_err(|e| PipelineError {
        stage: "00-setup",
        kind: ErrorKind::Io,
        message: format!("run directory: {e}"),
    })?;
    for sub in ["dataset", "artifacts"] {
        std::fs::create_dir_all(run_dir.join(sub)).map_err(|e| PipelineError {
            stage: "00-setup",
            kind: ErrorKind::Io,
            message: format!("create {sub}/: {e}"),
        })?;
    }

    // Default presentation surfaces: terminal echo, the live execution log,
    // and the JSON event stream (the automation contract). All three are
    // subscribers like any other — additional consumers add their own sink
    // and the pipeline never knows about it. The terminal surface is the
    // plain line echo unless the caller asked for the TUI renderer AND has
    // not already attached it (the downloader feeds the same renderer).
    if cfg.default_subscribers {
        if !cfg.terminal_pre_attached {
            hub.add(match cfg.terminal_renderer {
                TerminalRenderer::Plain => {
                    Arc::new(event::TerminalSubscriber) as Arc<dyn event::BenchmarkSubscriber>
                }
                TerminalRenderer::Tui => renderer::TuiSubscriber::new_arc_forced(false),
            });
        }
        match event::ExecutionLogSubscriber::create(&run_dir.join("execution.log")) {
            Ok(s) => hub.add(Arc::new(s)),
            Err(e) => {
                return Err(PipelineError {
                    stage: "00-setup",
                    kind: ErrorKind::Io,
                    message: e,
                })
            }
        }
        match event::JsonLinesSubscriber::to_file(&run_dir.join("events.jsonl")) {
            Ok(s) => hub.add(Arc::new(s)),
            Err(e) => {
                return Err(PipelineError {
                    stage: "00-setup",
                    kind: ErrorKind::Io,
                    message: e,
                })
            }
        }
    }

    let bridge = event::RcBridge::install(hub.clone());
    let ctx = PipelineCtx {
        cfg,
        hub,
        run_dir: run_dir.clone(),
        t0: Instant::now(),
        stages: Mutex::new(Vec::new()),
        warnings: Mutex::new(Vec::new()),
        _rc_bridge: bridge,
    };

    // Download provenance (RA-002): the disclosure rides the EVENT STREAM so
    // execution.log + events.jsonl carry it, lands in the manifest warnings,
    // and shows on the terminal surface. Emitted BEFORE stage 01 — the
    // download happened before this run, and the board must be describable
    // from its own records.
    if let Some(p) = ctx.cfg.download_provenance.clone() {
        let rung = p.get("rung_used").and_then(|v| v.as_str()).unwrap_or("?");
        let bytes = p
            .get("bytes_downloaded")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let receipt = p
            .get("receipt_path")
            .and_then(|v| v.as_str())
            .unwrap_or("?");
        ctx.warn(format!(
            "dataset auto-download provenance: rung '{rung}', {} bytes, receipt {receipt} (embedded in manifest.dataset.download)",
            download::human_bytes(bytes)
        ));
        if let Some(vs) = p.get("sha_verdicts").and_then(|v| v.as_array()) {
            for v in vs {
                let file = v.get("file").and_then(|f| f.as_str()).unwrap_or("?");
                let identical = v
                    .get("matches_certified")
                    .and_then(|m| m.as_bool())
                    .unwrap_or(false);
                let note = v.get("expected_mismatch_note").and_then(|n| n.as_str());
                if identical {
                    ctx.warn(format!(
                        "downloaded {file}: byte-identical to the certified staging"
                    ));
                } else {
                    ctx.warn(format!(
                        "downloaded {file}: NOT byte-identical to the certified staging — {}",
                        note.unwrap_or("see the download receipt")
                    ));
                }
            }
        }
    }

    let summary = drive(&ctx);
    let _ = std::fs::create_dir_all(&ctx.run_dir); // defensive; exists by now
    let final_status = summary
        .as_ref()
        .map(|s| s.status)
        .unwrap_or(RunStatus::Failed);
    ctx.emit(BenchmarkEvent::Completed {
        run_dir: ctx.run_dir.display().to_string(),
        status: final_status,
    });
    summary
}

/// The stage driver: each stage runs under its own guard (events at the
/// boundaries, the stage-ran marker recorded, cancellation honored between
/// stages). A failed stage stops the sequence; later stages are recorded as
/// Skipped; the summary reflects what actually happened.
fn drive(ctx: &PipelineCtx) -> Result<RunSummary, PipelineError> {
    let dataset = ctx.cfg.dataset.clone();

    // -- Stage 01: discovery ------------------------------------------------
    let disc = match guarded(ctx, PipelineStage::Discovery, || {
        stage01_discovery::run(ctx)
    }) {
        Ok(v) => v,
        Err(summary_back) => return finalize_from(ctx, summary_back, dataset),
    };

    // -- Stage 02: inspection ----------------------------------------------
    let insp = match guarded(ctx, PipelineStage::Inspection, || {
        stage02_inspection::run(ctx, &disc)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };
    ctx.emit(BenchmarkEvent::DatasetInspected {
        dataset: dataset.clone(),
        dim: insp.dim,
        base_vectors: insp.base_n.map(|v| v as usize),
        queries: insp.query_n.map(|v| v as usize),
        gt_topk: insp.gt_topk,
        roles: std::iter::once(insp.base.clone())
            .chain(insp.query.iter().cloned())
            .chain(insp.gt.iter().cloned())
            .chain(insp.aux.iter().cloned())
            .collect(),
    });

    // -- Stage 03: validation ----------------------------------------------
    let val = match guarded(ctx, PipelineStage::Validation, || {
        stage03_validation::run(ctx, &disc, &insp)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    // -- Stage 04: preparation ---------------------------------------------
    let prep = match guarded(ctx, PipelineStage::Preparation, || {
        stage04_preparation::run(ctx, &disc, &insp, &val)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    // -- Stage 05: planning -------------------------------------------------
    let plan = match guarded(ctx, PipelineStage::Planning, || {
        stage05_planning::run(ctx, &insp, &prep)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    // -- Stage 06: construction (through RC) --------------------------------
    let built = match guarded(ctx, PipelineStage::Construction, || {
        stage06_construction::run(ctx, &prep, &plan)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    // -- Stage 07: search evaluation ----------------------------------------
    let search = match guarded(ctx, PipelineStage::SearchEval, || {
        stage07_search::run(ctx, &built, &prep, &plan)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    // -- Stage 08: recall evaluation ----------------------------------------
    let recall = match guarded(ctx, PipelineStage::RecallEval, || {
        stage08_recall::run(ctx, &search, &prep)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    // -- Stage 09: verification ---------------------------------------------
    let verif = match guarded(ctx, PipelineStage::Verification, || {
        stage09_verification::run(ctx, &insp, &prep, &plan, &built, &search, &recall)
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    // -- Stage 10: results ---------------------------------------------------
    let summary = match guarded(ctx, PipelineStage::Results, || {
        stage10_results::run(
            ctx, &insp, &val, &prep, &plan, &built, &search, &recall, &verif,
        )
    }) {
        Ok(v) => v,
        Err(back) => return finalize_from(ctx, back, dataset),
    };

    Ok(summary)
}

/// Run one stage under the guard: StageStarted/Completed events, the stage
/// record, cancellation at entry. On error the guard emits Failed (or
/// Cancelled) and the error is returned; the caller stops the sequence.
fn guarded<T>(
    ctx: &PipelineCtx,
    stage: PipelineStage,
    f: impl FnOnce() -> Result<T, PipelineError>,
) -> Result<T, RunSummary> {
    if ctx.cancelled() {
        record(
            ctx,
            stage,
            StageStatus::Cancelled,
            None,
            Some("cancelled before start".into()),
        );
        ctx.emit(BenchmarkEvent::Failed {
            stage: Some(stage.id()),
            message: "cancelled before start".into(),
        });
        return Err(run_summary_partial(ctx, RunStatus::Cancelled));
    }
    ctx.emit(BenchmarkEvent::StageStarted {
        stage: stage.id(),
        ordinal: stage.ordinal(),
        label: stage.label().into(),
    });
    let t0 = Instant::now();
    match f() {
        Ok(v) => {
            record(
                ctx,
                stage,
                StageStatus::Complete,
                Some(t0.elapsed().as_millis() as u64),
                None,
            );
            Ok(v)
        }
        Err(e) => {
            let status = if e.kind == ErrorKind::Cancelled {
                StageStatus::Cancelled
            } else {
                StageStatus::Failed
            };
            // F-PX-4 (2026-11-18): the failed stage record carries the error
            // message. Before this fix `StageRecord.error` was always `None`
            // and the cause reached only the event stream — a RunSummary
            // consumer (or a run with default_subscribers=false, which writes
            // no events file at all) could not say WHY a stage failed.
            record(
                ctx,
                stage,
                status,
                Some(t0.elapsed().as_millis() as u64),
                Some(e.message.clone()),
            );
            ctx.emit(BenchmarkEvent::Failed {
                stage: Some(stage.id()),
                message: e.message.clone(),
            });
            let status = if e.kind == ErrorKind::Cancelled {
                RunStatus::Cancelled
            } else {
                // A failure after construction still produced artifacts:
                // the summary says Partial. Before construction: Failed.
                let built = matches!(
                    stage,
                    PipelineStage::SearchEval
                        | PipelineStage::RecallEval
                        | PipelineStage::Verification
                        | PipelineStage::Results
                ) && ctx.stage_status(PipelineStage::Construction)
                    == Some(StageStatus::Complete);
                if built {
                    RunStatus::Partial
                } else {
                    RunStatus::Failed
                }
            };
            Err(run_summary_partial(ctx, status))
        }
    }
}

fn record(
    ctx: &PipelineCtx,
    stage: PipelineStage,
    status: StageStatus,
    dur_ms: Option<u64>,
    error: Option<String>,
) {
    let rec = StageRecord {
        stage: stage.id(),
        ordinal: stage.ordinal(),
        status,
        duration_ms: dur_ms.unwrap_or(0),
        error,
    };
    ctx.emit(BenchmarkEvent::StageCompleted {
        stage: stage.id(),
        ordinal: stage.ordinal(),
        status,
        duration_ms: rec.duration_ms,
    });
    ctx.record_stage(rec);
}

/// A summary for a run that stopped early — what ran, what was skipped.
fn run_summary_partial(ctx: &PipelineCtx, status: RunStatus) -> RunSummary {
    let log = ctx.stage_log();
    // Later stages never ran: record them as Skipped so the log is complete.
    let last_ran = log
        .iter()
        .filter(|r| r.status == StageStatus::Complete)
        .map(|r| r.ordinal)
        .max()
        .unwrap_or(0);
    let mut stages = log;
    for s in ALL_STAGES {
        if s.ordinal() > last_ran && !stages.iter().any(|r| r.ordinal == s.ordinal()) {
            stages.push(StageRecord {
                stage: s.id(),
                ordinal: s.ordinal(),
                status: StageStatus::Skipped,
                duration_ms: 0,
                error: None,
            });
        }
    }
    stages.sort_by_key(|r| r.ordinal);
    RunSummary {
        run_dir: ctx.run_dir.clone(),
        dataset: ctx.cfg.dataset.clone(),
        status,
        stages,
        inspection: None,
        plan: None,
        build_ms: None,
        search: None,
        recall: None,
        verification: None,
        warnings: ctx.warnings(),
        elapsed_secs: ctx.elapsed_secs(),
    }
}

/// Convert an early-stop into the final Ok(summary) return.
fn finalize_from(
    ctx: &PipelineCtx,
    status: RunSummary,
    _dataset: String,
) -> Result<RunSummary, PipelineError> {
    ctx.emit(BenchmarkEvent::Completed {
        run_dir: ctx.run_dir.display().to_string(),
        status: status.status,
    });
    Ok(status)
}

// ---------------------------------------------------------------------------
// Run summary + helpers
// ---------------------------------------------------------------------------

/// The pipeline's final result: where the run landed and what it measured.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RunSummary {
    pub run_dir: PathBuf,
    pub dataset: String,
    pub status: RunStatus,
    pub stages: Vec<StageRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inspection: Option<Inspection>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub build_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub search: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recall: Option<RecallEval>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verification: Option<Verification>,
    pub warnings: Vec<String>,
    pub elapsed_secs: f64,
}

/// Allocate a unique run directory: `<root>/<yyyymmdd-hhmmss>` (local UTC),
/// with `-2`, `-3` … suffixes on collision. The directory is created HERE
/// with EXCLUSIVE semantics (`create_dir`, which fails with AlreadyExists
/// when taken) — a check-then-create TOCTOU would let two processes starting
/// in the same second both see a free name and share one run dir,
/// interleaving their summary.json/manifest.json. The winner owns the
/// directory; the loser retries the next suffix. The parent tree is created
/// first (create_dir_all) so a fresh results root works; an unwritable root
/// surfaces as the named Io error.
pub fn unique_run_dir(root: &Path) -> Result<PathBuf, String> {
    std::fs::create_dir_all(root)
        .map_err(|e| format!("create results root {}: {e}", root.display()))?;
    let stamp = compact_timestamp();
    let mut cand = root.join(&stamp);
    let mut n = 1u32;
    loop {
        match std::fs::create_dir(&cand) {
            Ok(()) => return Ok(cand),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                n += 1;
                if n >= 1000 {
                    return Err(format!(
                        "could not allocate a unique run dir under {}",
                        root.display()
                    ));
                }
                cand = root.join(format!("{stamp}-{n}"));
            }
            Err(e) => {
                return Err(format!("create {}: {e}", cand.display()));
            }
        }
    }
}

/// `yyyymmdd-hhmmss` UTC — filesystem-safe, sortable, unique per second
/// (the `-N` suffix covers same-second collisions).
pub fn compact_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}")
}

/// FNV-1a over a byte slice (the fingerprint hash formatting helper).
pub fn fnv1a_hex(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    format!("{hash:016x}")
}

#[cfg(test)]
pub(crate) mod test_support {
    /// A PROCESS-WIDE lock for tests that touch process env (USERPROFILE
    /// &c.): Rust test threads share the process env, so any env-mutating
    /// test must hold this lock or it races every other env-sensitive test.
    pub(crate) fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        use std::sync::{Mutex, OnceLock};
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
    }

    use super::*;
    use std::path::PathBuf;

    /// RAII temp directory (tests only; removed on drop).
    pub struct TempDir {
        pub dir: PathBuf,
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    impl TempDir {
        pub fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "{}_{}_{}",
                tag,
                std::process::id(),
                compact_timestamp()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            Self { dir }
        }
    }

    /// A pipeline context for tests: quiet hub (no terminal/log subscribers),
    /// run dir pre-created under the given root.
    pub fn make_ctx(cfg: PipelineConfig, run_dir: &Path) -> PipelineCtx {
        std::fs::create_dir_all(run_dir).unwrap();
        let hub = Arc::new(EventHub::new());
        let bridge = event::RcBridge::install(hub.clone());
        PipelineCtx {
            cfg,
            hub,
            run_dir: run_dir.to_path_buf(),
            t0: Instant::now(),
            stages: Mutex::new(Vec::new()),
            warnings: Mutex::new(Vec::new()),
            _rc_bridge: bridge,
        }
    }

    /// Serialization lock for tests that touch process env (env mutation is
    /// process-global; the planner's override tests must not race).
    pub fn temp_env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A placeholder fingerprint for stage-unit tests that do not exercise
    /// fingerprinting.
    pub fn stub_fingerprint() -> FileFingerprint {
        FileFingerprint {
            path: PathBuf::from("stub"),
            size_bytes: 0,
            hash: "stub0000000000".into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RA-002 closure: when the CLI auto-installed the dataset, run() emits
    /// the provenance disclosure on the EVENT STREAM before stage 01 — so it
    /// lands in execution.log, events.jsonl, the run summary warnings and
    /// (via stage 10) manifest.dataset.download. The pipeline here fails at
    /// discovery (no such dataset) AFTER the disclosures — exactly the
    /// fresh-machine ordering the closure is about.
    #[test]
    fn download_provenance_is_disclosed_on_the_event_stream_and_in_the_summary() {
        use crate::pipeline::benchmark::test_support::TempDir;
        let g = TempDir::new("px_provenance");
        let cfg = PipelineConfig {
            dataset: "no-such-board".into(),
            dataset_root: g.dir.join("datasets"),
            results_root: g.dir.join("results"),
            download_provenance: Some(serde_json::json!({
                "receipt_path": "datasets/deep1m/_download_receipt.json",
                "rung_used": "test-rung",
                "bytes_downloaded": 12345u64,
                "seconds": 1.5,
                "sha_verdicts": [
                    {
                        "file": "base.fvecs",
                        "pinned_sha256": "pin",
                        "actual_sha256": "actual",
                        "matches_certified": false,
                        "expected_mismatch_note": "chunk provenance differs",
                    },
                    {
                        "file": "query.fvecs",
                        "pinned_sha256": "pin",
                        "actual_sha256": "actual",
                        "matches_certified": true,
                        "expected_mismatch_note": null,
                    }
                ],
            })),
            ..Default::default()
        };
        let hub = Arc::new(event::EventHub::new());
        let summary = run(cfg, hub).unwrap(); // pre-run setup Ok; drive fails at discovery
        assert_eq!(summary.status, RunStatus::Failed);

        // The disclosures are in the run summary's warning list.
        let joined = summary.warnings.join(
            "
",
        );
        assert!(
            joined.contains("dataset auto-download provenance: rung 'test-rung'"),
            "{joined}"
        );
        assert!(
            joined.contains("12.1 KB"),
            "bytes are human-readable: {joined}"
        );
        assert!(
            joined
                .contains("NOT byte-identical to the certified staging — chunk provenance differs"),
            "{joined}"
        );
        assert!(
            joined.contains("byte-identical to the certified staging"),
            "{joined}"
        );

        // execution.log carries the provenance lines.
        let log = std::fs::read_to_string(summary.run_dir.join("execution.log")).unwrap();
        assert!(log.contains("dataset auto-download provenance"), "{log}");
        assert!(log.contains("chunk provenance differs"), "{log}");

        // events.jsonl carries them as warning events (automation contract).
        let events = std::fs::read_to_string(summary.run_dir.join("events.jsonl")).unwrap();
        assert!(
            events.contains(r#""t":"warning""#) && events.contains("auto-download provenance"),
            "{events}"
        );
    }

    #[test]
    fn stages_are_numbered_and_complete() {
        assert_eq!(ALL_STAGES.len(), 10);
        for (i, s) in ALL_STAGES.iter().enumerate() {
            assert_eq!(s.ordinal(), i as u8 + 1);
            let prefix = format!("{:02}-", s.ordinal());
            assert!(
                s.id().starts_with(&prefix),
                "stage id {} lacks ordinal prefix",
                s.id()
            );
            assert!(!s.label().is_empty());
        }
        assert_eq!(ALL_STAGES[0], PipelineStage::Discovery);
        assert_eq!(ALL_STAGES[9], PipelineStage::Results);
        assert_eq!(
            PipelineStage::from_id("07-search"),
            Some(PipelineStage::SearchEval)
        );
    }

    #[test]
    fn unique_run_dir_suffixes_on_collision() {
        let tmp = std::env::temp_dir().join(format!("px_unique_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let d1 = unique_run_dir(&tmp).unwrap();
        std::fs::create_dir_all(&d1).unwrap();
        let d2 = unique_run_dir(&tmp).unwrap();
        assert_ne!(d1, d2, "second allocation must not collide");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn compact_timestamp_is_shape_stable() {
        let ts = compact_timestamp();
        assert_eq!(ts.len(), 15); // yyyymmdd-hhmmss
        assert_eq!(ts.as_bytes()[8], b'-');
        assert!(ts.chars().all(|c| c.is_ascii_digit() || c == '-'));
    }

    #[test]
    fn error_kinds_serialize_snake_case() {
        assert_eq!(
            serde_json::to_string(&ErrorKind::InsufficientMemory).unwrap(),
            r#""insufficient_memory""#
        );
    }
}
