//! Typed engine-to-UI event foundation (master CLI spec §13).
//!
//! The engine reports what it actually does through [`Event`] values; the
//! presentation layer (plain renderer, JSON lines) decides how to render
//! them. Design rules:
//!
//! - **Never blocks the engine.** `emit` fans out to sinks with non-blocking
//!   sends; sinks coalesce or drop on their own side. With no sink subscribed
//!   the emission cost is one `OnceLock` read.
//! - **Honest numbers.** Every metric carries a [`MetricKind`]
//!   (Measured/Derived/Estimated/Provisional) and a [`Unit`]. A missing
//!   measurement is simply never emitted — renderers display "Not measured".
//! - **No presentation types.** No colors, no renderer-specific types, no
//!   strings that exist for layout reasons live in this module.
//!
//! ```ignore
//! // engine side (deep inside a hot loop):
//! crate::events::emit(&Event::Progress {
//!     stage: stages::ENCODE.into(),
//!     completed: list_idx as u64,
//!     total: Some(n_lists as u64),
//!     unit: Some(Unit::Lists),
//! });
//! if crate::events::check_cancel() { return Err(IndexError::Cancelled); }
//! ```

pub mod cancel;
pub mod sink;

pub use cancel::{
    check_cancel, install_ctrlc_handler, set_cancellation_token, CancellationGuard,
    CancellationToken,
};
pub use sink::{subscribe, ChannelSink, EventSink, Subscription};

use serde::Serialize;
use std::time::{SystemTime, UNIX_EPOCH};

/// Well-known stage identifiers used by the engine's long operations. The
/// strings are stable: they are the JSON `stage` field in event output.
pub mod stages {
    pub const DATASET_LOAD: &str = "dataset_load";
    pub const QUERY_LOAD: &str = "query_load";
    pub const GROUND_TRUTH_LOAD: &str = "ground_truth_load";
    pub const TRAIN_SAMPLE: &str = "train_sample";
    pub const KMEANS: &str = "kmeans";
    pub const COARSE_LEVEL: &str = "coarse_level";
    pub const ASSIGN: &str = "assign";
    pub const OPQ_TRAIN: &str = "opq_train";
    pub const BIT_ALLOCATION: &str = "bit_allocation";
    pub const PQ_TRAIN: &str = "pq_train";
    pub const LIST_STRUCTURES: &str = "list_structures";
    pub const ENCODE: &str = "encode";
    pub const BINARY_STORE: &str = "binary_store";
    pub const RERANK_STORE: &str = "rerank_store";
    pub const SEARCH_PASS: &str = "search_pass";
    pub const RECALL_EVAL: &str = "recall_eval";
    pub const MERGE: &str = "merge";
    pub const CALIBRATION: &str = "calibration";
    pub const SAVE_INDEX: &str = "save_index";
    pub const LOAD_INDEX: &str = "load_index";
}

/// The operation a CLI invocation is currently driving. Reported in
/// `OperationStarted` / `OperationFinished`; subscribers track the current one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationId {
    Build,
    Search,
    Validate,
    Bench,
    BenchmarkPipeline,
    Calibrate,
    RuntimeVerify,
    RuntimeBenchmark,
    Merge,
    Delete,
    Save,
    Load,
    Add,
    Doctor,
    Custom(String),
}

impl OperationId {
    /// Stable snake_case name (also used by JSON output).
    pub fn as_str(&self) -> &str {
        match self {
            OperationId::Build => "build",
            OperationId::Search => "search",
            OperationId::Validate => "validate",
            OperationId::Bench => "bench",
            OperationId::BenchmarkPipeline => "benchmark_pipeline",
            OperationId::Calibrate => "calibrate",
            OperationId::RuntimeVerify => "runtime_verify",
            OperationId::RuntimeBenchmark => "runtime_benchmark",
            OperationId::Merge => "merge",
            OperationId::Delete => "delete",
            OperationId::Save => "save",
            OperationId::Load => "load",
            OperationId::Add => "add",
            OperationId::Doctor => "doctor",
            OperationId::Custom(s) => s.as_str(),
        }
    }
}

/// How a displayed number came to exist. Renderers MUST surface this: an
/// Estimated value is labeled "Estimated", a Provisional one "Provisional".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    /// Directly measured by the engine (wall clock, counters, RSS).
    Measured,
    /// Computed from measured inputs (recall from hits+GT, MB from bytes).
    Derived,
    /// Predicted before the work happened (memory/disk estimates).
    Estimated,
    /// Measured so far but the evaluation has not finished; may still change.
    Provisional,
}

/// Unit of a metric value. Kept as a closed set so JSON output is stable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    Microseconds,
    Milliseconds,
    Seconds,
    Vectors,
    Queries,
    Lists,
    Bytes,
    Megabytes,
    Qps,
    Percent,
    Ratio,
    Count,
}

/// Result of a discrete check (doctor, preflight, validation steps).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    Pass,
    Warn,
    Fail,
}

/// How a stage ended. `Cancelled` is only reported after the engine confirmed
/// it stopped at a safe point — never speculatively.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StageStatus {
    Complete,
    Skipped,
    Failed,
    Cancelled,
}

/// How a whole operation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationStatus {
    Succeeded,
    Failed,
    Cancelled,
}

/// Severity for the free-form log stream (execution log, terminal echo).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LogLevel {
    Debug,
    Info,
    Warn,
    Error,
}

/// One event from the engine to the presentation layer. Serialized with a
/// stable `"t"` type tag so JSON Lines consumers can rely on the schema.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum Event {
    /// A top-level operation (build, bench, ...) began.
    OperationStarted {
        operation: OperationId,
        detail: Option<String>,
    },
    /// A named stage inside the current operation began.
    StageStarted {
        stage: String,
        label: String,
        total: Option<u64>,
    },
    /// Progress within a stage. `total` may be unknown; renderers then show
    /// raw counts instead of a percentage. Never fabricated.
    Progress {
        stage: String,
        completed: u64,
        total: Option<u64>,
        unit: Option<Unit>,
    },
    /// A measured/derived/estimated number with its unit and provenance.
    Metric {
        name: String,
        value: f64,
        unit: Unit,
        kind: MetricKind,
    },
    /// The engine selected something for a reason (backend, operating point).
    /// `reason` comes from real planner/decision output — never written by UI.
    Decision {
        subject: String,
        selected: String,
        reason: Option<String>,
    },
    /// A discrete check result (preflight, doctor, validation gates).
    Check {
        name: String,
        status: CheckStatus,
        detail: Option<String>,
    },
    /// A warning that does not abort the operation.
    Warning { message: String },
    /// A log line for the scrollable execution log.
    Log { level: LogLevel, message: String },
    /// A stage ended (with how).
    StageFinished { stage: String, status: StageStatus },
    /// A file artifact was fully written to disk.
    ArtifactWritten { path: String },
    /// The top-level operation ended (with how).
    OperationFinished {
        operation: OperationId,
        status: OperationStatus,
    },
    /// An error. `technical` carries the underlying detail for verbose modes.
    Error {
        stage: Option<String>,
        message: String,
        technical: Option<String>,
    },
}

/// Envelope every sink actually receives: the event plus a millisecond
/// timestamp (unix epoch, monotonic enough for display; ordering is guaranteed
/// by emission order).
#[derive(Debug, Clone, Serialize)]
pub struct Envelope {
    pub ts_ms: u64,
    #[serde(flatten)]
    pub event: Event,
}

impl Envelope {
    fn now(event: Event) -> Self {
        let ts_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Envelope { ts_ms, event }
    }
}

/// RAII stage reporter: emits `StageStarted` on construction and exactly one
/// `StageFinished` (Complete/Skipped via [`StageGuard::complete`]/[`StageGuard::skip`],
/// or Failed/Cancelled via Drop on early return) no matter how the scope ends.
pub struct StageGuard {
    stage: &'static str,
    finished: bool,
}

impl StageGuard {
    pub fn begin(stage: &'static str, label: impl Into<String>, total: Option<u64>) -> Self {
        emit(Event::StageStarted {
            stage: stage.into(),
            label: label.into(),
            total,
        });
        StageGuard {
            stage,
            finished: false,
        }
    }

    /// Mark the stage complete (consumes the guard without the Drop path).
    pub fn complete(mut self) {
        self.finished = true;
        emit(Event::StageFinished {
            stage: self.stage.into(),
            status: StageStatus::Complete,
        });
    }

    /// Mark the stage skipped (feature disabled, nothing to do).
    pub fn skip(mut self) {
        self.finished = true;
        emit(Event::StageFinished {
            stage: self.stage.into(),
            status: StageStatus::Skipped,
        });
    }
}

impl Drop for StageGuard {
    fn drop(&mut self) {
        if !self.finished {
            // The scope exited without an explicit verdict: an error return
            // (Failed) or a cancellation stop (Cancelled).
            let status = if check_cancel() {
                StageStatus::Cancelled
            } else {
                StageStatus::Failed
            };
            emit(Event::StageFinished {
                stage: self.stage.into(),
                status,
            });
        }
    }
}

/// Report a stage as skipped without occupying a scope (feature disabled).
pub fn stage_skipped(stage: &'static str, label: impl Into<String>) {
    emit(Event::StageStarted {
        stage: stage.into(),
        label: label.into(),
        total: None,
    });
    emit(Event::StageFinished {
        stage: stage.into(),
        status: StageStatus::Skipped,
    });
}

/// RAII operation reporter: `OperationStarted` on construction and exactly one
/// `OperationFinished` no matter how the scope ends (Drop verdict: Cancelled
/// when a cancellation was requested, otherwise Failed).
pub struct OperationGuard {
    operation: OperationId,
    finished: bool,
}

impl OperationGuard {
    pub fn begin(operation: OperationId, detail: Option<String>) -> Self {
        emit(Event::OperationStarted {
            operation: operation.clone(),
            detail,
        });
        OperationGuard {
            operation,
            finished: false,
        }
    }

    pub fn succeed(mut self) {
        self.finished = true;
        emit(Event::OperationFinished {
            operation: self.operation.clone(),
            status: OperationStatus::Succeeded,
        });
    }
}

impl Drop for OperationGuard {
    fn drop(&mut self) {
        if !self.finished {
            let status = if check_cancel() {
                OperationStatus::Cancelled
            } else {
                OperationStatus::Failed
            };
            emit(Event::OperationFinished {
                operation: self.operation.clone(),
                status,
            });
        }
    }
}

/// Fan an event out to every subscribed sink. Never blocks, never panics on
/// sink failure (sinks are responsible for their own error containment).
pub fn emit(event: Event) {
    sink::fan_out(Envelope::now(event));
}

/// Convenience: emit a [`Event::Log`] at info level.
pub fn log_info(message: impl Into<String>) {
    emit(Event::Log {
        level: LogLevel::Info,
        message: message.into(),
    });
}

/// Convenience: emit a [`Event::Warning`].
pub fn warn(message: impl Into<String>) {
    emit(Event::Warning {
        message: message.into(),
    });
}

#[cfg(test)]
pub(crate) mod test_support {
    /// Serializes tests that touch the process-global sink registry (tests in
    /// one binary run in parallel threads against the same global list).
    use std::sync::{Mutex, MutexGuard};
    static REGISTRY_LOCK: Mutex<()> = Mutex::new(());
    pub fn registry_lock() -> MutexGuard<'static, ()> {
        // Poison-safe: a panicking test must not wedge every later test.
        match REGISTRY_LOCK.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::test_support::registry_lock;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Collector(Mutex<Vec<String>>);

    impl EventSink for Collector {
        fn emit(&self, env: &Envelope) {
            let tag = match &env.event {
                Event::Progress { stage, .. } => format!("progress:{stage}"),
                Event::Metric { name, .. } => format!("metric:{name}"),
                Event::OperationStarted { operation, .. } => {
                    format!("op-start:{}", operation.as_str())
                }
                _ => "other".to_string(),
            };
            self.0.lock().unwrap().push(tag);
        }
        fn name(&self) -> &str {
            "collector"
        }
    }

    #[test]
    fn event_serializes_with_stable_type_tag() {
        let json = serde_json::to_string(&Event::Progress {
            stage: "kmeans".into(),
            completed: 3,
            total: Some(12),
            unit: Some(Unit::Count),
        })
        .unwrap();
        assert!(json.contains(r#""t":"progress""#), "{json}");
        assert!(json.contains(r#""stage":"kmeans""#), "{json}");

        let json = serde_json::to_string(&Event::Metric {
            name: "qps".into(),
            value: 1234.5,
            unit: Unit::Qps,
            kind: MetricKind::Measured,
        })
        .unwrap();
        assert!(json.contains(r#""t":"metric""#), "{json}");
        assert!(json.contains(r#""kind":"measured""#), "{json}");
    }

    #[test]
    fn fan_out_reaches_all_sinks_and_drop_unsubscribes() {
        let _g = registry_lock();
        let a = Arc::new(Collector::default());
        let b = Arc::new(Collector::default());
        let sub_a = subscribe(a.clone());
        let sub_b = subscribe(b.clone());
        emit(Event::Metric {
            name: "x".into(),
            value: 1.0,
            unit: Unit::Count,
            kind: MetricKind::Measured,
        });
        drop(sub_b);
        emit(Event::Metric {
            name: "y".into(),
            value: 2.0,
            unit: Unit::Count,
            kind: MetricKind::Measured,
        });
        drop(sub_a);
        // After all guards drop nothing is subscribed; emitting is a no-op.
        emit(Event::Metric {
            name: "z".into(),
            value: 3.0,
            unit: Unit::Count,
            kind: MetricKind::Measured,
        });
        // Count only the events this test emitted (other tests in the same
        // binary may legitimately emit into a globally subscribed sink).
        let a_tags = a.0.lock().unwrap();
        let b_tags = b.0.lock().unwrap();
        assert_eq!(
            a_tags.iter().filter(|t| *t == "metric:x" || *t == "metric:y").count(),
            2
        );
        assert_eq!(
            b_tags.iter().filter(|t| *t == "metric:x").count(),
            1
        );
        assert_eq!(
            b_tags.iter().filter(|t| *t == "metric:y").count(),
            0
        );
    }

    #[test]
    fn emit_from_another_thread_reaches_sink() {
        let _g = registry_lock();
        let c = Arc::new(Collector::default());
        let _sub = subscribe(c.clone());
        let handle = std::thread::spawn(|| {
            emit(Event::OperationStarted {
                operation: OperationId::Build,
                detail: None,
            });
        });
        handle.join().unwrap();
        // Membership (not exact-first): other engine tests in this binary may
        // legitimately emit events into any subscribed sink.
        assert!(
            c.0.lock().unwrap().iter().any(|t| t == "op-start:build"),
            "expected op-start:build in {:?}",
            c.0.lock().unwrap()
        );
    }

    #[test]
    fn operation_id_names_are_stable() {
        assert_eq!(
            OperationId::BenchmarkPipeline.as_str(),
            "benchmark_pipeline"
        );
        assert_eq!(OperationId::RuntimeVerify.as_str(), "runtime_verify");
    }
}
