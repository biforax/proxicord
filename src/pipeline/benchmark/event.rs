//! The benchmark pipeline's transparency event system.
//!
//! A typed [`BenchmarkEvent`] enum carries everything the pipeline wants
//! observable, with concrete subscribers for the three presentation surfaces
//! the owner's scope names:
//!
//! - Open extension — any component can subscribe a
//!   [`BenchmarkSubscriber`] on the [`EventHub`]; the pipeline never knows
//!   about its subscribers (works independently).
//! - Plain terminal output — [`TerminalSubscriber`].
//! - JSON event output — [`JsonLinesSubscriber`] (JSON Lines, one object per
//!   event; the automation contract).
//! - Execution log — [`ExecutionLogSubscriber`] writes the timestamped
//!   `execution.log` inside the run directory as the run happens.
//!
//! RC's own event stream (build phases, loader progress, warnings) is folded
//! into this stream by [`RcBridge`], an `events::EventSink` — the pipeline
//! adds NO instrumentation inside RC and never fabricates progress that RC
//! does not emit. Where RC only exposes a stage boundary, the bridge shows a
//! phase start/done marker and nothing more.

use crate::events::{Envelope, Event, LogLevel, MetricKind, StageStatus, Unit};
use serde::Serialize;
use std::io::Write;
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

// ---------------------------------------------------------------------------
// The typed event
// ---------------------------------------------------------------------------

/// How the WHOLE run ended. A run is `Partial` when it stopped early (a stage
/// failed or was cancelled after producing usable data) and `Failed` when no
/// usable result was produced. Never claim success implicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Succeeded,
    Partial,
    Failed,
    Cancelled,
}

/// One event from the benchmark pipeline to any subscriber. Serialized with a
/// stable `"t"` tag (JSON Lines contract). The variants mirror the owner's
/// transparency list, adapted to the repo's own status/unit/kind types.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "t", rename_all = "snake_case")]
pub enum BenchmarkEvent {
    /// One of the 10 pipeline stages began.
    StageStarted {
        stage: &'static str,
        ordinal: u8,
        label: String,
    },
    /// A pipeline stage ended (with how and how long it took).
    StageCompleted {
        stage: &'static str,
        ordinal: u8,
        status: StageStatus,
        duration_ms: u64,
    },
    /// The dataset inspection summary (stage 02 output, published once).
    DatasetInspected {
        dataset: String,
        dim: Option<usize>,
        base_vectors: Option<usize>,
        queries: Option<usize>,
        gt_topk: Option<usize>,
        /// Per-file role report (roles are detected from content, not names).
        roles: Vec<RoleReport>,
    },
    /// Progress within a pipeline stage. `total` may be unknown; renderers
    /// then show raw counts. Never fabricated.
    Progress {
        stage: &'static str,
        completed: u64,
        total: Option<u64>,
        unit: Option<Unit>,
    },
    /// An index-construction phase inside RC (k-means, OPQ, PQ-train, encode,
    /// ...). `completed: None` marks a phase START (boundary marker only —
    /// RC emits no sub-phase progress for it); `Some(n)` is real progress.
    IndexProgress {
        phase: String,
        completed: Option<u64>,
        total: Option<u64>,
        unit: Option<Unit>,
    },
    /// Query-workload progress (stage 07). Counts are real processed queries.
    QueryProgress { completed: u64, total: u64 },
    /// A measured/derived/estimated number with its unit and provenance.
    MetricUpdated {
        name: String,
        value: f64,
        unit: Unit,
        kind: MetricKind,
    },
    /// A warning that does not abort the run (e.g. "no ground truth: recall
    /// not measurable", "memory budget exceeded honestly").
    Warning { message: String },
    /// A failure, with the stage that produced it.
    Failed {
        stage: Option<&'static str>,
        message: String,
    },
    /// A free-form log line from RC forwarded through the bridge (kept out of
    /// the terminal by default; the execution log records it).
    RcLog { level: LogLevel, message: String },
    /// A step/status line from the dataset auto-download (the rung being
    /// tried, checksum verdicts, disclosures). The professional renderer
    /// prints these as `[download]` step lines.
    DownloadStep { message: String },
    /// Byte progress of one download (throttled by the downloader: every
    /// 8 MiB or 500 ms). `total` may be None when the server does not size
    /// the transfer up front; the renderer then shows raw bytes.
    DownloadProgress {
        file: String,
        completed: u64,
        total: Option<u64>,
    },
    /// The run ended. Emitted exactly once.
    Completed { run_dir: String, status: RunStatus },
}

/// Role report for one inspected file (stage 02). The detected role is
/// content-derived; `ambiguous` means the inspector could not decide from the
/// record structure alone and says so instead of guessing.
#[derive(Debug, Clone, Serialize)]
pub struct RoleReport {
    pub file: String,
    pub role: String,
    pub format: String,
    pub dim: Option<usize>,
    pub records: Option<u64>,
    pub ambiguous: bool,
    pub note: Option<String>,
}

// ---------------------------------------------------------------------------
// Hub + subscriber trait
// ---------------------------------------------------------------------------

/// A consumer of pipeline events. Implementors must never panic and must not
/// block for long (the pipeline emits from its worker context).
pub trait BenchmarkSubscriber: Send + Sync {
    fn on_event(&self, event: &BenchmarkEvent);
    /// Stable name (diagnostics: which subscribers are attached).
    fn name(&self) -> &str;
}

/// The pipeline's event hub: fan-out to every subscribed surface. The pipeline
/// owns one hub per run; consumers subscribe like any other and the pipeline
/// never depends on them.
#[derive(Default)]
pub struct EventHub {
    subs: RwLock<Vec<Arc<dyn BenchmarkSubscriber>>>,
}

impl EventHub {
    pub fn new() -> Self {
        Self::default()
    }

    /// Attach a subscriber for the hub's lifetime.
    pub fn add(&self, sub: Arc<dyn BenchmarkSubscriber>) {
        if let Ok(mut list) = self.subs.write() {
            list.push(sub);
        }
    }

    /// Fan one event out. A subscriber panic is a subscriber bug — the same
    /// containment contract as `events::sink` (sinks must not panic).
    pub fn emit(&self, event: BenchmarkEvent) {
        if let Ok(list) = self.subs.read() {
            for s in list.iter() {
                s.on_event(&event);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Subscribers
// ---------------------------------------------------------------------------

/// Plain terminal output: one human line per stage boundary, decision,
/// warning and completion; throttled progress (every ~5% or 25k units); no
/// per-query spam. Everything still lands in the execution log.
pub struct TerminalSubscriber;

impl BenchmarkSubscriber for TerminalSubscriber {
    fn on_event(&self, event: &BenchmarkEvent) {
        match event {
            BenchmarkEvent::StageStarted { stage, label, .. } => {
                println!("[{:>2}] {} — started", stage, label)
            }
            BenchmarkEvent::StageCompleted {
                stage,
                status,
                duration_ms,
                ..
            } => println!(
                "[{:>2}] {} ({:.1} s)",
                stage,
                status_str(*status),
                *duration_ms as f64 / 1000.0
            ),
            BenchmarkEvent::DatasetInspected {
                dataset,
                dim,
                base_vectors,
                queries,
                gt_topk,
                roles,
            } => {
                println!(
                    "        dataset {} : dim={:?} base={:?} queries={:?} gt_topk={:?}",
                    dataset, dim, base_vectors, queries, gt_topk
                );
                for r in roles {
                    println!(
                        "        {} -> {} ({}){}",
                        r.file,
                        r.role,
                        r.format,
                        if r.ambiguous { " [ambiguous]" } else { "" }
                    );
                }
            }
            BenchmarkEvent::Progress {
                stage,
                completed,
                total,
                unit,
            } => {
                if progress_worthy(*completed, *total) {
                    match total {
                        Some(t) => {
                            println!("        {} {}/{} {}", stage, completed, t, unit_str(*unit))
                        }
                        None => println!("        {} {} {}", stage, completed, unit_str(*unit)),
                    }
                }
            }
            BenchmarkEvent::IndexProgress {
                phase,
                completed,
                total,
                ..
            } => match (completed, total) {
                (Some(c), Some(t)) => {
                    if progress_worthy(*c, Some(*t)) {
                        println!("        build[{}] {}/{}", phase, c, t);
                    }
                }
                (Some(c), None) => println!("        build[{}] {}", phase, c),
                (None, _) => println!("        build[{}] ...", phase),
            },
            BenchmarkEvent::QueryProgress { completed, total } => {
                if progress_worthy(*completed, Some(*total)) {
                    println!("        queries {}/{}", completed, total);
                }
            }
            BenchmarkEvent::MetricUpdated {
                name, value, unit, ..
            } => println!("        {} = {}{}", name, value, unit_suffix(*unit)),
            BenchmarkEvent::Warning { message } => println!("        WARNING: {message}"),
            BenchmarkEvent::Failed { stage, message } => match stage {
                Some(s) => println!("        FAILED [{s}]: {message}"),
                None => println!("        FAILED: {message}"),
            },
            BenchmarkEvent::RcLog { .. } => {} // execution log only
            BenchmarkEvent::DownloadStep { message } => {
                println!("[download] {message}");
            }
            BenchmarkEvent::DownloadProgress {
                file,
                completed,
                total,
            } => {
                if progress_worthy(*completed, *total) {
                    match total {
                        Some(t) => println!("[download] {file} {completed}/{t} bytes"),
                        None => println!("[download] {file} {completed} bytes"),
                    }
                }
            }
            BenchmarkEvent::Completed { run_dir, status } => {
                println!("        run {} -> {}", status_str_status(*status), run_dir);
            }
        }
    }
    fn name(&self) -> &str {
        "terminal"
    }
}

/// JSON Lines output (the automation contract): one serialized
/// [`BenchmarkEvent`] per line into any writer (the run's `events.jsonl`, or
/// stdout when `--json` drives the machine surface).
pub struct JsonLinesSubscriber {
    out: Mutex<Box<dyn Write + Send>>,
}

impl JsonLinesSubscriber {
    pub fn new(writer: Box<dyn Write + Send>) -> Self {
        Self {
            out: Mutex::new(writer),
        }
    }

    pub fn to_file(path: &std::path::Path) -> Result<Self, String> {
        let f = std::fs::File::create(path)
            .and_then(|f| Ok(std::io::BufWriter::new(f)))
            .map_err(|e| format!("events.jsonl: {e}"))?;
        Ok(Self::new(Box::new(f)))
    }
}

impl BenchmarkSubscriber for JsonLinesSubscriber {
    fn on_event(&self, event: &BenchmarkEvent) {
        if let Ok(mut out) = self.out.lock() {
            if let Ok(line) = serde_json::to_string(event) {
                let _ = writeln!(out, "{line}");
                // Flush per event: automation may tail the file mid-run and a
                // crash must not lose the tail (log-safety over throughput).
                let _ = out.flush();
            }
        }
    }
    fn name(&self) -> &str {
        "json-lines"
    }
}

/// The execution log: timestamped `<elapsed> <LEVEL?> <one-line summary>`
/// records for EVERY event, written live into the run directory.
pub struct ExecutionLogSubscriber {
    out: Mutex<std::io::BufWriter<std::fs::File>>,
    t0: Instant,
}

impl ExecutionLogSubscriber {
    pub fn create(path: &std::path::Path) -> Result<Self, String> {
        let f = std::fs::File::create(path).map_err(|e| format!("execution.log: {e}"))?;
        Ok(Self {
            out: Mutex::new(std::io::BufWriter::new(f)),
            t0: Instant::now(),
        })
    }
}

impl BenchmarkSubscriber for ExecutionLogSubscriber {
    fn on_event(&self, event: &BenchmarkEvent) {
        let line = format!(
            "{} {:>9.3} {}",
            log_level_of(event),
            self.t0.elapsed().as_secs_f64(),
            summarize(event)
        );
        if let Ok(mut out) = self.out.lock() {
            let _ = writeln!(out, "{line}");
            // Stage boundaries and errors flush (a crash keeps the tail);
            // progress rides the buffer.
            if matches!(
                event,
                BenchmarkEvent::StageCompleted { .. }
                    | BenchmarkEvent::Failed { .. }
                    | BenchmarkEvent::Completed { .. }
                    | BenchmarkEvent::Warning { .. }
            ) {
                let _ = out.flush();
            }
        }
    }
    fn name(&self) -> &str {
        "execution-log"
    }
}

// ---------------------------------------------------------------------------
// RC bridge: fold the engine's own event stream into the pipeline stream
// ---------------------------------------------------------------------------

/// An `events::EventSink` that translates RC's stream into
/// [`BenchmarkEvent`]s on the hub. Subscribed for the duration of the pipeline
/// run. Translation is 1:1 and lossless in kind: progress stays progress,
/// warnings stay warnings, errors stay failures — no invention.
pub struct RcBridge {
    hub: Arc<EventHub>,
}

impl RcBridge {
    pub fn install(hub: Arc<EventHub>) -> crate::events::sink::Subscription {
        crate::events::subscribe(Arc::new(Self { hub }))
    }
}

impl crate::events::EventSink for RcBridge {
    fn emit(&self, envelope: &Envelope) {
        match &envelope.event {
            Event::StageStarted {
                stage,
                label,
                total,
            } => {
                // Build phases from RC carry through as IndexProgress start
                // markers (boundary honesty: RC performs these phases; the
                // pipeline did not invent them). The engine's phase total
                // (e.g. kmeans = kmeans_iters) rides through so the
                // renderer's bar has a real denominator from the start.
                let _ = label;
                self.hub.emit(BenchmarkEvent::IndexProgress {
                    phase: (*stage).to_string(),
                    completed: None,
                    total: *total,
                    unit: None,
                });
            }
            Event::StageFinished { stage, status } => {
                let phase = (*stage).to_string();
                match status {
                    StageStatus::Complete => {
                        self.hub.emit(BenchmarkEvent::IndexProgress {
                            phase,
                            completed: None,
                            total: None,
                            unit: None,
                        });
                    }
                    StageStatus::Failed | StageStatus::Cancelled => {
                        self.hub.emit(BenchmarkEvent::Warning {
                            message: format!("rc phase '{phase}' ended {status:?}"),
                        });
                    }
                    StageStatus::Skipped => {}
                }
            }
            Event::Progress {
                stage,
                completed,
                total,
                unit,
            } => {
                if *stage == crate::events::stages::SEARCH_PASS {
                    // RC's own live query progress over the timed pass — real
                    // processed-query counts, never GT-match counts.
                    self.hub.emit(BenchmarkEvent::QueryProgress {
                        completed: *completed,
                        total: total.unwrap_or(0),
                    });
                } else {
                    self.hub.emit(BenchmarkEvent::IndexProgress {
                        phase: (*stage).to_string(),
                        completed: Some(*completed),
                        total: *total,
                        unit: *unit,
                    });
                }
            }
            Event::Warning { message } => self.hub.emit(BenchmarkEvent::Warning {
                message: message.clone(),
            }),
            Event::Error {
                stage,
                message,
                technical,
            } => {
                let _ = technical;
                self.hub.emit(BenchmarkEvent::Failed {
                    stage: stage.as_deref().and_then(|s| {
                        STAGE_BY_RC_NAME
                            .iter()
                            .find(|(k, _)| *k == s)
                            .map(|(_, v)| *v)
                    }),
                    message: message.clone(),
                });
            }
            Event::Log { level, message } => self.hub.emit(BenchmarkEvent::RcLog {
                level: *level,
                message: message.clone(),
            }),
            // Operation/Metric/Decision/Check/Artifact events are the CLI
            // surface of engine operations; the pipeline emits its own typed
            // equivalents and does not double-forward them.
            _ => {}
        }
    }
    fn name(&self) -> &str {
        "rc-bridge"
    }
}

// ---------------------------------------------------------------------------
// Rendering helpers (shared by the subscribers)
// ---------------------------------------------------------------------------

fn status_str(s: StageStatus) -> &'static str {
    match s {
        StageStatus::Complete => "complete",
        StageStatus::Skipped => "skipped",
        StageStatus::Failed => "FAILED",
        StageStatus::Cancelled => "cancelled",
    }
}

fn status_str_status(s: RunStatus) -> &'static str {
    match s {
        RunStatus::Succeeded => "succeeded",
        RunStatus::Partial => "partial",
        RunStatus::Failed => "failed",
        RunStatus::Cancelled => "cancelled",
    }
}

fn unit_str(u: Option<Unit>) -> &'static str {
    match u {
        Some(Unit::Vectors) => "vectors",
        Some(Unit::Queries) => "queries",
        Some(Unit::Count) => "",
        Some(Unit::Bytes) => "bytes",
        Some(Unit::Megabytes) => "MB",
        Some(Unit::Microseconds) => "us",
        Some(Unit::Milliseconds) => "ms",
        Some(Unit::Seconds) => "s",
        Some(Unit::Lists) => "lists",
        Some(Unit::Qps) => "qps",
        Some(Unit::Percent) => "%",
        Some(Unit::Ratio) => "",
        None => "",
    }
}

fn unit_suffix(u: Unit) -> &'static str {
    match u {
        Unit::Microseconds => "us",
        Unit::Milliseconds => "ms",
        Unit::Seconds => "s",
        Unit::Vectors => " vectors",
        Unit::Queries => " queries",
        Unit::Lists => " lists",
        Unit::Bytes => " B",
        Unit::Megabytes => " MB",
        Unit::Qps => " qps",
        Unit::Percent => "%",
        Unit::Ratio => "",
        Unit::Count => "",
    }
}

/// Throttle rule: report progress at 0, every 10% boundary, every 25_000
/// units when the total is unknown, and at the end. Cheap and steady.
fn progress_worthy(completed: u64, total: Option<u64>) -> bool {
    match total {
        None => completed % 25_000 == 0,
        Some(t) if t == 0 => true,
        Some(t) => completed == 0 || completed >= t || completed % ((t / 10).max(1)) == 0,
    }
}

/// A stable severity for the log line prefix.
fn log_level_of(e: &BenchmarkEvent) -> &'static str {
    match e {
        BenchmarkEvent::Failed { .. } => "ERROR",
        BenchmarkEvent::Warning { .. } => "WARN ",
        BenchmarkEvent::StageStarted { .. } => "INFO ",
        BenchmarkEvent::StageCompleted { status, .. } => match status {
            StageStatus::Failed => "ERROR",
            _ => "INFO ",
        },
        BenchmarkEvent::RcLog { level, .. } => match level {
            LogLevel::Error => "ERROR",
            LogLevel::Warn => "WARN ",
            LogLevel::Info => "INFO ",
            LogLevel::Debug => "DEBUG",
        },
        _ => "INFO ",
    }
}

/// The one-line execution-log summary of an event.
fn summarize(e: &BenchmarkEvent) -> String {
    match e {
        BenchmarkEvent::StageStarted { stage, label, .. } => {
            format!("stage {stage} started: {label}")
        }
        BenchmarkEvent::StageCompleted {
            stage,
            status,
            duration_ms,
            ..
        } => {
            format!("stage {stage} {status:?} in {duration_ms} ms")
        }
        BenchmarkEvent::DatasetInspected {
            dataset,
            dim,
            base_vectors,
            queries,
            gt_topk,
            roles,
        } => {
            let _ = roles;
            format!(
                "inspected {dataset}: dim={dim:?} base={base_vectors:?} queries={queries:?} gt_topk={gt_topk:?}"
            )
        }
        BenchmarkEvent::Progress {
            stage,
            completed,
            total,
            unit,
        } => {
            format!(
                "progress {stage}: {completed}/{} {}",
                total.map(|t| t.to_string()).unwrap_or_else(|| "?".into()),
                unit_str(*unit)
            )
        }
        BenchmarkEvent::IndexProgress {
            phase,
            completed,
            total,
            ..
        } => match (completed, total) {
            (Some(c), Some(t)) => format!("index[{phase}] {c}/{t}"),
            (Some(c), None) => format!("index[{phase}] {c}"),
            (None, _) => format!("index[{phase}] begin"),
        },
        BenchmarkEvent::QueryProgress { completed, total } => {
            format!("queries processed {completed}/{total}")
        }
        BenchmarkEvent::MetricUpdated {
            name,
            value,
            unit,
            kind,
        } => {
            format!("metric {name} = {value}{} ({kind:?})", unit_suffix(*unit))
        }
        BenchmarkEvent::Warning { message } => format!("warning: {message}"),
        BenchmarkEvent::Failed { stage, message } => match stage {
            Some(s) => format!("failed [{s}]: {message}"),
            None => format!("failed: {message}"),
        },
        BenchmarkEvent::RcLog { message, .. } => message.clone(),
        BenchmarkEvent::DownloadStep { message } => format!("download step: {message}"),
        BenchmarkEvent::DownloadProgress {
            file,
            completed,
            total,
        } => format!(
            "download {file}: {completed}/{} bytes",
            total.map(|t| t.to_string()).unwrap_or_else(|| "?".into())
        ),
        BenchmarkEvent::Completed { run_dir, status } => {
            format!("run {} -> {}", status_str_status(*status), run_dir)
        }
    }
}

/// RC stage-name -> pipeline stage for error routing. RC's own build phases
/// (kmeans, assign, ...) route to the construction stage; dataset loading
/// routes to preparation.
const STAGE_BY_RC_NAME: &[(&str, &'static str)] = &[
    ("dataset_load", "04-preparation"),
    ("query_load", "04-preparation"),
    ("ground_truth_load", "04-preparation"),
    ("train_sample", "06-construction"),
    ("kmeans", "06-construction"),
    ("coarse_level", "06-construction"),
    ("assign", "06-construction"),
    ("opq_train", "06-construction"),
    ("bit_allocation", "06-construction"),
    ("pq_train", "06-construction"),
    ("list_structures", "06-construction"),
    ("encode", "06-construction"),
    ("binary_store", "06-construction"),
    ("rerank_store", "06-construction"),
    ("save_index", "06-construction"),
    ("load_index", "04-preparation"),
    ("search_pass", "07-search"),
    ("recall_eval", "08-recall"),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::EventSink;

    /// A subscriber that records everything it sees.
    #[derive(Default)]
    struct Recorder(std::sync::Mutex<Vec<BenchmarkEvent>>);

    impl BenchmarkSubscriber for Recorder {
        fn on_event(&self, event: &BenchmarkEvent) {
            self.0.lock().unwrap().push(event.clone());
        }
        fn name(&self) -> &str {
            "recorder"
        }
    }

    #[test]
    fn hub_fans_out_to_every_subscriber() {
        let hub = Arc::new(EventHub::new());
        let a = Arc::new(Recorder::default());
        let b = Arc::new(Recorder::default());
        hub.add(a.clone());
        hub.add(b.clone());
        hub.emit(BenchmarkEvent::Warning {
            message: "w".into(),
        });
        hub.emit(BenchmarkEvent::QueryProgress {
            completed: 5,
            total: 10,
        });
        assert_eq!(a.0.lock().unwrap().len(), 2);
        assert_eq!(b.0.lock().unwrap().len(), 2);
        let got = a.0.lock().unwrap();
        match &got[1] {
            BenchmarkEvent::QueryProgress { completed, total } => {
                assert_eq!((*completed, *total), (5, 10))
            }
            other => panic!("wrong event: {other:?}"),
        }
    }

    #[test]
    fn json_lines_round_trip_has_stable_tag() {
        let path = std::env::temp_dir().join(format!("px_jsonl_test_{}.jsonl", std::process::id()));
        {
            let sub = JsonLinesSubscriber::to_file(&path).unwrap();
            sub.on_event(&BenchmarkEvent::Warning {
                message: "no ground truth".into(),
            });
            sub.on_event(&BenchmarkEvent::QueryProgress {
                completed: 100,
                total: 1000,
            });
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let mut lines = text.lines();
        let l1 = lines.next().unwrap();
        let l2 = lines.next().unwrap();
        assert!(l1.contains(r#""t":"warning""#), "line1: {l1}");
        assert!(l1.contains("no ground truth"));
        assert!(l2.contains(r#""t":"query_progress""#), "line2: {l2}");
        assert!(l2.contains(r#""completed":100"#) && l2.contains(r#""total":1000"#));
    }

    #[test]
    fn rc_bridge_translates_progress_warning_error_and_log() {
        let hub = Arc::new(EventHub::new());
        let rec = Arc::new(Recorder::default());
        hub.add(rec.clone());
        let bridge = RcBridge { hub };
        let env = |e: Event| Envelope { ts_ms: 0, event: e };
        bridge.emit(&env(Event::Progress {
            stage: "kmeans".into(),
            completed: 7,
            total: Some(10),
            unit: Some(Unit::Count),
        }));
        bridge.emit(&env(Event::Warning {
            message: "mem".into(),
        }));
        bridge.emit(&env(Event::Error {
            stage: Some("kmeans".into()),
            message: "boom".into(),
            technical: None,
        }));
        bridge.emit(&env(Event::Log {
            level: LogLevel::Info,
            message: "hello".into(),
        }));
        bridge.emit(&env(Event::StageStarted {
            stage: "encode".into(),
            label: "encode".into(),
            total: None,
        }));
        let got = rec.0.lock().unwrap();
        assert_eq!(got.len(), 5);
        assert!(
            matches!(&got[0], BenchmarkEvent::IndexProgress { phase, completed: Some(7), .. } if phase == "kmeans")
        );
        assert!(matches!(&got[1], BenchmarkEvent::Warning { message } if message == "mem"));
        assert!(
            matches!(&got[2], BenchmarkEvent::Failed { stage: Some(s), message } if *s == "06-construction" && message == "boom")
        );
        assert!(matches!(&got[3], BenchmarkEvent::RcLog { message, .. } if message == "hello"));
        assert!(
            matches!(&got[4], BenchmarkEvent::IndexProgress { phase, completed: None, .. } if phase == "encode")
        );
    }

    #[test]
    fn progress_throttle_reports_boundaries() {
        // 10% steps of 1000: 0, 100, 200, ... and the end.
        assert!(progress_worthy(0, Some(1000)));
        assert!(progress_worthy(100, Some(1000)));
        assert!(!progress_worthy(150, Some(1000)));
        assert!(progress_worthy(1000, Some(1000)));
        // Unknown total: every 25k.
        assert!(progress_worthy(25_000, None));
        assert!(!progress_worthy(25_001, None));
    }
}
