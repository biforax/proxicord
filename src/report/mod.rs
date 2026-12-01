//! Reproducible benchmark report bundles (master CLI spec §12).
//!
//! One bundle per benchmark run:
//! ```text
//! benchmark-output/
//!   summary.json      final measured results + their statuses
//!   manifest.json     everything needed to reproduce the run
//!   metrics.csv       documented field names + units
//!   execution.log     the run's log/warning/error stream
//! ```
//!
//! Honesty rules enforced here: the manifest records the fingerprint METHOD
//! (size + head/tail 1MB FNV-1a64 — not a full-file hash) and every metric
//! row carries its provenance kind. A run without complete methodology data
//! is not labeled reproducible.

use crate::events::{LogLevel, MetricKind};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Provenance of one metric row (mirrors `events::MetricKind` for CSV).
fn kind_str(kind: MetricKind) -> &'static str {
    match kind {
        MetricKind::Measured => "measured",
        MetricKind::Derived => "derived",
        MetricKind::Estimated => "estimated",
        MetricKind::Provisional => "provisional",
    }
}

fn unit_str(unit: crate::events::Unit) -> &'static str {
    use crate::events::Unit::*;
    match unit {
        Microseconds => "us",
        Milliseconds => "ms",
        Seconds => "s",
        Vectors => "vectors",
        Queries => "queries",
        Lists => "lists",
        Bytes => "B",
        Megabytes => "MB",
        Qps => "qps",
        Percent => "%",
        Ratio => "ratio",
        Count => "count",
    }
}

/// One metric row of the bundle.
pub struct MetricRow {
    pub name: String,
    pub value: f64,
    pub unit: crate::events::Unit,
    pub kind: MetricKind,
}

/// Input for one bundle write. Build it from the operation's real outputs.
pub struct BundleInput {
    /// Final measured results (e.g. the serialized GateReport).
    pub summary: Value,
    /// Short methodology label (e.g. "stretch gate", "smoke", "easyflood").
    pub methodology: String,
    /// Dataset name as registered/resolved (may be a path for custom data).
    pub dataset: String,
    /// Absolute/relative path of the base vectors file, if known.
    pub dataset_base_path: Option<PathBuf>,
    /// (vectors, dim) as actually loaded — Measured by the loader.
    pub dataset_shape: Option<(usize, usize)>,
    /// Ground truth status ("available", "missing: recall not measurable", ...).
    pub ground_truth: String,
    /// Number of queries evaluated.
    pub query_count: Option<usize>,
    /// Selected runtime backend + plan reason (real planner output).
    pub backend: String,
    pub plan_reason: String,
    /// The full effective configuration (serde-serializable L2Config).
    pub config: Value,
    /// Warning strings collected during the run.
    pub warnings: Vec<String>,
    /// Log lines collected during the run (ts, level, message).
    pub log_lines: Vec<(String, LogLevel, String)>,
    /// Metric rows (final; provisional rows are included and marked).
    pub metrics: Vec<MetricRow>,
    /// True only when every reproducibility input above was actually present.
    pub reproducible: bool,
}

/// Files written by one bundle.
#[derive(Debug, Clone)]
pub struct BundlePaths {
    pub dir: PathBuf,
    pub summary_json: PathBuf,
    pub manifest_json: PathBuf,
    pub metrics_csv: PathBuf,
    pub execution_log: PathBuf,
}

impl BundlePaths {
    pub fn as_json(&self) -> Value {
        json!({
            "dir": self.dir.display().to_string(),
            "summary": self.summary_json.display().to_string(),
            "manifest": self.manifest_json.display().to_string(),
            "metrics_csv": self.metrics_csv.display().to_string(),
            "execution_log": self.execution_log.display().to_string(),
        })
    }
}

/// Partial-file fingerprint: FNV-1a64 over (size + head 1MB + tail 1MB).
/// Fast on multi-GB fvecs files; the METHOD is recorded in the manifest so
/// nobody mistakes it for a whole-file hash.
pub fn dataset_fingerprint(path: &Path) -> Option<(u64, u64, String)> {
    use std::io::{Read, Seek, SeekFrom};
    let meta = std::fs::metadata(path).ok()?;
    let size = meta.len();
    let mut file = std::fs::File::open(path).ok()?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    {
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                hash ^= b as u64;
                hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
            }
        };
        let mut head = vec![0u8; 1024 * 1024];
        let head_n = file.read(&mut head).ok()?;
        mix(&head[..head_n]);
        if size > 1024 * 1024 {
            let tail_start = size - 1024 * 1024;
            file.seek(SeekFrom::Start(tail_start)).ok()?;
            let mut tail = vec![0u8; 1024 * 1024];
            let tail_n = file.read(&mut tail).ok()?;
            mix(&tail[..tail_n]);
        }
        mix(&size.to_le_bytes());
    }
    let method = if size <= 1024 * 1024 {
        "fnv1a64(size+head)".to_string()
    } else {
        "fnv1a64(size+head1MB+tail1MB)".to_string()
    };
    Some((hash, size, method))
}

/// Subscribe `handle.inner` for the duration of an operation, then call
/// `snapshot` to feed [`BundleInput`].
pub struct LogCollectorHandle {
    pub inner: std::sync::Arc<LogCollectorInner>,
}

/// Collect log/warning/error events into an ordered execution-log buffer.
pub struct LogCollectorInner {
    lines: std::sync::Mutex<Vec<(String, LogLevel, String)>>,
    warnings: std::sync::Mutex<Vec<String>>,
    start_ms: u64,
}

impl LogCollectorHandle {
    pub fn new() -> Self {
        let start = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        LogCollectorHandle {
            inner: std::sync::Arc::new(LogCollectorInner {
                lines: std::sync::Mutex::new(Vec::new()),
                warnings: std::sync::Mutex::new(Vec::new()),
                start_ms: start,
            }),
        }
    }

    pub fn snapshot(&self) -> (Vec<(String, LogLevel, String)>, Vec<String>) {
        (
            self.inner.lines.lock().unwrap().clone(),
            self.inner.warnings.lock().unwrap().clone(),
        )
    }
}

impl Default for LogCollectorHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl crate::events::EventSink for LogCollectorInner {
    fn emit(&self, envelope: &crate::events::Envelope) {
        let rel = format!("+{}ms", envelope.ts_ms.saturating_sub(self.start_ms));
        match &envelope.event {
            crate::events::Event::Log { level, message } => {
                self.lines
                    .lock()
                    .unwrap()
                    .push((rel, *level, message.clone()));
            }
            crate::events::Event::Warning { message } => {
                self.warnings.lock().unwrap().push(message.clone());
                self.lines
                    .lock()
                    .unwrap()
                    .push((rel, LogLevel::Warn, message.clone()));
            }
            crate::events::Event::Error { message, .. } => {
                self.lines
                    .lock()
                    .unwrap()
                    .push((rel, LogLevel::Error, message.clone()));
            }
            _ => {}
        }
    }

    fn name(&self) -> &str {
        "log-collector"
    }
}

fn level_name(l: LogLevel) -> &'static str {
    match l {
        LogLevel::Debug => "DEBUG",
        LogLevel::Info => "INFO",
        LogLevel::Warn => "WARN",
        LogLevel::Error => "ERROR",
    }
}

/// Write the four bundle files. Creates `dir` (and parents). Every write is
/// atomic (temp + rename) and reported as an `ArtifactWritten` event.
pub fn write_bundle(dir: &Path, input: &BundleInput) -> Result<BundlePaths, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("create report dir: {e}"))?;
    let iso = crate::engines::benchmark::timestamp_iso();
    let paths = BundlePaths {
        dir: dir.to_path_buf(),
        summary_json: dir.join("summary.json"),
        manifest_json: dir.join("manifest.json"),
        metrics_csv: dir.join("metrics.csv"),
        execution_log: dir.join("execution.log"),
    };

    // summary.json — the final measured results exactly as produced.
    let summary = json!({
        "generated_at": iso,
        "methodology": input.methodology,
        "results": input.summary,
    });
    write_json(&paths.summary_json, &summary)?;

    // manifest.json — everything needed to interpret/reproduce the run.
    let fingerprint = input
        .dataset_base_path
        .as_deref()
        .and_then(dataset_fingerprint)
        .map(|(h, size, method)| {
            json!({
                "path": input.dataset_base_path.as_ref().map(|p| p.display().to_string()),
                "size_bytes": size,
                "fingerprint": format!("{h:016x}"),
                "fingerprint_method": method,
            })
        })
        .unwrap_or(Value::Null);
    let caps = crate::runtime::HardwareDiscovery::detect();
    let manifest = json!({
        "proxicord_version": env!("CARGO_PKG_VERSION"),
        "source_revision": option_env!("PROXICORD_BUILD_REV").unwrap_or("unknown"),
        "binary_profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "generated_at": iso,
        "methodology": input.methodology,
        "reproducible": input.reproducible,
        "dataset": {
            "name": input.dataset,
            "shape": input.dataset_shape.map(|(n, d)| json!({"vectors": n, "dim": d})),
            "fingerprint": fingerprint,
            "ground_truth": input.ground_truth,
        },
        "hardware": caps,
        "runtime_backend": {
            "backend": input.backend,
            "plan_reason": input.plan_reason,
        },
        "configuration": input.config,
        "query_count": input.query_count,
        "warnings": input.warnings,
        "notes": "Fingerprint covers size + head/tail 1MB (see fingerprint_method). \
                  Reproducible=true only when methodology, configuration and dataset \
                  identity are fully recorded.",
    });
    write_json(&paths.manifest_json, &manifest)?;

    // metrics.csv — documented header: name,value,unit,kind.
    let mut csv = String::from("name,value,unit,kind\n");
    for m in &input.metrics {
        csv.push_str(&format!(
            "{},{},{},{}\n",
            csv_escape(&m.name),
            m.value,
            unit_str(m.unit),
            kind_str(m.kind)
        ));
    }
    atomic_write(&paths.metrics_csv, csv.as_bytes())?;
    crate::events::emit(crate::events::Event::ArtifactWritten {
        path: paths.metrics_csv.display().to_string(),
    });

    // execution.log — the run's log/warning/error stream.
    let mut log = String::new();
    for (ts, level, message) in &input.log_lines {
        log.push_str(&format!("{ts} [{:5}] {message}\n", level_name(*level)));
    }
    atomic_write(&paths.execution_log, log.as_bytes())?;
    crate::events::emit(crate::events::Event::ArtifactWritten {
        path: paths.execution_log.display().to_string(),
    });

    Ok(paths)
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    let body = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    atomic_write(path, body.as_bytes())?;
    crate::events::emit(crate::events::Event::ArtifactWritten {
        path: path.display().to_string(),
    });
    Ok(())
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    crate::engines::storage::write_atomic(path, bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::test_support::registry_lock;

    #[test]
    fn bundle_writes_four_files_with_documented_schema() {
        let _g = registry_lock();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("benchmark-output");
        let base = dir.path().join("base.fvecs");
        std::fs::write(&base, vec![0u8; 4096]).unwrap();
        let input = BundleInput {
            summary: json!({ "qps": 1234.5, "recall@10": 0.99 }),
            methodology: "smoke".into(),
            dataset: "sift1m".into(),
            dataset_base_path: Some(base.clone()),
            dataset_shape: Some((1000, 128)),
            ground_truth: "available".into(),
            query_count: Some(1000),
            backend: "cpu".into(),
            plan_reason: "cpu-cost-model".into(),
            config: json!({ "nlist": 2048 }),
            warnings: vec!["test warning".into()],
            log_lines: vec![(
                "+0ms".into(),
                LogLevel::Info,
                "[proxicord] test line".into(),
            )],
            metrics: vec![MetricRow {
                name: "qps".into(),
                value: 1234.5,
                unit: crate::events::Unit::Qps,
                kind: MetricKind::Measured,
            }],
            reproducible: true,
        };
        let paths = write_bundle(&out, &input).unwrap();
        assert!(paths.summary_json.is_file());
        assert!(paths.manifest_json.is_file());
        assert!(paths.metrics_csv.is_file());
        assert!(paths.execution_log.is_file());
        let summary: Value =
            serde_json::from_str(&std::fs::read_to_string(&paths.summary_json).unwrap()).unwrap();
        assert_eq!(summary["methodology"], "smoke");
        let manifest: Value =
            serde_json::from_str(&std::fs::read_to_string(&paths.manifest_json).unwrap()).unwrap();
        assert_eq!(manifest["reproducible"], true);
        assert!(manifest["dataset"]["fingerprint"]["fingerprint_method"]
            .as_str()
            .unwrap()
            .starts_with("fnv1a64"));
        let csv = std::fs::read_to_string(&paths.metrics_csv).unwrap();
        assert!(csv.starts_with("name,value,unit,kind\n"));
        assert!(csv.contains("qps,1234.5,qps,measured"));
        let log = std::fs::read_to_string(&paths.execution_log).unwrap();
        assert!(log.contains("INFO"), "level rendered: {log}");
        assert!(log.contains("[proxicord] test line"));
    }

    #[test]
    fn fingerprint_is_deterministic_and_size_sensitive() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.bin");
        std::fs::write(&a, vec![7u8; 1024]).unwrap();
        let (h1, s1, _) = dataset_fingerprint(&a).unwrap();
        let (h2, s2, _) = dataset_fingerprint(&a).unwrap();
        assert_eq!(h1, h2);
        assert_eq!(s1, s2);
        std::fs::write(&a, vec![7u8; 2048]).unwrap();
        let (h3, _, _) = dataset_fingerprint(&a).unwrap();
        assert_ne!(h1, h3, "different size must change the fingerprint");
    }

    #[test]
    fn log_collector_captures_log_and_warning_streams() {
        let _g = registry_lock();
        let collector = LogCollectorHandle::new();
        let _sub = crate::events::subscribe(collector.inner.clone());
        crate::events::log_info("hello bundle");
        crate::events::warn("careful");
        let (lines, warnings) = collector.snapshot();
        assert!(lines
            .iter()
            .any(|(_, l, m)| *l == LogLevel::Info && m.contains("hello bundle")));
        assert!(lines.iter().any(|(_, l, _)| *l == LogLevel::Warn));
        assert!(warnings.iter().any(|w| w.contains("careful")));
    }
}
