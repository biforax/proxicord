//! Output-mode resolution and renderers (master CLI spec §4, §5).
//!
//! Two presentation modes over one set of engine events:
//! - **Plain**: readable terminal text; interactive progress rewrites one
//!   line, non-interactive output prints periodic standalone lines.
//! - **JSON**: stable JSON Lines events on stdout + one final result object;
//!   human diagnostics go to stderr. Never mixes colors or progress text
//!   into stdout.
//!
//! Global flags are extracted wherever they appear in argv (before or after
//! the command) and removed from the per-command argument list. None of the
//! global flags collide with any existing per-command flag.

use crate::events::{Envelope, Event, LogLevel, Unit};
use serde_json::json;
use std::io::{IsTerminal, Write};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Auto,
    Plain,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorChoice {
    Auto,
    Always,
    Never,
}

/// The parsed global flags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalOptions {
    pub format: OutputFormat,
    pub yes: bool,
    pub color: ColorChoice,
    pub quiet: bool,
    pub verbose: bool,
}

impl Default for GlobalOptions {
    fn default() -> Self {
        GlobalOptions {
            format: OutputFormat::Auto,
            yes: false,
            color: ColorChoice::Auto,
            quiet: false,
            verbose: false,
        }
    }
}

/// The resolved presentation mode for one invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedMode {
    Plain,
    Json,
}

/// Extract global flags from anywhere in argv (spec §4: "Add these without
/// breaking existing arguments"). `--format` consumes its value; the boolean
/// flags and `--color <v>` do not collide with any per-command flag.
/// Unknown arguments are returned unchanged, in order.
pub fn extract_global_options(args: Vec<String>) -> (GlobalOptions, Vec<String>) {
    let mut opts = GlobalOptions::default();
    let mut rest: Vec<String> = Vec::with_capacity(args.len());
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        match a.as_str() {
            "--format" => {
                // Value resolved in the second pass below.
                rest.push(a);
            }
            "--yes" | "-y" => opts.yes = true,
            "--quiet" | "-q" => opts.quiet = true,
            // (no -v alias: -v means --version on the public surface)
            "--verbose" => opts.verbose = true,
            "--color" => {
                rest.push(a);
            }
            _ => rest.push(a),
        }
    }
    // Resolve `--format <v>` / `--color <v>` from the kept flags in place.
    let mut out: Vec<String> = Vec::with_capacity(rest.len());
    let mut i = 0;
    while i < rest.len() {
        if rest[i] == "--format" {
            let val = rest.get(i + 1).cloned().unwrap_or_default();
            opts.format = match val.as_str() {
                "auto" => OutputFormat::Auto,
                "plain" => OutputFormat::Plain,
                "json" => OutputFormat::Json,
                other => {
                    // Unknown value: keep the flag so the command's parser can
                    // error on it with full context.
                    out.push("--format".into());
                    if !other.is_empty() {
                        out.push(other.to_string());
                        i += 1;
                    }
                    i += 1;
                    continue;
                }
            };
            if rest.get(i + 1).is_some() {
                i += 1; // consume the value
            }
            i += 1;
            continue;
        }
        if rest[i] == "--color" {
            let val = rest.get(i + 1).cloned().unwrap_or_default();
            opts.color = match val.as_str() {
                "always" => ColorChoice::Always,
                "never" => ColorChoice::Never,
                _ => ColorChoice::Auto,
            };
            if rest.get(i + 1).is_some() {
                i += 1;
            }
            i += 1;
            continue;
        }
        out.push(rest[i].clone());
        i += 1;
    }
    (opts, out)
}

/// True when both stdin and stdout are interactive terminals.
pub fn is_interactive() -> bool {
    std::io::stdout().is_terminal() && std::io::stdin().is_terminal()
}

/// CI detection: any of the common CI environment variables set.
pub fn ci_environment() -> bool {
    ["CI", "GITHUB_ACTIONS", "GITLAB_CI", "JENKINS_URL"]
        .iter()
        .any(|k| std::env::var(k).map(|v| !v.is_empty()).unwrap_or(false))
}

/// The resolved mode for THIS CLI invocation. Commands read it instead of
/// threading an options parameter through every signature; the dispatcher
/// sets it once before command dispatch (single-threaded).
static CLI_MODE: std::sync::RwLock<ResolvedMode> = std::sync::RwLock::new(ResolvedMode::Plain);

pub fn set_cli_mode(mode: ResolvedMode) {
    if let Ok(mut m) = CLI_MODE.write() {
        *m = mode;
    }
}

pub fn cli_mode() -> ResolvedMode {
    match CLI_MODE.read() {
        Ok(m) => *m,
        Err(_) => ResolvedMode::Plain,
    }
}

/// True when this invocation renders JSON.
pub fn is_json() -> bool {
    cli_mode() == ResolvedMode::Json
}

/// Print one JSON value as the command's final stdout line.
pub fn json_out(value: &impl serde::Serialize) -> Result<(), String> {
    let line = serde_json::to_string(value).map_err(|e| e.to_string())?;
    println!("{line}");
    Ok(())
}

/// Run a long operation with the current CLI mode's live rendering.
pub fn run_long_op_cli<T, F>(op: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    match cli_mode() {
        ResolvedMode::Json => {
            let mut out = std::io::stdout().lock();
            run_long_op(
                |env| {
                    let _ = render_event_json(&mut out, env);
                },
                || {},
                op,
            )
        }
        ResolvedMode::Plain => run_long_op_plain(std::io::stdout().is_terminal(), op),
    }
}

fn run_long_op_plain<T, F>(tty: bool, op: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
{
    let r = std::rc::Rc::new(std::cell::RefCell::new(PlainRenderer {
        tty,
        quiet: false,
        verbose: false,
        color: ColorChoice::Auto,
        last_progress_len: 0,
        last_percent: std::collections::HashMap::new(),
    }));
    let r2 = r.clone();
    run_long_op(
        move |env| r2.borrow_mut().render(env),
        move || r.borrow_mut().clear_progress(),
        op,
    )
}

/// Render one event in plain mode. `tty` selects single-line progress
/// rewriting; non-tty output prints standalone progress lines on ~10% steps.
pub struct PlainRenderer {
    pub tty: bool,
    pub quiet: bool,
    pub verbose: bool,
    /// The requested color choice. The plain renderer's ANSI lane is not
    /// wired yet (every plain output is currently uncolored); the field and
    /// the predicate below carry the parsed option until that lane lands.
    #[allow(dead_code)]
    color: ColorChoice,
    /// Last progress line length (for TTY \r rewriting).
    last_progress_len: usize,
    /// Last rendered percent per stage (non-tty stepping).
    last_percent: std::collections::HashMap<String, u64>,
}

impl PlainRenderer {
    pub fn new(opts: &GlobalOptions) -> Self {
        PlainRenderer {
            tty: std::io::stdout().is_terminal(),
            quiet: opts.quiet,
            verbose: opts.verbose,
            color: opts.color,
            last_progress_len: 0,
            last_percent: std::collections::HashMap::new(),
        }
    }

    #[allow(dead_code)]
    fn use_color(&self) -> bool {
        if self.color == ColorChoice::Always {
            return true;
        }
        if self.color == ColorChoice::Never {
            return false;
        }
        // Auto: colors only on an interactive stdout and when not disabled.
        self.tty && std::env::var_os("NO_COLOR").is_none()
    }

    fn out(&self, s: &str) {
        let mut stdout = std::io::stdout().lock();
        let _ = writeln!(stdout, "{s}");
    }

    fn same_line(&mut self, s: &str) {
        let mut stdout = std::io::stdout().lock();
        if self.last_progress_len > s.len() {
            // Clear the tail of the previous longer line.
            let pad = " ".repeat(self.last_progress_len - s.len());
            let _ = write!(stdout, "\r{s}{pad}");
        } else {
            let _ = write!(stdout, "\r{s}");
        }
        let _ = stdout.flush();
        self.last_progress_len = s.len();
    }

    pub fn unit_suffix(unit: Option<Unit>) -> &'static str {
        match unit {
            Some(Unit::Microseconds) => "us",
            Some(Unit::Milliseconds) => "ms",
            Some(Unit::Seconds) => "s",
            Some(Unit::Vectors) => "vectors",
            Some(Unit::Queries) => "queries",
            Some(Unit::Lists) => "lists",
            Some(Unit::Bytes) => "B",
            Some(Unit::Megabytes) => "MB",
            Some(Unit::Qps) => "qps",
            Some(Unit::Percent) => "%",
            Some(Unit::Ratio) | Some(Unit::Count) | None => "",
        }
    }

    /// Render one coalesced event. Returns nothing; writes to stdout (and
    /// stderr for errors/warnings so they survive output redirection).
    pub fn render(&mut self, env: &Envelope) {
        match &env.event {
            Event::Log { level, message } => {
                if *level == LogLevel::Debug && !self.verbose {
                    return;
                }
                if self.quiet && *level != LogLevel::Error && *level != LogLevel::Warn {
                    return;
                }
                self.clear_progress();
                self.out(message);
            }
            Event::Warning { message } => {
                self.clear_progress();
                let _ = writeln!(std::io::stderr(), "[proxicord] warning: {message}");
            }
            Event::Error {
                message, technical, ..
            } => {
                self.clear_progress();
                let _ = writeln!(std::io::stderr(), "[proxicord] error: {message}");
                if let (Some(t), true) = (technical, self.verbose) {
                    let _ = writeln!(std::io::stderr(), "  {t}");
                }
            }
            Event::Progress {
                stage,
                completed,
                total,
                unit,
            } => self.progress(stage, *completed, *total, *unit),
            Event::StageStarted { label, .. } => {
                if !self.quiet {
                    self.clear_progress();
                    self.out(&format!("[proxicord] {label}..."));
                }
            }
            Event::StageFinished { status, .. } => {
                if matches!(status, crate::events::StageStatus::Failed) {
                    self.clear_progress();
                    self.out("[proxicord] stage failed");
                }
            }
            Event::OperationStarted { detail, .. } => {
                if !self.quiet {
                    self.clear_progress();
                    match detail {
                        Some(d) => self.out(&format!("[proxicord] {d}")),
                        None => self.out("[proxicord] operation started"),
                    }
                }
            }
            Event::OperationFinished { status, .. } => match status {
                crate::events::OperationStatus::Failed => {
                    self.clear_progress();
                    self.out("[proxicord] operation FAILED");
                }
                crate::events::OperationStatus::Cancelled => {
                    self.clear_progress();
                    self.out("[proxicord] operation CANCELLED (confirmed at a safe point)");
                }
                crate::events::OperationStatus::Succeeded => {
                    self.clear_progress();
                }
            },
            Event::Metric {
                name,
                value,
                unit,
                kind,
            } => {
                // Provisional metrics are labeled; final metrics stay quiet in
                // plain mode (the summary prints them).
                if matches!(kind, crate::events::MetricKind::Provisional) && !self.quiet {
                    self.clear_progress();
                    self.out(&format!(
                        "[proxicord] {name} (provisional): {:.4} {}",
                        value,
                        Self::unit_suffix(Some(*unit))
                    ));
                }
            }
            Event::Check {
                name,
                status,
                detail,
            } => {
                self.clear_progress();
                let mark = match status {
                    crate::events::CheckStatus::Pass => "PASS",
                    crate::events::CheckStatus::Warn => "WARN",
                    crate::events::CheckStatus::Fail => "FAIL",
                };
                let suffix = detail
                    .as_deref()
                    .map(|d| format!(" — {d}"))
                    .unwrap_or_default();
                self.out(&format!("[{mark}] {name}{suffix}"));
            }
            Event::Decision {
                subject,
                selected,
                reason,
            } => {
                if !self.quiet {
                    self.clear_progress();
                    match reason {
                        Some(r) => self.out(&format!("[proxicord] {subject}: {selected} ({r})")),
                        None => self.out(&format!("[proxicord] {subject}: {selected}")),
                    }
                }
            }
            Event::ArtifactWritten { path } => {
                if !self.quiet {
                    self.clear_progress();
                    self.out(&format!("[proxicord] artifact written: {path}"));
                }
            }
        }
    }

    fn progress(&mut self, stage: &str, completed: u64, total: Option<u64>, unit: Option<Unit>) {
        if self.quiet {
            return;
        }
        let suffix = Self::unit_suffix(unit);
        match total {
            Some(t) if t > 0 => {
                let pct = (completed * 100 / t).min(100);
                let line = if suffix.is_empty() {
                    format!("{stage}: {pct:3}% ({completed}/{t})")
                } else {
                    format!("{stage}: {pct:3}% ({completed}/{t} {suffix})")
                };
                if self.tty {
                    self.same_line(&line);
                } else {
                    // Non-tty: one line per 10% step.
                    let step = self.last_percent.entry(stage.to_string()).or_insert(0);
                    if pct >= *step + 10 || pct < *step {
                        *step = pct;
                        self.out(&line);
                    }
                }
            }
            _ => {
                let line = if suffix.is_empty() {
                    format!("{stage}: {completed}")
                } else {
                    format!("{stage}: {completed} {suffix}")
                };
                if self.tty {
                    self.same_line(&line);
                } else if completed.is_multiple_of(100_000) {
                    self.out(&line);
                }
            }
        }
    }

    /// End a TTY progress line (newline) before printing something else.
    pub fn clear_progress(&mut self) {
        if self.tty && self.last_progress_len > 0 {
            let mut stdout = std::io::stdout().lock();
            let _ = writeln!(stdout);
            let _ = stdout.flush();
            self.last_progress_len = 0;
        }
    }
}

/// Render one event as one JSON Line on `out`.
pub fn render_event_json(out: &mut dyn Write, env: &Envelope) -> std::io::Result<()> {
    let line = serde_json::to_string(env)
        .unwrap_or_else(|_| json!({"t": "error", "message": "unserializable event"}).to_string());
    writeln!(out, "{line}")
}

/// JSON Lines event rendering that also classifies each event for the
/// documented schema (stable snake_case `t` tags — see `events::Event`).
pub fn json_event_schema_doc() -> serde_json::Value {
    json!({
        "event_types": [
            "operation_started", "stage_started", "progress", "metric",
            "decision", "check", "warning", "log", "stage_finished",
            "artifact_written", "operation_finished", "error"
        ],
        "metric_kinds": ["measured", "derived", "estimated", "provisional"],
        "note": "One JSON object per line on stdout; human diagnostics on stderr."
    })
}

/// Run a long engine operation off the main thread while the caller renders
/// the live event stream. The engine NEVER blocks on rendering (bounded
/// channel + coalescing drain, spec §13). Returns the operation's result.
///
/// `render` is called for each coalesced event; `finish` runs after the final
/// drain (e.g. to clear a TTY progress line).
pub fn run_long_op<T, F, R, D>(mut render: R, mut finish: D, op: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, String> + Send + 'static,
    R: FnMut(&Envelope),
    D: FnMut(),
{
    let (sink, rx) = crate::events::ChannelSink::channel(1024);
    let _sub = crate::events::subscribe(sink);
    let handle = std::thread::spawn(op);
    loop {
        std::thread::sleep(std::time::Duration::from_millis(33));
        for env in crate::events::ChannelSink::coalesce(&rx) {
            render(&env);
        }
        if handle.is_finished() {
            // One last drain (parked events, late emissions from the worker).
            std::thread::sleep(std::time::Duration::from_millis(10));
            for env in crate::events::ChannelSink::coalesce(&rx) {
                render(&env);
            }
            break;
        }
    }
    finish();
    handle
        .join()
        .unwrap_or_else(|_| Err("operation thread panicked".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_flags_extract_from_anywhere() {
        let (o, rest) = extract_global_options(vec![
            "--format".into(),
            "json".into(),
            "bench".into(),
            "--mode".into(),
            "smoke".into(),
            "--quiet".into(),
        ]);
        assert_eq!(o.format, OutputFormat::Json);
        assert!(o.quiet);
        assert_eq!(rest, vec!["bench", "--mode", "smoke"]);

        // After the command too.
        let (o, rest) = extract_global_options(vec![
            "search".into(),
            "--yes".into(),
            "--index".into(),
            "x.index".into(),
        ]);
        assert!(o.yes);
        assert_eq!(rest, vec!["search", "--index", "x.index"]);

        // No globals: untouched.
        let (o, rest) = extract_global_options(vec!["info".into()]);
        assert_eq!(o, GlobalOptions::default());
        assert_eq!(rest, vec!["info"]);
    }

    #[test]
    fn unknown_format_value_is_passed_through() {
        let (_o, rest) =
            extract_global_options(vec!["--format".into(), "bogus".into(), "bench".into()]);
        assert_eq!(rest, vec!["--format", "bogus", "bench"]);
    }

    #[test]
    fn plain_renderer_prints_events_to_buffer() {
        // The renderer writes to real stdout; here we only verify the JSONL
        // renderer for a couple of events.
        let mut buf: Vec<u8> = Vec::new();
        let env = Envelope {
            ts_ms: 1,
            event: Event::Progress {
                stage: "kmeans".into(),
                completed: 3,
                total: Some(12),
                unit: Some(Unit::Count),
            },
        };
        render_event_json(&mut buf, &env).unwrap();
        let s = String::from_utf8(buf).unwrap();
        assert!(s.contains(r#""t":"progress""#));
        assert!(s.contains(r#""ts_ms":1"#));
    }
}
