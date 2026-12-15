//! Runtime Policies — the retrieval governance point (audit contract).
//!
//! The execution path consults many scattered knobs today: the per-path
//! probe/rerank budgets (`PathsConfig`), the predictive controller's
//! calibrated table + escalation signals (`PredictiveConfig`), the routing
//! guardrails (`RoutingConfig`), the pipeline caps (`PipelineConfig`), and a
//! spread of environment switches (`L2_QUERY_TIME_CAP_US`, `L2_SEARCH_PHASE_TRACE`,
//! `L2_CASCADE`, ...). This module is the ONE place that resolves those into a
//! named, serializable governance snapshot — and the one place that defines the
//! three **retrieval modes** of the audited architecture:
//!
//! | Mode | Semantics | Budgets |
//! |---|---|---|
//! | `Production` | latency/throughput/recall@10 focus; the certified operating points; bit-identical default | unchanged config |
//! | `HighRecall` | larger budgets, deeper validation | floor-raised to the np256+/rr4000-class points |
//! | `Diagnostic` | oracle analysis, candidate tracing, explainability | Production budgets + diagnostics on |
//!
//! Mode selection is env/CLI driven (`L2_MODE=production|high_recall|diagnostic`,
//! aliases `high-recall`/`highrecall`); the default is `Production` and an
//! unknown name is an ERROR (a typo must never silently measure a different
//! mode under the wrong label — same rule as `search_profile`).
//!
//! Governing rule: a mode is a PRESET, not a second source of truth. It only
//! ever RAISES a budget (floor-raising, `max`-with), never lowers a
//! caller-configured one, and `Production` touches nothing — so every existing
//! env override and config file keeps its exact meaning.

use crate::engines::config::L2Config;
use serde::{Deserialize, Serialize};

/// The three retrieval modes (audit contract: named semantics).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum RetrievalMode {
    /// Latency/throughput/recall@10 focus. The certified operating points
    /// (DEEP1M np192/rr4000, SIFT1M np96/rr2000+spill2) are Production points.
    /// This is the default and applies no overrides.
    #[default]
    Production,
    /// High-recall validation: larger probe/rerank budgets (the measured
    /// np256+/rr4000-class points of the search-profile table), deeper
    /// validation runs. Never used for latency certification.
    HighRecall,
    /// Oracle analysis, candidate tracing, explainability. Budgets stay at the
    /// Production point so gap diagnostics measure the production lane, not a
    /// wider one; the phase trace and gap-attribution switches are ON.
    Diagnostic,
}

impl RetrievalMode {
    /// Canonical name (the `L2_MODE` value).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Production => "production",
            Self::HighRecall => "high_recall",
            Self::Diagnostic => "diagnostic",
        }
    }

    /// Parse a mode name. Accepts the canonical names plus `-`/no-separator
    /// aliases; anything else is an error (callers must report it, never
    /// silently fall back).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "production" | "prod" | "" => Ok(Self::Production),
            "high_recall" | "high-recall" | "highrecall" | "recall" => Ok(Self::HighRecall),
            "diagnostic" | "diagnostics" | "diag" => Ok(Self::Diagnostic),
            other => Err(format!(
                "unknown retrieval mode '{other}' (known: production, high_recall, diagnostic)"
            )),
        }
    }
}

/// Process-level mode resolution (`L2_MODE`), cached read-once like every
/// house env knob (`L2_CONSUME_SIMD`, `L2_SPILL`, ...).
///
/// 0 = unresolved, 1 = production, 2 = high_recall, 3 = diagnostic. CLI
/// drivers that take an explicit `--mode` flag call `init_mode` BEFORE the
/// first search; first setter wins and later calls are no-ops (documented,
/// deterministic semantics for a process-global).
static MODE_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn state_of(mode: RetrievalMode) -> u8 {
    match mode {
        RetrievalMode::Production => 1,
        RetrievalMode::HighRecall => 2,
        RetrievalMode::Diagnostic => 3,
    }
}

fn mode_of(state: u8) -> Option<RetrievalMode> {
    match state {
        1 => Some(RetrievalMode::Production),
        2 => Some(RetrievalMode::HighRecall),
        3 => Some(RetrievalMode::Diagnostic),
        _ => None,
    }
}

/// Read `L2_MODE` once. Unset / empty / `production` all resolve to
/// `Production`; an unknown name PANICS at first use — a mislabeled run is
/// worse than a loud one (the `search_profile` rule). Drivers must call
/// [`ensure_mode_resolved`] at process start so this panic precedes any
/// expensive work (RA-005: a first-SEARCH panic after a multi-minute index
/// build wastes the whole build).
fn mode_from_env() -> RetrievalMode {
    match std::env::var("L2_MODE") {
        Err(_) => RetrievalMode::Production,
        Ok(v) if v.trim().is_empty() => RetrievalMode::Production,
        Ok(v) => match RetrievalMode::parse(&v) {
            Ok(m) => m,
            Err(e) => panic!("[policies] {e}"),
        },
    }
}

/// The resolved process mode (env `L2_MODE`, or the first explicit
/// `init_mode` / `try_init_mode` call).
///
/// First-setter-wins under contention (RA-004/F1): the env resolution
/// claims the unset state with a compare-exchange RETRY loop — if an
/// `init_mode` claim wins the race, the loser re-reads the claimed state
/// and ADOPTS it (the old code `store`d unconditionally and could overwrite
/// a successful init claim). This holds in the asymmetric direction too
/// (`L2_MODE=high_recall` + `init_mode(Production)` racing): whichever
/// thread claims first wins, and the other adopts or is refused — never
/// overwrites.
pub fn resolve_mode() -> RetrievalMode {
    let mut state = MODE_STATE.load(std::sync::atomic::Ordering::Relaxed);
    loop {
        match mode_of(state) {
            Some(m) => return m,
            None => {
                let m = mode_from_env();
                match MODE_STATE.compare_exchange(
                    0,
                    state_of(m),
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                ) {
                    Ok(_) => return m,
                    Err(actual) => state = actual, // an init claimed first: adopt it
                }
            }
        }
    }
}

/// Process-start validation (RA-005): resolve (and claim) the mode NOW.
/// Drivers call this once at startup — CLI dispatch, profiler config
/// resolution — so an unknown `L2_MODE` aborts LOUDLY before any index
/// build/load instead of panicking at the first search.
pub fn ensure_mode_resolved() -> RetrievalMode {
    resolve_mode()
}

/// The mode an explicit `init_mode` / `try_init_mode` already claimed, if
/// any (read-only; does not claim the env default).
pub fn claimed_mode() -> Option<RetrievalMode> {
    mode_of(MODE_STATE.load(std::sync::atomic::Ordering::Relaxed))
}

/// Apply the process mode to an engine config at construction time
/// (RA-001: the modes are ENGINE-WIDE, not profiler-only — this is the one
/// place every CLI/engine driver's config resolves, `ProxicordEngine::new`).
///
/// Resolution order: an explicit `init_mode` claim (drivers that own the
/// process) beats a re-read of the env; otherwise `L2_MODE`. Library
/// consumers resolve LENIENTLY here: an unknown name logs a warning and
/// continues with Production instead of panicking the host process (the
/// strict panic stays with the process-start validation drivers do
/// themselves — `ensure_mode_resolved`). Documented judgment per review
/// finding RA-005.
pub fn apply_process_mode(cfg: &mut L2Config) -> RetrievalMode {
    let mode = claimed_mode().unwrap_or_else(|| match std::env::var("L2_MODE") {
        Err(_) => RetrievalMode::Production,
        Ok(v) if v.trim().is_empty() => RetrievalMode::Production,
        Ok(v) => match RetrievalMode::parse(&v) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[policies] warning: {e}; continuing with production budgets");
                RetrievalMode::Production
            }
        },
    });
    // Claim the global so strict readers agree with what was applied (a
    // no-op when a driver already claimed a mode).
    let _ = init_mode(mode);
    apply_mode(cfg, mode);
    mode
}

/// Set the process mode explicitly (CLI `--mode`). First setter wins; a later
/// call with a DIFFERENT mode is an error so one process can never half-run
/// two modes. Claiming the unset state is a compare-exchange (a refused init
/// must not write the value it refused).
pub fn init_mode(mode: RetrievalMode) -> Result<(), String> {
    let want = state_of(mode);
    let mut state = MODE_STATE.load(std::sync::atomic::Ordering::Relaxed);
    loop {
        match mode_of(state) {
            None => {
                match MODE_STATE.compare_exchange(
                    0,
                    want,
                    std::sync::atomic::Ordering::Relaxed,
                    std::sync::atomic::Ordering::Relaxed,
                ) {
                    Ok(_) => return Ok(()),
                    Err(actual) => state = actual, // someone claimed first: re-check
                }
            }
            Some(prev) if prev == mode => return Ok(()),
            Some(prev) => {
                return Err(format!(
                    "retrieval mode already initialized as '{}' in this process; refusing to switch to '{}'",
                    prev.as_str(),
                    mode.as_str()
                ));
            }
        }
    }
}

/// `init_mode` for fallible parse sites: parse + init, reporting the error.
pub fn try_init_mode(name: &str) -> Result<RetrievalMode, String> {
    let mode = RetrievalMode::parse(name)?;
    init_mode(mode)?;
    Ok(mode)
}

/// Whether the process runs the Diagnostic mode (the phase-trace and
/// gap-attribution switches consult this).
pub fn diagnostic_mode_active() -> bool {
    resolve_mode() == RetrievalMode::Diagnostic
}

/// The governance snapshot: every knob the execution lane consults, resolved
/// to its EFFECTIVE value under the active mode. This is a read-side VIEW over
/// `L2Config` + the mode — it never mutates the config and never overrides
/// env knobs that are read at their use site (the per-knob inventory stays in
/// `docs/ARCHITECTURE.md`); its job is one named point the reliability triad
/// (Lane Guard, Runtime Policies, Oracle Gap Diagnostics) and the reports can
/// quote so a run's governance is auditable from its artifact alone.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimePolicies {
    /// Active retrieval mode.
    pub mode: RetrievalMode,
    /// Probe policy: the per-path probe depths (lists scanned per query).
    pub fast_nprobe: usize,
    pub balanced_nprobe: usize,
    pub safety_nprobe: usize,
    /// Predictive controller bounds (the calibrated table clamps into these).
    pub predictive_min_nprobe: usize,
    pub predictive_max_nprobe: usize,
    /// Rerank policy: exact-rerank budgets per path + the global pool cap.
    pub fast_rerank: usize,
    pub balanced_rerank: usize,
    pub safety_rerank: usize,
    pub exact_rerank_top: usize,
    /// Escalation policy: the risk signals that widen a calibrated scan or
    /// re-run the Balanced lane (the Lane Guard consults these).
    pub predictive_enabled: bool,
    pub escalation_lists: usize,
    pub escalation_margin_ratio: f32,
    pub fast_guardrail_lists: usize,
    /// Budget policy.
    pub max_scored_vectors: usize,
    /// The optional hard query-time cap (env `L2_QUERY_TIME_CAP_US`; 0 =
    /// unlimited — the historical default). Resolved once like every house
    /// env knob and quoted here so a run artifact can audit the budget
    /// policy (RA-008: the field used to sit at 0 forever).
    pub time_budget_us: u64,
    /// Diagnostics policy (Diagnostic mode turns the first two ON).
    pub phase_trace: bool,
    pub gap_attribution: bool,
    pub candidate_tracing: bool,
    /// Cascade policy (candidate cascades; env `L2_CASCADE` gates the actual
    /// search behavior — see `pipeline::cascade`; this field mirrors the
    /// resolved state so reports can quote it).
    pub cascade_enabled: bool,
}

impl RuntimePolicies {
    /// Resolve the governance snapshot for `cfg` under the process mode
    /// (`L2_MODE` / `init_mode`). The mode's floor-raising presets are applied
    /// to a COPY of the config (never to the caller's), so callers can quote
    /// the effective policy without mutating their build config.
    pub fn resolve(cfg: &L2Config) -> Self {
        let mode = resolve_mode();
        Self::resolve_with_mode(cfg, mode)
    }

    /// Resolve for an explicit mode (tests, `--mode` drivers that resolve
    /// before `init_mode`).
    pub fn resolve_with_mode(cfg: &L2Config, mode: RetrievalMode) -> Self {
        let mut cfg = cfg.clone();
        apply_mode(&mut cfg, mode);
        Self {
            mode,
            fast_nprobe: cfg.paths.fast_nprobe,
            balanced_nprobe: cfg.paths.balanced_nprobe,
            safety_nprobe: cfg.paths.safety_nprobe,
            predictive_min_nprobe: cfg.predictive.min_nprobe,
            predictive_max_nprobe: cfg.predictive.max_nprobe,
            fast_rerank: cfg.paths.fast_rerank,
            balanced_rerank: cfg.paths.balanced_rerank,
            safety_rerank: cfg.paths.safety_rerank,
            exact_rerank_top: cfg.pipeline.exact_rerank_top,
            predictive_enabled: cfg.predictive.enabled,
            escalation_lists: cfg.predictive.escalation_lists,
            escalation_margin_ratio: cfg.predictive.escalation_margin_ratio,
            fast_guardrail_lists: cfg.routing.fast_escalation_lists,
            max_scored_vectors: cfg.paths.max_scored_vectors,
            time_budget_us: crate::engines::execution::query_time_cap_us(),
            phase_trace: mode == RetrievalMode::Diagnostic,
            gap_attribution: mode == RetrievalMode::Diagnostic,
            candidate_tracing: mode == RetrievalMode::Diagnostic,
            cascade_enabled: crate::pipeline::cascade::cascade_enabled(),
        }
    }

    /// One-line governance record for run artifacts.
    pub fn describe(&self) -> String {
        format!(
            "mode={} probes(fast/balanced/safety)={}/{}/{} predictive=[{} {}..{}] reranks(fast/balanced/safety)={}/{}/{} exact_top={} escalation=[lists>={} margin={:?} guardrail>={}] budget=[max_scored={} time_cap_us={}] cascade={} diagnostics=[trace={} gap={}]",
            self.mode.as_str(),
            self.fast_nprobe,
            self.balanced_nprobe,
            self.safety_nprobe,
            self.predictive_enabled,
            self.predictive_min_nprobe,
            self.predictive_max_nprobe,
            self.fast_rerank,
            self.balanced_rerank,
            self.safety_rerank,
            self.exact_rerank_top,
            self.escalation_lists,
            self.escalation_margin_ratio,
            self.fast_guardrail_lists,
            self.max_scored_vectors,
            self.time_budget_us,
            self.cascade_enabled,
            self.phase_trace,
            self.gap_attribution,
        )
    }
}

impl Default for RuntimePolicies {
    fn default() -> Self {
        Self::resolve_with_mode(&L2Config::default(), RetrievalMode::Production)
    }
}

/// Apply a mode's preset to a config. Floor-raising only (`max`-with): a
/// caller-configured budget ABOVE the preset survives, so HighRecall never
/// narrows an explicitly wider point and Production changes nothing.
///
/// HighRecall floors are the measured np256+/rr4000-class search-profile
/// points (`SEARCH_PROFILES` `recall`/`recall_max` rows): probe 256 with a
/// 4000-candidate exact pool is the deepest shipped operating point on the
/// 1M-vector boards. The global exact-rerank cap is raised with the budgets
/// (the cap clamps every path — see `L2Config::resolve_exact_rerank_cap`).
pub fn apply_mode(cfg: &mut L2Config, mode: RetrievalMode) {
    match mode {
        RetrievalMode::Production => {}
        RetrievalMode::HighRecall => {
            cfg.paths.fast_nprobe = cfg.paths.fast_nprobe.max(128);
            cfg.paths.balanced_nprobe = cfg.paths.balanced_nprobe.max(256);
            cfg.predictive.max_nprobe = cfg.predictive.max_nprobe.max(256);
            cfg.paths.fast_rerank = cfg.paths.fast_rerank.max(1024);
            cfg.paths.balanced_rerank = cfg.paths.balanced_rerank.max(4000);
            cfg.paths.safety_rerank = cfg.paths.safety_rerank.max(4000);
            cfg.pipeline.exact_rerank_top = cfg.pipeline.exact_rerank_top.max(4000);
            cfg.paths.balanced_candidates = cfg.paths.balanced_candidates.max(8000);
        }
        RetrievalMode::Diagnostic => {
            // Budgets stay at the Production point: gap diagnostics must
            // measure the production lane. The diagnostics switches live on
            // `RuntimePolicies` (phase trace consults the process mode).
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parse_accepts_names_and_rejects_unknown() {
        assert_eq!(
            RetrievalMode::parse("production"),
            Ok(RetrievalMode::Production)
        );
        assert_eq!(RetrievalMode::parse(""), Ok(RetrievalMode::Production));
        assert_eq!(
            RetrievalMode::parse("high_recall"),
            Ok(RetrievalMode::HighRecall)
        );
        assert_eq!(
            RetrievalMode::parse("high-recall"),
            Ok(RetrievalMode::HighRecall)
        );
        assert_eq!(
            RetrievalMode::parse("DIAGNOSTIC"),
            Ok(RetrievalMode::Diagnostic)
        );
        assert!(RetrievalMode::parse("turbo").is_err());
        // The error must name the valid modes (callers print it verbatim).
        let e = RetrievalMode::parse("turbo").unwrap_err();
        assert!(e.contains("production") && e.contains("high_recall") && e.contains("diagnostic"));
    }

    #[test]
    fn production_mode_changes_nothing() {
        // The bit-identity contract: Production must be the identity preset.
        {
            let cfg = L2Config::default();
            let before = cfg.clone();
            let mut after = cfg;
            apply_mode(&mut after, RetrievalMode::Production);
            assert_eq!(after.paths.fast_nprobe, before.paths.fast_nprobe);
            assert_eq!(after.paths.balanced_nprobe, before.paths.balanced_nprobe);
            assert_eq!(after.paths.balanced_rerank, before.paths.balanced_rerank);
            assert_eq!(
                after.pipeline.exact_rerank_top,
                before.pipeline.exact_rerank_top
            );
            assert_eq!(after.predictive.max_nprobe, before.predictive.max_nprobe);
        }
    }

    #[test]
    fn high_recall_raises_to_the_measured_class_and_never_lowers() {
        let mut cfg = L2Config::default();
        apply_mode(&mut cfg, RetrievalMode::HighRecall);
        // The np256+/rr4000-class floors (search-profile `recall` rows).
        assert_eq!(cfg.paths.balanced_nprobe, 256);
        assert_eq!(cfg.predictive.max_nprobe, 256);
        assert_eq!(cfg.paths.balanced_rerank, 4000);
        // The global cap must cover the widest budget (the requested ==
        // effective rule of `resolve_exact_rerank_cap`).
        assert!(cfg.pipeline.exact_rerank_top >= cfg.paths.balanced_rerank);
        // Floor-raising: an explicitly wider point survives.
        let mut wide = L2Config::default();
        wide.paths.balanced_nprobe = 512;
        wide.paths.balanced_rerank = 8000;
        apply_mode(&mut wide, RetrievalMode::HighRecall);
        assert_eq!(wide.paths.balanced_nprobe, 512);
        assert_eq!(wide.paths.balanced_rerank, 8000);
    }

    #[test]
    fn diagnostic_mode_keeps_production_budgets() {
        let mut cfg = L2Config::default();
        let before = cfg.clone();
        apply_mode(&mut cfg, RetrievalMode::Diagnostic);
        assert_eq!(cfg.paths.balanced_nprobe, before.paths.balanced_nprobe);
        assert_eq!(cfg.paths.balanced_rerank, before.paths.balanced_rerank);
    }

    #[test]
    fn resolve_reports_effective_policy_and_mode_switches() {
        let cfg = L2Config::default();
        let prod = RuntimePolicies::resolve_with_mode(&cfg, RetrievalMode::Production);
        assert_eq!(prod.mode, RetrievalMode::Production);
        assert!(!prod.phase_trace && !prod.gap_attribution);
        let diag = RuntimePolicies::resolve_with_mode(&cfg, RetrievalMode::Diagnostic);
        assert!(diag.phase_trace && diag.gap_attribution && diag.candidate_tracing);
        // Diagnostic budgets == Production budgets (measures the prod lane).
        assert_eq!(diag.balanced_rerank, prod.balanced_rerank);
        assert_eq!(diag.balanced_nprobe, prod.balanced_nprobe);
        // The snapshot quotes the config, not the caller's mutated copy.
        assert_eq!(cfg.paths.balanced_nprobe, 144);
        // Governance record renders the mode and the headline numbers.
        let d = prod.describe();
        assert!(d.contains("mode=production") && d.contains("balanced"));
    }

    #[test]
    fn mode_init_is_first_setter_wins() {
        // First-setter-wins semantics on a process global (parallel tests may
        // have already resolved the env default = Production via the phase
        // trace's consult — that IS a legitimate first setter, so the test
        // asserts the CONTRACT, not a specific winner):
        //   * a re-init with the ALREADY-SET mode is Ok;
        //   * a conflicting re-init is an error and changes nothing;
        //   * resolve_mode always reports the first-set mode.
        let current = resolve_mode();
        init_mode(current).unwrap(); // same-mode re-init: fine
        let other = match current {
            RetrievalMode::Production => RetrievalMode::HighRecall,
            _ => RetrievalMode::Production,
        };
        assert!(
            init_mode(other).is_err(),
            "conflicting re-init must be refused"
        );
        assert_eq!(resolve_mode(), current);
        // Try-init parses and reports unknown names (no global mutation on a
        // parse failure).
        assert!(try_init_mode("nope").is_err());
        assert_eq!(resolve_mode(), current);
    }

    #[test]
    fn mode_cas_race_never_lets_a_lazy_resolve_overwrite_a_claim() {
        // RA-004/F1 closure (in-process form): resolve_mode() and init_mode()
        // racing on the global must keep first-setter-wins semantics — a lazy
        // env resolve loses a race by ADOPTING the claimed state, never by
        // storing over it. The dedicated single-process attack probe
        // (breakroom/attack_crate, `race` / `race2` x400 on a fresh process
        // each run) covers the unset-state race; here the global is already
        // claimed by some test, so the contract is: every racer observes the
        // SAME claimed mode and a same-mode init stays Ok.
        let current = resolve_mode();
        let handle = std::thread::spawn(resolve_mode);
        let init_handle = std::thread::spawn(|| init_mode(resolve_mode()));
        let resolved_a = handle.join().unwrap();
        let init_b = init_handle.join().unwrap();
        assert!(
            init_b.is_ok(),
            "same-mode init under contention must stay Ok"
        );
        assert_eq!(resolved_a, current);
        assert_eq!(resolve_mode(), current);
    }

    #[test]
    fn apply_process_mode_is_engine_wide_and_claim_faithful() {
        // RA-001 closure (library form): the engine-constructor application
        // must (a) honor an explicit init claim over an env re-read, (b)
        // apply exactly that mode's preset. The L2_MODE=high_recall env
        // variant is a fresh-process property — covered by the attack probe's
        // `engine` subcommand (ProxicordEngine::new under L2_MODE=high_recall
        // reports balanced 256/4000).
        let claimed = claimed_mode().unwrap_or_else(|| {
            let _ = init_mode(RetrievalMode::Production);
            RetrievalMode::Production
        });
        let mut cfg = L2Config::default();
        let applied = apply_process_mode(&mut cfg);
        assert_eq!(applied, claimed, "an explicit claim wins over the env");
        let mut expected = L2Config::default();
        apply_mode(&mut expected, claimed);
        assert_eq!(cfg.paths.balanced_nprobe, expected.paths.balanced_nprobe);
        assert_eq!(cfg.paths.balanced_rerank, expected.paths.balanced_rerank);
        assert_eq!(
            cfg.pipeline.exact_rerank_top,
            expected.pipeline.exact_rerank_top
        );
    }

    #[test]
    fn time_budget_quotes_the_resolved_query_time_cap() {
        // RA-008 closure: the governance snapshot carries the resolved
        // L2_QUERY_TIME_CAP_US (0 = unlimited default), not a dead zero —
        // and describe() renders it so artifacts can audit the budget.
        let policies = RuntimePolicies::default();
        assert_eq!(
            policies.time_budget_us,
            crate::engines::execution::query_time_cap_us()
        );
        assert!(policies.describe().contains("time_cap_us="));
    }
}
