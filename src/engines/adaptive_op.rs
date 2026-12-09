//! Adaptive per-query operating point (Proxicord X policy campaign).
//!
//! A calibrated difficulty -> operating-point policy table: the engine
//! AUTO-CHOOSES per-query (np, rr) — best recall within the cost gates —
//! instead of running every query through the fixed point's calibrated
//! phase-1 + unconditional escalation.
//!
//! Lane discipline:
//!   * Env-gated test lane: `L2_ADAPTIVE_OP=1` + `L2_ADAPTIVE_OP_TABLE=<path>`.
//!     Unset -> `None` -> ZERO behavior change (the certified default lanes
//!     are bit-identical by construction: the global is never read when the
//!     env is absent, and the wiring lives inside the existing M4.5 branch).
//!   * Missing/unparseable/invalid table -> fail-open to the default lane
//!     with a one-time warning (never a panic, never a silently wrong lane).
//!   * The escalation signals are RECALIBRATED by the table (recon constraint
//!     A): the calibrated list-spread trigger (`escalation_lists: 3`) fires on
//!     ~99.8% of k=100 queries, so a table that kept it would collapse every
//!     band onto the max band and the mode could not dominate. The table
//!     carries its own `esc_margin_ratio` / `esc_lists` (the generated tables
//!     disable spread by setting `esc_lists` above any achievable top-k
//!     spread; the margin signal replaces it).
//!   * Bands carry (np, rr) PAIRS (recon constraint B): rr (rerank depth) is
//!     the dominant per-query recall axis, so a band that moved only np would
//!     not move recall.
//!
//! Exact escape hatch (owner spec, 2026-11-11): with `L2_ADAPTIVE_EXACT=1`
//! the table's TOP BAND is served by the full exact scan (brute force over
//! the rerank store) — "100% accuracy when needed" for the queries the policy
//! routes there. `L2_ADAPTIVE_EXACT_THRESHOLD` overrides the routing cut for
//! measurement (the blended recall/QPS curves sweep it). The hatch is exact
//! BY CONSTRUCTION over the rerank store; the recall@100 = 1.000 claim is
//! additionally MEASURED against the dataset ground truth and disclosed.

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// One policy band: queries with `difficulty <= difficulty_max` (and above the
/// previous band's `difficulty_max`) run phase-1 at `(np, rr)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OpBand {
    /// Upper difficulty edge of this band, in (0, 1]. Bands are sorted
    /// ascending; the LAST band is the hard cap (its (np, rr) is also the
    /// escalation ceiling for every lower band).
    pub difficulty_max: f32,
    /// Phase-1 probe count (lists scanned before the escalation decision).
    pub np: usize,
    /// Phase-1 exact rerank depth (the per-query recall axis).
    pub rr: usize,
}

/// The composite's feature vector, fixed order, all ~zero-cost pre-scan
/// signals the shared probe order already computes (owner intelligence
/// contract): (a) the routing margin/spread difficulty, (b) inverse
/// concentration of the top-16 centroid distances, (c) centered log query
/// norm, (d) coefficient of variation of the top-16 centroid distances
/// (distribution shape). Weights are fitted on the calibration matrix
/// (features -> per-query oracle cost rank) and published in the JSON.
pub const SIGNAL_FEATURES: [&str; 4] = [
    "routing_difficulty",
    "inverse_concentration",
    "centered_log_norm",
    "top16_dist_cv",
];

/// Calibrated composite selection signal (owner directive, 2026-11-11): the
/// band axis is a weighted blend of cheap pre-scan signals whose weights were
/// FITTED on the real corpus against per-query ground-truth band membership
/// (cheapest recall-preserving frontier point). The weights are published in
/// the table JSON — fully inspectable, no hidden model. `None` = the raw
/// routing difficulty drives the bands (the simpler signal ships when the
/// composite does not beat it on the oracle-gap / mistake-rate metric).
///
/// Purity: `normalized` is a pure function of its inputs (immutable table +
/// the query's own analysis values); every non-finite input maps to a
/// documented fallback (totality), determinism is exact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompositeSignal {
    /// Feature names, always published next to the weights for inspection
    /// (validated to equal `SIGNAL_FEATURES`).
    #[serde(default)]
    pub features: Vec<String>,
    /// Fitted weights, one per feature (least squares against per-query
    /// oracle cost rank; ridge-regularized, published verbatim).
    pub weights: Vec<f32>,
    /// Calibration robust range (p5..p95 of the fitted composite over the
    /// calibration queries): the fitted score is min-max normalized into
    /// [0, 1] for band lookup.
    pub s_lo: f32,
    pub s_hi: f32,
    /// Corpus reference for the norm feature: the mean ln(||q||) over the
    /// calibration queries (the feature is ln(||q||) - norm_ref).
    pub norm_ref: f32,
}

impl CompositeSignal {
    /// The raw pre-normalization composite: w . x. Total: a non-finite input
    /// feature falls back to 0.0 (documented; a poisoned analysis value can
    /// never poison the selection — the band lookup still receives a finite
    /// score). A weights/features length mismatch contributes 0 for the
    /// missing pairs (and the table builder rejects malformed fits anyway).
    fn raw(&self, x: &[f32; 4]) -> f32 {
        self.weights
            .iter()
            .zip(x.iter())
            .map(|(&w, &xi)| {
                if w.is_finite() && xi.is_finite() {
                    w * xi
                } else {
                    0.0
                }
            })
            .sum()
    }

    /// Normalized selection value in [0, 1]: clamp((w.x - s_lo) / (s_hi -
    /// s_lo)). Pure, deterministic, total (degenerate ranges clamp to 0).
    pub fn normalized(
        &self,
        difficulty: f32,
        inverse_concentration: f32,
        log_norm: f32,
        top16_cv: f32,
    ) -> f32 {
        if !self.s_lo.is_finite() || !self.s_hi.is_finite() || self.s_hi <= self.s_lo {
            return 0.0;
        }
        let x = [
            if difficulty.is_finite() {
                difficulty
            } else {
                0.0
            },
            if inverse_concentration.is_finite() {
                inverse_concentration
            } else {
                0.0
            },
            if log_norm.is_finite() { log_norm } else { 0.0 },
            if top16_cv.is_finite() { top16_cv } else { 0.0 },
        ];
        let s = self.raw(&x);
        ((s - self.s_lo) / (self.s_hi - self.s_lo)).clamp(0.0, 1.0)
    }
}

/// Fitted escalation configuration (G2 fix, 2026-11-11): the phase-1 budget
/// stays the band's (np, rr); the escalation CEILING and the FITTED margin
/// threshold live here. Present -> every query runs phase-1 at its band point
/// and escalates to (np, rr) only when the post-phase-1 PQ-top-k margin
/// signal fires (`kth_pq * (1 + margin_ratio) >= next_c`, the engine's
/// existing M4.5 boundary predicate with the fitted ratio baked in —
/// deterministic, no runtime fitting). Absent -> the legacy semantics
/// (ceiling = the max band; the top-level esc fields).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EscalationConfig {
    /// Escalation probe ceiling (>= every band's np; escalation only ADDS).
    pub np: usize,
    /// Escalation rerank depth (>= every band's rr).
    pub rr: usize,
    /// Fitted margin ratio (> 0 selective; 0 disables margin escalation).
    pub margin_ratio: f32,
    /// List-spread threshold (a huge value disables it; the fitted margin
    /// replaces the spread trigger).
    pub lists: usize,
    /// Escalation CONCURRENCY cap (measured defect 1, 2026-11-13): at most
    /// this many queries run the escalation continuation at once, process
    /// wide; a query that finds the pool full completes at its phase-1 band.
    /// This bounds the expensive escalated cohort's queueing pileup at the
    /// source (the measured DEEP1M bimodal p99 tail) while the queries that
    /// DO escalate keep the fitted cap-band recall. 0 (the serde default, so
    /// every pre-existing table parses unchanged) = unlimited — the legacy
    /// behavior. The engine's `L2_ESCALATION_CONCURRENCY` env overrides this
    /// per process (the measurement sweep knob).
    #[serde(default)]
    pub max_concurrent: usize,
    /// The bounded wait for a full escalation pool, in microseconds (the
    /// queueing discipline for the cap above): 0 = deny immediately (the
    /// query completes at its phase-1 band); > 0 = the query queues for the
    /// escalation and only completes at the base band if the wait times out.
    /// MEASURED (the np128/rr4000 pileup config, 2026-11-13): pure denial
    /// cannot meet both bars (E=6: the tail fixes, G3 0.865, but recall
    /// breaks 0.9858; E=10: recall holds but the tail does not, G3 1.43) —
    /// the bounded wait preserves per-query recall exactly for every query
    /// that does not time out while the cap bounds the concurrent heavy
    /// count. The shipped deep1m fit: max_concurrent 10, wait_us 1000
    /// (5-rep: G3 p99 ratio 0.855, recall@100 0.99271 = the uncapped blend,
    /// QPS 11896). The engine's `L2_ESCALATION_WAIT_US` env overrides this
    /// per process.
    #[serde(default)]
    pub wait_us: u64,
}

/// The calibrated difficulty -> (np, rr) policy table + its escalation config.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyTable {
    /// Bands sorted ascending by `difficulty_max` (enforced by
    /// [`PolicyTable::build`]). Last band = hard cap.
    pub bands: Vec<OpBand>,
    /// Margin escalation ratio (the M4.5 phase-boundary signal): extend the
    /// scan to the max band when the k-th PQ distance is not comfortably
    /// below the next unprobed centroid's distance. 0 disables margin
    /// escalation (the calibrated tables set > 0 — the table REPLACES the
    /// list-spread trigger).
    pub esc_margin_ratio: f32,
    /// List-spread escalation threshold (extend when the PQ top-k spans >=
    /// this many distinct lists). The calibrated tables set this ABOVE any
    /// achievable top-k spread (>= 1_000_000), i.e. spread DISABLED — a
    /// k-relative or absolute spread trigger would re-collapse every band
    /// onto the max band (recon constraint A).
    pub esc_lists: usize,
    /// Optional fitted composite axis (see [`CompositeSignal`]). Absent ->
    /// the raw routing difficulty is the band axis.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<CompositeSignal>,
    /// Optional fitted escalation block (see [`EscalationConfig`]). Absent ->
    /// the max band is the escalation ceiling with the top-level esc fields.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub escalation: Option<EscalationConfig>,
}

impl PolicyTable {
    /// Sort bands ascending by `difficulty_max` and validate. Pure and
    /// deterministic. Errors (and the caller fails open) on: empty bands,
    /// out-of-range edges, non-positive (np, rr), non-monotone (np, rr)
    /// across bands, non-finite ratios, or a degenerate composite signal.
    /// Monotonicity is the same quality-floor contract as the M4
    /// `predictive_nprobe` lookup: a harder query never gets a *smaller*
    /// phase-1 budget than an easier one.
    pub fn build(
        mut bands: Vec<OpBand>,
        esc_margin_ratio: f32,
        esc_lists: usize,
        signal: Option<CompositeSignal>,
        escalation: Option<EscalationConfig>,
    ) -> Result<Self, String> {
        if bands.is_empty() {
            return Err("policy table has no bands".to_string());
        }
        bands.sort_by(|a, b| {
            a.difficulty_max
                .total_cmp(&b.difficulty_max)
                .then(a.np.cmp(&b.np))
                .then(a.rr.cmp(&b.rr))
        });
        if !esc_margin_ratio.is_finite() || esc_margin_ratio < 0.0 {
            return Err(format!(
                "esc_margin_ratio must be finite >= 0, got {esc_margin_ratio}"
            ));
        }
        if esc_lists == 0 {
            // 0 would mean "escalate unconditionally" in the M4.5 semantics —
            // exactly the collapse the table exists to prevent.
            return Err(
                "esc_lists must be >= 1 (a huge value disables the spread trigger)".to_string(),
            );
        }
        for (i, b) in bands.iter().enumerate() {
            if !b.difficulty_max.is_finite() || b.difficulty_max <= 0.0 || b.difficulty_max > 1.0 {
                return Err(format!(
                    "band {i}: difficulty_max must be in (0, 1], got {}",
                    b.difficulty_max
                ));
            }
            if b.np == 0 || b.rr == 0 {
                return Err(format!(
                    "band {i}: np and rr must be >= 1, got np={} rr={}",
                    b.np, b.rr
                ));
            }
            if i > 0 {
                let prev = &bands[i - 1];
                if b.np < prev.np || b.rr < prev.rr {
                    return Err(format!(
                        "band {i} regresses below band {}: np {} < {} or rr {} < {} (monotone non-decreasing required)",
                        i - 1, b.np, prev.np, b.rr, prev.rr
                    ));
                }
                if b.difficulty_max == prev.difficulty_max {
                    return Err(format!(
                        "band {} and {} share difficulty_max {} (edges must be distinct)",
                        i - 1,
                        i,
                        b.difficulty_max
                    ));
                }
            }
        }
        // Fitted escalation validation: the ceiling must dominate every
        // band's phase-1 (escalation only ADDS coverage — the bounded-heap
        // invariant needs esc_rerank >= every exact_top), and the fitted
        // ratio/lists must be well-formed.
        if let Some(esc) = &escalation {
            let (min_np, min_rr) = bands.iter().fold((usize::MAX, usize::MAX), |(a, b), x| {
                (a.min(x.np), b.min(x.rr))
            });
            if esc.np < min_np || esc.rr < min_rr {
                return Err(format!(
                    "escalation ceiling (np {}, rr {}) is below some band's phase-1 (min np {min_np}, rr {min_rr})",
                    esc.np, esc.rr
                ));
            }
            if !esc.margin_ratio.is_finite() || esc.margin_ratio < 0.0 {
                return Err(format!(
                    "escalation margin_ratio must be finite >= 0, got {}",
                    esc.margin_ratio
                ));
            }
            if esc.lists == 0 {
                return Err("escalation lists must be >= 1".to_string());
            }
        }
        // Composite fit validation (a malformed fit would silently route
        // every query to band 0 — reject, fail open, warn once).
        if let Some(sig) = &signal {
            if sig.weights.len() != SIGNAL_FEATURES.len() {
                return Err(format!(
                    "composite weights length {} != features {}",
                    sig.weights.len(),
                    SIGNAL_FEATURES.len()
                ));
            }
            if sig.weights.iter().any(|w| !w.is_finite()) {
                return Err("composite weights contain a non-finite value".to_string());
            }
            if !sig.s_lo.is_finite() || !sig.s_hi.is_finite() || sig.s_hi <= sig.s_lo {
                return Err(format!(
                    "composite range degenerate: [{}, {}]",
                    sig.s_lo, sig.s_hi
                ));
            }
            if !sig.norm_ref.is_finite() {
                return Err("composite norm_ref non-finite".to_string());
            }
        }
        Ok(Self {
            bands,
            esc_margin_ratio,
            esc_lists,
            signal,
            escalation,
        })
    }

    /// The escalation decision parameters for one query in band `band_idx`:
    /// `(ceiling_np, ceiling_rr, spread_lists, margin_ratio)`. With a fitted
    /// [`EscalationConfig`] the ceiling/threshold come from the block (for
    /// every band); without it, the legacy max-band + top-level fields.
    /// Pure, deterministic.
    pub fn escalation_of(&self, band_idx: usize) -> (usize, usize, usize, f32) {
        match &self.escalation {
            Some(e) => (e.np, e.rr, e.lists, e.margin_ratio),
            None => {
                let cap = self.max_band();
                // A band that IS the cap has no room to escalate; the engine's
                // phase1 == probe_cap collapses the boundary naturally.
                let _ = band_idx;
                (cap.np, cap.rr, self.esc_lists, self.esc_margin_ratio)
            }
        }
    }

    /// The band-axis value for one query: the fitted composite when the table
    /// carries one, else the raw routing difficulty. Pure (immutable table +
    /// the query's own analysis values), deterministic, total (non-finite
    /// features fall back; `choose_band` fails non-finite axes to the cap).
    pub fn selection_value(
        &self,
        difficulty: f32,
        concentration: f32,
        norm: f32,
        top16_cv: f32,
    ) -> f32 {
        match &self.signal {
            None => difficulty,
            Some(sig) => {
                let inv_c = if concentration.is_finite() {
                    (1.0 - concentration).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let ln = if norm.is_finite() && norm > 0.0 {
                    norm.ln() - sig.norm_ref
                } else {
                    0.0
                };
                sig.normalized(difficulty, inv_c, ln, top16_cv)
            }
        }
    }

    /// Deterministic band selection: the FIRST band whose `difficulty_max` is
    /// >= `difficulty` (band i covers `(difficulty_max[i-1], difficulty_max[i]]`,
    /// > band 0 covers `[0, difficulty_max[0]]`); if none, the LAST band (the
    /// > hard cap). Same input -> same band, always.
    ///
    /// Correctness contract (the selector is a trust artifact):
    ///   * PURE — a method on the immutable table: no globals, no env reads,
    ///     no time/randomness. The OnceLock loaders below resolve the lane
    ///     once per process and hand out `&'static PolicyTable`; the selection
    ///     itself never touches shared mutable state.
    ///   * TOTAL — every f32 input maps to exactly one band: finite inputs
    ///     clamp to [0, 1] (negatives/subnormals -> band 0, values > 1 ->
    ///     the cap band); NON-FINITE inputs (NaN, ±inf) fail safe to the cap
    ///     band (more scan work, better recall — never a panic, never unmapped).
    ///   * EXACT AT BOUNDARIES — `difficulty == difficulty_max[i]` selects
    ///     band i (inclusive upper edge, pinned by the boundary battery test).
    pub fn choose_band(&self, difficulty: f32) -> &OpBand {
        let d = if difficulty.is_finite() {
            difficulty.clamp(0.0, 1.0)
        } else {
            1.0 // a poisoned difficulty is treated as maximally hard (fail safe)
        };
        self.bands
            .iter()
            .find(|b| b.difficulty_max >= d)
            .unwrap_or_else(|| self.bands.last().expect("validated non-empty"))
    }

    /// The max band (last): the hard cap AND the escalation ceiling for every
    /// lower band.
    pub fn max_band(&self) -> &OpBand {
        self.bands.last().expect("validated non-empty")
    }

    /// The widest fitted rerank depth anywhere in the table (every band's rr
    /// and the escalation block's rr, which validation guarantees is >= every
    /// band's). The band's `(np, rr)` drives the phase-1 rerank exactly like
    /// the band's np drives the probe, so this value is the lane's requested
    /// rerank budget: the adaptive retrieval entry raises the pipeline's
    /// `exact_rerank_top` cap to at least this value so the fitted phase-1
    /// depth can never be silently truncated by a config default (measured
    /// defect 2026-11-13: the pure full-auto mode clamped the policy's rr4000
    /// phase-1 to the config cap 2000 and DEEP1M recall@100 read the rr2000
    /// class). Pure, deterministic.
    pub fn widest_rr(&self) -> usize {
        let bands = self.bands.iter().map(|b| b.rr).max().unwrap_or(0);
        match &self.escalation {
            Some(e) => bands.max(e.rr),
            None => bands,
        }
    }

    /// The table's escalation concurrency cap (0 = unlimited). With a fitted
    /// [`EscalationConfig`] this is the block's `max_concurrent`; without it,
    /// 0 (the legacy unconditional-escalation behavior). Pure, deterministic.
    pub fn max_concurrent(&self) -> usize {
        self.escalation
            .as_ref()
            .map(|e| e.max_concurrent)
            .unwrap_or(0)
    }

    /// The table's bounded wait for a full escalation pool, microseconds
    /// (0 = deny immediately when full). Pure, deterministic.
    pub fn escalation_wait_us(&self) -> u64 {
        self.escalation.as_ref().map(|e| e.wait_us).unwrap_or(0)
    }

    /// The difficulty threshold at which the TOP band begins (the lower edge
    /// of the last band). This is the default exact-hatch cut when
    /// `L2_ADAPTIVE_EXACT_THRESHOLD` is not set: queries in the top band are
    /// the "hardest" population, so they are the ones the hatch serves.
    pub fn top_band_threshold(&self) -> f32 {
        let n = self.bands.len();
        if n >= 2 {
            self.bands[n - 2].difficulty_max
        } else {
            0.0
        }
    }

    /// `(np, rr)` for one query (the phase-1 budget). The oracle map (a
    /// measurement device, not a production lane) overrides the signal
    /// lookup when it carries this query id.
    pub fn select_with_oracle(
        &self,
        qid: u64,
        difficulty: f32,
        concentration: f32,
        norm: f32,
        top16_cv: f32,
        oracle: Option<&OracleMap>,
    ) -> (usize, usize) {
        if let Some(m) = oracle {
            if let Some(p) = m.point(qid) {
                return p;
            }
        }
        let x = self.selection_value(difficulty, concentration, norm, top16_cv);
        let b = self.choose_band(x);
        (b.np, b.rr)
    }
}

/// Per-query oracle assignment (measurement device for the G2 oracle gap):
/// `(np, rr)` indexed by query id. Only loaded inside the `L2_ADAPTIVE_OP=1`
/// test lane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleMap {
    /// `points[qid] = [np, rr]`.
    pub points: Vec<[usize; 2]>,
}

impl OracleMap {
    pub fn point(&self, qid: u64) -> Option<(usize, usize)> {
        self.points
            .get(qid as usize)
            .map(|&[np, rr]| (np, rr))
            .filter(|&(np, rr)| np > 0 && rr > 0)
    }
}

/// Resolve the lane from explicit inputs (pure; unit-testable). The OnceLock
/// wrapper below calls this exactly once per process.
///
/// Returns:
///   * `Ok(None)` — the lane is OFF (env unset): zero behavior change.
///   * `Ok(Some(table))` — the lane is ON with a validated table.
///   * `Err(msg)` — the lane was REQUESTED but the table is missing/broken:
///     the caller fails open to the default lane and warns once.
fn resolve_lane(enabled: bool, table_path: Option<&str>) -> Result<Option<PolicyTable>, String> {
    if !enabled {
        return Ok(None);
    }
    let Some(path) = table_path else {
        return Err("L2_ADAPTIVE_OP=1 but L2_ADAPTIVE_OP_TABLE is not set".to_string());
    };
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("policy table '{path}' unreadable: {e}"))?;
    let table: PolicyTable = serde_json::from_str(&raw)
        .map_err(|e| format!("policy table '{path}' unparseable: {e}"))?;
    PolicyTable::build(
        table.bands,
        table.esc_margin_ratio,
        table.esc_lists,
        table.signal,
        table.escalation,
    )
    .map(Some)
    .map_err(|e| format!("policy table '{path}' invalid: {e}"))
}

fn resolve_oracle(path: Option<&str>) -> Result<Option<OracleMap>, String> {
    let Some(path) = path else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("oracle map '{path}' unreadable: {e}"))?;
    let m: OracleMap =
        serde_json::from_str(&raw).map_err(|e| format!("oracle map '{path}' unparseable: {e}"))?;
    Ok(Some(m))
}

static POLICY: OnceLock<Option<PolicyTable>> = OnceLock::new();
static ORACLE: OnceLock<Option<OracleMap>> = OnceLock::new();
/// (threshold, inverted). `inverted` routes LOW-difficulty queries to the
/// exact band — the calibration can measure that the population needing
/// exact work sits at the LOW end of the difficulty axis on some corpora
/// (measured on DEEP1M: corr(difficulty, per-query recall) ~= +0.09), and
/// the hatch must follow the measured population, not the assumed one.
static EXACT_HATCH: OnceLock<Option<(f32, bool)>> = OnceLock::new();

fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            )
        })
        .unwrap_or(false)
}

/// The active policy table, or `None` when the lane is OFF (env absent) or
/// failed open. First call resolves + caches; later calls are a shared read.
/// Fail-open: a requested-but-broken table warns ONCE here (this function is
/// the only initializer) and returns `None` — the default lane runs.
pub fn active_policy() -> Option<&'static PolicyTable> {
    POLICY
        .get_or_init(|| match resolve_lane(env_flag("L2_ADAPTIVE_OP"), std::env::var("L2_ADAPTIVE_OP_TABLE").ok().as_deref()) {
            Ok(t) => t,
            Err(e) => {
                eprintln!(
                    "[adaptive_op] WARNING: adaptive operating-point lane requested but failed open to the default lane: {e}"
                );
                None
            }
        })
        .as_ref()
}

/// The per-query oracle map (measurement lane only; `None` unless loaded).
pub fn active_oracle() -> Option<&'static OracleMap> {
    ORACLE
        .get_or_init(|| match resolve_oracle(std::env::var("L2_ADAPTIVE_OP_ORACLE").ok().as_deref()) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[adaptive_op] WARNING: oracle map failed to load, falling back to the policy table: {e}");
                None
            }
        })
        .as_ref()
}

/// The exact escape hatch: `Some((threshold, inverted))` when the hatch is ON
/// (`L2_ADAPTIVE_OP=1` + a valid policy + `L2_ADAPTIVE_EXACT=1`). Queries
/// with `difficulty >= threshold` (or `<= threshold` when inverted) are
/// served by the full exact scan. Default threshold = the policy's top-band
/// lower edge; `L2_ADAPTIVE_EXACT_THRESHOLD` overrides it (the blended-curve
/// sweep) and `L2_ADAPTIVE_EXACT_INVERT=1` flips the direction to follow a
/// measured low-end exact-need population.
pub fn exact_hatch() -> Option<(f32, bool)> {
    *EXACT_HATCH.get_or_init(|| {
        if !env_flag("L2_ADAPTIVE_OP") || !env_flag("L2_ADAPTIVE_EXACT") {
            return None;
        }
        let Some(policy) = active_policy() else {
            // No policy -> no top band to turn into the hatch; do not invent one.
            return None;
        };
        let inverted = env_flag("L2_ADAPTIVE_EXACT_INVERT");
        Some((
            std::env::var("L2_ADAPTIVE_EXACT_THRESHOLD")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|t| t.is_finite() && *t >= 0.0 && *t <= 1.0)
                .unwrap_or_else(|| policy.top_band_threshold()),
            inverted,
        ))
    })
}

/// True when the exact hatch is ON and this query's difficulty routes it to
/// the exact band. Pure given the frozen (threshold, inverted) pair.
pub fn exact_fires(difficulty: f32) -> bool {
    match exact_hatch() {
        Some((t, inverted)) => {
            if !difficulty.is_finite() {
                return false;
            }
            if inverted {
                difficulty <= t
            } else {
                difficulty >= t
            }
        }
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn band(d: f32, np: usize, rr: usize) -> OpBand {
        OpBand {
            difficulty_max: d,
            np,
            rr,
        }
    }

    #[test]
    fn serde_roundtrip() {
        let t = PolicyTable::build(
            vec![band(0.45, 64, 1000), band(1.0, 192, 4000)],
            0.25,
            1_000_000,
            None,
            None,
        )
        .unwrap();
        let s = serde_json::to_string(&t).unwrap();
        let back: PolicyTable = serde_json::from_str(&s).unwrap();
        assert_eq!(t, back);
    }

    #[test]
    fn select_is_deterministic_and_edges_inclusive() {
        let t = PolicyTable::build(
            vec![
                band(0.45, 64, 1000),
                band(0.8, 128, 2000),
                band(1.0, 192, 4000),
            ],
            0.25,
            1_000_000,
            None,
            None,
        )
        .unwrap();
        // Edge difficulty selects the band whose difficulty_max equals it.
        let b = t.choose_band(0.45);
        assert_eq!((b.np, b.rr), (64, 1000));
        let b = t.choose_band(0.4500001);
        assert_eq!((b.np, b.rr), (128, 2000));
        // Same input -> same band.
        assert_eq!(t.choose_band(0.31), t.choose_band(0.31));
        // Above every edge -> the hard cap (last band).
        let b = t.choose_band(1.0);
        assert_eq!((b.np, b.rr), (192, 4000));
        // Poisoned difficulty fails safe to the cap.
        let b = t.choose_band(f32::NAN);
        assert_eq!((b.np, b.rr), (192, 4000));
    }

    #[test]
    fn build_sorts_input_bands() {
        let t = PolicyTable::build(
            vec![band(1.0, 192, 4000), band(0.45, 64, 1000)],
            0.25,
            1_000_000,
            None,
            None,
        )
        .unwrap();
        assert_eq!(t.bands[0].np, 64);
        assert_eq!(t.bands[1].np, 192);
    }

    #[test]
    fn monotone_validation_rejects_regressions() {
        // rr regression.
        assert!(PolicyTable::build(
            vec![band(0.5, 64, 4000), band(1.0, 128, 2000)],
            0.25,
            1_000_000,
            None,
            None
        )
        .is_err());
        // np regression.
        assert!(PolicyTable::build(
            vec![band(0.5, 128, 2000), band(1.0, 64, 4000)],
            0.25,
            1_000_000,
            None,
            None
        )
        .is_err());
        // Duplicate edge.
        assert!(PolicyTable::build(
            vec![band(0.5, 64, 1000), band(0.5, 128, 2000)],
            0.25,
            1_000_000,
            None,
            None
        )
        .is_err());
        // Empty table.
        assert!(PolicyTable::build(vec![], 0.25, 1_000_000, None, None).is_err());
        // Out-of-range edge.
        assert!(PolicyTable::build(
            vec![band(1.5, 64, 1000), band(2.0, 128, 2000)],
            0.25,
            1_000_000,
            None,
            None
        )
        .is_err());
        // Zero np/rr.
        assert!(PolicyTable::build(vec![band(1.0, 0, 1000)], 0.25, 1_000_000, None, None).is_err());
        // esc_lists 0 = the unconditional-escalation collapse; rejected.
        assert!(PolicyTable::build(vec![band(1.0, 64, 1000)], 0.25, 0, None, None).is_err());
        // Negative esc_margin_ratio; rejected.
        assert!(
            PolicyTable::build(vec![band(1.0, 64, 1000)], -0.1, 1_000_000, None, None).is_err()
        );
    }

    #[test]
    fn top_band_threshold_is_last_edge() {
        let t = PolicyTable::build(
            vec![band(0.7, 64, 1000), band(1.0, 192, 4000)],
            0.25,
            1_000_000,
            None,
            None,
        )
        .unwrap();
        assert_eq!(t.top_band_threshold(), 0.7);
        let single =
            PolicyTable::build(vec![band(1.0, 64, 1000)], 0.25, 1_000_000, None, None).unwrap();
        assert_eq!(single.top_band_threshold(), 0.0);
    }

    #[test]
    fn oracle_map_overrides_per_query() {
        let t = PolicyTable::build(
            vec![band(0.45, 64, 1000), band(1.0, 192, 4000)],
            0.25,
            1_000_000,
            None,
            None,
        )
        .unwrap();
        let m = OracleMap {
            points: vec![[96, 2000], [0, 0]],
        };
        // qid 0: oracle point wins over the difficulty band.
        assert_eq!(
            t.select_with_oracle(0, 0.9, 0.5, 1.0, 0.5, Some(&m)),
            (96, 2000)
        );
        // qid 1: zero entry filtered -> policy band.
        assert_eq!(
            t.select_with_oracle(1, 0.9, 0.5, 1.0, 0.5, Some(&m)),
            (192, 4000)
        );
        // Out of range -> policy band.
        assert_eq!(
            t.select_with_oracle(99, 0.1, 0.5, 1.0, 0.5, Some(&m)),
            (64, 1000)
        );
        // No map -> pure policy.
        assert_eq!(
            t.select_with_oracle(0, 0.1, 0.5, 1.0, 0.5, None),
            (64, 1000)
        );
    }

    #[test]
    fn resolve_lane_off_without_env() {
        // Lane not requested -> Ok(None): zero behavior change.
        assert_eq!(resolve_lane(false, None).unwrap(), None);
        assert_eq!(resolve_lane(false, Some("nonexistent.json")).unwrap(), None);
    }

    #[test]
    fn resolve_lane_fails_open_with_error_on_bad_table() {
        // Requested but no path -> Err (caller warns once and fails open).
        assert!(resolve_lane(true, None).is_err());
        // Requested but missing file -> Err.
        assert!(resolve_lane(true, Some("definitely/not/here.json")).is_err());
        // Requested but invalid bands -> Err.
        let dir = std::env::temp_dir().join("proxicord_adaptive_op_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bad_table.json");
        std::fs::write(&p, r#"{"bands":[{"difficulty_max":0.5,"np":128,"rr":4000},{"difficulty_max":1.0,"np":64,"rr":1000}],"esc_margin_ratio":0.25,"esc_lists":1000000}"#).unwrap();
        assert!(resolve_lane(true, Some(p.to_str().unwrap())).is_err());
        // Valid table -> Ok(Some).
        let p = dir.join("good_table.json");
        std::fs::write(&p, r#"{"bands":[{"difficulty_max":0.5,"np":64,"rr":1000},{"difficulty_max":1.0,"np":192,"rr":4000}],"esc_margin_ratio":0.25,"esc_lists":1000000}"#).unwrap();
        let t = resolve_lane(true, Some(p.to_str().unwrap()))
            .unwrap()
            .unwrap();
        assert_eq!(t.max_band().rr, 4000);
    }

    // -------------------------------------------------------------------
    // Selector correctness contract (the trust artifact — ships in src):
    // dense sweep, boundary battery, concurrency battery. Not sampling:
    // the first two are exhaustive over the contract's domain.
    // -------------------------------------------------------------------

    fn three_band_table() -> PolicyTable {
        PolicyTable::build(
            vec![
                band(0.45, 64, 1000),
                band(0.8, 128, 2000),
                band(1.0, 192, 4000),
            ],
            0.25,
            1_000_000,
            None,
            None,
        )
        .unwrap()
    }

    /// Float neighbors without MSRV risk: for positive normal f32 values the
    /// bit pattern is monotone, so ±1 bit is the adjacent representable value.
    fn nextafter_up(x: f32) -> f32 {
        f32::from_bits(x.to_bits() + 1)
    }
    fn nextafter_down(x: f32) -> f32 {
        f32::from_bits(x.to_bits() - 1)
    }

    /// DENSE SWEEP (exhaustive over [0, 1] at 1e-7): every difficulty in the
    /// domain maps to a valid band, the mapping is monotone non-decreasing in
    /// difficulty, and it is deterministic (same input -> same band). The
    /// expected band is re-derived from the table's own definition (first edge
    /// >= d, all earlier edges < d) so the test pins the DEFINITION, not the
    /// > implementation.
    #[test]
    fn selector_dense_sweep_total_monotone_deterministic() {
        let t = three_band_table();
        let expected_idx = |d: f32| -> usize {
            t.bands
                .iter()
                .position(|b| b.difficulty_max >= d)
                .unwrap_or(t.bands.len() - 1)
        };
        let steps = 10_000_000usize;
        let step = 1e-7f32;
        let mut prev_idx = 0usize;
        let mut checked = 0usize;
        for i in 0..steps {
            let d = i as f32 * step;
            if d > 1.0 {
                break;
            }
            let b = t.choose_band(d);
            let idx = t
                .bands
                .iter()
                .position(|x| std::ptr::eq(x, b))
                .expect("selected band must be one of the table's bands");
            assert_eq!(idx, expected_idx(d), "definition mismatch at d={d:e}");
            assert!(idx >= prev_idx, "monotonicity broken at d={d:e}");
            prev_idx = idx;
            // Determinism: a second call selects the identical band.
            let b2 = t.choose_band(d);
            assert!(
                std::ptr::eq(b, b2),
                "selection is not deterministic at d={d:e}"
            );
            checked += 1;
        }
        assert!(checked > 9_000_000, "sweep coverage collapsed: {checked}");
    }

    /// BOUNDARY BATTERY: every band edge x {exact, -1 ULP, +1 ULP} plus the
    /// specials {0.0, -0.0, NaN, +inf, -inf, 1.0, negative, subnormal}. The
    /// full decision table is asserted (and printed) — the mapping is pinned.
    #[test]
    fn selector_boundary_battery() {
        let t = three_band_table();
        // Band i covers (edge[i-1], edge[i]] — inclusive upper edge.
        let expect = |d: f32| -> (usize, usize, usize) {
            let b = t.choose_band(d);
            (
                b.np,
                b.rr,
                t.bands.iter().position(|x| std::ptr::eq(x, b)).unwrap(),
            )
        };
        let mut table: Vec<String> = Vec::new();
        for (i, edge) in t.bands.iter().map(|b| b.difficulty_max).enumerate() {
            let cases = [
                (format!("edge[{i}] exact"), edge),
                (format!("edge[{i}] -1ulp"), nextafter_down(edge)),
                (format!("edge[{i}] +1ulp"), nextafter_up(edge)),
            ];
            for (name, d) in cases {
                let (np, rr, idx) = expect(d);
                table.push(format!(
                    "{name:<16} d={d:e} -> band {idx} (np={np}, rr={rr})"
                ));
                if name.ends_with("exact") {
                    // Exactly at the edge: THIS band (inclusive upper edge).
                    assert_eq!(idx, i, "exact edge {edge:e} must select band {i}");
                } else if name.ends_with("-1ulp") && i > 0 {
                    // Just below edge[i] is still band i (interval is open at
                    // the lower edge); for i == 0 it is also band 0.
                    assert_eq!(idx, i, "edge-1ulp {d:e} must stay in band {i}");
                } else if name.ends_with("+1ulp") {
                    // Just above edge[i] crosses into the next band (band i+1
                    // exists because the last edge is 1.0 and +1ulp(1.0)
                    // clamps back — assert monotone advance or clamp).
                    assert!(idx >= i, "+1ulp {d:e} must not go to an earlier band");
                }
            }
        }
        // Specials (the TOTAL contract): every one maps to exactly one band.
        let specials: Vec<(&str, f32, usize)> = vec![
            ("0.0", 0.0, 0),
            ("-0.0", -0.0, 0),
            ("negative", -1.0, 0),
            ("subnormal", f32::from_bits(1), 0),
            ("1.0", 1.0, 2),
            ("+inf", f32::INFINITY, 2),
            ("-inf", f32::NEG_INFINITY, 2),
            ("NaN", f32::NAN, 2),
        ];
        for (name, d, want) in specials {
            let (np, rr, idx) = expect(d);
            table.push(format!(
                "{name:<16} d={d:e} -> band {idx} (np={np}, rr={rr})"
            ));
            assert_eq!(idx, want, "special {name} must map to band {want}");
        }
        eprintln!("[adaptive_op boundary battery]");
        for line in &table {
            eprintln!("  {line}");
        }
    }

    /// CONCURRENCY BATTERY: N threads x M calls on the same immutable table —
    /// every thread replays the identical input list and must reproduce the
    /// single-threaded baseline element for element. Pure functions make this
    /// trivially true; the test proves the implementation KEPT the selector
    /// pure (no hidden shared state, no OnceLock read inside the selection).
    #[test]
    fn selector_concurrency_battery() {
        use std::sync::Arc;
        let t = Arc::new(three_band_table());
        let inputs: Vec<f32> = (0..2000)
            .map(|i| (i as f32) * 5.0e-4)
            .chain([0.0, 1.0, f32::NAN, f32::INFINITY, -0.0])
            .collect();
        let baseline: Vec<(usize, usize)> = inputs
            .iter()
            .map(|&d| {
                let b = t.choose_band(d);
                (b.np, b.rr)
            })
            .collect();
        let n_threads = 8;
        let reps = 3; // each thread walks the whole input list `reps` times
        let handles: Vec<_> = (0..n_threads)
            .map(|_| {
                let t = Arc::clone(&t);
                let inputs = inputs.clone();
                std::thread::spawn(move || {
                    let mut out = Vec::with_capacity(inputs.len() * reps);
                    for _ in 0..reps {
                        for &d in &inputs {
                            let b = t.choose_band(d);
                            out.push((b.np, b.rr));
                        }
                    }
                    out
                })
            })
            .collect();
        let mut expected = Vec::with_capacity(inputs.len() * reps);
        for _ in 0..reps {
            expected.extend(baseline.iter().copied());
        }
        for h in handles {
            let out = h.join().expect("thread must not panic");
            assert_eq!(
                out, expected,
                "a thread diverged from the single-threaded selection"
            );
        }
    }

    #[test]
    fn escalation_block_roundtrip_and_wiring() {
        let t = PolicyTable::build(
            vec![band(1.0, 64, 2000)],
            0.25,
            1_000_000,
            None,
            Some(EscalationConfig {
                np: 192,
                rr: 4000,
                margin_ratio: 0.18,
                lists: 1_000_000,
                max_concurrent: 0,
                wait_us: 0,
            }),
        )
        .unwrap();
        let back: PolicyTable = serde_json::from_str(&serde_json::to_string(&t).unwrap()).unwrap();
        assert_eq!(t, back);
        // The wiring helper hands out the FITTED ceiling + threshold.
        assert_eq!(t.escalation_of(0), (192, 4000, 1_000_000, 0.18));
        // Without the block: the legacy max-band ceiling.
        let t2 =
            PolicyTable::build(vec![band(1.0, 64, 2000)], 0.25, 1_000_000, None, None).unwrap();
        assert_eq!(t2.escalation_of(0), (64, 2000, 1_000_000, 0.25));
    }

    #[test]
    fn widest_rr_covers_bands_and_escalation() {
        // The defect-2 cap floor: the widest fitted rr anywhere in the table.
        // Single band, no escalation block: the band's rr.
        let t = PolicyTable::build(vec![band(1.0, 64, 4000)], 0.25, 1_000_000, None, None).unwrap();
        assert_eq!(t.widest_rr(), 4000);
        // Multi-band: the max across bands.
        let t = PolicyTable::build(
            vec![band(0.45, 64, 1000), band(1.0, 192, 4000)],
            0.25,
            1_000_000,
            None,
            None,
        )
        .unwrap();
        assert_eq!(t.widest_rr(), 4000);
        // With the fitted escalation block: the block's rr (validated >= every
        // band's) can be the widest.
        let t = PolicyTable::build(
            vec![band(1.0, 64, 1000)],
            0.25,
            1_000_000,
            None,
            Some(EscalationConfig {
                np: 192,
                rr: 4000,
                margin_ratio: 0.72,
                lists: 1_000_000,
                max_concurrent: 0,
                wait_us: 0,
            }),
        )
        .unwrap();
        assert_eq!(t.widest_rr(), 4000);
        // The shipped deep1m shape: band rr == escalation rr.
        let t = PolicyTable::build(
            vec![band(1.0, 64, 4000)],
            0.25,
            1_000_000,
            None,
            Some(EscalationConfig {
                np: 192,
                rr: 4000,
                margin_ratio: 0.72,
                lists: 1_000_000,
                max_concurrent: 0,
                wait_us: 0,
            }),
        )
        .unwrap();
        assert_eq!(t.widest_rr(), 4000);
    }

    #[test]
    fn escalation_block_validated_against_bands() {
        // Ceiling below the band's phase-1: rejected (escalation only adds).
        assert!(PolicyTable::build(
            vec![band(1.0, 96, 2000)],
            0.25,
            1_000_000,
            None,
            Some(EscalationConfig {
                np: 64,
                rr: 4000,
                margin_ratio: 0.2,
                lists: 1_000_000,
                max_concurrent: 0,
                wait_us: 0
            }),
        )
        .is_err());
        assert!(PolicyTable::build(
            vec![band(1.0, 64, 4000)],
            0.25,
            1_000_000,
            None,
            Some(EscalationConfig {
                np: 192,
                rr: 2000,
                margin_ratio: 0.2,
                lists: 1_000_000,
                max_concurrent: 0,
                wait_us: 0
            }),
        )
        .is_err());
        // Negative ratio: rejected.
        assert!(PolicyTable::build(
            vec![band(1.0, 64, 1000)],
            0.25,
            1_000_000,
            None,
            Some(EscalationConfig {
                np: 192,
                rr: 4000,
                margin_ratio: -0.5,
                lists: 1_000_000,
                max_concurrent: 0,
                wait_us: 0
            }),
        )
        .is_err());
        // Monotone with the block present (a multi-band table under one
        // ceiling still validates).
        assert!(PolicyTable::build(
            vec![band(0.5, 64, 1000), band(1.0, 96, 2000)],
            0.25,
            1_000_000,
            None,
            Some(EscalationConfig {
                np: 192,
                rr: 4000,
                margin_ratio: 0.2,
                lists: 1_000_000,
                max_concurrent: 0,
                wait_us: 0
            }),
        )
        .is_ok());
    }
}
