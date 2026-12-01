//! Core data types for the Proxicord engine (blueprint §9.2 / §8.1 `core/types`).
//!
//! These types are shared by every engine. They are deliberately plain,
//! `Send + Sync` data structures with no behavior beyond construction,
//! so ownership stays unambiguous (blueprint principle §4.8).

use serde::{Deserialize, Serialize};

/// A dense row-major vector collection.
#[derive(Debug, Clone, Default)]
pub struct VectorSet {
    /// Row-major f32 data, `len == n * dim`.
    pub data: Vec<f32>,
    pub dim: usize,
    pub n: usize,
}

impl VectorSet {
    pub fn new(data: Vec<f32>, dim: usize) -> Self {
        debug_assert_eq!(data.len() % dim.max(1), 0);
        let n = data.len().checked_div(dim).unwrap_or(0);
        Self { data, dim, n }
    }

    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        let off = i * self.dim;
        &self.data[off..off + self.dim]
    }
}

/// A query submitted to the engine (blueprint §11.1 step 1).
#[derive(Debug, Clone)]
pub struct Query {
    pub id: u64,
    /// Query vector (dense, `dim` floats).
    pub vector: Vec<f32>,
    /// Number of neighbors requested.
    pub k: usize,
    /// Optional caller-supplied path override (`None` = let the router decide).
    pub path_override: Option<ExecutionPath>,
}

impl Query {
    pub fn new(id: u64, vector: Vec<f32>, k: usize) -> Self {
        Self {
            id,
            vector,
            k,
            path_override: None,
        }
    }
}

/// Execution paths (blueprint §18.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionPath {
    /// nprobe 32, low budget, < 0.3 ms target.
    Fast,
    /// nprobe 128, standard budget, < 0.6 ms target.
    Balanced,
    /// nprobe 1024 (or exhaustive), maximal safety, recall-first.
    Safety,
}

impl ExecutionPath {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExecutionPath::Fast => "fast",
            ExecutionPath::Balanced => "balanced",
            ExecutionPath::Safety => "safety",
        }
    }
}

/// A single candidate (`id` + squared-L2 distance).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub id: u32,
    pub distance: f32,
}

/// Ranked search results.
#[derive(Debug, Clone, Default)]
pub struct SearchResult {
    pub query_id: u64,
    /// Ordered ascending by distance.
    pub hits: Vec<Candidate>,
    pub stats: SearchStats,
}

/// Per-query work accounting (blueprint §21.1).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchStats {
    pub path: String,
    pub difficulty: f32,
    pub risk: String,
    pub cells_searched: usize,
    pub candidates_scored: usize,
    pub rerank_count: usize,
    /// Vectors examined across the whole pipeline.
    pub scanned_vectors: usize,
    /// Number of distinct source lists among the returned top-k. The fast-path
    /// guardrail (blueprint §18.5) escalates when a tiny-probe result is spread
    /// across many lists — the direct signature of a boundary/ambiguous query.
    pub lists_used: usize,
    pub fallback_used: bool,
    pub budget_exhausted: bool,
    pub stage_times_us: Vec<(String, u64)>,
    /// M4: measured predictor-controller overhead in microseconds (the
    /// controller's budget is `predictive.max_overhead_us`, checked by the
    /// cost model).
    pub predictor_overhead_us: u64,
    /// M4: 1 when the marginal-gain escalation extended the calibrated scan.
    pub escalated: bool,
    /// Next-gen: lists skipped by the certified list-level pruning bound
    /// (`L2_CERT_PRUNE=1`). Each skipped list is provably unable to contribute
    /// to the PQ-best `exact_top` prefix (triangle-inequality lower bound on
    /// every PQ distance in the list vs the current heap max), so a skip never
    /// changes the rerank input and never affects recall. 0 on the default
    /// path (pruning is opt-in and off).
    #[serde(default)]
    pub cert_skipped_lists: u64,
    /// Two-tier PQ (v5, additive honesty — no existing field is redefined):
    /// vectors whose tier-F (4-bit filter) codes were read. On the single-tier
    /// path this is 0; on the two-tier path `scanned_vectors` keeps its
    /// meaning (the full probed set) and equals this value.
    #[serde(default)]
    pub coarse_scanned_vectors: u64,
    /// Two-tier PQ (v5): vectors whose tier-R (8-bit rank) codes were read —
    /// the kept pool the rank pass actually scored (≈ pool_target).
    #[serde(default)]
    pub fine_scanned_vectors: u64,
    /// Aniso-HNSW lane: queries that failed open (returned the ADC ordering
    /// because the F16 stage arrived past the latency budget with a
    /// Two-tier PQ (v5): `fine_scanned / coarse_scanned`, reported for
    /// keep-fraction tuning; informational only (0 on the single-tier path).
    #[serde(default)]
    pub filter_keep_rate: f32,
    /// Oracle Gap Diagnostics: the worst PQ distance kept in the rerank-input
    /// pool (the bounded heap's cut). The gap attribution compares a missed
    /// true neighbor's PQ distance against this cut to separate scan losses
    /// (worse than the cut) from rerank losses (made the pool). 0.0 = not
    /// captured (binary-store lanes / empty scans) — attribution degrades to
    /// `Unknown` instead of guessing.
    #[serde(default)]
    pub pool_cut_pq_dist: f32,
    /// Candidate cascade: pool size after the last cascade step (0 = the
    /// cascade was not enabled for this query).
    #[serde(default)]
    pub cascade_kept: usize,
    /// Candidate cascade: the last step's partial-distance keep-cut (0.0 =
    /// not applied). Oracle Gap Diagnostics compares a missed neighbor's
    /// partial-F16 distance against this cut to attribute cascade losses.
    #[serde(default)]
    pub cascade_cut_dist: f32,
    /// Candidate cascade: F16 coordinates the partial re-score sampled (the
    /// attribution recomputes the same partial distance).
    #[serde(default)]
    pub cascade_sampled_dims: usize,
    /// Candidate cascade: TRUE when a step actually NARROWED the pool (kept
    /// < entries in), so `cascade_cut_dist` is a real keep-cut. F8: 0.0 is
    /// also a legitimate cut value (a zero-distance boundary), so the old
    /// `cut > 0` sentinel collided with real cuts — the explicit flag is the
    /// attribution's source of truth (legacy artifacts without the field
    /// keep the old heuristic).
    #[serde(default)]
    pub cascade_ran: bool,
    /// Oracle Gap Diagnostics: how many pool rows the exact stage ACTUALLY
    /// exact-scored (`min(pool_len, exact budget)`; the pre-select output
    /// size). The gap attribution compares a missed neighbor's PQ rank in
    /// the pool against this to separate PRE-SELECT losses (never
    /// exact-scored) from Rerank losses (exact-scored yet missed). 0 = not
    /// captured (legacy artifacts) — attribution keeps the old behavior.
    /// Additive honesty: `candidates_scored` keeps its per-path accounting
    /// meaning (scan-scored on the fused lane), so the exact-stage count
    /// needs its own field.
    #[serde(default)]
    pub exact_scored: usize,
    pub total_us: u64,
}

/// Routing analysis output (blueprint §18.1).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Analysis {
    /// 0.0 = easy, 1.0 = hard.
    pub difficulty: f32,
    /// Margin between the best and second-best centroid.
    pub margin: f32,
    /// Risk level: 0 = low, 1 = medium, 2 = high.
    pub risk: RiskLevel,
    /// Routing-score concentration in [0, 1]: how much of the top-16 centroid
    /// distance mass sits on the best centroid. 1.0 = a single clear winner
    /// (maximally confident routing), ~0 = uniformly spread (ambiguous). This
    /// is a secondary predictive feature (M4) derived from the same probe
    /// order the difficulty uses, so it costs nothing extra. It is exposed so
    /// the M4 controller and the calibration harness can use it as a
    /// confidence signal distinct from the margin/spread difficulty.
    #[serde(default)]
    pub concentration: f32,
}

impl Default for Analysis {
    fn default() -> Self {
        Self {
            difficulty: 0.0,
            margin: f32::INFINITY,
            risk: RiskLevel::Low,
            concentration: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RiskLevel {
    Low = 0,
    Medium = 1,
    High = 2,
}

impl RiskLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            RiskLevel::Low => "low",
            RiskLevel::Medium => "medium",
            RiskLevel::High => "high",
        }
    }
}

/// A candidate set passed between pipeline stages.
#[derive(Debug, Clone)]
pub struct CandidateSet {
    pub ids: Vec<u32>,
    /// Parallel to `ids`; approximate squared distances.
    pub distances: Vec<f32>,
}

impl CandidateSet {
    pub fn empty() -> Self {
        Self {
            ids: Vec::new(),
            distances: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Keep the best `k` candidates (stable on distance, then id).
    pub fn truncate_top(&mut self, k: usize) {
        // `k = 0` means "keep nothing", not "no-op". Returning early left the
        // set untouched and then `select_nth_unstable_by(k - 1)` underflowed
        // (arithmetic panic in debug, a usize::MAX index in release).
        if k == 0 {
            self.ids.clear();
            self.distances.clear();
            return;
        }
        if self.len() <= k {
            return;
        }
        let mut order: Vec<usize> = (0..self.len()).collect();
        order.select_nth_unstable_by(k - 1, |&a, &b| {
            self.distances[a]
                .total_cmp(&self.distances[b])
                .then_with(|| self.ids[a].cmp(&self.ids[b]))
        });
        order.truncate(k);
        order.sort_by(|&a, &b| {
            self.distances[a]
                .total_cmp(&self.distances[b])
                .then_with(|| self.ids[a].cmp(&self.ids[b]))
        });
        let ids: Vec<u32> = order.iter().map(|&i| self.ids[i]).collect();
        let distances: Vec<f32> = order.iter().map(|&i| self.distances[i]).collect();
        self.ids = ids;
        self.distances = distances;
    }

    /// Return `(ids, distances)` for the best `k` without mutating.
    pub fn best(&self, k: usize) -> (Vec<u32>, Vec<f32>) {
        let mut copy = self.clone();
        copy.truncate_top(k);
        (copy.ids, copy.distances)
    }
}

/// Per-path retrieval budgets (blueprint §18.2 / §12.3).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PathBudget {
    pub nprobe: usize,
    pub candidate_top: usize,
    pub rerank_top: usize,
    pub max_scored_vectors: usize,
    /// Hard wall-clock budget in microseconds (0 = unlimited).
    pub time_budget_us: u64,
}

/// Priority classes for the scheduler (blueprint §21.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    Low = 0,
    Normal = 1,
    High = 2,
}

/// Quantization level identifiers (blueprint §16.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantLevel {
    /// 1 bit / dimension (binary Hamming filter).
    L1Binary,
    /// 4 bits per subvector.
    L2Pq4,
    /// 8 bits per subvector.
    L3Pq8,
    /// 16 bits per subvector (precision ranking).
    L4Pq16,
}

/// Safety assessment (blueprint §22.2).
#[derive(Debug, Clone, Copy)]
pub struct SafetyAssessment {
    pub risk: RiskLevel,
    pub should_fallback: bool,
    pub reason: &'static str,
}

/// Version metadata for index lifecycle (blueprint §13.1).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct IndexVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub build_stamp: String,
}

impl IndexVersion {
    pub fn new(major: u32, minor: u32, patch: u32) -> Self {
        Self {
            major,
            minor,
            patch,
            build_stamp: String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `truncate_top(0)` / `best(0)` are legal "keep nothing" requests. Before
    /// the fix the early return left the set untouched and `k - 1` underflowed
    /// inside `select_nth_unstable_by`.
    #[test]
    fn truncate_top_zero_keeps_nothing_without_panicking() {
        let mut set = CandidateSet {
            ids: vec![1, 2, 3],
            distances: vec![0.25, 0.5, 0.75],
        };
        set.truncate_top(0);
        assert!(set.is_empty(), "k=0 keeps nothing");
        let (ids, dists) = set.best(0);
        assert!(ids.is_empty() && dists.is_empty(), "best(0) is empty");
        // A non-zero cut still behaves (regression guard on the happy path).
        let mut set = CandidateSet {
            ids: vec![3, 1, 2],
            distances: vec![0.75, 0.25, 0.5],
        };
        set.truncate_top(2);
        assert_eq!(set.ids, vec![1, 2], "ascending distance, id tiebreak");
    }
}
