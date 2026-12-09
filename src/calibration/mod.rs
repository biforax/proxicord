//! The calibration engine (P2 of the Provably Safe System plan).
//!
//! Given a built index, fit the operating point (nprobe × rerank) that meets
//! a recall floor with Wilson-interval confidence at the lowest measured
//! cost — or refuse HARD with a diagnosis and a suggestion. A calibration
//! that cannot meet the floor NEVER silently falls back to a default point:
//! the refusal is the product (`CalibError::Infeasible`).
//!
//! # The protocol (deterministic end to end)
//!
//! 1. **Pool**: an evenly strided row sample of the index's stored vectors
//!    (the retrievable universe — `pool_cap` rows, default 20k). When the
//!    pool covers the whole corpus this is full-GT mode; otherwise
//!    sample-GT mode (the report records which).
//! 2. **Query sample**: [`sampling::stratified_sample`] over the pool by
//!    difficulty (squared distance to the pool mean) — the adversarial-
//!    corpus defense: every difficulty band contributes, rare regions
//!    cannot vanish from the statistics.
//! 3. **Gate**: the sample must hold `min_n_for_confidence(floor, 0.95)`
//!    QUERIES — a thinner sample cannot certify the floor no matter what it
//!    observed → `CalibError::TooFewVectors`.
//! 4. **Ground truth**: [`gt::exact_knn`] — plain sequential f64 brute
//!    force, bit-identical on every platform, computed once.
//! 5. **Sweep**: [`grid::select`] — stage 1 measures a coarse
//!    cost-ordered stride and fits the [`cost_model::CostModel`]; stage 2
//!    measures what the model predicts can win (exhaustive when nothing is
//!    feasible yet); verdict = Pareto-min over Wilson-feasible points on the
//!    deterministic work axis (latency-based only under an explicit latency
//!    budget — the reproducibility law in `grid`).
//! 6. **Write-back**: the chosen point lands in
//!    `config.paths.balanced_nprobe / balanced_rerank`; the report carries
//!    every number the P3 header seals and VALIDATION.md publishes.
//!
//! # Statistical honesty
//!
//! The candidate gate pools per-query hits (successes/trials) into the
//! Wilson bound — the standard micro-average; hits within a query are
//! correlated, so the QUERY-count gate (step 3) is the conservative
//! independence backstop. The two together: enough independent units, and
//! an uncertainty-aware bound over them.
//!
//! # Safety
//!
//! Pure orchestration + statistics — `#![forbid(unsafe_code)]` holds across
//! the whole module tree (the child modules re-declare it per file). The
//! SIMD kernels stay behind the retrieval engine's documented boundary.

#![forbid(unsafe_code)]

pub mod cost_model;
pub mod grid;
pub mod gt;
pub mod sampling;
pub mod wilson;

use crate::core::types::ExecutionPath;
use crate::engines::config::L2Config;
use crate::engines::index::IvfIndex;
use crate::engines::retrieval::RetrievalEngine;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::time::Instant;

pub use cost_model::CostModel;
pub use grid::{classify_infeasible, default_grid, GridPoint, Measurement, Selection};
pub use sampling::stratified_sample;
pub use wilson::{min_n_for_confidence, WilsonInterval};

/// Why a calibration transition refused to produce `Index<Calibrated>`.
///
/// The plan's contract: an infeasible calibration is a HARD error with a
/// diagnosis and a suggestion — never a silent fallthrough to a default
/// operating point that cannot meet the floor.
#[derive(Debug, Clone, PartialEq)]
pub enum CalibError {
    /// The corpus/sample is too small for the Wilson-gated sample size: no
    /// calibration can distinguish signal from noise at this n.
    TooFewVectors { n: usize, min_required: usize },
    /// No operating point on the grid meets the recall floor within the
    /// resource budget. Hard refusal: `diagnosis` names the closest point
    /// and its shortfall, `suggestion` names the measured escape hatch.
    Infeasible {
        diagnosis: String,
        suggestion: String,
    },
}

impl std::fmt::Display for CalibError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CalibError::TooFewVectors { n, min_required } => write!(
                f,
                "sample too small to calibrate: {n} queries < min {min_required} \
                 (Wilson-gated sample size)"
            ),
            CalibError::Infeasible {
                diagnosis,
                suggestion,
            } => write!(f, "calibration infeasible: {diagnosis}; {suggestion}"),
        }
    }
}
impl std::error::Error for CalibError {}

/// What the calibration wants: the floor, the confidence, the budget, the
/// sample sizes. Defaults encode the shipped contract (recall@100 ≥ 0.99 at
/// 95% Wilson confidence, no hard latency budget).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalibrationSpec {
    /// The recall@k floor. A point qualifies only when its Wilson lower
    /// bound at `confidence` reaches this.
    pub floor: f64,
    /// k of recall@k.
    pub k: usize,
    /// Wilson confidence level (two-sided convention).
    pub confidence: f64,
    /// Hard per-query latency ceiling in ms (0 = no budget gate). A point
    /// over the measured ceiling is infeasible regardless of recall.
    pub budget_ms: f64,
    /// Query sample size cap (the stratified sample takes up to this many).
    pub max_queries: usize,
    /// GT pool cap in rows (full-GT mode when the corpus is smaller).
    pub pool_cap: usize,
}

impl Default for CalibrationSpec {
    fn default() -> Self {
        Self {
            floor: 0.99,
            k: 100,
            confidence: 0.95,
            budget_ms: 0.0,
            max_queries: 512,
            pool_cap: 20_000,
        }
    }
}

impl CalibrationSpec {
    fn validate(&self) -> Result<(), String> {
        if !(self.floor > 0.0 && self.floor < 1.0) {
            return Err(format!("floor must be in (0, 1), got {}", self.floor));
        }
        if !(self.confidence > 0.0 && self.confidence < 1.0) {
            return Err(format!(
                "confidence must be in (0, 1), got {}",
                self.confidence
            ));
        }
        if self.k == 0 {
            return Err("k must be >= 1".to_string());
        }
        if self.max_queries == 0 {
            return Err("max_queries must be >= 1".to_string());
        }
        if self.pool_cap == 0 {
            return Err("pool_cap must be >= 1".to_string());
        }
        if self.budget_ms < 0.0 {
            return Err("budget_ms must be >= 0".to_string());
        }
        Ok(())
    }
}

/// How the ground truth was built (published in the report; a consumer can
/// see at a glance whether the recall evidence is exact or sampled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GtMode {
    /// GT over the ENTIRE stored corpus (corpus ≤ pool cap).
    FullCorpus,
    /// GT over a stratified row sample; ANN results filtered to the sample
    /// (the sub-population protocol — an estimate, honestly labeled).
    Sampled { pool_rows: usize },
}

/// The calibration evidence (what the P3 header seals and VALIDATION.md
/// publishes).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub chosen: GridPoint,
    pub recall_point: f64,
    pub recall_lb: f64,
    pub latency_ms: f64,
    pub trials: usize,
    pub queries: usize,
    pub k: usize,
    pub floor: f64,
    pub confidence: f64,
    pub budget_ms: f64,
    pub grid_total: usize,
    pub measured_total: usize,
    pub pruned_by_cost_model: usize,
    pub gt_mode: GtMode,
    pub corpus_n: usize,
    pub dim: usize,
    pub nlist_built: usize,
    pub cost_model: Option<CostModel>,
}

/// The calibration entry: fit the operating point for `index` under `spec`,
/// writing the chosen point into `config` (balanced_nprobe / balanced_rerank)
/// and returning the full report. Refuses hard when the floor cannot be
/// certified — never a silent default.
///
/// Purity: the protocol is deterministic for a given (index, spec) — the
/// sample, the GT, and the grid are fixed, and with no latency budget (the
/// default spec) the verdict consumes NO wall-clock: the sealed decisions
/// (chosen point + recall evidence) are reproducible run-to-run and
/// machine-load-independent (the golden fixture pins the property; see
/// `grid`'s cost-axis law). The unsealed fields — the report's measured
/// `latency_ms` and the fitted cost model — still reflect the machine; under
/// an explicit latency budget the verdict itself is machine-timed by
/// necessity (a budget is a wall-clock contract).
pub fn run_calibration(
    index: &IvfIndex,
    config: &mut L2Config,
    spec: &CalibrationSpec,
) -> Result<CalibrationReport, CalibError> {
    spec.validate().map_err(|e| CalibError::Infeasible {
        diagnosis: format!("invalid calibration spec: {e}"),
        suggestion: "fix the spec (see CalibrationSpec field docs)".to_string(),
    })?;

    let n = index.n;
    let dim = index.dim;
    if n == 0 || dim == 0 {
        return Err(CalibError::Infeasible {
            diagnosis: format!("the index is empty (n={n}, dim={dim})"),
            suggestion: "build the index over a non-empty corpus first".to_string(),
        });
    }

    // -- 1-4. The protocol: pool, stratified queries, Wilson gate, GT. ------
    let protocol = build_protocol(index, spec.max_queries, spec.k, spec.pool_cap)?;
    let n_q = protocol.q_positions.len();
    let min_required = min_n_for_confidence(spec.floor, spec.confidence);
    if n_q < min_required {
        return Err(CalibError::TooFewVectors {
            n: n_q,
            min_required,
        });
    }

    // -- 5. The sweep. --------------------------------------------------------
    let nlist_built = index.centroids().len() / dim.max(1);
    let k_search = protocol.k_search;
    // Prewarm the F16 rerank store: touched once before any statistic so the
    // page-fault cost lands outside every measurement.
    index.prewarm_f16();
    let grid = default_grid(nlist_built.max(1), n, k_search);

    // WHERE the sweep searches. In sample-GT mode the pool-restricted walk
    // over a FULL-corpus search is structurally censored: a point can only
    // surface ~f·rr pool members (f = pool fraction), so every point with
    // rerank < k/f reads as a partial sample of its own top-k, and even an
    // uncensored point measures the pool-restricted needle-ranking
    // (~recall@(k/f)) — a strictly harder quantity than the customer's
    // recall@k (the P5 SIFT1M probe: 0.93 measured at a point whose
    // dataset-GT recall is 0.992). The sound sub-population estimator is
    // the EVIDENCE INDEX: the pool rows, built with the SAME geometry, are
    // their own universe — full-GT EXACT within it, uncensored, and the
    // same quantity the customer's protocol measures at this corpus scale
    // class. The report labels the mode (GtMode::Sampled{pool_rows}) and
    // the report's LATENCY comes from the REAL index at the chosen point
    // (the evidence index's latency is pool/N-th of the real one).
    //
    // The rerank store of the evidence index is F32 (exact rows): the
    // certification is about the geometry's reachability; the real board's
    // compressed-store rounding is measured by the dataset-GT lane and the
    // load path's re-measure rebuilds the evidence index the same way, so
    // the calibration and its verification measure the same estimator.
    let evidence;
    let ev_protocol;
    let (sweep_index_ref, sweep_protocol) = match protocol.gt_mode {
        GtMode::FullCorpus => (index, &protocol),
        GtMode::Sampled { pool_rows } => {
            evidence = IvfIndex::build(
                &protocol.pool_flat,
                dim,
                config,
                crate::engines::config::RerankPrecision::F32,
            )
            .map_err(|e| CalibError::Infeasible {
                diagnosis: format!(
                    "cannot build the evidence index over the {pool_rows}-row pool: {e}"
                ),
                suggestion:
                    "the pool may be degenerate for this geometry; raise pool_cap or lower nlist"
                        .to_string(),
            })?;
            evidence.prewarm_f16();
            // Full-Corpus protocol over the evidence universe: pool-local row
            // ids ARE the evidence index's row ids — exact, uncensored.
            ev_protocol = build_protocol(&evidence, spec.max_queries, spec.k, pool_rows)?;
            (&evidence, &ev_protocol)
        }
    };

    // The sweep must measure each point at its TRUE depth: the pipeline's
    // global exact-rerank cap (a safety default of 2000) must not silently
    // truncate the grid's deep points — a harness that asks for rr8000 and
    // is served rr2000 measures a point that does not exist (the P5 SIFT1M
    // run caught this: every deep point read ~0.24 recall, starved by the
    // cap). The certified harnesses set the cap equal to the rerank; the
    // sweep lifts it over the whole grid.
    let grid_max_rerank = grid.iter().map(|p| p.rerank).max().unwrap_or(0);
    let mut sweep_pipeline = config.pipeline.clone();
    sweep_pipeline.exact_rerank_top = sweep_pipeline.exact_rerank_top.max(grid_max_rerank);
    let retrieval = RetrievalEngine::new(sweep_pipeline);
    let base_budget = config.path_budget(ExecutionPath::Balanced);
    // Head-room for the deep points of the grid (candidate + scored caps).
    let base_budget = crate::core::types::PathBudget {
        candidate_top: base_budget.candidate_top.max(k_search),
        ..base_budget
    };

    // The work proxy stays on the REAL scale (the cost model transfers to
    // the real corpus; the evidence measurements order points by recall and
    // latency whose RATIO across points is what the Pareto-min consumes).
    let work_of =
        |p: GridPoint| -> f64 { CostModel::work_of(p.nprobe, p.rerank, n, nlist_built.max(1)) };
    let mut measure = |p: GridPoint| -> Measurement {
        measure_point(
            &sweep_protocol,
            &sweep_index_ref,
            &retrieval,
            base_budget.candidate_top,
            base_budget.max_scored_vectors,
            p,
            spec.k,
            work_of(p),
        )
    };

    let selection = grid::select(
        &grid,
        spec.floor,
        spec.confidence,
        spec.budget_ms,
        &work_of,
        &mut measure,
    )?;

    // -- 6. Write-back + report. ---------------------------------------------
    config.paths.balanced_nprobe = selection.point.nprobe;
    config.paths.balanced_rerank = selection.point.rerank;
    // Serve what was certified: the global exact-rerank cap must not
    // silently truncate the chosen point's own depth at query time.
    config.pipeline.exact_rerank_top = config.pipeline.exact_rerank_top.max(selection.point.rerank);
    // The report's latency is the REAL index's at the chosen point: in
    // sampled mode the sweep's latencies belong to the pool-scale evidence
    // index (pool/N-th of the real corpus) — consistent for RATIO-based
    // Pareto selection, but fiction for the header. One real measurement.
    let latency_ms = match protocol.gt_mode {
        GtMode::FullCorpus => selection.measurement.latency_ms,
        GtMode::Sampled { .. } => {
            let real = measure_point(
                &protocol,
                index,
                &retrieval,
                base_budget.candidate_top,
                base_budget.max_scored_vectors,
                selection.point,
                spec.k,
                work_of(selection.point),
            );
            real.latency_ms
        }
    };
    Ok(CalibrationReport {
        chosen: selection.point,
        recall_point: selection.measurement.recall_point(),
        recall_lb: selection.recall_lb,
        latency_ms,
        trials: selection.measurement.trials,
        queries: n_q,
        k: spec.k,
        floor: spec.floor,
        confidence: spec.confidence,
        budget_ms: spec.budget_ms,
        grid_total: selection.grid_total,
        measured_total: selection.measured_total,
        pruned_by_cost_model: selection.pruned_by_cost_model,
        gt_mode: protocol.gt_mode,
        corpus_n: n,
        dim,
        nlist_built,
        cost_model: selection.cost_model,
    })
}

/// The calibration measurement protocol, materialized once and reused for
/// every grid point (and by the load path's re-measure): the pool (an evenly
/// strided row sample of the stored vectors), the stratified query sample,
/// their exact ground truth, and the search depth the sub-population
/// protocol needs. Deterministic end to end.
pub struct Protocol {
    pub pool_flat: Vec<f32>,
    pub pool_ids: Vec<u32>,
    pub pool_set: HashSet<u32>,
    pub q_positions: Vec<usize>,
    pub q_flat: Vec<f32>,
    /// Exact top-k over the pool for every sampled query (row id, dist2).
    pub ground_truth: Vec<Vec<(u32, f64)>>,
    /// The search depth (k in full-GT mode; inflated in sample-GT mode so
    /// the pool-filtered top-k is not starved).
    pub k_search: usize,
    pub gt_mode: GtMode,
    pub k: usize,
}

/// Build the protocol for `index` (see the module docs, steps 1-2 and 4).
/// Errors name the degenerate input (empty index, too-small pool).
pub fn build_protocol(
    index: &IvfIndex,
    max_queries: usize,
    k: usize,
    pool_cap: usize,
) -> Result<Protocol, CalibError> {
    let n = index.n;
    let dim = index.dim;
    if n == 0 || dim == 0 {
        return Err(CalibError::Infeasible {
            diagnosis: format!("the index is empty (n={n}, dim={dim})"),
            suggestion: "build the index over a non-empty corpus first".to_string(),
        });
    }
    // -- The pool: evenly strided row sample of the stored vectors. ---------
    let pool_rows = pool_cap.min(n);
    let stride = n / pool_rows; // >= 1; covers [0, n) evenly
    let mut pool_ids: Vec<u32> = Vec::with_capacity(pool_rows);
    let mut pool_flat: Vec<f32> = Vec::with_capacity(pool_rows * dim);
    let mut i = 0usize;
    let mut next_row = 0usize;
    while next_row < n && i < pool_rows {
        pool_ids.push(next_row as u32);
        // Row ids 0..n: with no explicit id map, public id == row index.
        let v = index
            .row_f32_for_id(next_row as u32)
            .expect("pool row must exist: ids 0..n are dense");
        pool_flat.extend_from_slice(&v);
        i += 1;
        next_row = (i * stride).min(n - 1);
        if i == pool_rows {
            break;
        }
    }
    let pool_actual = pool_ids.len();
    if pool_actual < 2 {
        return Err(CalibError::TooFewVectors {
            n: pool_actual,
            min_required: 2,
        });
    }
    let gt_mode = if pool_actual >= n {
        GtMode::FullCorpus
    } else {
        GtMode::Sampled {
            pool_rows: pool_actual,
        }
    };

    // -- Difficulty keys + the stratified query sample. ----------------------
    // Difficulty = squared distance to the pool mean (f64, deterministic).
    let mut mean = vec![0.0f64; dim];
    for row in 0..pool_actual {
        let v = &pool_flat[row * dim..(row + 1) * dim];
        for (m, x) in mean.iter_mut().zip(v.iter()) {
            *m += *x as f64;
        }
    }
    for m in mean.iter_mut() {
        *m /= pool_actual as f64;
    }
    let difficulties: Vec<f64> = (0..pool_actual)
        .map(|row| {
            let v = &pool_flat[row * dim..(row + 1) * dim];
            v.iter()
                .zip(mean.iter())
                .map(|(&x, &m)| {
                    let d = x as f64 - m;
                    d * d
                })
                .sum::<f64>()
        })
        .collect();
    let q_positions = stratified_sample(&difficulties, max_queries.min(pool_actual));

    // -- Ground truth over the pool (once, reused by every point). -----------
    let n_q = q_positions.len();
    let mut q_flat: Vec<f32> = Vec::with_capacity(n_q * dim);
    for &pos in &q_positions {
        q_flat.extend_from_slice(&pool_flat[pos * dim..(pos + 1) * dim]);
    }
    // exact_knn's ids are indices into `pool_flat` (pool-LOCAL rows); the
    // search returns GLOBAL row ids. Translate the GT into global ids so the
    // `gid == id` comparison in measure_point is correct in sample-GT mode
    // too (full-GT mode: pool ids ARE global ids — identity). Before this
    // translation, every corpus larger than the pool cap measured ~zero
    // recall at every grid point (the P5 SIFT1M run caught it: the failure
    // was INFEASIBLE-with-0.0001, never a silent certification).
    let ground_truth: Vec<Vec<(u32, f64)>> = gt::exact_knn(&pool_flat, dim, &q_flat, k)
        .into_iter()
        .map(|gt_q| {
            gt_q.into_iter()
                .map(|(local, d)| (pool_ids[local as usize], d))
                .collect()
        })
        .collect();
    let pool_set: HashSet<u32> = pool_ids.iter().copied().collect();
    // Sample-GT mode searches deeper than k so the pool-filtered top-k is
    // not starved (the sub-population protocol).
    let k_search = match gt_mode {
        GtMode::FullCorpus => k,
        GtMode::Sampled { pool_rows: pr } => {
            let scale = (n / pr).max(1) * 2;
            (k * scale).clamp(k, 4000)
        }
    };
    Ok(Protocol {
        pool_flat,
        pool_ids,
        pool_set,
        q_positions,
        q_flat,
        ground_truth,
        k_search,
        gt_mode,
        k,
    })
}

/// Measure ONE operating point under the protocol: the mean per-query
/// latency (wall clock) and the pooled hits-vs-GT count over the sample.
/// A refused query contributes 0/k — counted, never skipped.
// The point, the protocol, the engine, the shared budget halves, the work
// proxy, and k are all required context; folding them into a struct would be
// churn without information gain (every caller builds them as a set).
#[allow(clippy::too_many_arguments)]
pub fn measure_point(
    protocol: &Protocol,
    index: &IvfIndex,
    retrieval: &RetrievalEngine,
    candidate_top: usize,
    max_scored_vectors: usize,
    point: GridPoint,
    k: usize,
    work: f64,
) -> Measurement {
    let dim = index.dim;
    let budget = crate::core::types::PathBudget {
        nprobe: point.nprobe,
        candidate_top,
        rerank_top: point.rerank,
        max_scored_vectors,
        time_budget_us: 0,
    };
    let n_q = protocol.q_positions.len();
    let mut successes = 0usize;
    let t0 = Instant::now();
    for (qi, _qpos) in protocol.q_positions.iter().enumerate() {
        let q = &protocol.q_flat[qi * dim..(qi + 1) * dim];
        let Ok((hits, _)) = retrieval.search(
            index,
            q,
            protocol.k_search,
            &budget,
            ExecutionPath::Balanced,
        ) else {
            continue; // a refused query contributes 0/k — counted, not skipped
        };
        // Sub-population protocol: the first `k` pool ids in distance order
        // are the ANN's top-k of the sample; count the GT hits among them.
        let mut pool_hits = 0usize;
        let mut found = 0usize;
        for &(id, _d) in hits.iter() {
            if protocol.pool_set.contains(&id) {
                pool_hits += 1;
                if protocol.ground_truth[qi].iter().any(|&(gid, _)| gid == id) {
                    found += 1;
                }
                if pool_hits >= k {
                    break;
                }
            }
        }
        successes += found;
    }
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0 / n_q as f64;
    Measurement {
        point,
        successes,
        trials: n_q * k,
        latency_ms,
        work,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::RerankPrecision;

    fn corpus(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        let mut v = Vec::with_capacity(n * d);
        for _ in 0..n * d {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            v.push(((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5);
        }
        v
    }

    /// REGRESSION (P5, found by the real SIFT1M board): in sample-GT mode
    /// (corpus > pool cap) the exact_knn ids are pool-LOCAL row indices and
    /// the search returns GLOBAL row ids. Before the global-id translation
    /// in build_protocol, every point on such a corpus measured ~zero
    /// recall — the sweep then refused INFEASIBLE (loudly, by design) on a
    /// perfectly calibratable board. Two invariants pin the fix:
    /// 1. every GT id in a sampled protocol is a GLOBAL id inside the pool,
    /// 2. a sampled-mode calibration of a corpus larger than the pool cap
    ///    certifies a sane recall (the translate-back makes the measured
    ///    recall match the pool's true top-k overlap).
    #[test]
    fn sampled_gt_mode_uses_global_ids_end_to_end() {
        // n=60k over a 20k pool: stride 3, so pool-global ids are {0,3,6,…}
        // — a pool-local GT id set would visibly NOT be a subset of it.
        let d = 16;
        let n = 60_000;
        let pool_cap = 20_000;
        let mut s = 7u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5
        };
        let mut base = vec![0f32; n * d];
        for c in 0..200 {
            let center: Vec<f32> = (0..d).map(|_| next() * 4.0).collect();
            for row in 0..n / 200 {
                let idx = c * (n / 200) + row;
                for dd in 0..d {
                    base[idx * d + dd] = center[dd] + next() * 0.2;
                }
            }
        }
        let cfg = L2Config::from_shape(n, d);
        let index = IvfIndex::build(&base, d, &cfg, RerankPrecision::F16).expect("build");
        let protocol = build_protocol(&index, 64, 10, pool_cap).expect("protocol");
        assert!(
            matches!(protocol.gt_mode, GtMode::Sampled { .. }),
            "the fixture must exercise sample-GT mode: {:?}",
            protocol.gt_mode
        );
        for (qi, gt_q) in protocol.ground_truth.iter().enumerate() {
            assert_eq!(gt_q.len(), 10, "gt k");
            for (gid, _) in gt_q {
                assert!(
                    protocol.pool_set.contains(gid),
                    "GT id {gid} (query {qi}) is not a global pool id — the sample-GT id space regressed"
                );
            }
        }
        // End-to-end: the sweep must now measure REAL recall on this corpus.
        let mut config = cfg.clone();
        let spec = CalibrationSpec {
            floor: 0.90,
            k: 10,
            max_queries: 64,
            pool_cap,
            ..CalibrationSpec::default()
        };
        let report = run_calibration(&index, &mut config, &spec).expect("sampled calibration");
        assert!(
            report.recall_point >= 0.90,
            "sampled-mode recall collapsed again: point {:.4} lb {:.4}",
            report.recall_point,
            report.recall_lb
        );
        assert!(report.recall_lb >= 0.90, "{report:?}");
    }

    /// End-to-end: build a small clustered index, calibrate to an attainable
    /// floor, and assert the chosen point is feasible + the config was
    /// written back.
    #[test]
    fn calibrates_a_small_index_end_to_end() {
        let d = 32;
        let n = 4000;
        // Clustered corpus: 40 clusters, real ANN structure.
        let mut s = 42u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5
        };
        let mut base = vec![0f32; n * d];
        for c in 0..40 {
            let center: Vec<f32> = (0..d).map(|_| next() * 3.0).collect();
            for row in 0..n / 40 {
                let idx = c * (n / 40) + row;
                for dd in 0..d {
                    base[idx * d + dd] = center[dd] + next() * 0.2;
                }
            }
        }
        let cfg = L2Config::from_shape(n, d);
        let index = IvfIndex::build(&base, d, &cfg, RerankPrecision::F32).expect("clustered build");
        let mut config = cfg.clone();
        let spec = CalibrationSpec {
            floor: 0.90, // attainable at this scale
            k: 10,
            max_queries: 60,
            ..CalibrationSpec::default()
        };
        // 60 queries < min_n(0.90)=35? 60 >= 35 — passes the gate.
        let report = run_calibration(&index, &mut config, &spec).expect("feasible calibration");
        assert!(
            report.recall_lb >= 0.90,
            "chosen point must certify: {report:?}"
        );
        assert!(config.paths.balanced_nprobe >= 1);
        assert!(config.paths.balanced_rerank >= 10);
        assert_eq!(report.corpus_n, n);
        assert_eq!(report.dim, d);
        assert!(report.grid_total >= report.measured_total);
        assert_eq!(report.gt_mode, GtMode::FullCorpus);
    }

    /// The sample gate: a floor whose min_n exceeds the available queries
    /// refuses with TooFewVectors — never a thin-sample certification.
    #[test]
    fn thin_samples_are_refused() {
        let d = 16;
        let n = 2000;
        let cfg = L2Config::from_shape(n, d);
        let index =
            IvfIndex::build(&corpus(n, d, 9), d, &cfg, RerankPrecision::F32).expect("build");
        let mut config = cfg.clone();
        let spec = CalibrationSpec {
            floor: 0.99, // min_n = 381 > 512-cap? no — but max_queries 100 < 381
            k: 10,
            max_queries: 100,
            ..CalibrationSpec::default()
        };
        let err = run_calibration(&index, &mut config, &spec).expect_err("thin sample");
        match err {
            CalibError::TooFewVectors { n, min_required } => {
                assert_eq!(n, 100);
                assert_eq!(min_required, 381);
            }
            other => panic!("expected TooFewVectors, got {other:?}"),
        }
    }

    /// An unmeetable spec is a hard Infeasible with diagnosis + suggestion
    /// (floor passes the sample gate; the latency budget cannot be met —
    /// the sweep runs EXHAUSTIVELY before refusing).
    #[test]
    fn unreachable_specs_are_hard_infeasible() {
        let d = 16;
        let n = 2000;
        let cfg = L2Config::from_shape(n, d);
        let index =
            IvfIndex::build(&corpus(n, d, 11), d, &cfg, RerankPrecision::F32).expect("build");
        let mut config = cfg.clone();
        let spec = CalibrationSpec {
            floor: 0.99, // min_n = 381 <= 400: the gate passes
            k: 10,
            max_queries: 400,
            budget_ms: 1e-6, // ...but no real point is this fast
            ..CalibrationSpec::default()
        };
        let err = run_calibration(&index, &mut config, &spec).expect_err("impossible budget");
        match &err {
            CalibError::Infeasible {
                diagnosis,
                suggestion,
            } => {
                assert!(
                    diagnosis.contains("recall_lb") || diagnosis.contains("nprobe"),
                    "{diagnosis}"
                );
                assert!(!suggestion.is_empty());
            }
            other => panic!("expected Infeasible, got {other:?}"),
        }
        // The refusal left the config untouched (no silent write-back).
        assert_eq!(config.paths.balanced_nprobe, cfg.paths.balanced_nprobe);
    }
}
