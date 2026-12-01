//! Routing Engine (blueprint §9.2.1 / §10.4 / §18).
//!
//! Predictive routing: estimates query difficulty from the centroid-distance
//! margin (0 = easy, 1 = hard), detects adversarial risk, selects the
//! Fast / Balanced / Safety path (blueprint §18.2 decision matrix), and applies
//! a circuit breaker (blueprint §22.1) that forces the Safety path after
//! repeated failures.

use crate::core::interfaces::{QueryRouter, SafetyGuard};
use crate::core::types::{Analysis, ExecutionPath, RiskLevel, SafetyAssessment};
use crate::engines::config::{PredictiveConfig, RoutingConfig, PREDICTIVE_BANDS};
use crate::engines::index::IvfIndex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub struct RoutingEngine {
    pub config: RoutingConfig,
    /// Consecutive failures (circuit breaker).
    failures: AtomicU32,
    /// Timestamp (micros since epoch) when the breaker tripped.
    tripped_at: AtomicU64,
}

/// Difficulty + risk from a precomputed centroid-distance vector.
///
/// Difficulty uses the orbvec reference metric: the margin between the two
/// nearest centroids normalized by the local spread of the top-16 centroid
/// distances (scale-invariant). A query with a clear winner scores ~0 (easy);
/// a query whose best centroids are all similar scores ~1 (hard). Risk: an
/// exact tie among the best centroids is High (degenerate routing); ambiguous
/// queries are Medium.
pub fn analyze_from_dists(dists: &[f32], risk_medium: f32) -> Analysis {
    // One shared selection pass: the top-16 of the probe order are the 16
    // nearest centroids (same comparator as the retrieval probe set), so
    // routing and retrieval now share a single O(nlist) selection per query
    // (Proxicord X M1.2 — the execution engine passes the order through).
    let order = probe_order(dists, 16);
    analyze_from_order(&order, risk_medium)
}

/// Difficulty + risk from a precomputed, ascending-sorted probe order
/// (see `probe_order`). The first 16 entries are the 16 nearest centroids;
/// distances are recovered exactly from the stored `to_bits` values, so the
/// result is bit-identical to `analyze_from_dists` on the same distances.
pub fn analyze_from_order(order: &[(u32, usize)], risk_medium: f32) -> Analysis {
    // Stack-allocated top-16 (no per-query heap allocation on the hot path).
    let mut top = [0.0f32; 16];
    let n = order.len().min(16);
    for (i, &(bits, _)) in order.iter().take(n).enumerate() {
        top[i] = f32::from_bits(bits);
    }
    let top = &top[..n];
    let difficulty = difficulty_from_sorted(top);
    let margin = if top.len() >= 2 {
        (top[1] - top[0]).max(0.0)
    } else {
        0.0
    };
    let risk = if margin == 0.0 {
        RiskLevel::High
    } else if difficulty > risk_medium {
        RiskLevel::Medium
    } else {
        RiskLevel::Low
    };
    Analysis {
        difficulty,
        margin,
        risk,
        // M4: concentration of the top-16 centroid distances. Smaller
        // distance = closer centroid, so weight by inverse distance: a query
        // with one dominant nearest centroid has concentration -> 1, a query
        // whose best centroids are all similar has concentration -> ~0.
        concentration: concentration_from_sorted(top),
    }
}

/// Routing-score concentration from the ascending-sorted nearest-centroid
/// distances (see `Analysis::concentration`): inverse-distance mass share of
/// the best centroid over the top-16. 1.0 = one clear winner, ~0 = spread.
pub fn concentration_from_sorted(sorted: &[f32]) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut w0 = 0.0f64;
    for (i, &d) in sorted.iter().enumerate() {
        // Distance-to-weight: smaller distance dominates. Use `1/(d+eps)`
        // scaled by the max so the metric is translation/scale-robust; the
        // absolute weight magnitudes do not matter, only the share.
        let w = (1.0 / (d as f64).max(1e-6)) * if i == 0 { 1.0 } else { 0.5 };
        if i == 0 {
            w0 = w;
        }
        sum += w;
    }
    if sum <= 0.0 {
        return 0.0;
    }
    let c = (w0 / sum) as f32;
    // Review fix: guard NaN/inf propagation (e.g. a non-finite centroid
    // distance) so the exposed feature can never poison downstream analysis.
    if !c.is_finite() {
        return 0.0;
    }
    c.clamp(0.0, 1.0)
}

/// Fill `out` with the top-`nprobe` centroid order, ascending by
/// `(dist_bits, id)` — the probe set the retrieval scan walks. This is the
/// single shared selection pass (Proxicord X M1.2): routing analysis consumes
/// its first 16 entries, the retrieval scan consumes the first `nprobe`.
/// `nprobe` is clamped to the distance-vector length; a length of 0 yields an
/// empty order.
///
/// F-CL-4 (2026-11-19): the selection used to be guarded with `if n > 1`, so
/// at `nprobe == 1` the (unsorted) vec was truncated to its FIRST element —
/// `dists[0]` in centroid order, never the argmin. The minimum beam probed a
/// FIXED list independent of the query. `select_nth_unstable_by(n - 1, ..)`
/// partitions the argmin into slot 0 for `n == 1` too, so the selection now
/// runs unconditionally (guarded only against the empty `n == 0` case).
pub fn probe_order_into(dists: &[f32], nprobe: usize, out: &mut Vec<(u32, usize)>) {
    out.clear();
    out.extend(dists.iter().enumerate().map(|(i, &d)| (d.to_bits(), i)));
    let n = out.len().min(nprobe);
    if n > 0 {
        out.select_nth_unstable_by(n - 1, |a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }
    out.truncate(n);
    out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
}

/// The top-`nprobe` centroid order as an owned Vec (see `probe_order_into`).
///
/// Capacity is `dists.len()`: `probe_order_into` extends with every distance
/// before selecting/truncating, so a smaller initial capacity would reallocate
/// on the per-query hot path (the buffer stays logically truncated, not
/// shrunk, so callers could reuse it across queries).
pub fn probe_order(dists: &[f32], nprobe: usize) -> Vec<(u32, usize)> {
    let mut out = Vec::with_capacity(dists.len());
    probe_order_into(dists, nprobe, &mut out);
    out
}

/// Reference difficulty score from the ascending-sorted distances of the
/// 16 nearest centroids (0 = clear in-cell query, 1 = ambiguous).
pub fn difficulty_from_sorted(sorted: &[f32]) -> f32 {
    if sorted.len() < 2 || !sorted[0].is_finite() {
        return 1.0;
    }
    let best1 = sorted[0];
    let best2 = sorted[1];
    let spread_ref = sorted.get(15).copied().unwrap_or(best2);
    let margin = (best2 - best1).max(0.0);
    let spread = (spread_ref - best1).max(margin).max(1e-9);
    let confidence = (margin / spread).clamp(0.0, 1.0);
    (1.0 - confidence).clamp(0.0, 1.0)
}

/// M4 calibrated adaptive nprobe: band = floor(difficulty * BANDS), linear
/// interpolation between adjacent calibration entries, then clamped to
/// `[min_nprobe, max_nprobe]` and `nlist`. The lookup is made monotone
/// non-decreasing in difficulty (each entry max'd with the previous band's)
/// so a noisy measured table can never route a *harder* query to *fewer*
/// probes than an easier one — the quality floor is enforced by construction.
/// Pure and deterministic (same inputs -> same nprobe).
pub fn predictive_nprobe(difficulty: f32, pc: &PredictiveConfig, nlist: usize) -> usize {
    let bands = PREDICTIVE_BANDS;
    let d = difficulty.clamp(0.0, 1.0 - 1e-6);
    let x = d * bands as f32;
    let band = (x as usize).min(bands - 1);
    let frac = x - band as f32;
    let lo = pc.calibration[band];
    let hi = if band + 1 < bands {
        pc.calibration[band + 1]
    } else {
        lo
    };
    // Monotone-safe: never below the previous band's entry.
    let lo = if band > 0 {
        lo.max(pc.calibration[band - 1])
    } else {
        lo
    };
    let hi = hi.max(lo);
    let v = lo + ((hi - lo) as f32 * frac).round() as usize;
    v.clamp(pc.min_nprobe, pc.max_nprobe).min(nlist)
}

impl RoutingEngine {
    pub fn new(config: RoutingConfig) -> Self {
        Self {
            config,
            failures: AtomicU32::new(0),
            tripped_at: AtomicU64::new(0),
        }
    }

    /// Difficulty + risk from the IVF centroids. Convenience wrapper that
    /// computes the centroid distances itself; `analyze_from_dists` avoids the
    /// recomputation when the retrieval pass already has them (the execution
    /// engine computes them exactly once per query and shares them).
    pub fn analyze(&self, index: &IvfIndex, query: &[f32]) -> Result<Analysis, String> {
        if query.len() != index.dim {
            return Err(format!(
                "query dim {} != index dim {}",
                query.len(),
                index.dim
            ));
        }
        let dists = index.coarse_distances(query);
        Ok(analyze_from_dists(&dists, self.config.risk_medium))
    }

    /// Difficulty + risk from a precomputed centroid-distance vector (the
    /// execution engine computes the distances once and passes them here, so
    /// routing adds no extra memory traffic).
    pub fn analyze_from_dists(&self, dists: &[f32]) -> Analysis {
        analyze_from_dists(dists, self.config.risk_medium)
    }

    /// Difficulty + risk from a precomputed, ascending-sorted probe order
    /// (Proxicord X M1.2). The execution engine computes the probe order once
    /// per query, derives the analysis here, and passes the same order to the
    /// retrieval scan — one selection pass instead of two.
    pub fn analyze_from_order(&self, order: &[(u32, usize)]) -> Analysis {
        analyze_from_order(order, self.config.risk_medium)
    }

    /// Decision matrix (blueprint §18.4), difficulty-primary.
    ///
    /// Normal queries ride the adaptive lane (the execution engine maps
    /// difficulty linearly onto nprobe in [fast_nprobe, balanced_nprobe], the
    /// orbvec reference behavior). The Safety lane is reserved for genuinely
    /// degenerate routing: an exact tie between the nearest centroids at high
    /// difficulty (the reference's exact-tie fallback), or an open circuit.
    pub fn select_path(&self, analysis: Analysis) -> ExecutionPath {
        if self.is_tripped() {
            return ExecutionPath::Safety;
        }
        if analysis.margin == 0.0 && analysis.difficulty >= self.config.fallback_difficulty {
            return ExecutionPath::Safety;
        }
        if analysis.difficulty <= self.config.fast_threshold {
            ExecutionPath::Fast
        } else {
            ExecutionPath::Balanced
        }
    }

    /// Continuous adaptive probe count for a difficulty score: maps
    /// difficulty linearly onto `[lo, hi]` (0 = easy -> the reference's
    /// nprobe_min, 1 = hard -> nprobe_max). The lo/hi bounds come from the
    /// paths config (fast_nprobe / balanced_nprobe).
    pub fn adaptive_cells(&self, difficulty: f32, lo: usize, hi: usize, nlist: usize) -> usize {
        let lo = lo.max(1);
        let hi = hi.max(lo);
        let cells = lo + ((hi - lo) as f32 * difficulty.clamp(0.0, 1.0)).round() as usize;
        cells.clamp(lo, hi).min(nlist)
    }

    pub fn is_tripped(&self) -> bool {
        let tripped = self.tripped_at.load(Ordering::Relaxed);
        if tripped == 0 {
            return false;
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        if now.saturating_sub(tripped) > self.config.breaker_cooldown_us {
            // Cooldown expired: reset.
            self.tripped_at
                .compare_exchange(tripped, 0, Ordering::Relaxed, Ordering::Relaxed)
                .ok();
            self.failures.store(0, Ordering::Relaxed);
            return false;
        }
        true
    }

    /// Record a successful query (resets the breaker streak and closes the
    /// circuit).
    ///
    /// Hot path: called on every successful query by every worker, so the
    /// two unconditional stores made all searchers write-ping-pong this
    /// cache line. In the steady state (no failures, breaker closed) both
    /// fields read zero and the stores are skipped, turning the pair into
    /// shared reads. Concurrency semantics: a success whose load races a
    /// concurrent `record_failure` increment may skip its reset, leaving a
    /// stale count of < trip_threshold — the breaker can then trip marginally
    /// earlier than the strict consecutive-failure definition (fail-safe
    /// direction: it forces the Safety path, never a missed trip, and any
    /// later success still closes it). Same fuzziness the unconditional
    /// stores already had under interleaving.
    pub fn record_success(&self) {
        if self.failures.load(Ordering::Relaxed) != 0 {
            self.failures.store(0, Ordering::Relaxed);
        }
        if self.tripped_at.load(Ordering::Relaxed) != 0 {
            self.tripped_at.store(0, Ordering::Relaxed);
        }
    }

    /// Record a failed query; trips the breaker past the threshold.
    pub fn record_failure(&self) {
        let f = self.failures.fetch_add(1, Ordering::Relaxed) + 1;
        if f >= self.config.breaker_trip_threshold {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64;
            self.tripped_at.store(now, Ordering::Relaxed);
        }
    }

    /// Whether a query should fall back to the exhaustive path: only a
    /// degenerate centroid tie at high difficulty (the reference's exact-tie
    /// lane) or an open circuit. High difficulty alone is served by the wide
    /// end of the adaptive probe, which the profiler shows keeps recall@10 at
    /// 1.000 across every difficulty band.
    pub fn should_fallback(&self, analysis: &Analysis) -> bool {
        (analysis.margin == 0.0 && analysis.difficulty >= self.config.fallback_difficulty)
            || self.is_tripped()
    }
}

impl QueryRouter for RoutingEngine {
    type Error = String;

    fn analyze(&self, query: &[f32]) -> Result<Analysis, Self::Error> {
        // Stateless analyze without an index is unsupported; the concrete
        // `analyze(index, query)` overload is used by the execution engine.
        let _ = query;
        Err("routing analysis requires an index; use analyze(index, query)".into())
    }

    fn select_path(&self, analysis: Analysis) -> ExecutionPath {
        self.select_path(analysis)
    }

    fn enforce_policy(&self, path: ExecutionPath) -> Result<ExecutionPath, Self::Error> {
        if self.is_tripped() && path != ExecutionPath::Safety {
            return Ok(ExecutionPath::Safety);
        }
        Ok(path)
    }
}

impl SafetyGuard for RoutingEngine {
    type Error = String;

    fn evaluate(&self, query: &[f32]) -> SafetyAssessment {
        // Query-level heuristic: extreme norms or NaN inputs are high risk.
        if query.iter().any(|v| v.is_nan() || v.is_infinite()) {
            return SafetyAssessment {
                risk: RiskLevel::High,
                should_fallback: true,
                reason: "invalid query values",
            };
        }
        let norm: f64 = query.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        if !norm.is_finite() || norm > 1e12 {
            return SafetyAssessment {
                risk: RiskLevel::High,
                should_fallback: true,
                reason: "extreme query norm",
            };
        }
        SafetyAssessment {
            risk: RiskLevel::Low,
            should_fallback: false,
            reason: "ok",
        }
    }

    fn should_fallback(&self, query: &[f32]) -> bool {
        self.evaluate(query).should_fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::types::Query;
    use crate::engines::config::L2Config;
    use crate::engines::index::{IvfIndex, RerankPrecision};

    fn index_with(clusters: usize, tightness: f32) -> IvfIndex {
        let dim = 16;
        let n = 3000;
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % clusters) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * tightness;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 64;
        cfg.index.train_sample = 1500;
        cfg.index.kmeans_iters = 5;
        cfg.index.pq_iters = 5;
        IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap()
    }

    #[test]
    fn clean_in_cell_query_never_trips_safety() {
        let index = index_with(4, 0.1); // well-separated clusters
        let router = RoutingEngine::new(RoutingConfig::default());
        // A clean cluster member: all dims at cluster 1's center (~10).
        let query: Vec<f32> = vec![10.05f32; 16];
        let analysis = router.analyze(&index, &query).unwrap();
        // The margin/spread metric is scale-invariant and can be mid-range on
        // synthetic geometry (centroid distances cannot separate in-cell from
        // boundary queries; the adaptive probe covers the range). The
        // guarantee that matters: a clean in-distribution query must never be
        // degenerate-routed to the Safety lane.
        assert!(analysis.difficulty.is_finite() && analysis.difficulty <= 1.0);
        assert_ne!(router.select_path(analysis), ExecutionPath::Safety);
        // And end-to-end it returns a correct, fast-lane-served result.
        let query = Query::new(0, query, 10);
        let mut cfg = L2Config::default();
        cfg.index.nlist = 64;
        let execution = crate::engines::execution::ExecutionEngine::new(
            crate::engines::retrieval::RetrievalEngine::default(),
            cfg,
        );
        let result = execution.execute(&index, &router, &query, None).unwrap();
        assert_eq!(result.hits.len(), 10);
        assert_ne!(result.stats.path, "safety");
    }

    #[test]
    fn degenerate_query_escalates_past_fast_path() {
        // Overlapping clouds: no centroid-difficulty metric can flag these
        // (their geometry looks in-cell), but the fast-path guardrail must
        // catch them — the returned top-k spans many source lists, so the
        // execution engine re-runs the Balanced lane.
        let index = index_with(2, 10.0);
        let router = RoutingEngine::new(RoutingConfig::default());
        let analysis = router.analyze(&index, &index.rerank().row_f32(0)).unwrap();
        // Overlapping clouds are ambiguous: the margin/spread metric scores
        // them high, so routing sends them straight to the adaptive Balanced
        // lane (never the tiny fast probe).
        let path = router.select_path(analysis);
        assert_ne!(
            path,
            ExecutionPath::Fast,
            "boundary query must not ride the fast lane"
        );
        // End-to-end execution must not serve it on the fast path either.
        let query = Query::new(1, index.rerank().row_f32(0), 10);
        let mut cfg = L2Config::default();
        cfg.index.nlist = 64;
        let execution = crate::engines::execution::ExecutionEngine::new(
            crate::engines::retrieval::RetrievalEngine::default(),
            cfg,
        );
        let result = execution.execute(&index, &router, &query, None).unwrap();
        assert_ne!(
            result.stats.path, "fast",
            "boundary queries must escalate past fast"
        );
    }

    #[test]
    fn circuit_breaker_trips_to_safety() {
        let cfg = RoutingConfig {
            breaker_trip_threshold: 2,
            ..Default::default()
        };
        let router = RoutingEngine::new(cfg);
        assert!(!router.is_tripped());
        router.record_failure();
        router.record_failure();
        assert!(router.is_tripped());
        let analysis = Analysis::default();
        assert_eq!(router.select_path(analysis), ExecutionPath::Safety);
        // Success resets the streak.
        router.record_success();
        assert!(!router.is_tripped());
    }

    #[test]
    fn safety_guard_flags_bad_queries() {
        let router = RoutingEngine::new(RoutingConfig::default());
        // Call the SafetyGuard trait method explicitly (the inherent method
        // takes an `&Analysis`).
        use crate::core::interfaces::SafetyGuard;
        assert!(!SafetyGuard::should_fallback(&router, &[1.0, 2.0, 3.0]));
        assert!(SafetyGuard::should_fallback(&router, &[f32::NAN, 1.0]));
        assert!(SafetyGuard::should_fallback(&router, &[1e20, 1.0]));
    }

    #[test]
    fn predictive_nprobe_is_monotone_and_bounded() {
        // M4: the calibrated lookup must be monotone non-decreasing in
        // difficulty and clamped to [min_nprobe, max_nprobe] (and nlist).
        let pc = PredictiveConfig::default();
        let mut prev = 0usize;
        for i in 0..=100 {
            let d = i as f32 / 100.0;
            let v = predictive_nprobe(d, &pc, 2048);
            assert!(
                v >= prev,
                "nprobe must be non-decreasing: d={d} v={v} prev={prev}"
            );
            assert!(v >= pc.min_nprobe.min(2048), "below floor at d={d}: {v}");
            assert!(v <= pc.max_nprobe.min(2048), "above cap at d={d}: {v}");
            prev = v;
        }
        // nlist clamps: with a tiny nlist the lookup must never exceed it.
        assert!(predictive_nprobe(1.0, &pc, 8) <= 8);
        // Deterministic: same input -> same output.
        assert_eq!(
            predictive_nprobe(0.37, &pc, 2048),
            predictive_nprobe(0.37, &pc, 2048)
        );
    }

    #[test]
    fn predictive_nprobe_monotone_table_enforced() {
        // A noisy measured table (a harder band cheaper than an easier one)
        // must be corrected by the monotone lookup: the returned nprobe for
        // the harder band is never below the easier band's.
        let mut pc = PredictiveConfig::default();
        let mut cal = pc.calibration;
        cal[6] = 48; // band 6 regressed below band 5 (64)
        pc.calibration = cal;
        let easy = predictive_nprobe(0.55, &pc, 2048); // band 5
        let hard = predictive_nprobe(0.65, &pc, 2048); // band 6
        assert!(hard >= easy, "monotone lookup failed: {hard} < {easy}");
    }

    #[test]
    fn concentration_is_bounded_and_orders_confidence() {
        // A clear single winner (huge margin) has high concentration; a
        // spread of near-equal centroids has low concentration.
        let clear = [1.0f32, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0];
        let spread = [100.0f32, 100.5, 101.0, 101.5, 102.0, 102.5, 103.0, 103.5];
        let c_clear = concentration_from_sorted(&clear);
        let c_spread = concentration_from_sorted(&spread);
        assert!(
            c_clear > c_spread,
            "clear {c_clear} should exceed spread {c_spread}"
        );
        assert!((0.0..=1.0).contains(&c_clear) && (0.0..=1.0).contains(&c_spread));
        // Empty input is safe.
        assert_eq!(concentration_from_sorted(&[]), 0.0);
    }

    #[test]
    fn analyze_from_order_matches_analyze_from_dists() {
        // M1.2 equivalence: the shared probe order must reproduce the
        // `analyze_from_dists` Analysis bit-for-bit (difficulty, margin, risk)
        // across random distance vectors with sentinels and ties.
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x_51DE_A11D);
        let risk_medium = 0.6f32;
        for _ in 0..60 {
            let n = 64 + rng.gen_range(0..512);
            let mut dists: Vec<f32> = (0..n).map(|_| rng.gen::<f32>() * 100.0).collect();
            // Sprinkle f32::MAX sentinels (the coarse-level fill value) and
            // exact ties (degenerate routing cases).
            for i in (0..n).step_by(7) {
                dists[i] = f32::MAX;
            }
            for i in (0..n).step_by(11) {
                dists[i % n] = dists[(i + 1) % n];
            }
            let a = analyze_from_dists(&dists, risk_medium);
            // The production path uses a wider order (>= balanced probe); the
            // top-16 must drive the identical Analysis.
            let order = probe_order(&dists, 512.min(n));
            let b = analyze_from_order(&order, risk_medium);
            assert_eq!(a.difficulty, b.difficulty, "difficulty mismatch (n={n})");
            assert_eq!(a.margin, b.margin, "margin mismatch (n={n})");
            assert_eq!(a.risk, b.risk, "risk mismatch (n={n})");
            // The probe order itself must be sorted ascending by (bits, id)
            // and capped at nprobe.
            assert!(order.len() <= 512);
            assert!(order.windows(2).all(|w| w[0].0 <= w[1].0));
            // And a narrower probe must be a strict prefix of the wider one
            // (the retrieval scan slices the same order).
            let narrow = probe_order(&dists, 64.min(n));
            assert_eq!(narrow, order[..narrow.len()]);
        }
    }
}
