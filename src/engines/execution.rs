//! Execution Engine (blueprint §10.8 / §11.1 / §31).
//!
//! Coordinates the query lifecycle: receipt -> routing -> retrieval pipeline
//! -> safety guard -> results (blueprint §12.1). Implements "fail open"
//! (blueprint §4.3): when in doubt, run the exhaustive path. Predictable
//! degradation (blueprint §4.5): on timeout, returns the best candidates
//! gathered so far.

use crate::core::types::{ExecutionPath, PathBudget, Query, SearchResult, SearchStats};
use crate::engines::config::L2Config;
use crate::engines::index::IvfIndex;
use crate::engines::retrieval::{ensure_query_finite, RetrievalEngine};
use crate::engines::routing::RoutingEngine;
use crate::pipeline::lane_guard::{LaneGuard, QueryClass};

/// Per-query fused-search outcome: ranked hits + work accounting.
type RankedOutcome = (Vec<(u32, f32)>, crate::core::types::SearchStats);

/// Optional hard query budget used by the pitch fail-open safety net. Zero
/// preserves the historical unlimited behavior exactly. Public so Runtime
/// Policies can quote the resolved cap in the governance snapshot (RA-008:
/// `RuntimePolicies::time_budget_us` used to sit at 0 forever).
static QUERY_TIME_CAP_US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

pub fn query_time_cap_us() -> u64 {
    *QUERY_TIME_CAP_US.get_or_init(|| {
        std::env::var("L2_QUERY_TIME_CAP_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
    })
}

pub struct ExecutionEngine {
    pub retrieval: RetrievalEngine,
    pub config: L2Config,
}

impl ExecutionEngine {
    pub fn new(retrieval: RetrievalEngine, config: L2Config) -> Self {
        // Two-tier PQ (v5): the query lanes read their tuning from the
        // retrieval engine; copy the build config's values here so every
        // constructor site (benchmark gate, CLI, harness) honors
        // `quant.two_tier_*` without touching the public API surface.
        let mut retrieval = retrieval;
        retrieval.set_two_tier_tuning(&config.quant);
        Self { retrieval, config }
    }

    /// Execute one query end-to-end.
    ///
    /// `path_override` bypasses the router (used by tests and direct API calls).
    pub fn execute(
        &self,
        index: &IvfIndex,
        routing: &RoutingEngine,
        query: &Query,
        path_override: Option<ExecutionPath>,
    ) -> Result<SearchResult, String> {
        let t0 = std::time::Instant::now();

        // 0a. Dimension gate FIRST (2026-10-16 audit, L2-003): every lane
        //     below — the step-0 brute-force path, the safety fallback, the
        //     coarse pass and the exact rerank — indexes `query[d]` for
        //     `d in 0..dim`, so a mismatched query must be rejected here, not
        //     after the first lane that happens to run. A short query
        //     previously panicked (release-mode slice OOB) instead of erroring.
        if query.vector.len() != index.dim {
            return Err(format!(
                "query dim {} != index dim {}",
                query.vector.len(),
                index.dim
            ));
        }

        // 0b. Non-finite query gate (F-PX-3 closure, re-review RA-001): a
        //     NaN/±Inf query must be REFUSED BY NAME here, before the small-
        //     dataset brute-force path (step 0) and before the LaneGuard
        //     classifies — the guard fails an unsafe query OPEN to the exact
        //     lane (`run_exact`), which scores the rerank store directly and
        //     never reaches a guarded retrieval entry. Through this funnel a
        //     poisoned query previously returned a fabricated Ok with inf/NaN
        //     distances. Same refusal vocabulary as the direct API
        //     (`RetrievalError::NonFiniteQuery`'s message).
        if let Err(e) = ensure_query_finite(&query.vector) {
            return Err(e.to_string());
        }

        // 0. Small-dataset brute-force: for ≤1000 vectors, skip the entire
        //    IVF-PQ pipeline (coarse routing, PQ scan, predictive escalation,
        //    exact rerank) and go straight to exact search. This gives:
        //    • Perfect recall (1.000) — no quantization loss, critical for
        //      text embeddings where PQ approximation destroys recall;
        //    • Sub-millisecond latency — the rerank store is ≤8 MB at
        //      1000×768×f16, a single sequential pass that fits in L2 cache;
        //    • Zero routing/predictive overhead — the dominant per-query
        //      cost on small indexes is the coarse-distance pass + LUT build,
        //      not the scan.
        //    The threshold is chosen conservatively: at n=1000 the rerank
        //    pass costs ~0.1 ms (f16, AVX2) and the IVF-PQ fast path costs
        //    ~0.3–0.5 ms (coarse + LUT + scan + pipeline), so brute-force
        //    wins on both recall and latency. Larger thresholds shift the
        //    crossover; 1000 is a safe production default.
        if index.n <= 1000 {
            let mut result = self.run_exact(index, query)?;
            result.stats.path = "bruteforce_small".to_string();
            result.stats.total_us = t0.elapsed().as_micros() as u64;
            return Ok(result);
        }

        // 1. Lane Guard classification (execution protection, audit contract):
        //    the cheap query-level checks — dimension gate above, NaN/inf/
        //    extreme-norm evaluation here — consulted through ONE guard API.
        //    Same signals as the pre-refactor inline safety guard; unsafe
        //    queries fail open to the exact lane.
        let guard = LaneGuard::new(routing, &self.config);
        if guard.classify(true, &query.vector) == QueryClass::UnsafeQuery {
            guard.record_failure();
            let mut result = self.run_exact(index, query)?;
            result.stats.fallback_used = true;
            result.stats.path = "safety".to_string();
            result.stats.total_us = t0.elapsed().as_micros() as u64;
            return Ok(result);
        }

        // 2. Routing analysis. The centroid-distance pass over the IVF
        //    centroids is the dominant per-query memory read (~2 MB at nlist
        //    4096), so it is computed exactly once per query and shared with
        //    the retrieval pass below (and with the guardrail re-run).
        if query.vector.len() != index.dim {
            return Err(format!(
                "query dim {} != index dim {}",
                query.vector.len(),
                index.dim
            ));
        }
        // 2b/2c/2d. One shared probe-order selection. Two-level (hierarchical)
        //    routing when enabled and the hierarchy can form: score `nsuper`
        //    super-centroids and exact-rescore only the member centroids of
        //    the nearest supers (a few hundred KB read, and probing
        //    concentrates on spatially coherent lists). Otherwise the flat
        //    coarse pass — scan the 8-bit centroid codes (tens of KB) and
        //    exact-score only the top `COARSE_KEEP` centroids — which is
        //    byte-for-byte the pre-rollout behavior. Both produce the same
        //    ascending `(dist_bits, list_id)` format, so routing analysis and
        //    every retrieval pass slice it identically, and the max probe any
        //    path can request (safety 512 == COARSE_KEEP) is selected once.
        let max_probe = self
            .config
            .paths
            .safety_nprobe
            .max(self.config.paths.balanced_nprobe)
            .min(crate::engines::index::COARSE_KEEP)
            .min(index.nlist)
            .max(1);
        let t_route = std::time::Instant::now();
        let order = if self.config.routing.hierarchical {
            match index.hier_probe_order(
                &query.vector,
                max_probe,
                self.config.routing.hier_nsuper,
                self.config.routing.hier_iters,
            ) {
                Some(o) => o,
                None => {
                    let dists = index.coarse_distances(&query.vector);
                    crate::engines::routing::probe_order(&dists, max_probe)
                }
            }
        } else {
            let dists = index.coarse_distances(&query.vector);
            crate::engines::routing::probe_order(&dists, max_probe)
        };
        let route_us = t_route.elapsed().as_micros() as u64;
        let analysis = guard.analyze_order(&order);
        // Pre-scan lane decision (the guard's decision matrix: path selection,
        // breaker enforcement, and the degenerate-tie fail-open check — the
        // same conditions in the same order as the pre-refactor inline calls).
        let pre = guard.decide_pre_scan(&analysis, path_override);
        let path = pre.path;

        // 3. Fail open: very hard queries take the exhaustive path.
        if pre.exact_fallback {
            guard.record_failure();
            let mut result = self.run_exact(index, query)?;
            result.stats.fallback_used = true;
            result.stats.difficulty = analysis.difficulty;
            result.stats.risk = analysis.risk.as_str().to_string();
            result.stats.path = "safety".to_string();
            result.stats.total_us = t0.elapsed().as_micros() as u64;
            return Ok(result);
        }

        // 4. Budgeted retrieval (reuses the routing centroid pass and the
        //    shared probe order). Normal queries probe adaptively: nprobe
        //    grows with difficulty — the M4 calibrated table when the
        //    predictive controller is enabled, otherwise the reference linear
        //    map (difficulty -> [fast_nprobe, balanced_nprobe]); the discrete
        //    path only sets the label. The controller decision is timed for
        //    the `max_overhead_us` budget (the cost model checks it).
        let mut budget = self.budget_for(index, path);
        let mut pred_us = 0u64;
        if path == ExecutionPath::Fast || path == ExecutionPath::Balanced {
            let tp = std::time::Instant::now();
            if self.config.predictive.enabled {
                budget.nprobe = crate::engines::routing::predictive_nprobe(
                    analysis.difficulty,
                    &self.config.predictive,
                    index.nlist,
                );
            } else {
                budget.nprobe = routing.adaptive_cells(
                    analysis.difficulty,
                    self.config.paths.fast_nprobe,
                    self.config.paths.balanced_nprobe,
                    index.nlist,
                );
            }
            pred_us = tp.elapsed().as_micros() as u64;
        }
        let probe_n = budget.nprobe.min(order.len()).max(1);
        // M4 scan-layer early termination (opt-in): pass the calibrated cap
        // and the early-stop ratio to the bounded scan. The heap-worst vs
        // next-centroid stop is heuristic (no per-list radius), so it is
        // validated by the quality gate and gated behind `early_stop_ratio`.
        let mg = if self.config.predictive.enabled
            && self.config.predictive.early_stop_ratio > 0.0
            && path != ExecutionPath::Safety
        {
            Some((budget.nprobe, self.config.predictive.early_stop_ratio))
        } else {
            None
        };
        // M4.5: incremental marginal-gain escalation — the production
        // predictive default. When the controller is enabled and the legacy
        // early-stop experiment is off, ONE retrieval call scans the
        // calibrated probe set, evaluates the risk signals on the PQ top-k,
        // extends to the balanced probe set only when a signal fires, and
        // runs the exact rerank exactly once. This replaces the M4 behavior
        // that re-ran the entire Balanced lane from scratch whenever a signal
        // fired (measured 99.75% of queries at k=100 with the default
        // threshold 3 — ~2x scan + 2x exact rerank per query, the measured
        // ~1.9x QPS regression vs predictive-off). The merged candidate set
        // is bit-identical to the old Balanced re-run, so the recall@100 gain
        // is preserved by construction. Lanes without the bounded heap
        // (binary store / residual refine) keep the legacy re-run path.
        if self.config.predictive.enabled
            && self.config.predictive.early_stop_ratio <= 0.0
            && path != ExecutionPath::Safety
            && index.binary().is_none()
            && !self.config.pipeline.residual_refine
        {
            let pc = &self.config.predictive;
            let b_bal = self.budget_for(index, ExecutionPath::Balanced);
            let mut max_probe = b_bal.nprobe.min(order.len()).max(1);
            let mut esc_lists = pc.escalation_lists;
            let mut esc_margin = pc.escalation_margin_ratio;
            let mut esc_rerank = b_bal.rerank_top;
            // Legacy lanes escalate unconditionally: no concurrency cap.
            let mut esc_max_concurrent = 0usize;
            // Adaptive per-query operating point (env-gated test lane,
            // `adaptive_op`): the calibrated difficulty -> (np, rr) band is
            // the phase-1 budget and the table's max band is the escalation
            // ceiling — the existing escalation continuation, no second pass
            // (an escalated query stays bit-identical to the max-band result
            // by the documented bounded-heap invariant). The table also
            // RECALIBRATES the escalation signals: the certified default
            // list-spread trigger fires on ~99.8% of k=100 queries, which
            // would collapse every band onto the max band, so the table
            // replaces it (spread disabled / margin-based). When
            // `adaptive_op::active_policy()` is None (lane off / failed open)
            // every value below keeps the certified defaults bit-for-bit.
            if let Some(policy) = crate::engines::adaptive_op::active_policy() {
                // Exact escape hatch (`L2_ADAPTIVE_EXACT=1`): queries the
                // policy routes to the exact band (difficulty >= threshold,
                // default = the table's top-band lower edge) take the full
                // exact scan — "100% accuracy when needed" at the honestly
                // measured exact cost.
                if crate::engines::adaptive_op::exact_fires(analysis.difficulty) {
                    return self.run_exact_adaptive(index, query, analysis.difficulty, t0);
                }
                // Composite selection features (all ~zero-cost: derived from
                // the shared probe order / the query itself). The table's
                // fitted weights (published in the JSON) blend them; without
                // a fitted signal the raw routing difficulty is the axis.
                let top16_cv = {
                    let tn = order.len().min(16);
                    let mut m0 = 0.0f32;
                    let mut m1 = 0.0f32;
                    let mut m2 = 0.0f32;
                    for &(bits, _) in order.iter().take(tn) {
                        let d = f32::from_bits(bits);
                        if !d.is_finite() {
                            continue;
                        }
                        m0 += 1.0;
                        m1 += d;
                        m2 += d * d;
                    }
                    if m0 >= 2.0 && m1 > 0.0 {
                        let mean = m1 / m0;
                        let var = (m2 / m0 - mean * mean).max(0.0);
                        if mean > 1e-9 {
                            var.sqrt() / mean
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    }
                };
                let qnorm = query
                    .vector
                    .iter()
                    .fold(0.0f64, |a, &v| a + (v as f64) * (v as f64))
                    .sqrt() as f32;
                let (np1, rr1) = policy.select_with_oracle(
                    query.id,
                    analysis.difficulty,
                    analysis.concentration,
                    qnorm,
                    top16_cv,
                    crate::engines::adaptive_op::active_oracle(),
                );
                budget.nprobe = np1.min(order.len()).max(1);
                // The band's rr drives the phase-1 rerank with the same
                // authority as the np drives the probe: the retrieval entry
                // (`search_with_order_adaptive`) raises the pipeline's
                // exact_rerank_top cap to the table's widest rr so a config
                // default (2000) can never silently truncate a fitted rr4000
                // band (measured full-auto defect, 2026-11-13).
                budget.rerank_top = rr1;
                // Escalation ceiling + fitted threshold: the table's
                // escalation block when present (phase-1 stays the band's
                // point; the fitted margin ratio is baked, deterministic),
                // else the legacy max-band + top-level fields.
                let band_idx = policy
                    .bands
                    .iter()
                    .position(|b| {
                        std::ptr::eq(
                            b,
                            policy.choose_band(policy.selection_value(
                                analysis.difficulty,
                                analysis.concentration,
                                qnorm,
                                top16_cv,
                            )),
                        )
                    })
                    .unwrap_or(policy.bands.len() - 1);
                let (cap_np, cap_rr, esc_l, esc_m) = policy.escalation_of(band_idx);
                max_probe = cap_np.min(order.len()).max(1);
                esc_rerank = cap_rr;
                esc_lists = esc_l;
                esc_margin = esc_m;
                // Escalation concurrency cap (measured defect 1): the table's
                // fitted bound on the expensive escalated cohort (0 =
                // unlimited; `L2_ESCALATION_CONCURRENCY` overrides in the
                // retrieval entry).
                esc_max_concurrent = policy.max_concurrent();
            }
            if let Ok((hits, mut stats)) = self.retrieval.search_with_order_adaptive(
                index,
                &query.vector,
                query.k,
                &budget,
                path,
                &order,
                esc_lists,
                esc_margin,
                max_probe,
                esc_rerank,
                esc_max_concurrent,
            ) {
                guard.record_success();
                stats.difficulty = analysis.difficulty;
                stats.risk = analysis.risk.as_str().to_string();
                stats.predictor_overhead_us = pred_us;
                stats
                    .stage_times_us
                    .push(("pq_coarse".to_string(), route_us));
                stats.total_us = t0.elapsed().as_micros() as u64;
                return Ok(SearchResult {
                    query_id: query.id,
                    hits: hits
                        .into_iter()
                        .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                        .collect(),
                    stats,
                });
            }
            // Retrieval error: fall through to the legacy path (the old
            // escalation also fell back to the calibrated result).
        }
        let search = |order_slice: &[(u32, usize)]| match mg {
            Some((cap, ratio)) => self.retrieval.search_with_order_mg(
                index,
                &query.vector,
                query.k,
                &budget,
                path,
                order_slice,
                Some((cap, ratio)),
            ),
            None => self.retrieval.search_with_order(
                index,
                &query.vector,
                query.k,
                &budget,
                path,
                order_slice,
            ),
        };
        match search(&order[..probe_n]) {
            Ok((hits, mut stats)) => {
                // M4 marginal-gain escalation (quality-floor enforcement): the
                // calibrated scan ran at `budget.nprobe`; when the cheap
                // result signals risk, re-run the full Balanced lane. The
                // guard's post-scan consult wraps the same two OR'd signals:
                //   (a) list-spread guardrail — a top-k spread across many
                //       lists means a boundary/ambiguous query (the existing
                //       fast-path guardrail, generalized to any calibrated
                //       path);
                //   (b) marginal-gain margin — the k-th best exact distance
                //       is not comfortably below the next unprobed centroid's
                //       distance, so a better candidate may live in an
                //       unprobed list.
                // Escalation only ADDS work (never removes the calibrated
                // scan), so the quality floor is protected by construction.
                let kth_exact = hits.last().map(|&(_, d)| d).unwrap_or(f32::INFINITY);
                let next_centroid = order
                    .get(probe_n)
                    .map(|&(bits, _)| f32::from_bits(bits))
                    .unwrap_or(f32::MAX);
                let guard_decision =
                    guard.decide_post_scan(path, stats.lists_used, kth_exact, next_centroid);
                if guard_decision.escalate {
                    let b2 = self.budget_for(index, ExecutionPath::Balanced);
                    let probe2 = b2.nprobe.min(order.len()).max(1);
                    if let Ok((hits2, mut stats2)) = self.retrieval.search_with_order(
                        index,
                        &query.vector,
                        query.k,
                        &b2,
                        ExecutionPath::Balanced,
                        &order[..probe2],
                    ) {
                        stats2.difficulty = analysis.difficulty;
                        stats2.risk = analysis.risk.as_str().to_string();
                        // By definition escalated: the balanced re-run replaced
                        // the cheap first pass (marginal-gain escalation or
                        // legacy fast-path guardrail).
                        stats2.escalated = true;
                        stats2.predictor_overhead_us = pred_us;
                        stats2
                            .stage_times_us
                            .push(("pq_coarse".to_string(), route_us));
                        stats2.total_us = t0.elapsed().as_micros() as u64;
                        guard.record_success();
                        return Ok(SearchResult {
                            query_id: query.id,
                            hits: hits2
                                .into_iter()
                                .map(|(id, distance)| crate::core::types::Candidate {
                                    id,
                                    distance,
                                })
                                .collect(),
                            stats: stats2,
                        });
                    }
                    // Balanced re-run failed: fall through to the first-pass
                    // result (the original fallback semantics).
                }
                guard.record_success();
                stats.difficulty = analysis.difficulty;
                stats.risk = analysis.risk.as_str().to_string();
                stats.predictor_overhead_us = pred_us;
                stats
                    .stage_times_us
                    .push(("pq_coarse".to_string(), route_us));
                stats.total_us = t0.elapsed().as_micros() as u64;
                Ok(SearchResult {
                    query_id: query.id,
                    hits: hits
                        .into_iter()
                        .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                        .collect(),
                    stats,
                })
            }
            Err(e) => {
                guard.record_failure();
                Err(e.to_string())
            }
        }
    }

    /// Execute a batch of queries together (blueprint §21.2 / the orbvec
    /// fused fast lane): the centroid matrix is read once for the whole
    /// batch, each query builds one shared LUT, and probed lists are scanned
    /// once with code bytes shared across the batch's queries. Falls back to
    /// per-query execution for residual-PQ indexes. Returns per-query results
    /// in input order.
    pub fn execute_batch(
        &self,
        index: &IvfIndex,
        routing: &RoutingEngine,
        queries: &[Query],
    ) -> Vec<Result<SearchResult, String>> {
        let nq = queries.len();
        let mut out: Vec<Result<SearchResult, String>> = Vec::with_capacity(nq);
        if nq == 0 {
            return out;
        }

        // Small-dataset brute-force: same logic as single-query path.
        if index.n <= 1000 {
            return queries.iter().map(|q| self.run_exact(index, q)).collect();
        }

        // 1. Safety guard + dimension check (cheap per-query checks) — the
        //    Lane Guard's classification consult (same signals, one API).
        //    `valid`/`fallback` stay parallel to `queries` so every later
        //    index is aligned regardless of interleaved invalid queries.
        //    F-PX-3 (re-review RA-001): a non-finite query is flagged
        //    `poisoned` BEFORE the guard classifies — the guard would fail it
        //    open to `run_exact`, which fabricates inf/NaN distances. The
        //    poisoned item gets its own named per-item Err at assembly (the
        //    same per-item shape the invalid-dimension arm already uses);
        //    healthy items are never dragged down.
        let guard = LaneGuard::new(routing, &self.config);
        let mut valid: Vec<bool> = vec![true; nq];
        let mut fallback: Vec<bool> = vec![false; nq];
        let mut poisoned: Vec<bool> = vec![false; nq];
        for (qi, q) in queries.iter().enumerate() {
            if q.vector.len() != index.dim {
                valid[qi] = false;
                continue;
            }
            if ensure_query_finite(&q.vector).is_err() {
                poisoned[qi] = true;
                valid[qi] = false;
                continue;
            }
            fallback[qi] = guard.classify(true, &q.vector) == QueryClass::UnsafeQuery;
        }

        // 2. Batch routing: per-query coarse centroid pass (code scan + exact
        //    rescore of the top `COARSE_KEEP` centroids — a few hundred KB,
        //    not the full f32 centroid matrix).
        let t_coarse_batch = std::time::Instant::now();
        let mut dists_list: Vec<Vec<f32>> = Vec::with_capacity(nq);
        for qi in 0..nq {
            if !valid[qi] {
                continue;
            }
            dists_list.push(index.coarse_distances(&queries[qi].vector));
        }
        let valid_cnt = dists_list.len().max(1);
        let coarse_us_per_q =
            ((t_coarse_batch.elapsed().as_nanos() / valid_cnt as u128) / 1000) as u64;
        // Align dists with query indices.
        let mut dists_by_q: Vec<Option<Vec<f32>>> = vec![None; nq];
        for qi in 0..nq {
            if valid[qi] {
                dists_by_q[qi] = Some(dists_list.remove(0));
            }
        }

        // 3. Routing: path + adaptive budget per query.
        let mut paths: Vec<ExecutionPath> = vec![ExecutionPath::Safety; nq];
        let mut budgets: Vec<PathBudget> = Vec::with_capacity(nq);
        let mut analyses: Vec<crate::core::types::Analysis> = Vec::with_capacity(nq);
        for qi in 0..nq {
            if !valid[qi] || fallback[qi] {
                budgets.push(self.budget_for(index, ExecutionPath::Safety));
                analyses.push(crate::core::types::Analysis::default());
                continue;
            }
            let a = routing.analyze_from_dists(dists_by_q[qi].as_ref().unwrap());
            analyses.push(a);
            // Batch pre-scan decision (the guard's batch variant: same
            // select_path + breaker enforcement, and — as before this
            // refactor — no degenerate-tie fallback in the batch lane).
            let path = guard.decide_pre_scan_batch(&a).path;
            let mut budget = self.budget_for(index, path);
            if path == ExecutionPath::Fast || path == ExecutionPath::Balanced {
                budget.nprobe = if self.config.predictive.enabled {
                    crate::engines::routing::predictive_nprobe(
                        a.difficulty,
                        &self.config.predictive,
                        index.nlist,
                    )
                } else {
                    routing.adaptive_cells(
                        a.difficulty,
                        self.config.paths.fast_nprobe,
                        self.config.paths.balanced_nprobe,
                        index.nlist,
                    )
                };
            }
            paths[qi] = path;
            budgets.push(budget);
        }
        // Align budgets with query indices.
        let mut budgets_by_q: Vec<Option<PathBudget>> = vec![None; nq];
        for qi in 0..nq {
            if valid[qi] {
                budgets_by_q[qi] = Some(budgets.remove(0));
            }
        }

        // 4. Fused retrieval (shared-LUT lane) or per-query fallback. NOTE:
        //    since M8-P6 the fused lane accumulates into the same bounded
        //    max-heaps as the per-query path (`L2_FUSED_BOUNDED=0` restores
        //    the full-buffer lane for A/B) — the buffering note below is
        //    historical: what still differs is that this batch lane is not
        //    the gate path (the gate drives per-query, measured faster on
        //    this hardware).
        let t0 = std::time::Instant::now();
        let fused = !index.residual;
        let mut per_query: Vec<Option<RankedOutcome>> = vec![None; nq];
        if fused {
            let valid_ids: Vec<usize> = (0..nq).filter(|&qi| valid[qi] && !fallback[qi]).collect();
            let qs: Vec<&[f32]> = valid_ids
                .iter()
                .map(|&qi| queries[qi].vector.as_slice())
                .collect();
            let ks: Vec<usize> = valid_ids.iter().map(|&qi| queries[qi].k).collect();
            let bs: Vec<PathBudget> = valid_ids
                .iter()
                .map(|&qi| *budgets_by_q[qi].as_ref().unwrap())
                .collect();
            let ps: Vec<ExecutionPath> = valid_ids.iter().map(|&qi| paths[qi]).collect();
            let ds: Vec<&[f32]> = valid_ids
                .iter()
                .map(|&qi| dists_by_q[qi].as_ref().unwrap().as_slice())
                .collect();
            let results = self
                .retrieval
                .search_fused_batch(index, &qs, &ks, &bs, &ps, &ds);
            for (slot, r) in valid_ids.iter().zip(results) {
                if let Ok(mut v) = r {
                    v.1.stage_times_us
                        .push(("pq_coarse".to_string(), coarse_us_per_q));
                    per_query[*slot] = Some(v);
                }
            }
        } else {
            for qi in 0..nq {
                if !valid[qi] || fallback[qi] {
                    continue;
                }
                if let Ok(mut v) = self.retrieval.search_with_dists(
                    index,
                    &queries[qi].vector,
                    queries[qi].k,
                    budgets_by_q[qi].as_ref().unwrap(),
                    paths[qi],
                    dists_by_q[qi].as_ref().unwrap(),
                ) {
                    v.1.stage_times_us
                        .push(("pq_coarse".to_string(), coarse_us_per_q));
                    per_query[qi] = Some(v);
                }
            }
        }
        let fused_elapsed = t0.elapsed().as_micros() as u64;

        // 5. Assemble results in query order: invalid dim -> Err, safety
        //    fallback -> exact, guardrail escalation for fast-path boundary
        //    queries, otherwise the routed result.
        for qi in 0..nq {
            let q = &queries[qi];
            if !valid[qi] {
                if poisoned[qi] {
                    // F-PX-3: named per-item refusal (same vocabulary as the
                    // direct API); the item was excluded before the LaneGuard
                    // could fail it open to the exact lane.
                    out.push(Err(
                        crate::engines::retrieval::RetrievalError::NonFiniteQuery.to_string(),
                    ));
                } else {
                    out.push(Err(format!(
                        "query dim {} != index dim {}",
                        q.vector.len(),
                        index.dim
                    )));
                }
                continue;
            }
            if fallback[qi] {
                match self.run_exact(index, q) {
                    Ok(mut result) => {
                        result.stats.path = "safety".to_string();
                        result.stats.fallback_used = true;
                        out.push(Ok(result));
                    }
                    Err(e) => out.push(Err(e)),
                }
                continue;
            }
            let (hits, mut stats) = per_query[qi].take().unwrap();
            // Fast-path guardrail + M4 marginal-gain escalation: boundary
            // queries re-run on the Balanced lane (post-hoc verification,
            // blueprint §18.5). In the fused lane the margin signal needs the
            // sorted probe order (not kept here), so only the list-spread
            // signal applies in batch mode (the guard's batch decision);
            // the per-query path uses both.
            let guard_decision = guard.decide_post_scan_batch(paths[qi], stats.lists_used);
            if guard_decision.escalate {
                // Review fix: escalate to the same plain Balanced budget as the
                // per-query path (nprobe 120, rerank 1500) — not the calibrated
                // cap — so the two lanes cannot diverge in escalation semantics.
                let b2 = self.budget_for(index, ExecutionPath::Balanced);
                if let Ok((hits2, stats2)) = self.retrieval.search_with_dists(
                    index,
                    &q.vector,
                    q.k,
                    &b2,
                    ExecutionPath::Balanced,
                    dists_by_q[qi].as_ref().unwrap(),
                ) {
                    let mut stats2 = stats2;
                    stats2.path = "balanced".to_string();
                    stats2.difficulty = analyses[qi].difficulty;
                    stats2.risk = analyses[qi].risk.as_str().to_string();
                    stats2.escalated = true;
                    // The fused lane has no per-query controller timing (the
                    // nprobe decision is a batch-side table lookup); report 0.
                    stats2.predictor_overhead_us = 0;
                    stats2.total_us = fused_elapsed;
                    out.push(Ok(SearchResult {
                        query_id: q.id,
                        hits: hits2
                            .into_iter()
                            .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                            .collect(),
                        stats: stats2,
                    }));
                    continue;
                }
            }
            stats.difficulty = analyses[qi].difficulty;
            stats.risk = analyses[qi].risk.as_str().to_string();
            stats.total_us = fused_elapsed;
            out.push(Ok(SearchResult {
                query_id: q.id,
                hits: hits
                    .into_iter()
                    .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                    .collect(),
                stats,
            }));
        }
        out
    }

    /// Budget for a path, clamped to the index (blueprint §18.2).
    ///
    /// `nprobe` is also clamped to `COARSE_KEEP`: the coarse routing pass only
    /// exact-scores the top `COARSE_KEEP` centroids (the rest are `f32::MAX`
    /// sentinels), so a larger probe would silently scan arbitrary sentinel
    /// lists instead of ranked ones.
    pub fn budget_for(&self, index: &IvfIndex, path: ExecutionPath) -> PathBudget {
        let mut b = self.config.path_budget(path);
        b.nprobe = b
            .nprobe
            .min(index.nlist)
            .min(crate::engines::index::COARSE_KEEP);
        b.max_scored_vectors = b.max_scored_vectors.min(index.n.saturating_mul(2));
        b.time_budget_us = query_time_cap_us();
        // Small-dataset budget scaling: for n ≤ 5000, force nprobe = nlist
        // and rerank ≥ n so the PQ scan covers every vector and the exact
        // rerank sees the full candidate set. Without this, the default
        // nprobe/rerank budgets (tuned for SIFT1M) miss lists and candidates,
        // destroying recall on text-embedding datasets where the PQ
        // approximation is lossy.
        if index.n <= 5000 {
            b.nprobe = index.nlist;
            let full_rerank = index.n;
            b.rerank_top = b.rerank_top.max(full_rerank);
            b.candidate_top = b.candidate_top.max(full_rerank);
        }
        b
    }

    /// Exhaustive fallback (recall 1.000 by construction).
    ///
    /// Belt-and-braces (F-PX-3, re-review RA-001): this lane is the fail-open
    /// target of the LaneGuard's UnsafeQuery classification and the
    /// small-dataset brute-force path — it scores the rerank store DIRECTLY
    /// and never passes through a guarded retrieval entry, so the query is
    /// re-checked here. The `execute()` / `execute_batch()` pre-scans normally
    /// refuse first; this guard makes ANY future fail-open path to exact
    /// refuse too instead of fabricating inf/NaN distances.
    fn run_exact(&self, index: &IvfIndex, query: &Query) -> Result<SearchResult, String> {
        if let Err(e) = ensure_query_finite(&query.vector) {
            return Err(e.to_string());
        }
        let hits = index.exact_search(&query.vector, query.k);
        let mut stats = SearchStats {
            path: "safety".to_string(),
            cells_searched: index.nlist,
            candidates_scored: index.n,
            scanned_vectors: index.n,
            fallback_used: true,
            ..Default::default()
        };
        stats.stage_times_us.push(("exact_fallback".to_string(), 0));
        Ok(SearchResult {
            query_id: query.id,
            hits: hits
                .into_iter()
                .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                .collect(),
            stats,
        })
    }

    /// Exact escape hatch of the adaptive operating-point lane
    /// (`adaptive_op`, `L2_ADAPTIVE_EXACT=1`): the same exhaustive computation
    /// as `run_exact` — brute force over the rerank store — but reached as an
    /// INTENTIONAL policy decision for the hardest band, not a fallback.
    /// Recall vs the dataset ground truth is exact-by-construction over the
    /// rerank store (f16-dequantized distances); the campaign measures the
    /// number and discloses it. The labels differ from `run_exact` because
    /// "fallback_used" would misreport a planned exact lane as a degradation.
    ///
    /// Belt-and-braces (F-PX-3, re-review RA-001): same direct rerank-store
    /// scoring as `run_exact` (no guarded retrieval entry on this path), so
    /// the same non-finite refusal applies — the adaptive-exact escape hatch
    /// must refuse a poisoned query by name, never fabricate distances.
    fn run_exact_adaptive(
        &self,
        index: &IvfIndex,
        query: &Query,
        difficulty: f32,
        t0: std::time::Instant,
    ) -> Result<SearchResult, String> {
        if let Err(e) = ensure_query_finite(&query.vector) {
            return Err(e.to_string());
        }
        let hits = index.exact_search(&query.vector, query.k);
        let mut stats = SearchStats {
            path: "adaptive_exact".to_string(),
            cells_searched: index.nlist,
            candidates_scored: index.n,
            scanned_vectors: index.n,
            difficulty,
            ..Default::default()
        };
        stats.stage_times_us.push(("exact_adaptive".to_string(), 0));
        stats.total_us = t0.elapsed().as_micros() as u64;
        Ok(SearchResult {
            query_id: query.id,
            hits: hits
                .into_iter()
                .map(|(id, distance)| crate::core::types::Candidate { id, distance })
                .collect(),
            stats,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::{L2Config, RoutingConfig};
    use crate::engines::index::{IvfIndex, RerankPrecision};

    fn build() -> (IvfIndex, RoutingEngine, ExecutionEngine) {
        let dim = 32;
        let n = 4000;
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(11);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 8) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.5;
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 128;
        cfg.index.train_sample = 2000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        let index = IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap();
        let routing = RoutingEngine::new(RoutingConfig::default());
        let execution = ExecutionEngine::new(RetrievalEngine::default(), cfg.clone());
        (index, routing, execution)
    }

    #[test]
    fn end_to_end_query() {
        let (index, routing, execution) = build();
        let query = Query::new(1, index.rerank().row_f32(42), 10);
        let result = execution.execute(&index, &routing, &query, None).unwrap();
        assert_eq!(result.hits.len(), 10);
        assert!(!result.stats.stage_times_us.is_empty());
        // Top-1 must be the query's own vector (distance ~0).
        assert_eq!(result.hits[0].id, 42);
    }

    #[test]
    fn path_override_works() {
        let (index, routing, execution) = build();
        let query = Query::new(2, index.rerank().row_f32(7), 5);
        let result = execution
            .execute(&index, &routing, &query, Some(ExecutionPath::Fast))
            .unwrap();
        assert_eq!(result.stats.path, "fast");
        assert_eq!(result.hits.len(), 5);
    }

    #[test]
    fn predictive_path_is_deterministic_and_complete() {
        // M4: with the predictive controller enabled, in-distribution queries
        // must return exactly k hits, never route to safety spuriously, and be
        // deterministic across repeated execution.
        let (index, routing, _execution) = build();
        let pc = crate::engines::config::PredictiveConfig {
            enabled: true,
            ..crate::engines::config::PredictiveConfig::default()
        };
        let cfg = L2Config {
            predictive: pc,
            ..L2Config::default()
        };
        let execution = ExecutionEngine::new(RetrievalEngine::default(), cfg);
        let q = Query::new(9, index.rerank().row_f32(123), 10);
        let r1 = execution.execute(&index, &routing, &q, None).unwrap();
        assert_eq!(r1.hits.len(), 10);
        assert_ne!(r1.stats.path, "safety");
        assert!(r1.hits[0].id == 123);
        let r2 = execution.execute(&index, &routing, &q, None).unwrap();
        assert_eq!(r1.hits, r2.hits, "predictive path must be deterministic");
        assert_eq!(
            r1.stats.escalated, r2.stats.escalated,
            "escalation decision must be deterministic"
        );
    }

    /// Updated with the F-PX-3 lane closure (re-review RA-001, 2026-11-18).
    /// This test previously PINNED the fail-open behavior: a NaN query got an
    /// Ok with `fallback_used = true` and fabricated inf/NaN distances off the
    /// exact lane — the exact silent-garbage failure mode the owner's loop
    /// ordered closed through `execute()`. The pre-scan now refuses a
    /// non-finite query BY NAME before the LaneGuard can fail open, so the
    /// pin asserts the refusal. (Discriminated: revert the execute() pre-scan
    /// and the old Ok-with-fabricated-fallback reappears, failing the
    /// expect_err; the end-to-end discrimination lives in
    /// tests/stress_suite.rs `non_finite_query_is_refused_by_the_execution_engine_on_both_paths`.)
    #[test]
    fn nan_query_through_execute_is_a_named_refusal() {
        let (index, routing, execution) = build();
        let mut q = index.rerank().row_f32(0);
        q[0] = f32::NAN;
        let query = Query::new(3, q, 10);
        let err = execution
            .execute(&index, &routing, &query, None)
            .expect_err("a NaN query must be refused by name through execute() (F-PX-3/RA-001)");
        assert!(
            err.contains("non-finite"),
            "the refusal must name the defect (same vocabulary as the direct API): {err}"
        );
    }
}
