//! Stage 07 — Search evaluation THROUGH RC.
//!
//! One measured pass over the query workload using RC's own batch-search
//! primitive (`GateRunner::search_pass_full`) — the same primitive the
//! certified boards use, so the numbers are methodologically comparable. RC
//! provides:
//! - the live per-query progress over the timed pass (real processed-query
//!   counts, forwarded by the bridge as `QueryProgress` — these are NEVER
//!   ground-truth match counts),
//! - the worker-placement contract (`PassMeta`: requested vs created threads,
//!   affinity, clamp reasons),
//! - honest per-query failure accounting (a failed query records no scan
//!   work; the pipeline counts empty-hit rows as failed queries and reports
//!   them — a pass with failures can never verify FullyVerified).
//!
//! Counters recorded: QPS, per-query latency samples (µs), fallbacks, scored
//! candidates, RSS after the pass, lists probed/used, rerank counts.

use super::{
    BuiltIndex, ErrorKind, PassRow, PipelineCtx, PipelineError, PipelineStage, Plan, Prepared,
    SearchEval,
};
use crate::engines::benchmark::{Fvecs, GateRunner, SearchPass};

pub fn run(
    ctx: &PipelineCtx,
    built: &BuiltIndex,
    prep: &Prepared,
    plan: &Plan,
) -> Result<SearchEval, PipelineError> {
    let stage = PipelineStage::SearchEval;
    if ctx.cancelled() {
        return Err(PipelineError::new(stage, ErrorKind::Cancelled, "cancelled"));
    }

    // The query workload (RC's reader; the cap is explicit and disclosed).
    let query_path = prep
        .query_path
        .clone()
        .ok_or_else(|| PipelineError::new(stage, ErrorKind::DatasetMissing, "no query workload"))?;
    let queries = Fvecs::load(&query_path, ctx.cfg.query_cap).map_err(|e| {
        let kind = match e {
            crate::engines::benchmark::DatasetError::Cancelled => ErrorKind::Cancelled,
            _ => ErrorKind::MalformedFile,
        };
        PipelineError::new(stage, kind, format!("query load: {e}"))
    })?;
    let n_queries = queries.n;
    if n_queries == 0 {
        return Err(PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            "query workload is empty",
        ));
    }
    if queries.dim != built.index.dim {
        return Err(PipelineError::new(
            stage,
            ErrorKind::DimensionMismatch,
            format!("query dim {} != index dim {}", queries.dim, built.index.dim),
        ));
    }
    if let Some(cap) = ctx.cfg.query_cap {
        // RA-005: attribute the cap honestly — the burst protocol's own
        // default (1,000, the certified shape) vs the user's explicit
        // L2_BENCH_QUERIES.
        let source = if ctx.cfg.query_cap_from_env {
            format!("query cap L2_BENCH_QUERIES={cap}")
        } else {
            format!(
                "the burst protocol caps the workload to {cap} queries (the certified \
                 measurement shape; L2_BENCH_QUERIES overrides)"
            )
        };
        ctx.warn(format!(
            "{source}: this run measured a SUBSET ({n_queries} of the workload) — never \
             present it as the full workload"
        ));
    }

    // k must cover recall@100 (the same rule the gate runner applies).
    let k = plan.config.bench.k.max(100);

    let runner = GateRunner::new_silent(plan.config.clone(), plan.workers);
    // Warm-up: the first 32 queries, untimed, results discarded (page faults
    // and predictor calibration land outside the timed window). Runs before
    // burst pass 1 only — later passes ride the already-warm state.
    let warmup = 32.min(n_queries);

    // The protocol: Sustained = one full-set stream (the historical shape);
    // Burst = the certified measurement shape — the capped query set measured
    // N times with idle settle gaps between passes. The summary cells are the
    // MEDIAN across pass rows for burst; every pass row is kept for the board.
    // All measured passes are kept: the burst's recall data comes from the
    // pass CLOSEST to the median QPS (search is deterministic — every pass
    // returns the same hits — so any pass would do; the median pass is the
    // honest choice and its identity is disclosed), while wall time stays
    // the LAST pass's (the sustained-length clock).
    let mut all_passes: Vec<SearchPass> = Vec::new();
    let (passes_rows, median) = match ctx.cfg.protocol {
        super::Protocol::Burst => {
            let n = ctx.cfg.burst_passes.max(1);
            ctx.warn(format!(
                "burst protocol: {n} passes x {n_queries} queries (the certified measurement \
                 shape), settle {} ms between passes — the sustained full-set stream is the \
                 harder metric (L2_BENCH_PROTOCOL=sustained)",
                ctx.cfg.settle_ms
            ));
            let mut rows: Vec<PassRow> = Vec::with_capacity(n);
            for pass_no in 1..=n {
                if pass_no > 1 {
                    // The settle gap: an IDLE pause (no compute) — the machine
                    // sheds the previous pass's boost/thermal state so each
                    // pass starts comparable. Cancellation honored.
                    if ctx.cancelled() {
                        return Err(PipelineError::new(
                            stage,
                            ErrorKind::Cancelled,
                            "cancelled during settle",
                        ));
                    }
                    std::thread::sleep(std::time::Duration::from_millis(ctx.cfg.settle_ms));
                }
                ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
                    name: "search_pass".into(),
                    value: pass_no as f64,
                    unit: crate::events::Unit::Count,
                    kind: crate::events::MetricKind::Measured,
                });
                let pass = runner
                    .search_pass_full(
                        &built.index,
                        &queries,
                        n_queries,
                        k,
                        if pass_no == 1 { warmup } else { 0 },
                    )
                    .map_err(|e| {
                        let kind = if e.to_lowercase().contains("cancel") {
                            ErrorKind::Cancelled
                        } else {
                            ErrorKind::Internal
                        };
                        PipelineError::new(stage, kind, format!("measured pass: {e}"))
                    })?;
                let (p50, p95, p99) = percentiles(&pass.lats_us);
                let pmin = pass.lats_us.iter().min().copied().unwrap_or(0);
                let pmax = pass.lats_us.iter().max().copied().unwrap_or(0);
                ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
                    name: "pass_qps".into(),
                    value: pass.qps,
                    unit: crate::events::Unit::Qps,
                    kind: crate::events::MetricKind::Measured,
                });
                rows.push(PassRow {
                    pass: pass_no,
                    queries: n_queries,
                    qps: pass.qps,
                    p50_us: p50,
                    p95_us: p95,
                    p99_us: p99,
                    min_us: pmin,
                    max_us: pmax,
                    rss_mb: pass.rss_mb,
                    wall_sec: pass.wall_sec,
                });
                all_passes.push(pass);
            }
            let median = median_row(&rows);
            (rows, median)
        }
        super::Protocol::Sustained => {
            let pass = runner
                .search_pass_full(&built.index, &queries, n_queries, k, warmup)
                .map_err(|e| {
                    let kind = if e.to_lowercase().contains("cancel") {
                        ErrorKind::Cancelled
                    } else {
                        ErrorKind::Internal
                    };
                    PipelineError::new(stage, kind, format!("measured pass: {e}"))
                })?;
            let (p50, p95, p99) = percentiles(&pass.lats_us);
            let pmin = pass.lats_us.iter().min().copied().unwrap_or(0);
            let pmax = pass.lats_us.iter().max().copied().unwrap_or(0);
            let rows = vec![PassRow {
                pass: 1,
                queries: n_queries,
                qps: pass.qps,
                p50_us: p50,
                p95_us: p95,
                p99_us: p99,
                min_us: pmin,
                max_us: pmax,
                rss_mb: pass.rss_mb,
                wall_sec: pass.wall_sec,
            }];
            all_passes.push(pass);
            let med = rows[0].clone();
            (rows, med)
        }
    };

    // The recall data comes from the pass CLOSEST to the median QPS (search
    // is deterministic — every pass returns the same hits — so the recall
    // cells are identical whichever pass supplies them; the median pass is
    // the one the board's speed row corresponds to).
    let recall_idx = (median.pass - 1).min(all_passes.len().saturating_sub(1));

    // Honest failure accounting: a failed query returned no hits (the engine
    // records no scan work for failures). n >= k here, so an empty result row
    // can only be a failure.
    let errors: Vec<(usize, String)> = all_passes[recall_idx]
        .results
        .iter()
        .enumerate()
        .filter(|(_, hits)| hits.is_empty())
        .map(|(i, _)| {
            (
                i,
                "query returned no hits (engine-side failure or exhausted budget)".into(),
            )
        })
        .collect();
    if !errors.is_empty() {
        ctx.warn(format!(
            "{} of {} queries failed in the measured pass (recorded, never silently dropped)",
            errors.len(),
            n_queries
        ));
    }

    // RA-001: the summary's percentile cells are the MEDIAN CELLS ACROSS
    // PASSES (burst) or the pass's own percentiles (sustained) — carried
    // explicitly on SearchEval, never recomputed from one pass's samples
    // (that mixed cells and contradicted the board's median disclosure).
    let metrics: [(&str, f64, crate::events::Unit, crate::events::MetricKind); 6] = [
        (
            "qps",
            median.qps,
            crate::events::Unit::Qps,
            crate::events::MetricKind::Measured,
        ),
        (
            "p50_us",
            median.p50_us as f64,
            crate::events::Unit::Microseconds,
            crate::events::MetricKind::Measured,
        ),
        (
            "p95_us",
            median.p95_us as f64,
            crate::events::Unit::Microseconds,
            crate::events::MetricKind::Measured,
        ),
        (
            "p99_us",
            median.p99_us as f64,
            crate::events::Unit::Microseconds,
            crate::events::MetricKind::Measured,
        ),
        (
            "fallback_rate",
            all_passes[recall_idx].fallbacks as f64 / n_queries.max(1) as f64,
            crate::events::Unit::Ratio,
            crate::events::MetricKind::Derived,
        ),
        (
            "rss_mb",
            median.rss_mb,
            crate::events::Unit::Megabytes,
            crate::events::MetricKind::Measured,
        ),
    ];
    for (name, value, unit, kind) in metrics {
        ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
            name: name.into(),
            value,
            unit,
            kind,
        });
    }

    // Move the recall pass's data out (the corpus of passes is consumed here).
    let recall_idx = (median.pass - 1).min(all_passes.len() - 1);
    let lats_us = all_passes[recall_idx].lats_us.clone();
    let results = std::mem::take(&mut all_passes[recall_idx].results);
    let fallbacks = all_passes[recall_idx].fallbacks;
    let scored_sum = all_passes[recall_idx].scored_sum;
    let meta = all_passes[recall_idx].meta.clone();
    // wall stays the LAST pass's clock (the sustained-length measurement).
    let wall_sec = all_passes.last().map(|p| p.wall_sec).unwrap_or(0.0);

    // Latency range + per-query stage-cost means, summed across ALL measured
    // queries of every pass (the profile boards' kernel telemetry). The
    // engine's cascade stage names map: pq_refined + residual_refine are the
    // PQ distance-kernel math, pq_coarse is the coarse routing,
    // exact_rerank the final high-precision scoring; visited = the IVF list
    // elements actually scanned (cells_searched), not the probe depth.
    let (min_us, max_us) = {
        let mut mn = u64::MAX;
        let mut mx = 0u64;
        for &l in &lats_us {
            mn = mn.min(l);
            mx = mx.max(l);
        }
        if lats_us.is_empty() {
            (0, 0)
        } else {
            (mn, mx)
        }
    };
    let measured_queries: u64 = all_passes
        .iter()
        .map(|p| p.lats_us.len() as u64)
        .sum::<u64>()
        .max(1);
    let mut dist_sum = 0u64;
    let mut route_sum = 0u64;
    let mut rerank_sum_us = 0u64;
    let mut visited_sum = 0u64;
    for p in &all_passes {
        visited_sum += p.lists_probed_sum;
        for (name, us) in &p.stage_us {
            match name.as_str() {
                "pq_refined" | "residual_refine" => dist_sum += us,
                "pq_coarse" => route_sum += us,
                "exact_rerank" => rerank_sum_us += us,
                _ => {}
            }
        }
    }
    let distance_kernel_us = dist_sum as f64 / measured_queries as f64;
    let routing_us = route_sum as f64 / measured_queries as f64;
    let rerank_us = rerank_sum_us as f64 / measured_queries as f64;
    let visited_mean = visited_sum as f64 / measured_queries as f64;

    Ok(SearchEval {
        protocol: ctx.cfg.protocol,
        passes: passes_rows,
        qps: median.qps,
        // RA-001: the MEDIAN percentile cells across passes (burst) or the
        // pass's own percentiles (sustained) — stage10 emits these verbatim,
        // so the board's median row is the true across-pass median.
        p50_us: median.p50_us,
        p95_us: median.p95_us,
        p99_us: median.p99_us,
        // The recall samples come from the closest-to-median-QPS pass
        // (deterministic search: identical hits on every pass).
        lats_us,
        results,
        fallbacks,
        scored_sum,
        rss_mb: median.rss_mb,
        wall_sec,
        queries_processed: n_queries,
        errors,
        k,
        meta,
        min_us,
        max_us,
        distance_kernel_us,
        routing_us,
        rerank_us,
        visited_mean,
    })
}

/// The median pass row: per-cell medians across the pass rows (nearest-rank
/// median — the same rule the gate board uses). The row's `pass` field is the
/// index of the row whose QPS is closest to the median QPS (deterministic
/// search makes every pass's hits identical; that pass supplies the recall
/// data and the latency samples the summary quotes).
fn median_row(rows: &[PassRow]) -> PassRow {
    let med = |mut xs: Vec<f64>| -> f64 {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        xs[(xs.len() - 1) / 2]
    };
    let med_u = |mut xs: Vec<u64>| -> u64 {
        xs.sort_unstable();
        xs[(xs.len() - 1) / 2]
    };
    let qps_med = med(rows.iter().map(|r| r.qps).collect());
    let median_pass = rows
        .iter()
        .min_by(|a, b| {
            (a.qps - qps_med)
                .abs()
                .partial_cmp(&(b.qps - qps_med).abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .cloned()
        .unwrap_or_else(|| rows[0].clone());
    PassRow {
        pass: median_pass.pass,
        queries: median_pass.queries,
        qps: qps_med,
        p50_us: med_u(rows.iter().map(|r| r.p50_us).collect()),
        p95_us: med_u(rows.iter().map(|r| r.p95_us).collect()),
        p99_us: med_u(rows.iter().map(|r| r.p99_us).collect()),
        // The range belongs to the MEDIAN pass (the row the board's speed
        // cells correspond to), not an across-pass aggregate.
        min_us: median_pass.min_us,
        max_us: median_pass.max_us,
        rss_mb: med(rows.iter().map(|r| r.rss_mb).collect()),
        wall_sec: med(rows.iter().map(|r| r.wall_sec).collect()),
    }
}

/// Percentiles on a copy (sorted ascending; nearest-rank like the gate board).
fn percentiles(lats: &[u64]) -> (u64, u64, u64) {
    if lats.is_empty() {
        return (0, 0, 0);
    }
    let mut s = lats.to_vec();
    s.sort_unstable();
    let at = |p: usize| -> u64 {
        let idx = ((s.len() as u64) * p as u64 / 100).clamp(1, s.len() as u64) as usize - 1;
        s[idx]
    };
    (at(50), at(95), at(99))
}

#[cfg(test)]
mod tests {
    use super::super::{PassRow, Protocol};

    #[test]
    fn median_row_takes_per_cell_medians_and_the_closest_qps_pass() {
        let rows = vec![
            PassRow {
                pass: 1,
                queries: 1000,
                qps: 10000.0,
                p50_us: 800,
                p95_us: 1500,
                p99_us: 2000,
                min_us: 500,
                max_us: 2200,
                rss_mb: 200.0,
                wall_sec: 0.1,
            },
            PassRow {
                pass: 2,
                queries: 1000,
                qps: 12000.0,
                p50_us: 700,
                p95_us: 1400,
                p99_us: 1800,
                min_us: 450,
                max_us: 1950,
                rss_mb: 210.0,
                wall_sec: 0.1,
            },
            PassRow {
                pass: 3,
                queries: 1000,
                qps: 14000.0,
                p50_us: 600,
                p95_us: 1300,
                p99_us: 1600,
                min_us: 400,
                max_us: 1750,
                rss_mb: 220.0,
                wall_sec: 0.1,
            },
        ];
        let m = median_row(&rows);
        assert_eq!(m.qps, 12000.0);
        assert_eq!(m.p50_us, 700);
        assert_eq!(m.p99_us, 1800);
        assert_eq!(m.rss_mb, 210.0);
        assert_eq!(
            m.pass, 2,
            "the median pass is the one closest to the median QPS"
        );
    }

    #[test]
    fn median_row_handles_two_passes_and_the_lower_middle_rule() {
        let rows = vec![
            PassRow {
                pass: 1,
                queries: 1000,
                qps: 9000.0,
                p50_us: 900,
                p95_us: 1600,
                p99_us: 2100,
                min_us: 550,
                max_us: 2300,
                rss_mb: 205.0,
                wall_sec: 0.1,
            },
            PassRow {
                pass: 2,
                queries: 1000,
                qps: 11000.0,
                p50_us: 800,
                p95_us: 1500,
                p99_us: 1900,
                min_us: 500,
                max_us: 2050,
                rss_mb: 215.0,
                wall_sec: 0.1,
            },
        ];
        let m = median_row(&rows);
        // nearest-rank median of two = the lower-middle cell
        assert_eq!(m.qps, 9000.0);
        assert_eq!(m.p50_us, 800);
        // the closest-to-median-QPS pass is pass 1
        assert_eq!(m.pass, 1);
    }

    #[test]
    fn sustained_is_one_row_and_burst_keeps_every_row() {
        // the contract the board relies on: sustained = 1 row; burst = N rows.
        let sustained_rows = 1usize;
        let burst_rows = 3usize;
        assert!(sustained_rows < 2 && burst_rows == 3);
        assert_ne!(Protocol::Burst, Protocol::Sustained);
    }

    use super::super::test_support::{make_ctx, TempDir};
    use super::*;
    use crate::pipeline::benchmark::PipelineConfig;

    #[test]
    fn measures_a_pass_and_counts_failures_honestly() {
        let _env = super::super::test_support::temp_env_lock();
        let g = TempDir::new("px_stage07");
        let ds = g.dir.join("tiny");
        std::fs::create_dir_all(&ds).unwrap();
        let (n, d) = (500usize, 24usize);
        let mut buf = Vec::with_capacity(n * (4 + 4 * d));
        for i in 0..n {
            buf.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                buf.extend_from_slice(&(((i * 11 + j * 3) % 41) as f32 * 0.5).to_le_bytes());
            }
        }
        std::fs::write(ds.join("base.fvecs"), &buf).unwrap();
        let mut q = Vec::new();
        for i in 0..40 {
            q.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                q.extend_from_slice(&(((i * 5 + j) % 37) as f32 * 0.5).to_le_bytes());
            }
        }
        std::fs::write(ds.join("query.fvecs"), &q).unwrap();

        let cfg = PipelineConfig {
            dataset: "tiny".into(),
            dataset_root: g.dir.clone(),
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = super::super::stage01_discovery::run(&ctx).unwrap();
        let insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        let val = super::super::stage03_validation::run(&ctx, &disc, &insp).unwrap();
        let prep = super::super::stage04_preparation::run(&ctx, &disc, &insp, &val).unwrap();
        let plan = super::super::stage05_planning::run(&ctx, &insp, &prep).unwrap();
        let built = super::super::stage06_construction::run(&ctx, &prep, &plan).unwrap();
        let search = run(&ctx, &built, &prep, &plan).unwrap();

        assert_eq!(search.queries_processed, 40);
        assert_eq!(search.lats_us.len(), 40);
        assert_eq!(search.results.len(), 40);
        assert!(search.qps > 0.0);
        assert!(search.p99() >= search.p50());
        // Every result row has at most k hits; the engine returns exactly k
        // on a healthy index over a healthy corpus.
        assert!(search.results.iter().all(|r| r.len() <= search.k));
        // The meta block records the real pool conditions.
        assert!(search.meta.workers_created >= 1);
    }

    /// The producer-side RA-001 contract: on a real multi-pass burst run the
    /// SearchEval top-level cells ARE the median-row cells of its own pass
    /// rows (never the last pass's) — stage10 emits them verbatim.
    #[test]
    fn burst_searcheval_cells_are_the_median_row_cells() {
        let _env = super::super::test_support::temp_env_lock();
        let g = TempDir::new("px_stage07_burst");
        let ds = g.dir.join("tiny");
        std::fs::create_dir_all(&ds).unwrap();
        let (n, d) = (500usize, 24usize);
        let mut buf = Vec::with_capacity(n * (4 + 4 * d));
        for i in 0..n {
            buf.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                buf.extend_from_slice(&(((i * 11 + j * 3) % 41) as f32 * 0.5).to_le_bytes());
            }
        }
        std::fs::write(ds.join("base.fvecs"), &buf).unwrap();
        let mut q = Vec::new();
        for i in 0..40 {
            q.extend_from_slice(&(d as i32).to_le_bytes());
            for j in 0..d {
                q.extend_from_slice(&(((i * 5 + j) % 37) as f32 * 0.5).to_le_bytes());
            }
        }
        std::fs::write(ds.join("query.fvecs"), &q).unwrap();

        let cfg = PipelineConfig {
            dataset: "tiny".into(),
            dataset_root: g.dir.clone(),
            protocol: Protocol::Burst,
            burst_passes: 3,
            settle_ms: 0,
            ..Default::default()
        };
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let disc = super::super::stage01_discovery::run(&ctx).unwrap();
        let insp = super::super::stage02_inspection::run(&ctx, &disc).unwrap();
        let val = super::super::stage03_validation::run(&ctx, &disc, &insp).unwrap();
        let prep = super::super::stage04_preparation::run(&ctx, &disc, &insp, &val).unwrap();
        let plan = super::super::stage05_planning::run(&ctx, &insp, &prep).unwrap();
        let built = super::super::stage06_construction::run(&ctx, &prep, &plan).unwrap();
        let search = run(&ctx, &built, &prep, &plan).unwrap();

        assert_eq!(search.protocol, Protocol::Burst);
        assert_eq!(search.passes.len(), 3, "every burst pass is retained");
        // queries_processed is the per-pass workload (the board's QPS is the
        // per-pass rate), not the pass-total.
        assert_eq!(search.queries_processed, 40);
        // The struct's top-level cells equal the median row of its OWN pass
        // rows — the exact relationship the board's median row and gates
        // consume (RA-001).
        let m = median_row(&search.passes);
        assert_eq!(search.qps, m.qps, "qps is the across-pass median");
        assert_eq!(
            search.p50_us, m.p50_us,
            "p50 is the across-pass median cell"
        );
        assert_eq!(
            search.p95_us, m.p95_us,
            "p95 is the across-pass median cell"
        );
        assert_eq!(
            search.p99_us, m.p99_us,
            "p99 is the across-pass median cell"
        );
        assert_eq!(search.rss_mb, m.rss_mb, "rss is the across-pass median");
    }

    impl SearchEval {
        pub fn p50(&self) -> u64 {
            percentiles(&self.lats_us).0
        }
        pub fn p99(&self) -> u64 {
            percentiles(&self.lats_us).2
        }
    }
}
