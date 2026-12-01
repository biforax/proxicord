//! Candidate Cascades — staged candidate refinement between the ADC scan and
//! the exact rerank (audit contract; previously NOT implemented).
//!
//! The audited pipeline is: ADC scan -> cascade stage(s) of increasingly
//! precise cheap filters over the candidate pool -> exact rerank. The scan
//! already scores every probed candidate with the full mixed-bit PQ LUT, so
//! the pool it hands the pipeline is PQ-ordered; the exact rerank then scores
//! the pool against the F16 store — for k=100 on the DEEP1M operating point
//! that is up to 2000 rows x 96 dims x 2 B = ~384 KB of exact-rerank memory
//! traffic per query. A cascade buys throughput by exact-scoring FEWER rows:
//! cheap partial-precision re-ranking narrows the pool first, the exact stage
//! scores only the survivors, and recall is preserved as far as the measured
//! keep-cut allows.
//!
//! The shipped cascade stage (measured, not proven):
//!   1. ADC scan          (existing bounded-heap output, PQ-ordered pool)
//!   2. partial-F16 re-rank: score every pool row against a spread-sampled
//!      subset of the F16 rerank store (`RerankStore::dist_partial_batch`,
//!      the same sampled-coordinate ranking the opt-in rescue lane uses) and
//!      keep the `keep` best. A coordinate sample is a cheap correlated
//!      estimate of the exact distance — it is NOT a lower bound on the
//!      ranking, so the keep-cut is a recall risk that MUST be measured
//!      (recall@100 + QPS on DEEP1M np128/rr2000) before any default change.
//!   3. exact rerank      (existing F16 stage, now over the narrowed pool)
//!
//! Honesty rule (audit): a cascade that costs more than it gains is reported,
//! not shipped. The stage is therefore env-gated OFF by default
//! (`L2_CASCADE=1` to enable) and its accounting lands in the ordinary stage
//! records (`stage_times_us` / `stage_entries`, names prefixed `cascade:`)
//! plus `SearchStats::cascade_kept` / `cascade_cut_dist` so the A/B is
//! readable straight from the run artifact.
//!
//! Determinism: the keep-cut uses the same total-order trick as the bounded
//! heap — non-negative f32 distances ordered by `to_bits`, ties broken by id
//! — so identical pools always produce identical kept sets regardless of the
//! scan's input order.

use crate::pipeline::stages::{Scored, StageRuntime};
use serde::{Deserialize, Serialize};

/// One cascade step: narrow the pool to `keep` candidates ranked by a
/// partial-precision re-score over `dims` sampled F16 coordinates.
///
/// `dims == 0` means "resolve at query time" (the step then samples half of
/// the index's dimension). `keep == 0` disables the step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeStep {
    /// Stage name in the accounting records (`cascade:<name>`).
    pub name: String,
    /// Candidates kept after this step (the keep-cut).
    pub keep: usize,
    /// F16 coordinates sampled for the partial re-score (0 = dim/2 at runtime).
    pub dims: usize,
}

impl CascadeStep {
    /// The shipped partial-F16 step with the measured defaults.
    pub fn partial_f16(keep: usize, dims: usize) -> Self {
        Self {
            name: "f16_prefix".to_string(),
            keep,
            dims,
        }
    }
}

/// Cascade policy: the ordered steps the pool passes through before the exact
/// rerank. Resolved from the environment once per process (`query_policy`);
/// `resolve_from` is the pure core the tests exercise.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CascadePolicy {
    pub enabled: bool,
    pub steps: Vec<CascadeStep>,
}

/// Pure policy resolution over an env-like accessor (testable without
/// mutating process state).
///
/// Env contract (F7 fixed): `L2_CASCADE_KEEP=0` is honored as "the step is
/// disabled" exactly as `CascadeStep`'s doc promises — it is NOT silently
/// replaced by the 1200 default. An unparsable value still falls back to the
/// measured default (loud rules apply to typos of known knobs; 0 is a
/// deliberate value).
pub fn resolve_from(get: impl Fn(&str) -> Option<String>) -> CascadePolicy {
    let enabled = get("L2_CASCADE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"))
        .unwrap_or(false);
    if !enabled {
        return CascadePolicy::default();
    }
    let keep = get("L2_CASCADE_KEEP")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(1200);
    let dims = get("L2_CASCADE_DIMS")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    CascadePolicy {
        enabled: true,
        steps: vec![CascadeStep::partial_f16(keep, dims)],
    }
}

/// Read-once env resolution (house style: `PARTIAL_RESCUE`, `L2_SPILL`, ...).
static CASCADE_POLICY: std::sync::OnceLock<CascadePolicy> = std::sync::OnceLock::new();

/// The resolved process-wide cascade policy (env `L2_CASCADE` et al). A
/// `&'static` reference: the ladder consults this per query, so the hot path
/// must not pay a clone.
pub fn query_policy() -> &'static CascadePolicy {
    CASCADE_POLICY.get_or_init(|| resolve_from(|k| std::env::var(k).ok()))
}

/// Whether the cascade is enabled for this process (policies + reports quote
/// this; the pipeline wiring consults the full policy).
pub fn cascade_enabled() -> bool {
    query_policy().enabled
}

/// Per-step cascade accounting (merged into `PipelineOutcome`'s stage
/// records; the cut distance lands in `SearchStats::cascade_cut_dist`).
#[derive(Debug, Clone, Default)]
pub struct CascadeTrace {
    /// One record per executed step (including measured no-ops).
    pub steps: Vec<CascadeStepRun>,
}

/// One executed cascade step.
#[derive(Debug, Clone)]
pub struct CascadeStepRun {
    /// `cascade:<step name>` — the accounting record's stage name.
    pub name: String,
    pub entries_in: usize,
    pub kept: usize,
    pub elapsed_us: u64,
    /// Partial-distance keep-cut (the kept-best's cut threshold; 0.0 for a
    /// no-op pass-through).
    pub cut_dist: f32,
    /// F16 coordinates the partial re-score sampled (resolved at runtime).
    pub sampled_dims: usize,
}

/// Run the cascade over the scanned pool.
///
/// The pool enters with the scan's PQ distances in `Scored::dist`. Each step
/// re-ranks the pool by a partial-precision distance and keeps its `keep`
/// best; the SURVIVING rows keep their original PQ distance in `dist` so the
/// exact stage's own pre-select (PQ-best `exact_top` when the pool exceeds
/// the cap) stays meaningful for any policy where `keep > exact_top`.
///
/// Returns the narrowed pool (ordered by the last step's partial ranking,
/// ascending) plus the trace. A disabled policy, an empty pool, or a pool
/// already within the keep-cut is a measured no-op.
pub fn run(
    pool: Vec<Scored>,
    rt: &StageRuntime,
    policy: &CascadePolicy,
) -> (Vec<Scored>, CascadeTrace) {
    let mut trace = CascadeTrace::default();
    if !policy.enabled || pool.is_empty() {
        return (pool, trace);
    }
    let mut current = pool;
    for step in &policy.steps {
        if step.keep == 0 || current.len() <= step.keep {
            // No-op step: record it so the accounting shows the pass-through
            // explicitly (an A/B diff must never wonder whether a stage ran).
            trace.steps.push(CascadeStepRun {
                name: format!("cascade:{}", step.name),
                entries_in: current.len(),
                kept: current.len(),
                elapsed_us: 0,
                cut_dist: 0.0,
                sampled_dims: 0,
            });
            continue;
        }
        let t = std::time::Instant::now();
        let entries_in = current.len();
        // F8: the configured sample is clamped at the index dimension — a
        // larger value would over-read the sampled coordinates AND record a
        // meaningless `sampled_dims` in the accounting the gap attribution
        // replays. The resolved value is what the trace and stats report.
        let dims = if step.dims == 0 {
            (rt.index.dim / 2).max(1)
        } else {
            step.dims.min(rt.index.dim).max(1)
        };
        // Score in ascending id order (the same access-pattern rationale as
        // the exact stage: the compressed rerank store is keyed by id, so
        // sequential ids touch sequential rows — the first (unsorted) cut of
        // this stage measured -45% QPS on DEEP1M np128/rr2000 because 2000
        // random row reads dominated the traffic it was supposed to save).
        current.sort_unstable_by_key(|c| c.id);
        let mut partial = vec![0.0f32; current.len()];
        let ids: Vec<u32> = current.iter().map(|c| c.id).collect();
        rt.index
            .rerank()
            .dist_partial_batch(&ids, rt.query, dims, &mut partial);
        // Keep-cut by (partial_dist bits | id) — the same total-order key the
        // bounded heap and the exact stage use (non-negative distances, so
        // to_bits orders like f32; id breaks ties deterministically).
        let mut ranked: Vec<(u64, Scored)> = current
            .into_iter()
            .zip(partial)
            .map(|(s, p)| {
                let p = if p.is_finite() { p } else { f32::INFINITY };
                ((p.to_bits() as u64) << 32 | s.id as u64, s)
            })
            .collect();
        ranked.select_nth_unstable_by_key(step.keep - 1, |(k, _)| *k);
        ranked.truncate(step.keep);
        ranked.sort_unstable_by_key(|(k, _)| *k);
        let cut = (ranked.last().unwrap().0 >> 32) as u32;
        let cut_dist = f32::from_bits(cut);
        trace.steps.push(CascadeStepRun {
            name: format!("cascade:{}", step.name),
            entries_in,
            kept: ranked.len(),
            elapsed_us: t.elapsed().as_micros() as u64,
            cut_dist,
            sampled_dims: dims,
        });
        current = ranked.into_iter().map(|(_, s)| s).collect();
    }
    (current, trace)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engines::config::L2Config;
    use crate::engines::index::{IvfIndex, RerankPrecision};

    fn build_test_index() -> IvfIndex {
        let dim = 32;
        let n = 3000;
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 6) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 8.0 + rng.gen::<f32>();
            }
        }
        let mut cfg = L2Config::default();
        cfg.index.nlist = 64;
        cfg.index.train_sample = 1500;
        cfg.index.kmeans_iters = 5;
        cfg.index.pq_iters = 5;
        IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap()
    }

    fn pool_for(index: &IvfIndex, ids: &[u32]) -> Vec<Scored> {
        let _ = index;
        ids.iter()
            .map(|&id| Scored {
                id,
                list: 0,
                pos: 0,
                dist: (id as f32) * 0.25,
            })
            .collect()
    }

    #[test]
    fn policy_resolution_reads_env_contract() {
        // Off by default; on with L2_CASCADE=1; the knobs are honored; junk
        // values fall back to the measured defaults.
        let off = resolve_from(|_| None);
        assert!(!off.enabled);
        let on = resolve_from(|k| match k {
            "L2_CASCADE" => Some("1".into()),
            "L2_CASCADE_KEEP" => Some("800".into()),
            "L2_CASCADE_DIMS" => Some("16".into()),
            _ => None,
        });
        assert!(on.enabled);
        assert_eq!(on.steps.len(), 1);
        assert_eq!(on.steps[0].keep, 800);
        assert_eq!(on.steps[0].dims, 16);
        assert_eq!(on.steps[0].name, "f16_prefix");
        let defaults = resolve_from(|k| (k == "L2_CASCADE").then(|| "true".into()));
        assert!(defaults.enabled);
        assert_eq!(defaults.steps[0].keep, 1200);
        assert_eq!(defaults.steps[0].dims, 0); // dim/2 at runtime
        let junk = resolve_from(|k| (k == "L2_CASCADE").then(|| "on".into()));
        assert!(junk.enabled);
        assert_eq!(junk.steps[0].keep, 1200);
        // F7 closure: keep=0 is honored as "the step is disabled" (the
        // CascadeStep doc contract) — NOT silently replaced by the default.
        let zero = resolve_from(|k| match k {
            "L2_CASCADE" => Some("1".into()),
            "L2_CASCADE_KEEP" => Some("0".into()),
            _ => None,
        });
        assert!(zero.enabled);
        assert_eq!(zero.steps[0].keep, 0);
    }

    #[test]
    fn disabled_or_small_pool_is_a_no_op() {
        let index = build_test_index();
        let query = vec![0.0f32; 32];
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        let pool = pool_for(&index, &[5, 3, 9]);
        let (out, trace) = run(pool.clone(), &rt, &CascadePolicy::default());
        assert_eq!(out.len(), 3);
        assert!(trace.steps.is_empty());
        // Enabled but the pool is already within the keep-cut: measured
        // pass-through (the trace records the no-op explicitly).
        let policy = CascadePolicy {
            enabled: true,
            steps: vec![CascadeStep::partial_f16(10, 0)],
        };
        let (out, trace) = run(pool, &rt, &policy);
        assert_eq!(out.len(), 3);
        assert_eq!(trace.steps.len(), 1);
        assert_eq!(trace.steps[0].entries_in, 3);
        assert_eq!(trace.steps[0].kept, 3);
    }

    #[test]
    fn keep_cut_is_deterministic_and_preserves_pq_distances() {
        let index = build_test_index();
        let query = vec![0.0f32; 32];
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        let ids: Vec<u32> = (0..500u32).collect();
        let pool = pool_for(&index, &ids);
        let policy = CascadePolicy {
            enabled: true,
            steps: vec![CascadeStep::partial_f16(50, 16)],
        };
        let (out, trace) = run(pool, &rt, &policy);
        assert_eq!(out.len(), 50);
        let step = &trace.steps[0];
        assert_eq!(step.entries_in, 500); // entries in
        assert_eq!(step.kept, 50); // kept
        assert!(step.cut_dist.is_finite());
        // Determinism: the same pool yields the same kept set (id set
        // equality), whatever the scan's input order was.
        let mut shuffled = pool_for(&index, &ids);
        shuffled.reverse();
        let (out2, _) = run(shuffled, &rt, &policy);
        let mut a: Vec<u32> = out.iter().map(|s| s.id).collect();
        let mut b: Vec<u32> = out2.iter().map(|s| s.id).collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "keep-cut must be input-order independent");
        // The PQ distance rides along on every survivor (the exact stage's
        // pre-select contract).
        for s in &out {
            assert!((s.dist - (s.id as f32) * 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn dims_are_clamped_at_the_index_dimension() {
        // F8 closure: a configured sample above the index dimension is
        // clamped at resolve/run time — the trace records the RESOLVED value
        // (what the gap attribution replays), never the raw over-read.
        let index = build_test_index();
        let query = vec![0.0f32; 32];
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        let pool = pool_for(&index, &[(0..200u32).collect::<Vec<_>>()].concat());
        for requested in [0usize, 1, 32, 33, 10_000] {
            let policy = CascadePolicy {
                enabled: true,
                steps: vec![CascadeStep::partial_f16(50, requested)],
            };
            let (out, trace) = run(pool.clone(), &rt, &policy);
            assert_eq!(out.len(), 50);
            let sampled = trace.steps[0].sampled_dims;
            assert!(
                sampled >= 1 && sampled <= index.dim,
                "requested {requested} resolved to sampled={sampled}, outside [1, dim={}]",
                index.dim
            );
            if requested == 0 {
                assert_eq!(sampled, index.dim / 2);
            } else if requested >= 1 && requested <= index.dim {
                assert_eq!(sampled, requested);
            } else {
                assert_eq!(sampled, index.dim);
            }
        }
    }

    #[test]
    fn keep_zero_resolves_to_a_disabled_step_not_the_default() {
        // F7 closure at the run level: keep=0 through the env resolver is a
        // disabled step — the pass-through is recorded, nothing is pruned.
        let policy = resolve_from(|k| match k {
            "L2_CASCADE" => Some("1".into()),
            "L2_CASCADE_KEEP" => Some("0".into()),
            _ => None,
        });
        assert_eq!(policy.steps[0].keep, 0);
        let index = build_test_index();
        let query = vec![0.0f32; 32];
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        let pool = pool_for(&index, &[1, 2, 3, 4, 5]);
        let (out, trace) = run(pool, &rt, &policy);
        assert_eq!(out.len(), 5, "keep=0 disables the step: nothing pruned");
        assert_eq!(trace.steps.len(), 1);
        assert_eq!(trace.steps[0].kept, trace.steps[0].entries_in);
    }

    #[test]
    fn cascade_narrows_toward_exact_neighbors_not_away() {
        // End-to-end sanity on a real index: the true nearest neighbors of a
        // query must survive a generous keep-cut taken over a pool that
        // contains them. (Recall on the FULL operating point is the A/B
        // measurement's job; this pins the mechanism.)
        let index = build_test_index();
        let query = index.rerank().row_f32(17);
        // A pool: everything from a few lists.
        let mut ids: Vec<u32> = Vec::new();
        for list in 0..3usize {
            let start = index.list_offsets()[list] as usize;
            let end = index.list_offsets()[list + 1] as usize;
            let block = &index.list_ids()[start..end];
            ids.extend_from_slice(block);
        }
        ids.sort_unstable();
        ids.dedup();
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        let policy = CascadePolicy {
            enabled: true,
            steps: vec![CascadeStep::partial_f16(100, 0)],
        };
        let (out, _) = run(pool_for(&index, &ids), &rt, &policy);
        // Exact check: exact top-10 of the pool must be a subset of the
        // cascade's top-100 by partial distance for a generous cut.
        let mut exact: Vec<(u32, f32)> = ids
            .iter()
            .map(|&id| {
                let d = index.rerank().dist(id, &query);
                (id, d)
            })
            .collect();
        exact.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let exact_top10: Vec<u32> = exact.iter().take(10).map(|&(id, _)| id).collect();
        let kept: Vec<u32> = out.iter().map(|s| s.id).collect();
        for id in exact_top10 {
            assert!(
                kept.contains(&id),
                "exact neighbor {id} pruned by the keep-cut"
            );
        }
    }
}
