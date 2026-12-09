//! Pipeline orchestration (blueprint §17.2).
//!
//! Runs the stage ladder over the scanned candidate set with early exit and a
//! wall-clock budget. Stage outcomes are recorded for the work accounting
//! (blueprint §21.1).

use crate::engines::config::PipelineConfig;
use crate::pipeline::stages::{default_stages, PipelineStage, Scored, StageRuntime};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;
#[cfg(target_arch = "wasm32")]
use web_time::Instant;

#[derive(Debug, Default)]
pub struct PipelineOutcome {
    /// Final ranked candidates (id + distance), ascending.
    pub final_candidates: Vec<Scored>,
    pub stage_times_us: Vec<(String, u64)>,
    /// Candidate count entering each stage.
    pub stage_entries: Vec<(String, usize)>,
    pub early_exited: bool,
    /// Candidate cascade (audit contract): pool size after the last cascade
    /// step (0 = the cascade was not enabled for this query).
    pub cascade_kept: usize,
    /// The last cascade step's partial-distance keep-cut (0.0 = not applied).
    pub cascade_cut_dist: f32,
    /// F16 coordinates the cascade's partial re-score sampled.
    pub cascade_sampled_dims: usize,
    /// TRUE when a step actually narrowed the pool (kept < entries in) —
    /// a real keep-cut was applied (F8: distinguishes real cuts from the
    /// 0.0 no-op sentinel).
    pub cascade_ran: bool,
}

/// Run the stage ladder.
///
/// `exact_top` bounds the exact-rerank stage's candidate count (the
/// per-path rerank budget clamped by the global `exact_rerank_top`); it is
/// what makes the fast lane cheap — easy queries only exact-score their
/// PQ-best prefix instead of the full global cap.
pub fn execute(
    scanned: Vec<Scored>,
    rt: &StageRuntime,
    k: usize,
    cfg: &PipelineConfig,
    time_budget_us: u64,
    exact_top: usize,
) -> PipelineOutcome {
    let deadline = if time_budget_us > 0 {
        Some(Instant::now() + std::time::Duration::from_micros(time_budget_us))
    } else {
        None
    };
    let mut outcome = PipelineOutcome::default();
    let mut current = scanned;
    let has_binary = rt.index.binary().is_some();
    let mut stages: Vec<PipelineStage> = default_stages(k, cfg, exact_top, has_binary);

    if current.is_empty() {
        return outcome;
    }

    let n_stages = stages.len();
    for i in 0..n_stages {
        if let Some(d) = deadline {
            if Instant::now() >= d {
                outcome.early_exited = true;
                break;
            }
        }
        let entry = current.len();
        let t = Instant::now();
        // Take ownership of the current set, run the stage, put the result back.
        let next = {
            let stage = &mut stages[i];
            stage.process(std::mem::take(&mut current), rt)
        };
        let elapsed_us = t.elapsed().as_micros() as u64;
        let name = stages[i].name().to_string();
        // The cascade records per-step entries (name includes the step), so
        // the generic stage record is only pushed for the other stages.
        if name != "cascade" {
            outcome.stage_times_us.push((name, elapsed_us));
            outcome
                .stage_entries
                .push((name_of(stages[i].name()), entry));
        }
        record_cascade_trace(&stages[i], &mut outcome);
        if next.is_empty() {
            current = next;
            break;
        }
        // Early exit: stages whose capacity already covers the set are no-ops;
        // if the next stage would not reduce anything, skip straight to the
        // final exact rerank (early exit, blueprint §17.4). The candidate
        // cascade is NOT skippable: it runs on this path too (its whole
        // purpose is narrowing the pool the exact stage scores — on the
        // production operating point the early-exit jump is the common path).
        if i + 1 < n_stages && next.len() <= cfg.residual_top {
            if let Some(d) = deadline {
                if Instant::now() >= d {
                    outcome.final_candidates = next;
                    outcome.early_exited = true;
                    return outcome;
                }
            }
            // Run any cascade stages that sit between here and the exact
            // stage (at most one today; the ladder supports a chain). The
            // per-step trace is the only record pushed (no generic duplicate).
            let mut pool = next;
            for j in (i + 1)..n_stages {
                if let crate::pipeline::stages::PipelineStage::Cascade(_) = &stages[j] {
                    if let Some(d) = deadline {
                        if Instant::now() >= d {
                            break;
                        }
                    }
                    pool = {
                        let stage = &mut stages[j];
                        stage.process(std::mem::take(&mut pool), rt)
                    };
                    record_cascade_trace(&stages[j], &mut outcome);
                }
            }
            let entry = pool.len();
            let t = Instant::now();
            let final_candidates = {
                let exact = stages.last_mut().unwrap();
                exact.process(pool, rt)
            };
            let elapsed_us = t.elapsed().as_micros() as u64;
            outcome
                .stage_times_us
                .push(("exact_rerank".to_string(), elapsed_us));
            outcome
                .stage_entries
                .push(("exact_rerank".to_string(), entry));
            outcome.final_candidates = final_candidates;
            outcome.early_exited = true;
            return outcome;
        }
        current = next;
    }
    outcome.final_candidates = current;
    outcome
}

/// Merge a cascade stage's per-step trace into the outcome (the accounting
/// the A/B artifact and the gap diagnostics read).
fn record_cascade_trace(
    stage: &crate::pipeline::stages::PipelineStage,
    outcome: &mut PipelineOutcome,
) {
    if let crate::pipeline::stages::PipelineStage::Cascade(c) = stage {
        for step in &c.trace.steps {
            outcome
                .stage_times_us
                .push((step.name.clone(), step.elapsed_us));
            outcome
                .stage_entries
                .push((step.name.clone(), step.entries_in));
            outcome.cascade_kept = step.kept;
            outcome.cascade_cut_dist = step.cut_dist;
            outcome.cascade_sampled_dims = step.sampled_dims;
            // A real keep-cut = the step narrowed the pool. No-op
            // pass-throughs (kept == entries in) do not set it: their cut
            // distance is not a pruning boundary.
            if step.kept < step.entries_in {
                outcome.cascade_ran = true;
            }
        }
    }
}

fn name_of(name: &'static str) -> String {
    name.to_string()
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

    #[test]
    fn pipeline_runs_end_to_end() {
        let index = build_test_index();
        let query = vec![0.0f32; 32];
        let cfg = PipelineConfig::default();
        // Simulate a scan result: exact rerank must still recover top-k.
        let scanned: Vec<Scored> = (0..index.n)
            .map(|id| Scored {
                id: id as u32,
                list: (id % index.nlist) as u32,
                pos: 0,
                dist: 1.0,
            })
            .collect();
        let rt = StageRuntime {
            index: &index,
            query: &query,
        };
        let out = execute(scanned, &rt, 10, &cfg, 0, cfg.exact_rerank_top);
        assert!(!out.final_candidates.is_empty());
        assert!(out.final_candidates.len() <= 10);
        // Early exit should have triggered (scanned set is big, exact stage ran).
        assert!(!out.stage_entries.is_empty());
    }
}
