//! The grid selector — stage-1 cost-pruned coarse sweep + stage-2 Pareto-min.
//!
//! # The two stages
//!
//! **Stage 1** cost-orders the grid (ascending scored-vectors work) and
//! MEASURES every second point (the coarse stride). The measurements fit
//! the [`CostModel`] (work → per-query latency).
//!
//! **Stage 2** decides which REMAINING points are worth measuring: a point
//! is measured when it can be the winner — cheaper than the best feasible
//! point so far, with a 25% margin for model error. If nothing is feasible
//! yet, EVERY remaining point is measured — the sweep is exhaustive before
//! an `Infeasible` verdict may exist (the purity contract: no silent miss,
//! and no unsupported refusal). Selection is the Pareto-min over the
//! FEASIBLE measured points: among the non-dominated (recall, cost) front,
//! the cheapest; ties break to the highest Wilson lower bound, then the
//! lowest work.
//!
//! # The cost axis (the reproducibility law)
//!
//! With NO latency budget (`budget_ms <= 0` — the default spec, the golden
//! fixture, and the certified boards' specs) the verdict consumes NO
//! wall-clock: both the stage-2 margin and the Pareto-min run on the
//! deterministic work proxy, so the sealed calibration decisions are
//! reproducible run-to-run and machine-load-independent. Wall-clock latency
//! is then measured and REPORTED only (the report's `latency_ms` and the
//! fitted cost model — both unsealed). With a latency budget the budget is
//! a wall-clock contract: the margin and the verdict stay latency-based and
//! the selection is machine-timed by necessity (disclosed, not hidden).
//!
//! The model prunes and orders — it never certifies. A selected point is
//! always a measured point.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use super::cost_model::CostModel;
use super::wilson::WilsonInterval;
use super::CalibError;

/// One operating point on the sweep grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct GridPoint {
    pub nprobe: usize,
    pub rerank: usize,
}

/// One MEASURED grid point (the raw evidence of the sweep).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measurement {
    pub point: GridPoint,
    /// Total hits found against ground truth over the whole sample.
    pub successes: usize,
    /// Total trials = n_queries × k.
    pub trials: usize,
    /// Mean wall-clock latency per query, milliseconds.
    pub latency_ms: f64,
    /// The scored-vectors work proxy of the point.
    pub work: f64,
}

impl Measurement {
    /// The point estimate of recall@k over the sample.
    pub fn recall_point(&self) -> f64 {
        if self.trials == 0 {
            0.0
        } else {
            self.successes as f64 / self.trials as f64
        }
    }

    /// The Wilson lower bound of the recall (the gate value).
    pub fn recall_lower_bound(&self, confidence: f64) -> f64 {
        WilsonInterval::at(self.successes, self.trials, confidence).lower
    }
}

/// The sweep verdict: the Pareto-min feasible point with its evidence.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub point: GridPoint,
    pub measurement: Measurement,
    pub recall_lb: f64,
    /// The fitted cost model (the stage-1 signal).
    pub cost_model: Option<CostModel>,
    pub grid_total: usize,
    pub measured_total: usize,
    /// Points the cost model pruned from measurement (recorded, not hidden).
    pub pruned_by_cost_model: usize,
}

/// The default sweep grid for an index of `nlist` built lists and `n`
/// vectors: the nprobe ladder (1/64 … 1/1 of nlist) × the rerank ladder
/// (200 … 8000, clamped to at least k and at most n). Deterministic,
/// deduplicated, ascending.
pub fn default_grid(nlist: usize, n: usize, k: usize) -> Vec<GridPoint> {
    let nlist = nlist.max(1);
    let mut probes: Vec<usize> = vec![
        (nlist / 64).max(1),
        (nlist / 32).max(1),
        (nlist / 16).max(1),
        (nlist / 8).max(1),
        (nlist / 4).max(1),
        (nlist / 2).max(1),
        nlist,
    ];
    probes.sort_unstable();
    probes.dedup();
    let reranks = [200usize, 500, 1000, 2000, 4000, 8000];
    let mut grid = Vec::with_capacity(probes.len() * reranks.len());
    for &np in &probes {
        for &rr in &reranks {
            let rr = rr.clamp(k.max(1), n.max(k.max(1)));
            grid.push(GridPoint {
                nprobe: np,
                rerank: rr,
            });
        }
    }
    grid.sort();
    grid.dedup();
    grid
}

/// The two-stage sweep. `measure` MUST actually run the pipeline at the
/// given point and return its measurement (the selector owns the protocol,
/// the caller owns the engine). `work_of` is the scored-vectors work proxy
/// the caller uses for its measurements — ONE axis for ordering, fitting,
/// and predicting. With no latency budget the verdict is latency-free (the
/// work proxy is the cost axis; see the module docs' reproducibility law).
pub fn select(
    grid: &[GridPoint],
    floor: f64,
    confidence: f64,
    budget_ms: f64,
    work_of: &dyn Fn(GridPoint) -> f64,
    measure: &mut dyn FnMut(GridPoint) -> Measurement,
) -> Result<Selection, CalibError> {
    if grid.is_empty() {
        return Err(CalibError::Infeasible {
            diagnosis: "the sweep grid is empty (no operating points to evaluate)".to_string(),
            suggestion:
                "check the index geometry: nlist and the vector count must both be positive"
                    .to_string(),
        });
    }
    // Cost-order (ascending work) — stage 1 walks the cheap end first.
    let mut order: Vec<(f64, usize)> = grid
        .iter()
        .enumerate()
        .map(|(i, &p)| (work_of(p), i))
        .collect();
    order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut measured: Vec<Option<Measurement>> = vec![None; grid.len()];
    let mut stage1_points: Vec<(f64, f64)> = Vec::new();

    // -- Stage 1: the coarse stride (every 2nd cost-ordered point). ----------
    for (stride_i, &(_, idx)) in order.iter().enumerate() {
        if stride_i % 2 != 0 {
            continue;
        }
        let point = grid[idx];
        let m = measure(point);
        stage1_points.push((m.work, m.latency_ms));
        measured[idx] = Some(m);
    }
    let cost_model = CostModel::fit(&stage1_points);

    // Feasibility (a measured point meets floor + budget).
    let is_feasible = |m: &Measurement| -> bool {
        m.recall_lower_bound(confidence) >= floor && (budget_ms <= 0.0 || m.latency_ms <= budget_ms)
    };
    let best_feasible_latency = |measured: &[Option<Measurement>]| -> Option<f64> {
        measured
            .iter()
            .flatten()
            .filter(|m| is_feasible(m))
            .map(|m| m.latency_ms)
            .fold(None, |acc: Option<f64>, l| {
                Some(match acc {
                    Some(b) => b.min(l),
                    None => l,
                })
            })
    };
    // The same fold on the deterministic work axis — the stage-2 margin and
    // the verdict consume it whenever the spec sets no latency budget (see
    // the reproducibility note in stage 2).
    let best_feasible_work = |measured: &[Option<Measurement>]| -> Option<f64> {
        measured
            .iter()
            .flatten()
            .filter(|m| is_feasible(m))
            .map(|m| m.work)
            .fold(None, |acc: Option<f64>, w| {
                Some(match acc {
                    Some(b) => b.min(w),
                    None => w,
                })
            })
    };

    // -- Stage 2: model-guided completion ------------------------------------
    // Measure a remaining point when it can win: under the latency budget and
    // cheaper than the current best feasible, with a 25% margin for model
    // error. When nothing is feasible yet, measure EVERYTHING — the sweep is
    // exhaustive before an Infeasible verdict may exist.
    //
    // The margin comparison runs on the verdict's OWN cost axis (below). With
    // no latency budget the verdict is latency-FREE: the sealed calibration
    // decisions (the chosen point + its recall evidence) must be REPRODUCIBLE
    // — the golden fixture pins the property — and no scheduler noise may be
    // able to flip a sealed decision. The work proxy is the deterministic
    // cost unit, so the 25% margin is applied to the best feasible point's
    // WORK, a quantity no measurement noise can move. The margin stays
    // winner-safe: a pruned point carries > 1.25× the best feasible point's
    // work, so even if measured and feasible it could never win a
    // work-ordered verdict. With a latency budget the margin stays on the
    // model-predicted latency (the budget is a wall-clock contract; the
    // machine-timed selection is then inherent and disclosed).
    let latency_free = budget_ms <= 0.0;
    let mut pruned = 0usize;
    for &(_, idx) in order.iter() {
        if measured[idx].is_some() {
            continue;
        }
        let point = grid[idx];
        let worth_measuring = if latency_free {
            match best_feasible_work(&measured) {
                // Nothing feasible yet → the sweep must stay exhaustive.
                None => true,
                Some(best_work) => work_of(point) <= best_work * 1.25,
            }
        } else {
            let predict_latency = cost_model.map(|cm| cm.predict(work_of(point)));
            let best = best_feasible_latency(&measured);
            match (best, predict_latency) {
                // Nothing feasible yet → the sweep must stay exhaustive.
                (None, _) => true,
                // No model signal → measure (never prune on a guess).
                (Some(_), None) => true,
                (Some(best_lat), Some(pred)) => pred <= best_lat * 1.25,
            }
        };
        if worth_measuring {
            let m = measure(point);
            measured[idx] = Some(m);
        } else {
            pruned += 1;
        }
    }

    // -- Verdict --------------------------------------------------------------
    let all: Vec<Measurement> = measured.iter().flatten().copied().collect();
    let feasible: Vec<Measurement> = all.iter().filter(|m| is_feasible(m)).copied().collect();
    if feasible.is_empty() {
        return Err(classify_infeasible(&all, floor, confidence, budget_ms));
    }
    // The verdict's cost axis: WORK when the spec sets no latency budget
    // (deterministic — the sealed chosen point must not depend on scheduler
    // noise), measured LATENCY under a budget (the budgeted quantity;
    // machine-timed by nature, disclosed in the module docs).
    let cost = |m: &Measurement| -> f64 {
        if latency_free {
            m.work
        } else {
            m.latency_ms
        }
    };
    // Pareto frontier over (recall_lb, cost): a point is dominated when
    // another feasible point has recall_lb ≥ and cost ≤ (one strict).
    let fes: Vec<(f64, f64, &Measurement)> = feasible
        .iter()
        .map(|m| (m.recall_lower_bound(confidence), cost(m), m))
        .collect();
    let mut frontier: Vec<&Measurement> = Vec::new();
    for &(r, c, m) in &fes {
        let dominated = fes
            .iter()
            .any(|&(r2, c2, _)| r2 >= r && c2 <= c && (r2 > r || c2 < c));
        if !dominated {
            frontier.push(m);
        }
    }
    // Pareto-min: the cheapest point on the front; ties → highest recall_lb,
    // then lowest work (the deterministic axis; on the work axis this arm is
    // unreachable — work is already the primary key). The sort is STABLE and
    // the front is built in grid order, so a full tie resolves to the
    // grid-ordered point — never to scheduler noise.
    frontier.sort_by(|a, b| {
        cost(a)
            .partial_cmp(&cost(b))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                b.recall_lower_bound(confidence)
                    .partial_cmp(&a.recall_lower_bound(confidence))
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(
                a.work
                    .partial_cmp(&b.work)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    let winner = frontier[0];
    Ok(Selection {
        point: winner.point,
        measurement: *winner,
        recall_lb: winner.recall_lower_bound(confidence),
        cost_model,
        grid_total: grid.len(),
        measured_total: all.len(),
        pruned_by_cost_model: pruned,
    })
}

/// The hard `Infeasible` verdict: a diagnosis naming the closest measured
/// point and its shortfall, and a suggestion naming the measured escape
/// hatch. Never a silent fallthrough to a default operating point.
pub fn classify_infeasible(
    measured: &[Measurement],
    floor: f64,
    confidence: f64,
    budget_ms: f64,
) -> CalibError {
    let best = measured.iter().max_by(|a, b| {
        a.recall_lower_bound(confidence)
            .partial_cmp(&b.recall_lower_bound(confidence))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let (diagnosis, suggestion) = match best {
        None => (
            "no operating point could be measured".to_string(),
            "check that the index is built and the sample is non-empty".to_string(),
        ),
        Some(m) => {
            let lb = m.recall_lower_bound(confidence);
            let shortfall = floor - lb;
            let budget_note = if budget_ms > 0.0 {
                format!(" (budget {budget_ms:.2} ms/query)")
            } else {
                String::new()
            };
            let suggestion = if shortfall <= 0.02 {
                // Close: the measured escape hatches, in measured order.
                format!(
                    "close miss ({:.4} vs floor {:.4}{}, shortfall {:.4}): \
                     enable residual PQ coding (quant.pq_residual), spill lists \
                     (index.spill >= 2), or raise the rerank pool beyond the grid",
                    lb, floor, budget_note, shortfall
                )
            } else {
                format!(
                    "far miss ({:.4} vs floor {:.4}{}, shortfall {:.4}): \
                     the geometry cannot reach this floor — rebuild with a finer \
                     PQ geometry (higher m / two-tier), probe deeper than the grid, \
                     or lower the floor to the measured bound plus margin",
                    lb, floor, budget_note, shortfall
                )
            };
            (
                format!(
                    "best measured point nprobe={} rerank={} recall_lb={:.4} \
                     (point est {:.4}, {} trials)",
                    m.point.nprobe,
                    m.point.rerank,
                    lb,
                    m.recall_point(),
                    m.trials
                ),
                suggestion,
            )
        }
    };
    CalibError::Infeasible {
        diagnosis,
        suggestion,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The work axis shared by ordering, fitting, and predicting.
    fn synth_work(point: GridPoint) -> f64 {
        (point.nprobe + point.rerank) as f64
    }

    /// A synthetic sweep where recall grows with nprobe and rerank and
    /// latency grows with work — the physics the selector is built for.
    fn synth_measure(point: GridPoint) -> Measurement {
        let work = synth_work(point);
        // Recall: saturating in the knobs; the cheap corner fails the floor.
        let r = 1.0 - (-(point.nprobe as f64 / 8.0 + point.rerank as f64 / 800.0)).exp();
        let successes = (r * 381.0).round() as usize; // 381 trials = the 0.99 gate
        let latency = 0.01 * work + 0.2;
        Measurement {
            point,
            successes,
            trials: 381,
            latency_ms: latency,
            work,
        }
    }

    #[test]
    fn selects_the_pareto_min_feasible_point() {
        let grid = default_grid(64, 100_000, 100);
        assert!(!grid.is_empty());
        let sel =
            select(&grid, 0.95, 0.95, 0.0, &synth_work, &mut synth_measure).expect("feasible grid");
        // The winner must meet the floor with Wilson confidence...
        assert!(sel.recall_lb >= 0.95);
        // ...and no CHEAPER measured point may also meet it (Pareto-min).
        let cheaper_feasible = |sel: &Selection| {
            // re-measure the cheaper half of the grid: any point with lower
            // work that meets the floor would dominate the winner.
            let mut bad = 0;
            for &p in &grid {
                let m = synth_measure(p);
                if m.work < sel.measurement.work
                    && m.recall_lower_bound(0.95) >= 0.95
                    && m.latency_ms <= sel.measurement.latency_ms
                {
                    bad += 1;
                }
            }
            bad
        };
        assert_eq!(cheaper_feasible(&sel), 0, "winner must be Pareto-min");
        assert!(sel.measured_total >= sel.grid_total / 2 - 1);
    }

    #[test]
    fn infeasible_is_hard_with_diagnosis_and_suggestion() {
        // A floor nothing can reach (recall saturates below 0.999999).
        let grid = default_grid(8, 10_000, 100);
        let err = select(&grid, 0.999999, 0.95, 0.0, &synth_work, &mut synth_measure)
            .expect_err("unreachable floor must refuse");
        match &err {
            CalibError::Infeasible {
                diagnosis,
                suggestion,
            } => {
                assert!(diagnosis.contains("recall_lb"));
                assert!(suggestion.contains("floor") || suggestion.contains("geometry"));
            }
            other => panic!("expected Infeasible, got {other:?}"),
        }
        // The refusal is exhaustive: every grid point was measured first.
        // (Re-run with a counting measure to prove it.)
        let mut count = 0usize;
        let _ = select(&grid, 0.999999, 0.95, 0.0, &synth_work, &mut |p| {
            count += 1;
            synth_measure(p)
        });
        assert_eq!(
            count,
            grid.len(),
            "an Infeasible verdict must be exhaustive"
        );
    }

    #[test]
    fn budget_gate_refuses_points_over_the_latency_ceiling() {
        let grid = default_grid(64, 100_000, 100);
        // Budget below the cheapest possible latency (0.01·work + 0.2 >= 0.2).
        let err = select(&grid, 0.5, 0.95, 0.1, &synth_work, &mut synth_measure)
            .expect_err("impossible budget must refuse");
        assert!(matches!(err, CalibError::Infeasible { .. }));
    }

    #[test]
    fn default_grid_shape() {
        let g = default_grid(2048, 1_000_000, 100);
        // 7 probe depths × 6 rerank steps = 42 points, deduplicated.
        assert_eq!(g.len(), 42);
        assert!(g.iter().all(|p| p.nprobe >= 1 && p.nprobe <= 2048));
        assert!(g.iter().all(|p| p.rerank >= 100 && p.rerank <= 1_000_000));
        // Tiny corpora clamp the rerank pool to n.
        let g2 = default_grid(8, 300, 100);
        assert!(g2.iter().all(|p| p.rerank <= 300));
    }
}
