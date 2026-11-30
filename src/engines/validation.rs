//! Validation Engine (blueprint §10.9 / §33).
//!
//! Recall@K against ground truth or a brute-force oracle, oracle-gap analysis
//! (production path vs safety path), determinism checks, and the certification
//! quality gates (blueprint §30.2).

use crate::core::types::Candidate;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallReport {
    pub queries: usize,
    pub k: usize,
    /// Mean recall@K over the evaluated queries.
    pub recall: f64,
    pub recall10: f64,
    pub recall20: f64,
    pub recall50: f64,
    pub recall100: f64,
    /// Fraction of queries where the ANN path missed a true neighbor.
    pub miss_rate: f64,
    /// Mean oracle gap: |production distance - safety distance| for the top-1.
    pub oracle_gap: f64,
    pub fallback_rate: f64,
    pub deterministic: bool,
}

/// Per-rank recall-loss analysis (oracle-gap diagnostics): for each rank
/// `1..=k`, the fraction of queries where the production path missed the
/// `rank`-th true neighbor — i.e. exactly WHERE recall leaks (routing losses
/// concentrate at low ranks, rerank/scan losses at high ranks).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleGapReport {
    pub queries: usize,
    pub k: usize,
    /// `k` entries: miss rate at rank 1..=k.
    pub miss_at_rank: Vec<f64>,
    /// Fraction of queries where production top-1 != exact top-1.
    pub top1_miss_rate: f64,
    /// Mean absolute distance gap between production and exact top-1.
    pub top1_distance_gap_mean: f64,
    /// Mean squared-L2 gap over the top-k (production vs exact distances).
    pub dist_gap_mean: f64,
}

/// Recall@K: fraction of the `k` true neighbors present in the results.
///
/// The same cutoff is applied to both sides: `k` nearest true neighbours vs
/// the first `k` returned hits, i.e. `|results[:k] ∩ gt[:k]| / k`. Measuring
/// the returned hits against the *whole* ground-truth row instead answers a
/// different question — "how many of the returned top-k appear anywhere in the
/// first `ground_truth.len()` neighbours" — which is not recall@k and is more
/// generous whenever the row is deeper than `k` (measured on sift1m with 100
/// neighbours per row: the whole-row form reported recall@10 = 1.0000 where the
/// true recall@10 is 0.9982). This definition is the one the cross-engine
/// harness computes for every engine (`scripts/run_full_metric_suite.py` and
/// `scripts/run_vector_engine_competition.py`, both `|ids[:k] ∩ gt[:k]| / k`),
/// so the engine's own numbers stay comparable with the harness's.
pub fn recall_at(results: &[Candidate], ground_truth: &[i32], k: usize) -> f64 {
    let k = k.min(ground_truth.len());
    if k == 0 {
        return 0.0;
    }
    let gt = &ground_truth[..k];
    let found = results
        .iter()
        .take(k)
        .filter(|c| gt.contains(&(c.id as i32)))
        .count();
    found as f64 / k as f64
}

pub struct ValidationEngine;

impl ValidationEngine {
    /// Evaluate recall against ground truth rows (`gt[i]` = `k` ints for query `i`).
    pub fn evaluate_recall(
        &self,
        results: &[Vec<Candidate>],
        ground_truth: &[Vec<i32>],
        k: usize,
    ) -> RecallReport {
        let queries = results.len().min(ground_truth.len());
        if queries == 0 {
            return RecallReport {
                queries: 0,
                k,
                recall: 0.0,
                recall10: 0.0,
                recall20: 0.0,
                recall50: 0.0,
                recall100: 0.0,
                miss_rate: 0.0,
                oracle_gap: 0.0,
                fallback_rate: 0.0,
                deterministic: false,
            };
        }
        let mut sum = 0.0f64;
        let mut sum10 = 0.0f64;
        let mut sum20 = 0.0f64;
        let mut sum50 = 0.0f64;
        let mut sum100 = 0.0f64;
        let mut misses = 0usize;
        for i in 0..queries {
            let r = &results[i];
            let gt = &ground_truth[i];
            sum += recall_at(r, gt, k);
            sum10 += recall_at(r, gt, 10);
            sum20 += recall_at(r, gt, 20);
            sum50 += recall_at(r, gt, 50);
            sum100 += recall_at(r, gt, 100);
            // Miss: the top-1 true neighbor is absent from the results.
            if !r.iter().any(|c| gt.first() == Some(&(c.id as i32))) {
                misses += 1;
            }
        }
        RecallReport {
            queries,
            k,
            recall: sum / queries as f64,
            recall10: sum10 / queries as f64,
            recall20: sum20 / queries as f64,
            recall50: sum50 / queries as f64,
            recall100: sum100 / queries as f64,
            miss_rate: misses as f64 / queries as f64,
            oracle_gap: 0.0,
            fallback_rate: 0.0,
            deterministic: false,
        }
    }

    /// Oracle-gap / loss-location diagnostics against an exact oracle:
    /// per-rank miss rates plus distance gaps. `exact` rows are the brute-force
    /// top-k (the oracle), `gt` the ground-truth id rows. This is the
    /// measurable version of "recall loss locations, candidate failures,
    /// reranking limitations" — a query whose true top-1 is missing shows a
    /// routing failure; losses that appear only at rank >= 20 indicate the
    /// scan/rerank budget, not routing.
    pub fn oracle_gap_report(
        &self,
        production: &[Vec<Candidate>],
        exact: &[Vec<Candidate>],
        ground_truth: &[Vec<i32>],
        k: usize,
    ) -> OracleGapReport {
        let queries = production.len().min(ground_truth.len()).min(exact.len());
        let k = k.clamp(1, 100);
        if queries == 0 {
            return OracleGapReport {
                queries: 0,
                k,
                miss_at_rank: vec![0.0; k],
                top1_miss_rate: 0.0,
                top1_distance_gap_mean: 0.0,
                dist_gap_mean: 0.0,
            };
        }
        let mut miss_rank = vec![0usize; k];
        let mut top1_miss = 0usize;
        let mut top1_gap = 0.0f64;
        let mut dist_gap = 0.0f64;
        for i in 0..queries {
            let r = &production[i];
            let gt = &ground_truth[i];
            let ex = &exact[i];
            for (rank, &truth_id) in gt.iter().take(k).enumerate() {
                if !r.iter().take(k).any(|c| c.id as i32 == truth_id) {
                    miss_rank[rank] += 1;
                }
            }
            if r.first().map(|c| c.id as i32) != gt.first().copied() {
                top1_miss += 1;
            }
            // Distance gap only over ids that both paths return (matched
            // candidates), so it measures ranking/score divergence, not
            // membership loss (which `miss_at_rank` already captures).
            if let (Some(p), Some(e)) = (r.first(), ex.first()) {
                top1_gap += (p.distance - e.distance).abs() as f64;
            }
            for c in r.iter().take(k) {
                if let Some(e) = ex.iter().find(|e| e.id == c.id) {
                    dist_gap += (c.distance - e.distance).abs() as f64;
                }
            }
        }
        OracleGapReport {
            queries,
            k,
            miss_at_rank: miss_rank
                .iter()
                .map(|&m| m as f64 / queries as f64)
                .collect(),
            top1_miss_rate: top1_miss as f64 / queries as f64,
            top1_distance_gap_mean: top1_gap / queries as f64,
            dist_gap_mean: dist_gap / (queries * k) as f64,
        }
    }

    /// Oracle gap analysis: compare production results to safety-path results
    /// and measure how often they disagree on the top-1 (blueprint §33.1).
    pub fn oracle_gap(
        &self,
        production: &[Vec<Candidate>],
        safety: &[Vec<Candidate>],
    ) -> (f64, f64) {
        let n = production.len().min(safety.len());
        if n == 0 {
            return (0.0, 0.0);
        }
        let mut disagree = 0usize;
        let mut dist_gap = 0.0f64;
        for i in 0..n {
            if production[i].first().map(|c| c.id) != safety[i].first().map(|c| c.id) {
                disagree += 1;
            }
            if let (Some(p), Some(s)) = (production[i].first(), safety[i].first()) {
                dist_gap += (p.distance - s.distance).abs() as f64;
            }
        }
        (disagree as f64 / n as f64, dist_gap / n as f64)
    }

    /// Determinism check: identical queries must produce identical results.
    pub fn deterministic(&self, run_a: &[Vec<Candidate>], run_b: &[Vec<Candidate>]) -> bool {
        run_a.len() == run_b.len()
            && run_a.iter().zip(run_b.iter()).all(|(a, b)| {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.id == y.id)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_is_correct() {
        let results = vec![
            Candidate {
                id: 1,
                distance: 0.1,
            },
            Candidate {
                id: 2,
                distance: 0.2,
            },
        ];
        let gt = vec![2i32, 1, 3];
        assert_eq!(recall_at(&results, &gt, 2), 1.0);
        assert_eq!(recall_at(&results, &gt, 3), 2.0 / 3.0);
    }

    /// The cutoff has to be the same on both sides. This test only passes when
    /// the ground truth is truncated to its first `k` entries: the returned hit
    /// `9` is a true neighbour, but only at rank 10, so it must not count
    /// towards recall@1 or recall@2. Measuring the results against the whole
    /// row (the pre-fix behaviour) returned 1.0 for both and hid the difference.
    #[test]
    fn recall_uses_the_same_cutoff_on_results_and_ground_truth() {
        let results = vec![
            Candidate {
                id: 9,
                distance: 0.1,
            },
            Candidate {
                id: 1,
                distance: 0.2,
            },
        ];
        // 10 neighbours: 9 is the LAST true neighbour, 1 is the first.
        let gt = vec![1i32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        // k = 1: results[:1] = {9}, gt[:1] = {1} -> no hit.
        assert_eq!(recall_at(&results, &gt, 1), 0.0);
        // k = 2: results[:2] = {9, 1}, gt[:2] = {1, 2} -> one hit out of two.
        assert_eq!(recall_at(&results, &gt, 2), 0.5);
        // k = 10 (the full row): both returned hits are true neighbours.
        assert_eq!(recall_at(&results, &gt, 10), 0.2);
        // A k larger than the row is clamped to the row (unchanged behaviour).
        assert_eq!(recall_at(&results, &gt, 99), 0.2);
    }

    #[test]
    fn oracle_gap_counts_disagreement() {
        let v = ValidationEngine;
        let a = vec![vec![Candidate {
            id: 1,
            distance: 0.1,
        }]];
        let b = vec![vec![Candidate {
            id: 2,
            distance: 0.2,
        }]];
        let (disagree, _gap) = v.oracle_gap(&a, &b);
        assert_eq!(disagree, 1.0);
        let (disagree, _) = v.oracle_gap(&a, &a);
        assert_eq!(disagree, 0.0);
    }

    #[test]
    fn determinism_check() {
        let v = ValidationEngine;
        let a = vec![vec![Candidate {
            id: 1,
            distance: 0.1,
        }]];
        assert!(v.deterministic(&a, &a));
        let b = vec![vec![Candidate {
            id: 2,
            distance: 0.1,
        }]];
        assert!(!v.deterministic(&a, &b));
    }

    #[test]
    fn recall_report_includes_20_and_50() {
        // 2026-08-12: recall@20/@50 are part of the standard report.
        let v = ValidationEngine;
        let results = vec![vec![
            Candidate {
                id: 1,
                distance: 0.0,
            },
            Candidate {
                id: 2,
                distance: 1.0,
            },
        ]];
        let gt = vec![(1i32..=100).collect()];
        let rep = v.evaluate_recall(&results, &gt, 100);
        assert_eq!(rep.recall20, 0.1); // 2 found of 20 gt slots
        assert_eq!(rep.recall50, 0.04); // 2 of 50
    }

    #[test]
    fn oracle_gap_report_locates_loss_rank() {
        // A production path that misses the true top-1 must report it at
        // rank 0 and a top-1 miss rate of 1.0; a path that only loses the
        // 20th neighbor must show the loss at rank 19, not rank 0.
        let v = ValidationEngine;
        let mk = |ids: Vec<u32>| {
            ids.into_iter()
                .enumerate()
                .map(|(i, id)| Candidate {
                    id,
                    distance: i as f32,
                })
                .collect::<Vec<_>>()
        };
        let gt: Vec<i32> = (0..100).collect();
        // Exact oracle = identity.
        let exact = vec![mk((0..100).collect())];
        // Production misses id 0 (true top-1) but keeps the rest.
        let prod = vec![mk((1..101).collect())];
        let rep = v.oracle_gap_report(&prod, &exact, std::slice::from_ref(&gt), 100);
        assert_eq!(rep.top1_miss_rate, 1.0);
        assert_eq!(rep.miss_at_rank[0], 1.0);
        assert_eq!(rep.miss_at_rank[19], 0.0); // id 19 present in prod (1..=100)
        assert_eq!(rep.miss_at_rank[20], 0.0); // id 20 present (prod has 1..=100)
                                               // Loss at rank 50 only: production = identity shifted at 50.
        let mut ids: Vec<u32> = (0..100).collect();
        ids[50] = 999;
        let prod2 = vec![mk(ids)];
        let rep2 = v.oracle_gap_report(&prod2, &exact, std::slice::from_ref(&gt), 100);
        assert_eq!(rep2.top1_miss_rate, 0.0);
        assert_eq!(rep2.miss_at_rank[50], 1.0);
        assert_eq!(rep2.miss_at_rank[49], 0.0);
    }
}
