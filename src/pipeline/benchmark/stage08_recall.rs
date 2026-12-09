//! Stage 08 — Recall evaluation.
//!
//! Recall is computed ONLY against the exact ground truth that exists on
//! disk — never invented, never estimated from a sample of itself. Where GT
//! is absent the result is the explicit `measured: false` state with the
//! methodology string "not measured: <reason>", and the manifest carries it
//! as such. `queries processed` (stage 07) and `GT matches` (here) are
//! different counters and are never conflated.
//!
//! recall@k = mean over queries of |ANN top-k ∩ GT top-k| / k
//!            (the standard set-intersection definition; k ≤ GT topk).

use super::{
    ErrorKind, PipelineCtx, PipelineError, PipelineStage, Prepared, RecallEval, SearchEval,
};
use crate::engines::benchmark::Ivecs;

pub fn run(
    ctx: &PipelineCtx,
    search: &SearchEval,
    prep: &Prepared,
) -> Result<RecallEval, PipelineError> {
    let stage = PipelineStage::RecallEval;
    if ctx.cancelled() {
        return Err(PipelineError::new(stage, ErrorKind::Cancelled, "cancelled"));
    }

    let gt_path = match &prep.gt_path {
        Some(p) => p.clone(),
        None => {
            let r = RecallEval::not_measured("no ground truth file in the dataset");
            ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
                name: "recall_measured".into(),
                value: 0.0,
                unit: crate::events::Unit::Ratio,
                kind: crate::events::MetricKind::Derived,
            });
            ctx.warn(
                "no ground truth: recall is reported as Not measured (never invented); \
                 latency/QPS metrics stand on their own",
            );
            return Ok(r);
        }
    };

    let gt = Ivecs::load(&gt_path, None).map_err(|e| {
        let kind = match e {
            crate::engines::benchmark::DatasetError::Cancelled => ErrorKind::Cancelled,
            _ => ErrorKind::MalformedFile,
        };
        PipelineError::new(stage, kind, format!("ground truth load: {e}"))
    })?;
    if gt.n == 0 {
        return Err(PipelineError::new(
            stage,
            ErrorKind::MalformedFile,
            "ground truth file has zero rows",
        ));
    }

    let n = search.queries_processed.min(gt.n);
    let gt_topk = gt.dim;
    if n < search.queries_processed {
        ctx.warn(format!(
            "ground truth covers only {n} of {} processed queries; recall is computed on \
             the covered subset and disclosed as such",
            search.queries_processed
        ));
    }

    // recall@k is measurable only for k <= GT topk.
    let ks = [1usize, 10, 20, 50, 100];
    let mut recalls = std::collections::BTreeMap::new();
    for &k in &ks {
        if k <= gt_topk {
            let r = (0..n)
                .map(|i| {
                    let hits = &search.results[i];
                    let truth = gt.row(i);
                    recall_at(hits, truth, k)
                })
                .sum::<f64>()
                / n.max(1) as f64;
            recalls.insert(k, r);
            ctx.emit(super::event::BenchmarkEvent::MetricUpdated {
                name: format!("recall@{k}"),
                value: r,
                unit: crate::events::Unit::Ratio,
                kind: crate::events::MetricKind::Derived,
            });
        }
    }

    let methodology = format!(
        "recall@k = mean over {n} queries of |ANN top-k ∩ exact GT top-k| / k; GT: {} \
         (top-{gt_topk}, exact brute-force per the dataset's GT generator); measured k: {:?}",
        gt_path.display(),
        recalls.keys().copied().collect::<Vec<_>>(),
    );

    Ok(RecallEval {
        measured: !recalls.is_empty(),
        recall1: *recalls.get(&1).unwrap_or(&0.0),
        recall10: *recalls.get(&10).unwrap_or(&0.0),
        recall20: *recalls.get(&20).unwrap_or(&0.0),
        recall50: *recalls.get(&50).unwrap_or(&0.0),
        recall100: *recalls.get(&100).unwrap_or(&0.0),
        methodology,
        gt_path: Some(gt_path),
    })
}

/// |ANN top-k ∩ GT top-k| / k — the standard set-intersection recall.
fn recall_at(hits: &[crate::core::types::Candidate], truth: &[i32], k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    let top: std::collections::HashSet<u32> = truth
        .iter()
        .take(k)
        .filter_map(|v| u32::try_from(*v).ok())
        .collect();
    let found = hits.iter().take(k).filter(|c| top.contains(&c.id)).count();
    found as f64 / k as f64
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{make_ctx, stub_fingerprint, TempDir};
    use super::*;
    use crate::core::types::Candidate;
    use crate::pipeline::benchmark::PipelineConfig;

    fn write_ivecs(path: &std::path::Path, rows: &[(usize, Vec<i32>)], topk: usize) {
        let mut buf = Vec::new();
        for (_, ids) in rows {
            buf.extend_from_slice(&(topk as i32).to_le_bytes());
            for j in 0..topk {
                let id = ids.get(j).copied().unwrap_or(0);
                buf.extend_from_slice(&(id as i32).to_le_bytes());
            }
        }
        std::fs::write(path, buf).unwrap();
    }

    fn dummy_search(n: usize, hits_of: impl Fn(usize) -> Vec<Candidate>) -> SearchEval {
        SearchEval {
            protocol: crate::pipeline::benchmark::Protocol::Sustained,
            passes: Vec::new(),
            p50_us: 0,
            p95_us: 0,
            p99_us: 0,
            qps: 1.0,
            lats_us: vec![100; n],
            results: (0..n).map(hits_of).collect(),
            fallbacks: 0,
            scored_sum: 0,
            rss_mb: 1.0,
            wall_sec: 1.0,
            queries_processed: n,
            errors: vec![],
            k: 10,
            min_us: 100,
            max_us: 100,
            distance_kernel_us: 0.0,
            routing_us: 0.0,
            rerank_us: 0.0,
            visited_mean: 0.0,
            meta: crate::engines::benchmark::PassMeta::from_allocation(
                &crate::engines::benchmark::WorkerAllocation {
                    workers_requested: 1,
                    pinning_requested: false,
                    pinning_applied: false,
                    affinity_mask: 0,
                    affinity_cores: 0,
                    pool_capacity: 1,
                    workers_created: 1,
                    clamp_reason: None,
                },
                0,
            ),
        }
    }

    #[test]
    fn recall_computes_per_k_and_is_bound_by_gt_topk() {
        let g = TempDir::new("px_stage08");
        // GT topk = 4: recall@10/20/50/100 are NOT measurable.
        let ids: Vec<Vec<i32>> = (0..4)
            .map(|q| {
                vec![
                    (q * 10) as i32,
                    (q * 10 + 1) as i32,
                    (q * 10 + 2) as i32,
                    999,
                ]
            })
            .collect();
        let rows: Vec<(usize, Vec<i32>)> = ids
            .iter()
            .enumerate()
            .map(|(i, v)| (i, v.clone()))
            .collect();
        write_ivecs(&g.dir.join("gt.ivecs"), &rows, 4);

        // ANN returns ids 0,1,2 correctly for query 0 (3 of GT top-3 in the
        // first 3), and garbage elsewhere.
        let search = dummy_search(4, |q| {
            if q == 0 {
                vec![
                    Candidate {
                        id: 0,
                        distance: 0.1,
                    },
                    Candidate {
                        id: 1,
                        distance: 0.2,
                    },
                    Candidate {
                        id: 2,
                        distance: 0.3,
                    },
                    Candidate {
                        id: 500,
                        distance: 0.4,
                    },
                ]
            } else {
                vec![
                    Candidate {
                        id: 12345,
                        distance: 0.1,
                    },
                    Candidate {
                        id: 6789,
                        distance: 0.2,
                    },
                ]
            }
        });
        let cfg = PipelineConfig::default();
        let ctx = make_ctx(cfg, &g.dir.join("run"));
        let prep = Prepared {
            base_path: g.dir.join("b"),
            query_path: None,
            gt_path: Some(g.dir.join("gt.ivecs")),
            base_fp: stub_fingerprint(),
            query_fp: None,
            gt_fp: None,
            converted: false,
            notes: vec![],
        };
        let rec = run(&ctx, &search, &prep).unwrap();
        assert!(rec.measured);
        // recall@1: query 0 hit id 0 (in GT top-1) -> 1.0; others miss -> 0.
        assert!((rec.recall1 - 0.25).abs() < 1e-9);
        // recall@4: query 0 has 3/4; others 0.
        let r4_expected = 3.0 / 4.0 / 4.0;
        // (recall@4 is not one of the reported ks; use recall@10 which is
        // above gt_topk and therefore 0/unmeasured in the struct.)
        assert_eq!(rec.recall10, 0.0);
        assert_eq!(rec.recall100, 0.0);
        assert!(rec.methodology.contains("top-4"));
        let _ = r4_expected;
    }

    #[test]
    fn missing_gt_is_explicit_not_measured() {
        let g = TempDir::new("px_stage08_nogt");
        let ctx = make_ctx(PipelineConfig::default(), &g.dir.join("run"));
        let search = dummy_search(3, |_| {
            vec![Candidate {
                id: 1,
                distance: 0.1,
            }]
        });
        let prep = Prepared {
            base_path: g.dir.join("b"),
            query_path: None,
            gt_path: None,
            base_fp: stub_fingerprint(),
            query_fp: None,
            gt_fp: None,
            converted: false,
            notes: vec![],
        };
        let rec = run(&ctx, &search, &prep).unwrap();
        assert!(!rec.measured);
        assert!(rec.methodology.contains("not measured"));
        assert!(ctx.warnings().iter().any(|w| w.contains("Not measured")));
    }

    #[test]
    fn corrupted_gt_rows_are_a_named_error_not_zero_recall() {
        let g = TempDir::new("px_stage08_badgt");
        // A GT row with a negative id: stage 03 would catch it, but stage 08
        // also guards (ids cast-fail -> treated as out-of-set, and the row is
        // still real). Here the load itself is truncated: 1.5 rows.
        let mut buf = Vec::new();
        buf.extend_from_slice(&4i32.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&3i32.to_le_bytes());
        buf.extend_from_slice(&4i32.to_le_bytes());
        buf.extend_from_slice(&[0u8; 6]);
        std::fs::write(g.dir.join("gt.ivecs"), buf).unwrap();
        let ctx = make_ctx(PipelineConfig::default(), &g.dir.join("run"));
        let search = dummy_search(2, |_| {
            vec![Candidate {
                id: 1,
                distance: 0.1,
            }]
        });
        let prep = Prepared {
            base_path: g.dir.join("b"),
            query_path: None,
            gt_path: Some(g.dir.join("gt.ivecs")),
            base_fp: stub_fingerprint(),
            query_fp: None,
            gt_fp: None,
            converted: false,
            notes: vec![],
        };
        // The RC reader refuses a size that is not whole records.
        let res = run(&ctx, &search, &prep);
        assert!(res.is_err(), "truncated GT must not silently score 0");
    }
}
