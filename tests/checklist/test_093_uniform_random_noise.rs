//! Checklist item 93 — Uniform Random Noise (Curse of Dimensionality).
//!
//! "Benchmark recall and latency on pure uniform random 128D vectors (hardest
//! case for ANN)."
//!
//! ADAPTATION (budget: n=600, d=128 — the checklist's scale is out of
//! budget): the honest pins on the hardest distribution are (a) the build
//! completes bounded, (b) the exact-budget answer is exact (recall@10 == 1.0
//! vs f64 truth — no NaN/Inf anywhere), (c) self-retrieval at rank 1, and
//! (d) the recall-vs-nprobe curve at [8, 32, 128] is MEASURED and REPORTED
//! (uniform 128D is where approximate recall legitimately degrades — the
//! numbers are printed for the breaker, only the non-decreasing property is
//! asserted since probing more lists is a superset operation). Status:
//! ADAPTED.

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_093_uniform_128d_hardest_case() {
    let d = 128usize;
    let n = 600usize;
    let vectors = uniform(n, d, 1093, 1.0);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 16;
    cfg.index.kmeans_iters = 6;
    cfg.index.pq_iters = 4;
    let t0 = Instant::now();
    let index = build(&vectors, d, &cfg);
    let build_ms = t0.elapsed().as_millis();
    assert!(
        build_ms < 120_000,
        "the 128D build must stay bounded ({build_ms}ms)"
    );
    let built = nlist_built(&index, d);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (b)+(c) Exactness on the hardest distribution: sampled queries.
    for qi in [0usize, 300, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, qi as u32);
        let truth = brute_f64(&vectors, d, &q, 10);
        assert_eq!(
            recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>()),
            1.0,
            "exact-budget recall@10 must be exact even on uniform 128D (query {qi})"
        );
        for (id, dist) in &hits {
            let ref_d = l2sq_f64(row(&vectors, d, *id as usize), &q);
            assert!(
                (*dist as f64 - ref_d).abs() <= 1e-3 * (1.0 + ref_d.abs()),
                "128D distance {dist} vs f64 {ref_d} (id {id})"
            );
        }
    }

    // (d) The recall/nprobe curve: measured, reported, non-decreasing.
    let mut prev = -1.0f64;
    for nprobe in [8usize, 32, 128] {
        let b = PathBudget {
            nprobe: nprobe.min(built),
            ..budget
        };
        let t = Instant::now();
        let mut total = 0.0f64;
        for qi in (0..n).step_by(60) {
            let q = vectors[qi * d..(qi + 1) * d].to_vec();
            let (hits, _) = engine
                .search(&index, &q, 10, &b, ExecutionPath::Balanced)
                .expect("sweep query");
            let truth = brute_f64(&vectors, d, &q, 10);
            total += recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        }
        let avg = total / ((n + 59) / 60) as f64;
        let lat = t.elapsed().as_millis();
        println!(
            "item 93 (informational): uniform 128D n={n} nprobe={nprobe} -> avg recall@10 = {avg:.3}, {}ms",
            lat
        );
        assert!(
            avg >= prev,
            "recall must be non-decreasing in nprobe (superset argument)"
        );
        prev = avg;
    }
}
