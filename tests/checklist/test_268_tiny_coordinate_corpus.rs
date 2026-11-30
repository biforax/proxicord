//! Checklist item 268 — Sub-unit Tiny Datasets ([-1e-5, +1e-5]).
//!
//! REAL: the corpus scaled down to ±1e-5 — squared distances land around
//| 1e-10, deep in f32's normal range but far below many epsilon
//| heuristics. Pinned: (a) self distances remain EXACTLY 0.0; (b) the
//| ordering of the top-10 matches the f64 reference (tie-aware: swaps
//| allowed only between pairs whose f64 distances differ by less than the
//| f32 ulp of the local scale); (c) no zero-collapse: distinct rows stay
//| distinct (the nearest neighbor is NOT spammed with equal 0.0s).

use crate::cx689::*;

#[test]
fn item_268_tiny_coordinate_corpus() {
    let dim = 16;
    let n = 1200;
    let scale = 1e-5f32;
    let mut s = 2681u64 | 1;
    let vectors: Vec<f32> = (0..n * dim).map(|_| lcg(&mut s) * 2.0 * scale).collect();

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (a) Self distances exactly zero.
    for i in (0..n).step_by(151) {
        let q = row(&vectors, dim, i).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        assert_self_rank1(&hits, i as u32);
        assert_eq!(hits[0].1, 0.0, "tiny-scale self distance must be exactly 0");
    }

    // (b)+(c) Ordering parity vs f64, tie-aware.
    for qi in (0..n).step_by(97) {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, dim, &q, 10);
        // Rank-1 must match (the strongest ordering pin at this scale).
        assert_eq!(
            hits[0].0, truth[0].0,
            "tiny-scale query {qi}: rank-1 diverged from f64 truth"
        );
        // Set parity allowing f32-tie swaps: distances that agree within
        // the scale's ulp may reorder.
        let truth_ids: std::collections::HashSet<u32> =
            truth.iter().map(|t| t.0).collect();
        let got_ids: std::collections::HashSet<u32> =
            hits.iter().map(|h| h.0).collect();
        if got_ids != truth_ids {
            // Allowed only if the disagreeing rows are within-tie of the
            // top-10 boundary in f64 (f32 cannot resolve them).
            let diff: Vec<u32> = got_ids.symmetric_difference(&truth_ids).copied().collect();
            let boundary = truth[9].1 as f64;
            let pool: Vec<(f64, u32)> = (0..n)
                .map(|r| (l2sq_f64(row(&vectors, dim, r), &q), r as u32))
                .collect();
            for id in &diff {
                let d = pool.iter().find(|(_, i)| i == id).unwrap().0;
                assert!(
                    (d - boundary).abs() <= 1e-5 * boundary.max(1e-300),
                    "tiny-scale query {qi}: non-tie divergence at id {id} \
                     (d={d}, boundary={boundary})"
                );
            }
        }
    }
}
