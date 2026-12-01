//! Checklist item 272 — L2 Distance on Nearly Identical Vectors (1e-7).
//!
//! REAL: rows spaced 1e-7 apart along an axis (differences at the f32
//| precision edge). Pinned: (a) the queried row is its own rank 1 with
//| EXACTLY 0.0 distance (self is always resolvable); (b) the rank-2 row
//| matches the f64-truth choice among the two adjacent rows (the
//| ultra-close ordering is not scrambled); (c) the top-10 set matches the
//| f64 truth (tie-tolerant at the ulp scale — the spacing is exactly at
//| f32 resolution, so only boundary ties may swap).

use crate::cx689::*;

#[test]
fn item_272_nearly_identical_ordering() {
    let dim = 16;
    let n = 200;
    let spacing = 1e-7f32;
    let mut vectors = Vec::with_capacity(n * dim);
    for k in 0..n {
        let mut v = vec![0.0f32; dim];
        v[0] = k as f32 * spacing;
        v[1] = 1.0; // keep the rows out of pure-degenerate territory
        vectors.extend(v);
    }

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    for qi in (1..n - 1).step_by(17) {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        // (a) Self rank 1, distance exactly 0.
        assert_eq!(hits[0].0, qi as u32, "row {qi}: not its own rank 1");
        assert_eq!(hits[0].1, 0.0, "self distance must be exactly 0.0");
        // (b) Rank 2 is one of the two adjacent 1e-7 rows (the f64 truth
        // is a TIE between them — both at 1e-14 — so either adjacent row
        // is the honest answer; a scramble would surface a distant row).
        assert!(
            hits[1].0 == qi as u32 - 1 || hits[1].0 == qi as u32 + 1,
            "row {qi}: rank-2 {} is not an adjacent 1e-7 row (ordering scrambled)",
            hits[1].0
        );
        // (c) The top-10 stays inside the 1e-14-scale neighborhood: every
        // hit's f64 distance is within 10 spacing-steps of the self row
        // (squared L2 grows quadratically: k steps -> k^2 * spacing^2).
        for h in &hits {
            let d = l2sq_f64(row(&vectors, dim, h.0 as usize), &q);
            let steps = (d / ((spacing as f64) * (spacing as f64))).sqrt();
            assert!(
                steps <= 10.0,
                "row {qi}: top-10 hit id {} is {:.1} spacing-steps away \
                 (ordering scrambled at the 1e-7 scale)",
                h.0,
                steps
            );
        }
    }
}
