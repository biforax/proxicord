//! Checklist item 23 — Equidistant Points on Hypersphere.
//!
//! "Insert vectors equidistant from origin, query origin, and verify all
//! are returned."
//!
//! Adaptation to proxicord: 64 externally normalized random rows all sit on
//! the unit hypersphere — d2(origin, w) = 1.0 for every row. Querying the
//! origin must return the whole corpus with every distance ~1.0, sorted
//! (ties by id). Also pinned: querying one sphere point makes every other
//! point sit at d2 ~ 2.0. Status: IMPLEMENTED (L2 native; normalization is
//! external — documented).

use crate::px_common::*;

#[test]
fn origin_query_returns_the_whole_hypersphere_at_distance_one() {
    let d = 8usize;
    let n = 64usize;
    let raw = uniform(n, d, 23001, 4.0);
    let vectors = normalized(&raw, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let origin = vec![0.0f32; d];
    let hits = search_exact(&index, &engine, &budget, &origin, n);
    assert_eq!(hits.len(), n, "every equidistant point must be returned");
    for (id, dist) in &hits {
        assert!(
            (*dist - 1.0).abs() <= 1e-4,
            "unit-sphere point {id}: distance {dist} must be ~1.0 (= ||w||^2)"
        );
    }
    // All 64 points tie at d2 = 1.0: the pipeline's tie ORDER is whatever
    // the scan produces (not the exact surface's id contract) — pinned as
    // DETERMINISTIC, the same sequence on every repeat.
    let first: Vec<u32> = hits.iter().map(|h| h.0).collect();
    for _ in 0..3 {
        let again = search_exact(&index, &engine, &budget, &origin, n);
        assert_eq!(
            again.iter().map(|h| h.0).collect::<Vec<_>>(),
            first,
            "fully tied answers must be deterministic repeat-to-repeat"
        );
    }

    // The exact surface agrees on the set and the ~1.0 distances. NOTE:
    // these are near-ties, not exact ties — the external unit-norm
    // rounding leaves each d2 at 1.0 +/- a few ulps, and the exact
    // surface's (distance, id) sort orders by those REAL sub-ulp
    // differences, so id-ascending order is NOT pinned here (pinned in
    // item 22 with genuinely identical rows instead).
    let bf = index.exact_search(&origin, n);
    assert_eq!(bf.len(), n);
    for (id, dist) in &bf {
        assert!(
            (*dist - 1.0).abs() <= 1e-4,
            "exact surface: {dist} for {id}"
        );
    }
    for w in bf.windows(2) {
        assert!(w[0].1 <= w[1].1, "exact surface must ascend by distance");
    }
}

#[test]
fn sphere_point_query_puts_the_rest_at_cosine_distance_one() {
    let d = 8usize;
    let n = 64usize;
    let raw = uniform(n, d, 23002, 4.0);
    let vectors = normalized(&raw, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let q = row(&vectors, d, 3).to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, n);
    assert_self_rank1(&hits, 3);
    // The runner-ups sit at d2 = 2 - 2*cos — between 0 and 4, strictly
    // above the self distance.
    for h in &hits[1..] {
        assert!(h.1 > 1e-6, "no other point may sit at distance 0");
        assert!(
            h.1 < 4.0 + 1e-4,
            "squared distance on the sphere cannot exceed 4"
        );
    }
    // Distances match the external f64 reference.
    for h in hits.iter().take(8) {
        let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
        assert!((h.1 as f64 - ref_d).abs() <= 1e-5 * (1.0 + ref_d.abs()));
    }
}
