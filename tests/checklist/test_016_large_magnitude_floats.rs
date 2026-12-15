//! Checklist item 16 — Large Magnitude Floats.
//!
//! "Insert 1e18 values in L2 distance to test for intermediate x^2 overflow
//! to Inf."
//!
//! Adaptation to proxicord: the engine builds from a flat f32 buffer. At
//! dim 8, 1e18-scale values keep every intermediate square (max (2e18)^2 =
//! 4e36) and the sum (max ~3.2e37) below f32::MAX (3.4e38), so ALL
//! distances must stay finite — the honest f32-semantics pin. The engine's
//! distances must match the algebraic values within f32 relative epsilon,
//! the ordering must be preserved, and the self distance must be exactly
//! 0.0. NaN anywhere is a FINDING. Status: ADAPTED (pin observed f32
//! semantics — finite distances, ordering; Inf would be a FINDING at this
//! magnitude).

use crate::px_common::*;

#[test]
fn large_magnitude_distances_stay_finite_and_exact() {
    let d = 8usize;
    let mut vectors: Vec<f32> = Vec::new();
    // Row 0: all 1e18.
    vectors.extend(std::iter::repeat(1e18f32).take(d));
    // Row 1: all 1.5e18.
    vectors.extend(std::iter::repeat(1.5e18f32).take(d));
    // Row 2: all 1e18, one coordinate perturbed by 1e15 (0.1% of scale).
    let mut r2 = vec![1e18f32; d];
    r2[3] = 1e18 + 1e15;
    vectors.extend_from_slice(&r2);
    // Row 3: all 1.0 (normal scale).
    vectors.extend(std::iter::repeat(1.0f32).take(d));
    let n = 4usize;
    let cfg = fast_cfg(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("1e18 corpus: build refused: {e}"));
    let rerank = index.rerank();

    // Self distances exactly 0 (diff 0 squares to 0 — no overflow path).
    for i in 0..n {
        let d2 = rerank.dist(i as u32, row(&vectors, d, i));
        assert!(d2.is_finite(), "row {i}: self distance {d2} not finite");
        assert_eq!(d2, 0.0);
    }

    // Every cross distance is finite and matches the algebraic value.
    for i in 0..n {
        for j in 0..n {
            let d2 = rerank.dist(i as u32, row(&vectors, d, j));
            assert!(
                d2.is_finite() && d2 >= 0.0,
                "d2({i},{j}) = {d2}: must stay finite and non-negative (FINDING if NaN)"
            );
            let ref_d = l2sq_f64(row(&vectors, d, i), row(&vectors, d, j));
            assert!(
                (d2 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "d2({i},{j}) = {d2} vs f64 reference {ref_d}"
            );
        }
    }

    // Ordering: the perturbed sibling (row 2) is much closer to row 0 than
    // the 1.5e18 row and the 1.0 row.
    let d2_sib = rerank.dist(0, row(&vectors, d, 2));
    let d2_15 = rerank.dist(0, row(&vectors, d, 1));
    let d2_one = rerank.dist(0, row(&vectors, d, 3));
    assert!(
        d2_sib < d2_15 && d2_15 < d2_one,
        "ordering: sibling {d2_sib} < 1.5e18 row {d2_15} < 1.0 row {d2_one}"
    );
}

#[test]
fn large_magnitude_pipeline_search_preserves_ordering() {
    let d = 8usize;
    let n = 32usize;
    let mut vectors = corpus(n, d, 16001); // rows 0..31 normal scale
                                           // Row 0 becomes a 1e18-scale row.
    for x in vectors.iter_mut().take(d) {
        *x = 1e18 + (*x as f64) as f32;
    }
    let cfg = fast_cfg(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("mixed 1e18 corpus: build refused: {e}"));
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = row(&vectors, d, 0).to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, n);
    for (id, dist) in &hits {
        assert!((*id as usize) < n);
        assert!(
            dist.is_finite(),
            "distance {dist} not finite (FINDING if NaN)"
        );
    }
    for w in hits.windows(2) {
        assert!(w[0].1 <= w[1].1, "answer must ascend");
    }
    assert_self_rank1(&hits, 0);
}
