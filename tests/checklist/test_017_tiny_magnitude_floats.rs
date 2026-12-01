//! Checklist item 17 — Tiny Magnitude Floats.
//!
//! "Insert 1e-20 values in L2 distance to test for underflow to 0.0."
//!
//! Adaptation to proxicord: 1e-20 is NORMAL in f32 but its square (1e-40)
//! is SUBNORMAL — the squared-distance accumulation may underflow to 0.0
//! (flush-to-zero) or retain the subnormal value; both are legal f32
//! semantics. The pinned sane behavior: no panic, all distances finite and
//! non-negative, self distances exactly 0.0, and the ORDERING across
//! magnitude decades is preserved (a 100x-magnitude gap must dominate any
//! subnormal noise). Underflow to 0.0 between near-twin rows is accepted
//! observed behavior, not a FINDING. Status: ADAPTED (pin observed f32
//! semantics).

use crate::px_common::*;

#[test]
fn tiny_magnitude_distances_stay_sane_and_ordered() {
    let d = 8usize;
    let mut vectors: Vec<f32> = Vec::new();
    // Rows 0..7: k * 1e-20 (twin scale, distinct rows).
    for k in 0..8usize {
        vectors.extend(std::iter::repeat((k + 1) as f32 * 1e-20).take(d));
    }
    // Row 8: 1e-18 (100x bigger) — a real decade gap.
    vectors.extend(std::iter::repeat(1e-18f32).take(d));
    // Row 9: 1.0 (a normal-magnitude anchor).
    vectors.extend(std::iter::repeat(1.0f32).take(d));
    let n = 10usize;
    let cfg = fast_cfg(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("1e-20 corpus: build refused: {e}"));
    let rerank = index.rerank();

    // Sanity: finite, non-negative, self exactly 0.
    for i in 0..n {
        for j in 0..n {
            let d2 = rerank.dist(i as u32, row(&vectors, d, j));
            assert!(
                d2.is_finite() && d2 >= 0.0,
                "d2({i},{j}) = {d2}: must be finite and non-negative"
            );
        }
        assert_eq!(rerank.dist(i as u32, row(&vectors, d, i)), 0.0);
    }

    // The decade gap must dominate: d2(1e-20 row, 1e-18 row) is ~
    // d * (1e-18)^2 = 8e-36 (normal, representable) — strictly greater
    // than the twin-scale distances (which underflow to <= 1e-35).
    let d2_decade = rerank.dist(0, row(&vectors, d, 8));
    assert!(
        d2_decade > 0.0 && d2_decade >= 1e-38,
        "the 100x decade gap must produce a real distance, got {d2_decade}"
    );
    for j in 0..8usize {
        let d2_twin = rerank.dist(0, row(&vectors, d, j));
        assert!(
            d2_decade > d2_twin,
            "ordering: decade gap {d2_decade} must exceed twin-scale distance {d2_twin}"
        );
    }

    // The normal anchor is farthest of all.
    let d2_anchor = rerank.dist(0, row(&vectors, d, 9));
    assert!(
        d2_anchor > d2_decade,
        "the 1.0 anchor must be farther than the 1e-18 row"
    );
}
