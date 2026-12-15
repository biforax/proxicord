//! Checklist item 24 — Single-Dimension Dominance.
//!
//! "One dimension is 100.0, all others 0.0; verify distance matches
//! |x1 - x2|."
//!
//! Adaptation to proxicord: the engine returns SQUARED L2, so the pinned
//! quantity is (x1 - x2)^2 = |x1 - x2|^2 on the dominant axis. The pin:
//! with axis-0 values in {0, 50, 100, 150} and tiny noise on the other
//! axes, distances to the [100, 0, ...] query match the dominant-axis
//! algebra to within 1% (the noise contribution is bounded) and the
//! dominant value wins the ordering. Status: IMPLEMENTED (L2 native).

use crate::px_common::*;

#[test]
fn dominant_axis_distance_matches_the_axis_algebra() {
    let d = 16usize;
    let axis_vals = [0.0f32, 50.0, 100.0, 150.0];
    let mut vectors: Vec<f32> = Vec::new();
    for (i, v) in axis_vals.iter().enumerate() {
        let mut row = vec![0.0f32; d];
        row[0] = *v;
        // Tiny secondary noise so the "all others 0.0" assumption is not
        // load-bearing beyond the 1% tolerance.
        let mut s = 24001u64 + i as u64;
        for c in row.iter_mut().skip(1) {
            *c = lcg(&mut s) * 0.01;
        }
        vectors.extend_from_slice(&row);
    }
    let n = axis_vals.len();
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    let q = {
        let mut row = vec![0.0f32; d];
        row[0] = 100.0;
        row
    };

    for (i, v) in axis_vals.iter().enumerate() {
        let d2 = index.rerank().dist(i as u32, &q);
        let expect = (100.0 - v) * (100.0 - v);
        // 1% tolerance covers the 15 tiny secondary axes' noise.
        assert!(
            (d2 - expect).abs() <= 0.01 * expect.max(1.0),
            "axis value {v}: d2 = {d2}, dominant-axis expectation {expect} (= |x1-x2|^2)"
        );
    }

    // Ordering: the [100, ...] row is rank 1 (it IS the query); 50 and 150
    // tie at 2500; 0 is last at 10000.
    let hits = index.exact_search(&q, n);
    assert_eq!(hits[0].0, 2, "the identical row must be rank 1");
    assert_eq!(hits[n - 1].0, 0, "the 0-row must be farthest");
}

#[test]
fn equal_total_norms_tie_from_the_origin_and_split_exactly_off_axis() {
    // A dominant-axis vector [100, 0, ...] and an evenly-spread vector of
    // the SAME total norm: from the origin L2 sees only the norm, so both
    // distances must be exactly 10000 (a genuine norm tie); from an
    // off-axis query [50, 0, ...] the two distances split, each matching
    // its exact algebra.
    let d = 8usize;
    let mut vectors: Vec<f32> = Vec::new();
    vectors.extend_from_slice(&[100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]); // dominant
    let even = 100.0f32 / (d as f32).sqrt();
    vectors.extend_from_slice(&vec![even; d]); // same norm, spread
    let n = 2usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    // From the origin: both are exactly ||w||^2 = 10000.
    let origin = vec![0.0f32; d];
    let d2_dom0 = index.rerank().dist(0, &origin);
    let d2_even0 = index.rerank().dist(1, &origin);
    assert!((d2_dom0 - 10000.0).abs() <= 1e-2, "dominant row: {d2_dom0}");
    assert!(
        (d2_even0 - 10000.0).abs() <= 1e-2,
        "spread row: {d2_even0} (norm-only tie)"
    );

    // From [50, 0, ...]: exact per-vector algebra (f64 references).
    let q = {
        let mut row = vec![0.0f32; d];
        row[0] = 50.0;
        row
    };
    let d2_dom = index.rerank().dist(0, &q);
    let d2_even = index.rerank().dist(1, &q);
    let ref_dom = l2sq_f64(row(&vectors, d, 0), &q);
    let ref_even = l2sq_f64(row(&vectors, d, 1), &q);
    assert!(
        (d2_dom as f64 - ref_dom).abs() <= 1e-6 * (1.0 + ref_dom.abs()),
        "dominant-axis d2 {d2_dom} vs algebra {ref_dom} (= 2500 = |50-100|^2)"
    );
    assert!(
        (d2_even as f64 - ref_even).abs() <= 1e-6 * (1.0 + ref_even.abs()),
        "spread-row d2 {d2_even} vs algebra {ref_even}"
    );
    assert!(
        d2_dom < d2_even,
        "the dominant-axis row (50 vs 100 on axis 0) must be CLOSER to the \
         off-axis query than the spread row (whose every axis is 35.36 away \
         from 0): {d2_dom} vs {d2_even}"
    );
}
