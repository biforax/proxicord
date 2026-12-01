//! Checklist item 49 — 129-Dimensional Vectors (D=129).
//!
//! "SIFT1M + 1 tail-loop stress test."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=129 — 2 full AVX-512
//! registers plus a 1-wide spill. Not in the stress suite's boundary list:
//! the full probe plus the tail-dominance check (129 = 128 + 1: the last
//! coordinate is alone in its tail block). Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_129_boundary_probe() {
    dim_boundary_probe(129, 128, 49001);
}

#[test]
fn dim_129_last_coordinate_carries_its_full_contribution() {
    let d = 129usize;
    let mut vectors: Vec<f32> = Vec::new();
    let mut a = vec![0.05f32; d];
    a[128] = 0.0;
    let mut b = vec![0.05f32; d];
    b[128] = 6.0;
    vectors.extend_from_slice(&a);
    vectors.extend_from_slice(&b);
    let n = 2usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let d2 = index.rerank().dist(0, row(&vectors, d, 1));
    assert!(
        (d2 - 36.0).abs() <= 1e-4,
        "129th-lane-only difference: d2 = {d2}, must be 6.0^2 = 36.0"
    );
}
