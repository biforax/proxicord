//! Checklist item 45 — 63-Dimensional Vectors (D=63).
//!
//! "Cache-line boundary minus 4 bytes."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=63. stress_suite
//! covers dims 63/64/65 with SELF-RETRIEVAL only — this item EXTENDS with
//! the full probe (parity, f64 fidelity) plus the tail-dominance value
//! check on the 63rd lane. Status: IMPLEMENTED (extends, does not
//! duplicate).

use crate::px_common::*;

#[test]
fn dim_63_boundary_probe() {
    dim_boundary_probe(63, 128, 45001);
}

#[test]
fn dim_63_tail_lane_carries_its_full_contribution() {
    let d = 63usize;
    let mut vectors: Vec<f32> = Vec::new();
    let mut a = vec![0.1f32; d];
    a[62] = 0.0;
    let mut b = vec![0.1f32; d];
    b[62] = 5.0;
    vectors.extend_from_slice(&a);
    vectors.extend_from_slice(&b);
    let n = 2usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let d2 = index.rerank().dist(0, row(&vectors, d, 1));
    assert!(
        (d2 - 25.0).abs() <= 1e-4,
        "63rd-lane-only difference: d2 = {d2}, must be 5.0^2 = 25.0"
    );
}
