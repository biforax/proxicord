//! Checklist item 44 — 31-Dimensional Vectors (D=31).
//!
//! "Unaligned tail test for 2x AVX-512 / 4x AVX2 unrolled loops."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=31 (three AVX-512
//! registers + a 7-wide tail). Not in the stress suite's boundary list:
//! the full probe plus the tail-dominance value check. Status:
//! IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_31_boundary_probe() {
    dim_boundary_probe(31, 128, 44001);
}

#[test]
fn dim_31_tail_spill_dominates_when_it_must() {
    let d = 31usize;
    let mut vectors: Vec<f32> = Vec::new();
    // Rows agreeing on coordinates 0..30, differing ONLY on the tail.
    let mut a = vec![0.25f32; d];
    a[30] = 0.0;
    let mut b = vec![0.25f32; d];
    b[30] = 4.0;
    vectors.extend_from_slice(&a);
    vectors.extend_from_slice(&b);
    let n = 2usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let d2 = index.rerank().dist(0, row(&vectors, d, 1));
    assert!(
        (d2 - 16.0).abs() <= 1e-5,
        "tail-only difference at dim 31: d2 = {d2}, must be 4.0^2 = 16.0"
    );
}
