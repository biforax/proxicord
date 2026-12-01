//! Checklist item 43 — 17-Dimensional Vectors (D=17).
//!
//! "One float spill over AVX-512 width."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=17 — the 17th float
//! exercises the spill/tail path. Not in the stress suite's boundary list:
//! the full probe plus a targeted value check where the tail coordinate
//! carries the DOMINANT difference (a dropped tail lane would collapse the
//! distance). Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_17_boundary_probe() {
    dim_boundary_probe(17, 128, 43001);
}

#[test]
fn dim_17_tail_spill_dominates_when_it_must() {
    let d = 17usize;
    let mut vectors: Vec<f32> = Vec::new();
    // Row 0/1 agree on coordinates 0..16 and differ ONLY on the tail
    // coordinate 16 (the AVX-512 spill lane): the distance must be the
    // tail's contribution alone.
    let mut a = vec![0.5f32; d];
    a[16] = 0.0;
    let mut b = vec![0.5f32; d];
    b[16] = 3.0;
    vectors.extend_from_slice(&a);
    vectors.extend_from_slice(&b);
    // Row 2: differs by 1.0 on EVERY coordinate (a "wide" competitor).
    let mut c = vec![1.5f32; d];
    c[16] = 4.0;
    vectors.extend_from_slice(&c);
    let n = 3usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    let d2_tail = index.rerank().dist(0, row(&vectors, d, 1));
    assert!(
        (d2_tail - 9.0).abs() <= 1e-5,
        "tail-only difference: d2 = {d2_tail}, must be 3.0^2 = 9.0 — \
         a dropped spill lane would report 0.0"
    );
    let d2_wide = index.rerank().dist(0, row(&vectors, d, 2));
    // 16 full lanes at 1.0^2 each + the tail lane at 4.0^2 = 32.0.
    assert!(
        (d2_wide - 32.0).abs() <= 1e-5,
        "wide difference (1.0 on every full lane, 4.0 on the tail): d2 = {d2_wide}, \
         must be 16 * 1.0 + 4.0^2 = 32.0"
    );
    assert!(d2_tail < d2_wide);
}
