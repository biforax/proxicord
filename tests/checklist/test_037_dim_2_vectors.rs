//! Checklist item 37 — 2-Dimensional Vectors (D=2).
//!
//! "Verify graph/index construction on 2D planar data."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=2 on planar data.
//! EXTENDS the stress_suite pin (dim 2 self-retrieval only): the full
//! probe (build, self-retrieval, parity, f64 fidelity) plus the planar
//! Pythagoras contract on a grid: distances between grid points equal the
//! exact dx^2 + dy^2. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_2_boundary_probe() {
    dim_boundary_probe(2, 256, 37001);
}

#[test]
fn dim_2_planar_distances_are_exact_pythagoras() {
    let d = 2usize;
    // A 6x6 grid on the plane (row-major).
    let mut vectors: Vec<f32> = Vec::new();
    for gy in 0..6 {
        for gx in 0..6 {
            vectors.extend_from_slice(&[gx as f32 * 1.5, gy as f32 * 2.5]);
        }
    }
    let n = 36usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    // Query = grid point (2, 3): check every other grid point.
    let q = [3.0f32, 7.5];
    let q_idx = 3 * 6 + 2;
    for i in 0..n {
        let gx = (i % 6) as f32 * 1.5;
        let gy = (i / 6) as f32 * 2.5;
        let expect = (gx - 3.0) * (gx - 3.0) + (gy - 7.5) * (gy - 7.5);
        let d2 = index.rerank().dist(i as u32, &q);
        assert!(
            (d2 - expect).abs() <= 1e-4 * (1.0 + expect.abs()),
            "grid point ({gx},{gy}): d2 = {d2}, Pythagoras = {expect}"
        );
    }
    assert_eq!(index.exact_search(&q, 1)[0].0, q_idx as u32);
}
