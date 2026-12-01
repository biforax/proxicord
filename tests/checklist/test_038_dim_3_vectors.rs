//! Checklist item 38 — 3-Dimensional Vectors (D=3).
//!
//! "Test odd, non-power-of-two tiny dimension."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=3. EXTENDS the
//! stress_suite pin (dim 3 self-retrieval only): the full probe plus a
//! 3-D Pythagoras value check on lattice points. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_3_boundary_probe() {
    dim_boundary_probe(3, 256, 38001);
}

#[test]
fn dim_3_lattice_distances_are_exact_pythagoras() {
    let d = 3usize;
    let mut vectors: Vec<f32> = Vec::new();
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..4 {
                vectors.extend_from_slice(&[x as f32, y as f32, z as f32]);
            }
        }
    }
    let n = 64usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let q = [1.0f32, 2.0, 3.0];
    for i in 0..n {
        let (x, y, z) = (
            (i / 16) as f32,
            ((i / 4) % 4) as f32,
            (i % 4) as f32,
        );
        let expect = (x - 1.0) * (x - 1.0) + (y - 2.0) * (y - 2.0) + (z - 3.0) * (z - 3.0);
        let d2 = index.rerank().dist(i as u32, &q);
        assert!(
            (d2 - expect).abs() <= 1e-5 * (1.0 + expect.abs()),
            "lattice ({x},{y},{z}): d2 = {d2}, expectation {expect}"
        );
    }
    // The query's own lattice point (1,2,3) is index 1*16 + 2*4 + 3 = 27.
    assert_eq!(index.exact_search(&q, 1)[0].0, 27);
}
