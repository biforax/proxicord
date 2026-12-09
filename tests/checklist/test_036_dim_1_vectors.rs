//! Checklist item 36 — 1-Dimensional Vectors (D=1).
//!
//! "Build, insert, and query 1D vectors (scalar fallback test)."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=1 (PQ subdim
//! collapses to 1). EXTENDS the stress_suite pin (which covers dim 1
//! self-retrieval only): here the full probe runs (build, self-retrieval,
//! pipeline-vs-exact-scan parity, f64 distance fidelity) plus the 1-D
//! scalar contract: the squared distance is exactly (x - y)^2 — the
//! scalar-fallback value, not a lane artifact. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_1_boundary_probe() {
    dim_boundary_probe(1, 256, 36001);
}

#[test]
fn dim_1_distance_is_the_exact_scalar_square() {
    let d = 1usize;
    // Four 1-D rows; distances to the query must equal the plain scalar
    // (x - y)^2 to the last ulp.
    let vectors: Vec<f32> = vec![-2.0, 0.5, 1.25, 3.0];
    let cfg = fast_cfg(4, d);
    let index = build(&vectors, d, &cfg);
    let q = [1.5f32];
    let expect = [12.25f32, 1.0, 0.0625, 2.25];
    for (i, e) in expect.iter().enumerate() {
        let d2 = index.rerank().dist(i as u32, &q);
        assert_eq!(
            d2,
            *e,
            "1-D d2(x={v}, q=1.5) = {d2}, must be {e}",
            v = vectors[i]
        );
    }
}
