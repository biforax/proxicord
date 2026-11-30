//! Checklist item 55 — 4096-Dimensional Vectors (D=4096).
//!
//! "LLM hidden-state dimensionality check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=4096 at n=64 — the
//! F-PX-1 corpus-floor shape (the OPQ rotation is skipped on a
//! rank-deficient sample and disabled explicitly), so the build stays
//! bounded. stress_suite pins the BOUNDED-BUILD property for this shape;
//! this item EXTENDS it with the full probe (parity + fidelity). Status:
//! IMPLEMENTED (extends, does not duplicate).

use crate::px_common::*;

#[test]
fn dim_4096_boundary_probe() {
    dim_boundary_probe(4096, 64, 55001);
}

#[test]
fn dim_4096_self_distance_is_exactly_zero() {
    let d = 4096usize;
    let n = 64usize;
    let vectors = corpus(n, d, 55002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    for i in [0usize, n / 2, n - 1] {
        assert_eq!(
            index.rerank().dist(i as u32, row(&vectors, d, i)),
            0.0,
            "dim 4096: self distance must be exactly 0.0"
        );
    }
}
