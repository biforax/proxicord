//! Checklist item 50 — 384-Dimensional Vectors (D=384).
//!
//! "Standard MiniLM embedding size check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=384. Not in the
//! stress suite's boundary list: the full probe (n=64 keeps the build
//! bounded; the OPQ floor would skip the rotation at this shape anyway and
//! it is disabled explicitly). Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_384_boundary_probe() {
    dim_boundary_probe(384, 64, 50001);
}

#[test]
fn dim_384_self_and_value_checks() {
    let d = 384usize;
    let n = 64usize;
    let vectors = corpus(n, d, 50002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    // Self distance exactly 0 on the F32 rerank store.
    for i in [0usize, n / 2, n - 1] {
        assert_eq!(
            index.rerank().dist(i as u32, row(&vectors, d, i)),
            0.0,
            "dim 384: self distance must be exactly 0.0"
        );
    }
    // Value fidelity on the top-3 of a mid-corpus query.
    let q = row(&vectors, d, n / 2).to_vec();
    for h in index.exact_search(&q, 3) {
        let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
        assert!(
            (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "dim 384: distance {} vs f64 reference {ref_d}",
            h.1
        );
    }
}
