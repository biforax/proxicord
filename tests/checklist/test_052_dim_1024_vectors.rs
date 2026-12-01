//! Checklist item 52 — 1024-Dimensional Vectors (D=1024).
//!
//! "Standard BGE-large / Cohere embedding size check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=1024 (n=64; OPQ
//! disabled for a bounded build). Not in the stress suite's boundary list:
//! the full probe. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_1024_boundary_probe() {
    dim_boundary_probe(1024, 64, 52001);
}

#[test]
fn dim_1024_value_fidelity() {
    let d = 1024usize;
    let n = 64usize;
    let vectors = corpus(n, d, 52002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let q = row(&vectors, d, 5).to_vec();
    for h in index.exact_search(&q, 3) {
        let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
        assert!(
            (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "dim 1024: distance {} vs f64 reference {ref_d}",
            h.1
        );
    }
}
