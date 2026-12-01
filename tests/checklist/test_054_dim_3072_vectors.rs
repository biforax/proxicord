//! Checklist item 54 — 3072-Dimensional Vectors (D=3072).
//!
//! "High-dimensional text-embedding-3-large check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=3072 at n=64 (the
//! OPQ corpus floor skips the rotation at this shape and it is disabled
//! explicitly for a bounded build). Not in the stress suite's boundary
//! list: the full probe. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_3072_boundary_probe() {
    dim_boundary_probe(3072, 64, 54001);
}

#[test]
fn dim_3072_value_fidelity() {
    let d = 3072usize;
    let n = 64usize;
    let vectors = corpus(n, d, 54002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let q = row(&vectors, d, 9).to_vec();
    for h in index.exact_search(&q, 3) {
        let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
        assert!(
            (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "dim 3072: distance {} vs f64 reference {ref_d}",
            h.1
        );
    }
}
