//! Checklist item 48 — 128-Dimensional Vectors (D=128).
//!
//! "Exact SIFT1M dimensionality check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=128 (SIFT1M). Not
//! in the stress suite's boundary list: the full probe plus a value
//! battery. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_128_boundary_probe() {
    dim_boundary_probe(128, 256, 48001);
}

#[test]
fn dim_128_pipeline_distances_are_exact() {
    let d = 128usize;
    let n = 128usize;
    let vectors = corpus(n, d, 48002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = row(&vectors, d, 77).to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, 10);
    assert_wellformed(&hits, 10, n);
    assert_self_rank1(&hits, 77);
    for h in &hits {
        let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
        assert!(
            (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "dim 128: distance {} vs f64 reference {ref_d}",
            h.1
        );
    }
}
