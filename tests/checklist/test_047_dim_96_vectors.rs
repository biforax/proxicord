//! Checklist item 47 — 96-Dimensional Vectors (D=96).
//!
//! "Exact DEEP1M dimensionality check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=96 (the production
//! corpus dimensionality — DEEP1M). Not in the stress suite's boundary
//! list: the full probe plus a value battery. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_96_boundary_probe() {
    dim_boundary_probe(96, 256, 47001);
}

#[test]
fn dim_96_pipeline_distances_are_exact() {
    let d = 96usize;
    let n = 128usize;
    let vectors = corpus(n, d, 47002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = row(&vectors, d, 11).to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, 10);
    assert_wellformed(&hits, 10, n);
    assert_self_rank1(&hits, 11);
    for h in &hits {
        let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
        assert!(
            (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "dim 96: distance {} vs f64 reference {ref_d}",
            h.1
        );
    }
}
