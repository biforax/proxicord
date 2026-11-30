//! Checklist item 1 — L2 Exact Zero.
//!
//! "Query a vector with itself and verify distance is 0.0 (within
//! floating-point epsilon)."
//!
//! Adaptation to proxicord: L2 (squared L2) is the engine's first-class
//! metric. Three surfaces are pinned: (a) the exact rerank store scores a
//! row against itself at exactly 0.0 on the F32 store; (b) the full
//! retrieval pipeline under an exact budget returns the query's own row at
//! rank 1 with distance ~0; (c) `exact_search` (the brute-force surface)
//! agrees. Status: IMPLEMENTED (L2 is native).

use crate::px_common::*;

#[test]
fn l2_exact_zero_self_query_on_all_surfaces() {
    let d = 16usize;
    let n = 256usize;
    let vectors = corpus(n, d, 1001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    // (a) The rerank store scores a row against itself at exactly 0.0.
    for i in [0usize, n / 2, n - 1] {
        let self_dist = index.rerank().dist(i as u32, row(&vectors, d, i));
        assert_eq!(
            self_dist, 0.0,
            "rerank self-distance must be exactly 0.0 on the F32 store"
        );
    }

    // (b) The full pipeline under an exact budget: own row rank 1, ~0.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    for i in [0usize, n / 3, n / 2, n - 1] {
        let hits = search_exact(&index, &engine, &budget, row(&vectors, d, i), 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, i as u32);
        assert!(
            hits[0].1.abs() < 1e-6,
            "pipeline self-distance {} must be ~0 (F32 rerank)",
            hits[0].1
        );
    }

    // (c) Brute-force surface agrees: self-query top-1 at 0.
    let q = row(&vectors, d, n / 2).to_vec();
    let bf = index.exact_search(&q, 1);
    assert_eq!(bf.len(), 1);
    assert_eq!(bf[0].0, (n / 2) as u32);
    assert_eq!(bf[0].1, 0.0, "exact_search self-distance must be 0.0");
}

#[test]
fn l2_exact_zero_on_a_boundary_dim() {
    // Dim 8 (the 256-bit AVX2 boundary) — the zero must survive the SIMD
    // reduction too, not just the scalar path.
    let d = 8usize;
    let n = 128usize;
    let vectors = uniform(n, d, 1002, 1.0);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    for i in [0usize, n / 2, n - 1] {
        let self_dist = index.rerank().dist(i as u32, row(&vectors, d, i));
        assert_eq!(self_dist, 0.0, "dim 8: self-distance must be 0.0");
    }
}
