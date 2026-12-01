//! Checklist item 22 — Exact Tie-Breaking Determinism.
//!
//! "Insert 50 identical vectors with different IDs and verify deterministic
//! ordering across repeated queries."
//!
//! Adaptation to proxicord: the engine builds from a flat buffer — 50
//! identical rows have implicit row ids 0..49. The exact surface sorts ties
//! by (distance, id) — pinned as ASCENDING id order with all-equal
//! distances; the pipeline surface is pinned as repeat-to-repeat
//! deterministic (identical id sequence over repeated queries and across
//! two independent builds of the same corpus). Status: IMPLEMENTED (L2
//! native; tie behavior observed and pinned).

use crate::px_common::*;

#[test]
fn identical_rows_tie_break_by_ascending_id_on_the_exact_surface() {
    let d = 8usize;
    let n = 50usize;
    let vectors = vec![0.5f32; n * d];
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    for _ in 0..5 {
        let hits = index.exact_search(&vec![0.5f32; d], n);
        assert_eq!(hits.len(), n);
        for (i, (id, dist)) in hits.iter().enumerate() {
            assert_eq!(*id, i as u32, "ties must be broken by ascending id");
            assert_eq!(*dist, 0.0, "every identical row is at distance 0");
        }
    }
}

#[test]
fn pipeline_ties_are_deterministic_across_repeats_and_rebuilds() {
    let d = 8usize;
    let n = 50usize;
    let vectors = vec![0.5f32; n * d];
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = vec![0.5f32; d];

    let first = search_exact(&index, &engine, &budget, &q, n);
    assert_wellformed(&first, n, n);
    for _ in 0..4 {
        let again = search_exact(&index, &engine, &budget, &q, n);
        assert_eq!(
            again, first,
            "repeated queries on a fully tied corpus must return the identical sequence"
        );
    }

    // A second independent build from the same bytes must tie-break the
    // same way (the build is deterministic given the same corpus/config).
    let index2 = build(&vectors, d, &cfg);
    let engine2 = RetrievalEngine::new(cfg.pipeline.clone());
    let budget2 = exact_budget(nlist_built(&index2, d), n);
    let rebuilt = search_exact(&index2, &engine2, &budget2, &q, n);
    assert_eq!(rebuilt, first, "rebuild must reproduce the tie order");
}
