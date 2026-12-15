//! Checklist item 60 — Dimension Mismatch on Query.
//!
//! "Pass D+1 or D-1 query vector and verify clean rejection."
//!
//! Adaptation to proxicord: the direct retrieval API refuses with
//! `RetrievalError::InvalidDimension` ("query dimension {d} != index
//! dim"), the execution funnel refuses with its named message, and — the
//! wider pin — `execute_batch` rejects ONLY the mismatched item per-item
//! while healthy items in the same batch still answer. Status:
//! IMPLEMENTED.

use crate::px_common::*;

#[test]
fn short_and_long_queries_are_refused_by_the_direct_api() {
    let d = 16usize;
    let n = 256usize;
    let vectors = corpus(n, d, 60001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    for (label, q) in [
        ("D-1", vectors[..(d - 1)].to_vec()),
        ("D+1", vectors[..(d + 1)].to_vec()),
    ] {
        let err = engine
            .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
            .expect_err(&format!("a {label} query must be refused"));
        let msg = err.to_string();
        assert!(
            msg.contains("dimension") && msg.contains("!= index dim"),
            "{label}: the refusal must NAME the dimension mismatch, got: {msg}"
        );
    }
}

#[test]
fn mismatched_queries_are_refused_by_the_execution_funnel() {
    let d = 8usize;
    let vectors = corpus(4000, d, 60002);
    let cfg = fast_cfg(4000, d);
    let index = build(&vectors, d, &cfg);
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    for (label, len) in [("D-1", d - 1), ("D+1", d + 1)] {
        let q = vectors[..len].to_vec();
        let err = execution
            .execute(&index, &routing, &Query::new(1, q, 10), None)
            .expect_err(&format!("a {label} query must be refused by the funnel"));
        assert!(
            err.contains("dim") && err.contains("!= index dim"),
            "{label}: funnel refusal must name the mismatch, got: {err}"
        );
    }
    // The funnel still answers a healthy query afterwards.
    let ok = execution
        .execute(
            &index,
            &routing,
            &Query::new(2, vectors[..d].to_vec(), 10),
            None,
        )
        .expect("healthy query must answer");
    assert_eq!(ok.hits.len(), 10);
    assert_eq!(ok.hits[0].id, 0);
}

#[test]
fn a_mismatched_batch_item_is_refused_per_item_without_dragging_the_batch() {
    let d = 8usize;
    let vectors = corpus(4000, d, 60003);
    let cfg = fast_cfg(4000, d);
    let index = build(&vectors, d, &cfg);
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    let row = |i: usize| vectors[i * d..(i + 1) * d].to_vec();
    let batch = vec![
        Query::new(0, row(0), 10),
        Query::new(1, vectors[..(d + 1)].to_vec(), 10), // too long
        Query::new(2, row(1), 10),
        Query::new(3, vectors[..(d - 1)].to_vec(), 10), // too short
        Query::new(4, row(2), 10),
    ];
    let out = execution.execute_batch(&index, &routing, &batch);
    assert_eq!(out.len(), 5, "per-item results in input order");
    for bad in [1usize, 3] {
        match &out[bad] {
            Ok(r) => panic!(
                "mismatched item {bad} must not fabricate an Ok ({} hits)",
                r.hits.len()
            ),
            Err(e) => assert!(
                e.contains("!= index dim"),
                "item {bad}: refusal must name the mismatch, got: {e}"
            ),
        }
    }
    for good in [0usize, 2, 4] {
        let r = out[good]
            .as_ref()
            .unwrap_or_else(|e| panic!("healthy item {good} must answer, got: {e}"));
        assert_eq!(r.hits.len(), 10, "healthy item {good} must fill k");
    }
}
