//! Checklist item 18 — NaN Injection in Query.
//!
//! "Pass a query containing NaN and verify immediate error rejection."
//!
//! Adaptation to proxicord: the direct retrieval API refuses non-finite
//! queries fail-closed with `RetrievalError::NonFiniteQuery` ("non-finite"
//! in the message) — the recent F-PX-3 closure. Pinned on the direct API,
//! through the ExecutionEngine funnel, at first/middle/last coordinates,
//! with a post-refusal health check (no index corruption). Status:
//! IMPLEMENTED (the named refusal exists).

use crate::px_common::*;

#[test]
fn nan_query_is_refused_by_name_on_the_direct_api() {
    let d = 16usize;
    let n = 256usize;
    let vectors = corpus(n, d, 18001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    for pos in [0usize, d / 2, d - 1] {
        let mut q = vectors[..d].to_vec();
        q[pos] = f32::NAN;
        let err = engine
            .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
            .expect_err("a NaN query must be refused, never answered");
        let msg = err.to_string();
        assert!(
            msg.contains("non-finite"),
            "position {pos}: the refusal must NAME the defect (NonFiniteQuery), got: {msg}"
        );
    }
}

#[test]
fn nan_query_is_refused_through_the_execution_funnel_and_index_stays_healthy() {
    let d = 8usize;
    let vectors = corpus(4000, d, 18002);
    let cfg = fast_cfg(4000, d);
    let index = build(&vectors, d, &cfg);
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(
        RetrievalEngine::new(cfg.pipeline.clone()),
        cfg.clone(),
    );

    for pos in [0usize, d - 1] {
        let mut q = vectors[..d].to_vec();
        q[pos] = f32::NAN;
        let err = execution
            .execute(&index, &routing, &Query::new(1, q, 10), None)
            .expect_err("the execution funnel must refuse a NaN query");
        assert!(
            err.contains("non-finite"),
            "the funnel refusal must name the defect, got: {err}"
        );
    }

    // No index corruption: a valid query still answers exactly afterwards.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), 4000);
    let hits = search_exact(&index, &engine, &budget, row(&vectors, d, 0), 10);
    assert_wellformed(&hits, 10, 4000);
    assert_self_rank1(&hits, 0);
}
