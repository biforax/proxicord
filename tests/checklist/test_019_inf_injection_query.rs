//! Checklist item 19 — Inf / -Inf Injection in Query.
//!
//! "Pass +/-Inf in query and verify error rejection without index
//! corruption."
//!
//! Adaptation to proxicord: the same `RetrievalError::NonFiniteQuery`
//! refusal family covers +/-Inf on the direct API and the execution funnel.
//! The "without index corruption" half is pinned explicitly: after the
//! refusals, self-retrieval and brute-force parity still hold. Status:
//! IMPLEMENTED (the named refusal exists).

use crate::px_common::*;

#[test]
fn plus_and_minus_inf_queries_are_refused_by_name() {
    let d = 16usize;
    let n = 512usize;
    let vectors = corpus(n, d, 19001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let poisons = [f32::INFINITY, f32::NEG_INFINITY];
    for (label, poison) in [("+Inf", poisons[0]), ("-Inf", poisons[1])] {
        for pos in [0usize, d / 2, d - 1] {
            let mut q = vectors[..d].to_vec();
            q[pos] = poison;
            let err = engine
                .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
                .expect_err(&format!("{label} at {pos} must be refused"));
            let msg = err.to_string();
            assert!(
                msg.contains("non-finite"),
                "{label} at {pos}: refusal must NAME the defect, got: {msg}"
            );
        }
    }

    // Both infinities at once.
    let mut q = vectors[..d].to_vec();
    q[1] = f32::INFINITY;
    q[d - 1] = f32::NEG_INFINITY;
    assert!(engine
        .search(&index, &q, 10, &budget, ExecutionPath::Balanced)
        .is_err());
}

#[test]
fn inf_refusals_leave_the_index_uncorrupted() {
    let d = 8usize;
    let n = 512usize;
    let vectors = corpus(n, d, 19002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());

    // A burst of refused poisoned queries.
    for i in 0..8 {
        let mut q = vectors[(i * d)..(i * d + d)].to_vec();
        q[i % d] = if i % 2 == 0 {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
        let err = execution
            .execute(&index, &routing, &Query::new(i as u64, q, 10), None)
            .expect_err("poisoned query must be refused");
        assert!(err.contains("non-finite"), "got: {err}");
    }

    // The index still answers exactly on the same rows.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    for i in [0usize, n / 2, n - 1] {
        let hits = search_exact(&index, &engine, &budget, row(&vectors, d, i), 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, i as u32);
    }
}
