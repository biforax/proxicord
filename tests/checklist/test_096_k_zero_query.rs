//! Checklist item 96 — K = 0 Query.
//!
//! "Request top_k = 0; verify clean error or immediate empty array."
//!
//! Native mapping, EXTENDS stress_suite's `budget_and_k_boundaries` pin
//! (direct RetrievalEngine k=0 -> Ok(empty)): this file pins the surfaces
//! that test did not cover — the engine facade (k=0 is a VALID request:
//! Ok, empty, stats.path == "empty_k0"), the facade's exact lane, the batch
//! lane via `execute_batch` (k=0 items answer per-item without dragging the
//! batch), the direct IvfIndex::exact_search, and the k=0-after-purges
//! interaction. Status: IMPLEMENTED (extends).

use crate::cx34::*;
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::routing::RoutingEngine;

#[test]
fn item_096_k0_is_a_valid_empty_request_on_every_surface() {
    let d = 16usize;
    let n = 400usize;
    let mut e = engine_build(n, d, 1096);
    let vectors = corpus(n, d, 1096);
    let q = vectors[..d].to_vec();

    // Facade pipeline search: Ok, empty, and the named lane label.
    let r = e.search(&q, 0).expect("k=0 must be a valid request");
    assert!(r.hits.is_empty(), "k=0 must return an empty answer");
    assert_eq!(r.stats.path, "empty_k0", "the empty answer must be labeled");

    // Facade exact lane: same contract.
    let re = e.exact_search(&q, 0).expect("exact k=0");
    assert!(re.hits.is_empty(), "exact k=0 must be empty");

    // Direct retrieval + index surfaces.
    let cloned = e.clone_index().expect("clone");
    let engine = RetrievalEngine::new(fast_cfg(n, d).pipeline.clone());
    let budget = exact_budget(nlist_built(&cloned, d), n);
    let (hits, _) = engine
        .search(&cloned, &q, 0, &budget, ExecutionPath::Balanced)
        .expect("direct k=0");
    assert!(hits.is_empty());
    assert!(cloned.exact_search(&q, 0).is_empty());

    // The batch lane: k=0 items answer per-item, healthy k>0 items in the
    // same batch still answer (n=400 <= 1000: the exact batch lane).
    let ex = ExecutionEngine::new(
        RetrievalEngine::new(fast_cfg(n, d).pipeline.clone()),
        fast_cfg(n, d),
    );
    let routing = RoutingEngine::new(fast_cfg(n, d).routing.clone());
    let queries = vec![
        Query::new(0, q.clone(), 0),
        Query::new(1, vectors[100 * d..101 * d].to_vec(), 5),
        Query::new(2, vectors[200 * d..201 * d].to_vec(), 0),
    ];
    let out = ex.execute_batch(&cloned, &routing, &queries);
    assert_eq!(out.len(), 3, "every batch item gets an outcome");
    assert!(out[0].as_ref().expect("k=0 item").hits.is_empty());
    let mid = out[1].as_ref().expect("healthy item");
    assert_eq!(mid.hits.len(), 5);
    assert_eq!(mid.hits[0].id, 100, "the healthy item's top hit");
    assert!(out[2].as_ref().expect("k=0 item").hits.is_empty());

    // k=0 after purges: still a clean empty answer (no interaction traps).
    e.remove_vectors(&[0, 1, 2]).expect("purge");
    let r = e.search(&q, 0).expect("k=0 after purges");
    assert!(r.hits.is_empty() && r.stats.path == "empty_k0");
}
