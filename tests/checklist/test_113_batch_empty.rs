//! Checklist item 113 — Empty Batch Query (batch_size = 0).
//!
//! "Verify immediate empty response without crash."
//!
//! Native mapping: `execute_batch` with zero queries returns an empty
/// outcome vec immediately (the early return is the engine's contract), no
/// panic, no index touching. Also pinned: a size-1 batch right after still
/// answers normally — the empty batch leaves nothing poisoned. Status:
/// IMPLEMENTED.
use crate::cx34::*;
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::routing::RoutingEngine;
use std::time::Instant;

#[test]
fn item_113_empty_batch_is_an_immediate_noop() {
    let d = 16usize;
    let n = 600usize;
    let vectors = corpus(n, d, 1113);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let ex = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    let routing = RoutingEngine::new(cfg.routing.clone());

    let t = Instant::now();
    let out = ex.execute_batch(&index, &routing, &[]);
    let elapsed = t.elapsed();
    assert!(
        out.is_empty(),
        "an empty batch must return an empty response"
    );
    assert!(
        elapsed < std::time::Duration::from_millis(100),
        "the empty batch must be immediate (took {elapsed:?})"
    );

    // Nothing poisoned: a real batch right after answers normally.
    let queries = vec![
        Query::new(0, vectors[..d].to_vec(), 5),
        Query::new(1, vectors[100 * d..101 * d].to_vec(), 5),
    ];
    let out = ex.execute_batch(&index, &routing, &queries);
    assert_eq!(out.len(), 2);
    let want_rows = [0usize, 100];
    for (i, r) in out.into_iter().enumerate() {
        let r = r.expect("post-empty-batch item");
        assert_eq!(r.hits.len(), 5);
        assert_eq!(
            r.hits[0].id as usize, want_rows[i],
            "self rank 1 after the empty batch"
        );
    }
}
