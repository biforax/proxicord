//! Checklist item 307 — Batch Search With Variable K.
//!
//! ADAPTATION: per-request variable K IS supported on the BMP batch — each
//! EngineRequest carries its own `k` param, and execute_batch must honor
//! each independently. Pin: a batch with k = 1, 5, 50, 800 over the same
//! engine returns exactly k hits per item (k <= n on the exact small lane).

use crate::common::build_engine_locked;
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_SEARCH};

#[test]
fn item_307_variable_k_batch() {
    let dim = 16;
    let n = 800;
    let e = build_engine_locked(n, dim, 307);

    let ks = [1usize, 5, 50, 800];
    let requests: Vec<EngineRequest> = ks
        .iter()
        .map(|k| {
            let mut req = EngineRequest::with_payload(
                OP_SEARCH,
                "0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25,0.25",
            );
            req.params.insert("k".to_string(), k.to_string());
            req
        })
        .collect();

    let batch = futures::executor::block_on(e.execute_batch(&requests));
    assert_eq!(batch.len(), 4, "one response per request");
    for (i, k) in ks.iter().enumerate() {
        assert!(batch[i].success, "k={k}: {:?}", batch[i].message);
        let hits = batch[i]
            .payload
            .split(' ')
            .filter(|s| !s.is_empty())
            .count();
        assert_eq!(
            hits, *k,
            "k={k} must return exactly {k} hits in the batch, got {hits}"
        );
    }

    // The direct API honors variable k across sequential calls identically
    // (same query, different k: a prefix relationship).
    let q = vec![0.25f32; dim];
    let one = e.search(&q, 1).expect("k=1");
    let many = e.search(&q, 50).expect("k=50");
    assert_eq!(
        one.hits[0], many.hits[0],
        "k=1 top hit must be the k=50 top hit"
    );
}
