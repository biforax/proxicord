//! Checklist item 109 — Result Uniqueness Verification.
//!
//! "Assert zero duplicate IDs appear within a single query's top-K result
//! list."
//!
//! Native mapping: the uniqueness invariant across the same surface x K
//! ladder grid as item 108, PLUS the batch lane (per-item uniqueness on a
//! 16-query batch). Status: IMPLEMENTED.

use crate::cx34::*;
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::routing::RoutingEngine;

fn assert_unique(hits: &[(u32, f32)]) {
    let mut ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
    ids.sort_unstable();
    let before = ids.len();
    ids.dedup();
    assert_eq!(
        before,
        ids.len(),
        "duplicate ids in one answer: {:?}",
        &ids[..ids.len().min(8)]
    );
}

#[test]
fn item_109_no_duplicates_on_any_surface() {
    let d = 16usize;
    let n = 600usize;
    let vectors = corpus(n, d, 1109);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let mut facade = ProxicordEngine::new(engine_cfg(n, d));
    facade.build(vectors.clone(), d).expect("facade build");

    for qi in (0..n).step_by(40) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        for k in [1usize, 5, 10, 100] {
            assert_unique(&index.exact_search(&q, k));
            assert_unique(&search_exact(&index, &engine, &budget, &q, k));
            let r = facade.search(&q, k).expect("facade");
            assert_unique(
                &r.hits
                    .iter()
                    .map(|h| (h.id, h.distance))
                    .collect::<Vec<_>>(),
            );
        }
    }
}

#[test]
fn item_109_batch_lane_uniqueness() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 2109);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let ex = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    let routing = RoutingEngine::new(cfg.routing.clone());
    let queries: Vec<Query> = (0..16)
        .map(|i| Query::new(i as u64, vectors[i * 73 * d..(i * 73 + 1) * d].to_vec(), 50))
        .collect();
    let out = ex.execute_batch(&index, &routing, &queries);
    for (i, r) in out.into_iter().enumerate() {
        let r = r.unwrap_or_else(|e| panic!("batch item {i} refused: {e}"));
        let as_tuples: Vec<(u32, f32)> = r.hits.iter().map(|h| (h.id, h.distance)).collect();
        assert_unique(&as_tuples);
    }
}
