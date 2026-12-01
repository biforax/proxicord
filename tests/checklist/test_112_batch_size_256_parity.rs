//! Checklist item 112 — Batch Query (batch_size = 256).
//!
//! "Large batch execution check; verify results match single-query
//! execution 1-for-1."
//!
//! Native mapping: a 256-query batch through `execute_batch` on the n=1200
/// fused pipeline lane vs 256 single `execute` calls — 1-for-1 id parity
/// and distance parity, in input order, plus a bounded total wall clock.
/// Status: IMPLEMENTED.

use crate::cx34::*;
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::routing::RoutingEngine;
use std::time::Instant;

#[test]
fn item_112_batch256_matches_singles_one_for_one() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1112);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let ex = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    let routing = RoutingEngine::new(cfg.routing.clone());

    let rows: Vec<usize> = (0..256).map(|i| (i * 4 + (i % 3) * 97) % n).collect();
    let queries: Vec<Query> = rows
        .iter()
        .enumerate()
        .map(|(i, &r)| Query::new(i as u64, vectors[r * d..(r + 1) * d].to_vec(), 10))
        .collect();

    let t = Instant::now();
    let out = ex.execute_batch(&index, &routing, &queries);
    let batch_elapsed = t.elapsed();

    for (i, r) in out.into_iter().enumerate() {
        let r = r.unwrap_or_else(|e| panic!("batch item {i} refused: {e}"));
        let single = ex
            .execute(&index, &routing, &queries[i], None)
            .unwrap_or_else(|e| panic!("single {i} refused: {e}"));
        let got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
        let want: Vec<u32> = single.hits.iter().map(|h| h.id).collect();
        assert_eq!(
            got, want,
            "batch item {i} must match its single query 1-for-1\nbatch: {got:?}\nsingle: {want:?}"
        );
        for (b, s) in r.hits.iter().zip(single.hits.iter()) {
            assert!(
                (b.distance - s.distance).abs() <= 1e-4 * (1.0 + s.distance.abs()),
                "batch item {i} distance drift: {} vs {}",
                b.distance,
                s.distance
            );
        }
    }
    assert!(
        batch_elapsed < std::time::Duration::from_secs(60),
        "the 256-query batch must stay bounded (took {batch_elapsed:?})"
    );
}
