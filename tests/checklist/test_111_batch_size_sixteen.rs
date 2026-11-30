//! Checklist item 111 — Batch Query (batch_size = 16).
//!
//! "Small micro-batch execution check."
//!
//! Native mapping: a 16-query batch through `execute_batch` on the n=1200
/// fused lane — every item answers, input order is preserved, and each
/// item matches its single-query `execute` counterpart 1-for-1 (ids exact,
/// distances within f32 tolerance). Status: IMPLEMENTED.

use crate::cx34::*;
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::routing::RoutingEngine;

#[test]
fn item_111_batch16_order_and_parity() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1111);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let ex = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    let routing = RoutingEngine::new(cfg.routing.clone());

    let rows: Vec<usize> = (0..16).map(|i| i * 61).collect();
    let queries: Vec<Query> = rows
        .iter()
        .enumerate()
        .map(|(i, &r)| Query::new(i as u64, vectors[r * d..(r + 1) * d].to_vec(), 10))
        .collect();

    // Single-query references.
    let singles: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            ex.execute(&index, &routing, &queries[i], None)
                .unwrap_or_else(|e| panic!("single {i} refused: {e}"))
        })
        .collect();

    // The batch: order preserved, per-item parity.
    let out = ex.execute_batch(&index, &routing, &queries);
    assert_eq!(out.len(), 16, "one outcome per query, in input order");
    for (i, r) in out.into_iter().enumerate() {
        let r = r.unwrap_or_else(|e| panic!("batch item {i} refused: {e}"));
        assert_eq!(r.query_id, i as u64, "input order preserved");
        let got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
        let want: Vec<u32> = singles[i].hits.iter().map(|h| h.id).collect();
        assert_eq!(got, want, "batch item {i} must match its single query");
        for (b, s) in r.hits.iter().zip(singles[i].hits.iter()) {
            assert!(
                (b.distance - s.distance).abs() <= 1e-4 * (1.0 + s.distance.abs()),
                "batch item {i} distance drift"
            );
        }
    }
}
