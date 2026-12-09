//! Checklist item 110 — Batch Query (batch_size = 1).
//!
//! "Single query latency baseline."
//!
//! ADAPTATION: `ExecutionEngine::execute_batch` with ONE query must equal
//! the single-query `execute` 1-for-1 (ids and distances) on the n=1200
/// fused pipeline lane, and the per-query latency baseline is REPORTED
/// (host noise is disclosed, not asserted beyond a hard bound). Status:
/// IMPLEMENTED (adapted scale).
use crate::cx34::*;
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::routing::RoutingEngine;

#[test]
fn item_110_batch_size1_equals_single_execute() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1110);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let ex = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    let routing = RoutingEngine::new(cfg.routing.clone());

    let mut worst_us = 0u64;
    for qi in (0..n).step_by(97) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let single = ex
            .execute(
                &index,
                &routing,
                &Query::new(qi as u64, q.clone(), 10),
                None,
            )
            .expect("single execute");
        worst_us = worst_us.max(single.stats.total_us);
        let batch = ex
            .execute_batch(&index, &routing, &[Query::new(0, q.clone(), 10)])
            .remove(0)
            .expect("batch-1 execute");
        // 1-for-1 parity, ids exact.
        let got: Vec<u32> = batch.hits.iter().map(|h| h.id).collect();
        let want: Vec<u32> = single.hits.iter().map(|h| h.id).collect();
        assert_eq!(
            got, want,
            "batch-1 must match the single query 1-for-1 (row {qi})"
        );
        // Distances within f32 tolerance.
        for (b, s) in batch.hits.iter().zip(single.hits.iter()) {
            assert!(
                (b.distance - s.distance).abs() <= 1e-4 * (1.0 + s.distance.abs()),
                "distance drift batch={} single={}",
                b.distance,
                s.distance
            );
        }
    }
    println!("item 110 (informational): worst single-query latency {worst_us}us (debug build)");
    assert!(worst_us < 500_000, "the latency baseline must stay bounded");
}
