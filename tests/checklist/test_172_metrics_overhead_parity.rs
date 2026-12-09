//! Checklist item 172 — False Sharing Check on Per-Thread Metrics/Counters.
//!
//! ADAPTED: proxicord has no per-thread metric counters — observability is
//! one shared engine-wide store (a Mutex-protected Vec counter + one
//! histogram), so "per-thread false sharing" is unrepresentable. The real
//! measurable question survives: does the metrics/observability layer cost
//! search throughput? Pinned: (a) identical answers with observability
//! active (engine facade, traces recorded) vs the raw retrieval lane
//! (RetrievalEngine::search directly — no observability); (b) throughput
//! parity reported, with a generous bound (metrics-on >= metrics-off / 10)
//! that catches only a pathological per-query lock stampede, not honest
//! noise.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_172_metrics_overhead_parity() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 172));
    let queries: Vec<Vec<f32>> = (0..32)
        .map(|i| row(&corpus(n, dim, 172), dim, (i * 13) % n).to_vec())
        .collect();

    // Answers parity: engine facade (metrics on) vs raw retrieval lane.
    for q in queries.iter().take(8) {
        let via_engine = engine.search(q, 10).expect("engine search");
        let idx = engine.clone_index().expect("index");
        let re = RetrievalEngine::new(engine.config.pipeline.clone());
        let budget = engine.config.path_budget(ExecutionPath::Balanced);
        let (raw, _stats) = re
            .search(&idx, q, 10, &budget, ExecutionPath::Balanced)
            .expect("raw retrieval search");
        let via_engine_ids: Vec<u32> = via_engine.hits.iter().map(|h| h.id).collect();
        let raw_ids: Vec<u32> = raw.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            via_engine_ids, raw_ids,
            "metrics layer changed the answer (it must be pure telemetry)"
        );
    }

    // Throughput parity: the observability counter is observed to MOVE with
    // queries (metrics are live), and the metrics-on QPS is within a factor
    // of 10 of the metrics-off (raw-lane) QPS.
    let warm: usize = engine
        .metrics()
        .counters
        .iter()
        .find(|(n, _)| n == "queries_total")
        .map(|(_, v)| *v as usize)
        .unwrap_or(0);
    let qps_on = qps_single(&engine, &queries, 400, 10);
    let after: usize = engine
        .metrics()
        .counters
        .iter()
        .find(|(n, _)| n == "queries_total")
        .map(|(_, v)| *v as usize)
        .unwrap_or(0);
    assert!(
        after >= warm + 400,
        "metrics counters must move with queries (got {warm} -> {after})"
    );

    let idx = engine.clone_index().expect("index");
    let re = RetrievalEngine::new(engine.config.pipeline.clone());
    let budget = engine.config.path_budget(ExecutionPath::Balanced);
    let t0 = std::time::Instant::now();
    for i in 0..400 {
        let q = &queries[i % queries.len()];
        let _ = re
            .search(&idx, q, 10, &budget, ExecutionPath::Balanced)
            .expect("raw search");
    }
    let qps_off = 400.0 / t0.elapsed().as_secs_f64();
    println!("item 172: qps metrics-on={qps_on:.0} raw-lane={qps_off:.0}");
    assert!(
        qps_on > qps_off / 10.0,
        "metrics overhead pathological: on={qps_on:.0} off={qps_off:.0}"
    );
}
