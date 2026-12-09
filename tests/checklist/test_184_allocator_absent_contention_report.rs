//! Checklist item 184 — Memory Allocator Contention (jemalloc/mimalloc/system).
//!
//! N/A + ADAPTED: the allocator is NOT swappable — the crate deliberately
//! uses the system allocator (no jemalloc/mimalloc dependency; no feature
//! flags), so an allocator A/B comparison is unrepresentable. ADAPTED
//! executable leg: measure search p99 under 32 concurrent threads (the
//! allocation-churn storm the allocator comparison hunts: per-query LUT /
//! heap / result allocations) and pin a bounded p99 (5 s wedge guard; the
//! measured p50/p99/QPS are REPORTED). Absence pin rides along.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_184_allocator_absent_contention_report() {
    // Absence: no swappable-allocator surface in the config.
    assert_config_free_of(184, &["jemalloc", "mimalloc", "allocator"]);

    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 184));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..48)
            .map(|i| row(&corpus(n, dim, 184), dim, (i * 17) % n).to_vec())
            .collect(),
    );

    let reports = run_readers(engine.clone(), queries.clone(), 32, 32, 10);
    let mut all: Vec<f64> = reports
        .iter()
        .flat_map(|r| r.lat_ms.iter().copied())
        .collect();
    for rep in &reports {
        assert!(
            rep.errs.is_empty(),
            "32-thread churn errored: {:?}",
            rep.errs.first()
        );
    }
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = all[all.len() / 2];
    let p99 = all[(all.len() as f64 * 0.99) as usize];
    let qps = qps_of(&reports);
    println!("item 184: 32 threads p50={p50:.2}ms p99={p99:.2}ms qps={qps:.0}");
    assert!(
        p99 < 5000.0,
        "heap-contention wedge under 32 threads: p99={p99}ms"
    );
}
