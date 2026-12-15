//! Checklist item 244 — Metrics / Telemetry Memory Cap.
//!
//! REAL: 20,000 queries (bounded half-scale of the checklist's millions)
//! against an engine; the telemetry structures must stay FLAT: (a) the
//! latency histogram has FIXED 16 buckets (never grows with query count);
//! (b) the event ring is capped at 2048 entries after 20k queries; (c) the
//! counter list stays a fixed small set; (d) a metrics snapshot's
//! structural size is identical before and after the flood.

use crate::cx689::*;

#[test]
fn item_244_metrics_cap_bounded() {
    let dim = 16;
    let n = 800;
    let engine = engine_cpu(n, dim, 244);
    let cv = corpus(n, dim, 244);
    let queries: Vec<Vec<f32>> = (0..64)
        .map(|i| row(&cv, dim, (i * 11) % n).to_vec())
        .collect();

    engine.search(&queries[0], 10).expect("warmup");
    let snap_before = engine.metrics();
    let counters_before = snap_before.counters.len();
    let buckets_before = snap_before
        .histogram
        .first()
        .map(|(_, b, _)| b.len())
        .unwrap_or(0);

    // The flood.
    for i in 0..20_000 {
        let _ = engine
            .search(&queries[i % queries.len()], 10)
            .expect("flood query");
    }

    let snap_after = engine.metrics();
    let counters_after = snap_after.counters.len();
    let buckets_after = snap_after
        .histogram
        .first()
        .map(|(_, b, _)| b.len())
        .unwrap_or(0);
    let (_, count) = snap_after
        .histogram
        .first()
        .map(|(_, _, c)| (0u64, *c))
        .unwrap_or((0, 0));

    assert_eq!(
        counters_before, counters_after,
        "counter set grew with queries"
    );
    assert_eq!(buckets_before, buckets_after, "histogram buckets grew");
    assert_eq!(
        buckets_after, 16,
        "the histogram must stay the fixed 16-bucket shape"
    );
    assert_eq!(count, 20_001, "every query observed exactly once");
    assert!(
        snap_after.events.len() <= 2048,
        "event ring exceeded the cap: {} entries",
        snap_after.events.len()
    );
    println!(
        "item 244: after 20k queries — counters={} (flat), buckets={} (fixed), events={} (cap 2048)",
        counters_after,
        buckets_after,
        snap_after.events.len()
    );
}
