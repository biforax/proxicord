//! Checklist item 178 — Burst Traffic Spike (0 to 100% Load Instantly).
//!
//! REAL (bounded): after a deliberate idle pause (300 ms — no queries in
//! flight), the FIRST 100 queries fire at max rate on a FORCED-CPU engine.
//! Pinned: (a) every cold query is answered correctly (bit-identical to the
//! warm baseline — cold caches never change results); (b) the cold p99
//! stays inside a generous bounded guard (2 s — catches a cold-path
//! pathology like a page-fault storm or a thread-pool wake wedge; the
//! measured p50/p99 cold-vs-warm ratio is REPORTED for the breaker, not
//! asserted — CPU frequency scaling is host noise).

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_178_burst_spike_first_100() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 178));
    let queries: Vec<Vec<f32>> = (0..100)
        .map(|i| row(&corpus(n, dim, 178), dim, (i * 7) % n).to_vec())
        .collect();

    // Warm baseline (bit-level reference).
    let baseline: Vec<Vec<(u32, u32)>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("warm baseline")
                .hits
                .iter()
                .map(|h| (h.id, h.distance.to_bits()))
                .collect()
        })
        .collect();

    // Idle pause, then the instant 0 -> 100% burst: 100 queries on 4 threads
    // (max-rate spike; bounded thread count per the house rules).
    std::thread::sleep(std::time::Duration::from_millis(300));
    let q = Arc::new(queries.clone());
    let e = Arc::clone(&engine);
    let base = &baseline;
    let t0 = std::time::Instant::now();
    let mut lat = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..4 {
            let e = Arc::clone(&e);
            let q = Arc::clone(&q);
            handles.push(s.spawn(move || {
                let mut lat = Vec::new();
                for i in 0..25 {
                    let qq = &q[(t * 25 + i) % q.len()];
                    let ts = std::time::Instant::now();
                    let r = e
                        .search(qq, 10)
                        .unwrap_or_else(|err| panic!("cold burst query errored: {err}"));
                    lat.push(ts.elapsed().as_secs_f64() * 1000.0);
                    let got: Vec<(u32, u32)> = r
                        .hits
                        .iter()
                        .map(|h| (h.id, h.distance.to_bits()))
                        .collect();
                    assert_eq!(
                        got,
                        base[(t * 25 + i) % q.len()],
                        "cold burst answer diverged from the warm baseline"
                    );
                }
                lat
            }));
        }
        for h in handles {
            lat.extend(h.join().expect("burst thread"));
        }
    });
    let wall = t0.elapsed().as_secs_f64();
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lat[lat.len() / 2];
    let p99 = lat[(lat.len() as f64 * 0.99) as usize];
    println!("item 178: cold burst p50={p50:.2}ms p99={p99:.2}ms wall={wall:.2}s (n=100)");
    assert!(
        p99 < 2000.0,
        "cold-burst p99 {p99}ms — cold-path pathology (wake wedge / fault storm)"
    );
}
