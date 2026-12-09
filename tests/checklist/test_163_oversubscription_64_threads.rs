//! Checklist item 163 — CPU Core Oversubscription (256 threads on 16 cores).
//!
//! ADAPTED to the house bound (threads <= 32): 64 query threads (2 waves of
//! 32) on the host's physical cores — heavy OS context switching on the
//! shared RwLock read path. Pinned: no livelock / priority inversion — the
//! whole oversubscribed wave COMPLETES within a bounded wall time, every
//! query is answered correctly (bit-identical to the sequential baseline —
//! the index is immutable), and per-query latency stays finite. The wall
//! time and aggregate QPS are REPORTED.

use crate::cx689::*;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn item_163_oversubscription_64_threads() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 163));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..32)
            .map(|i| row(&corpus(n, dim, 163), dim, (i * 7) % n).to_vec())
            .collect(),
    );
    let baseline: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("baseline")
                .hits
                .iter()
                .map(|h| h.id)
                .collect()
        })
        .collect();

    let t0 = Instant::now();
    let reports = run_readers(engine.clone(), queries.clone(), 64, 16, 10);
    let wall = t0.elapsed().as_secs_f64();

    let total: usize = reports.iter().map(|r| r.total()).sum();
    assert_eq!(total, 64 * 16, "oversubscribed wave lost queries");
    for rep in &reports {
        assert!(rep.errs.is_empty(), "errored under oversubscription");
        for (i, ans) in rep.answers.iter().enumerate() {
            let qi = i % queries.len();
            let got: Vec<u32> = ans.iter().map(|(id, _)| *id).collect();
            assert_eq!(got, baseline[qi], "answer diverged under 64-thread load");
        }
    }
    println!(
        "item 163: 64 threads x 16 iters wall={wall:.2}s qps={:.0}",
        (64 * 16) as f64 / wall.max(1e-9)
    );
    assert!(
        wall < 60.0,
        "oversubscribed wave took {wall}s — livelock/priority-inversion signature"
    );
}
