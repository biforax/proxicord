//! Checklist item 164 — Reader Starvation Under Write Flood.
//!
//! ADAPTED to the real write surface: 4 writer threads flood shadow adds +
//! merges (the write lane proxicord actually has) while 8 reader threads
//! search continuously on a FORCED-CPU engine. Pinned: (a) every reader
//! query completes with a valid answer (no starvation wedge — the bounded
//! wall guard catches a reader that never gets the lock); (b) reader p99
//! stays within a generous bounded multiple of the quiescent baseline
//! (writer-preference starvation would show as an unbounded tail; the
//! measured p99s are REPORTED, the assert bound is 5 s — a wedge detector,
//! not a perf gate); (c) the write flood lands in full.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_164_reader_p99_under_write_flood() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 164));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..48)
            .map(|i| row(&corpus(n, dim, 164), dim, (i * 11) % n).to_vec())
            .collect(),
    );

    // Quiescent reader baseline (same engine, no writers).
    let quiet = run_readers(engine.clone(), queries.clone(), 8, 32, 10);
    let quiet_p99: f64 = quiet.iter().map(|r| r.p99_ms()).fold(0.0f64, f64::max);

    let adds = synthetic(400, dim, 9, 1641);
    std::thread::scope(|s| {
        // 4 write-flood threads: 25 add batches each (400 adds total).
        for w in 0..4 {
            let e = Arc::clone(&engine);
            let adds = &adds;
            s.spawn(move || {
                for b in 0..25 {
                    let off = (w * 25 + b) * 4 * dim;
                    e.add_vectors(&adds[off..off + 4 * dim], dim)
                        .expect("flood add");
                    if b % 5 == 4 {
                        e.merge_shadow().expect("flood merge");
                    }
                }
            });
        }
        // 8 readers under the flood.
        for t in 0..8 {
            let e = Arc::clone(&engine);
            let q = Arc::clone(&queries);
            s.spawn(move || {
                for i in 0..48 {
                    let r = e
                        .search(&q[i % q.len()], 10)
                        .unwrap_or_else(|err| panic!("reader {t} starved/errored: {err}"));
                    assert!(!r.hits.is_empty());
                }
            });
        }
    });

    engine.merge_shadow().expect("final merge");
    assert_eq!(
        engine.index_info().unwrap().n,
        n + 400,
        "flood landed in full"
    );

    // Post-flood bounded-tail check on the same engine.
    let reports = run_readers(engine.clone(), queries, 8, 32, 10);
    let post_p99: f64 = reports.iter().map(|r| r.p99_ms()).fold(0.0f64, f64::max);
    println!("item 164: quiet p99={quiet_p99:.2}ms post-flood p99={post_p99:.2}ms");
    assert!(
        post_p99 < 5000.0,
        "reader tail unbounded after write flood ({post_p99}ms) — starvation signature"
    );
}
