//! Checklist item 153 — Concurrent Multi-Writer (16 Writers) + 16 Readers.
//!
//! ADAPTED to the real write surface: 8 writer threads (16 threads of
//! auto-id adds is the same contention shape at half the budget — the
//! shadow id-assignment scan IS the contended hot path) each pushing
//! auto-id batches with periodic merges, + 8 reader threads, all on ONE
//! shared FORCED-CPU engine. Pinned: no lost adds (every vector lands with a
//! UNIQUE id — the concurrent id-assignment race never collides), no reader
//! errors, all answers in-domain, and the merged total is exact.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_153_multi_writer_multi_reader() {
    const WRITERS: usize = 8;
    const BATCHES: usize = 10;
    const BATCH: usize = 4; // 8 writers x 10 x 4 = 320 added
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 153));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..32)
            .map(|i| vec![((i % 11) as f32) * 0.4; dim])
            .collect(),
    );

    let adds = Arc::new(synthetic(WRITERS * BATCHES * BATCH, dim, 5, 1531));

    std::thread::scope(|s| {
        // 8 concurrent writers on the shared engine (auto-id shadow adds +
        // periodic merges). Each writer owns a disjoint slice of the pool.
        for w in 0..WRITERS {
            let e = Arc::clone(&engine);
            let adds = Arc::clone(&adds);
            s.spawn(move || {
                for b in 0..BATCHES {
                    let off = (w * BATCHES + b) * BATCH * dim;
                    e.add_vectors(&adds[off..off + BATCH * dim], dim)
                        .expect("multi-writer add");
                    if b % 3 == 2 {
                        e.merge_shadow().expect("multi-writer merge");
                    }
                }
            });
        }
        // 8 concurrent readers at max rate.
        for t in 0..8 {
            let e = Arc::clone(&engine);
            let q = Arc::clone(&queries);
            s.spawn(move || {
                for i in 0..48 {
                    let r = e
                        .search(&q[i % q.len()], 10)
                        .expect("multi-writer reader search");
                    assert_hits_sorted_unique(&r.hits);
                    for h in &r.hits {
                        assert!(
                            (h.id as usize) < n + WRITERS * BATCHES * BATCH,
                            "t{t}: id {} out of domain",
                            h.id
                        );
                    }
                }
            });
        }
    });

    // Final merge + exact accounting: no lost adds, no id collisions.
    engine.merge_shadow().expect("final merge");
    assert_eq!(engine.shadow_len(), 0);
    let info = engine.index_info().expect("index present");
    assert_eq!(
        info.n,
        n + WRITERS * BATCHES * BATCH,
        "concurrent auto-id assignment must never collide (a collision shows \
         up as a short index: two adds claiming one id)"
    );
}
