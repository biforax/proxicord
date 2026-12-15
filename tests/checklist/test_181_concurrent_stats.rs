//! Checklist item 181 — Concurrent count() / stats() Calls.
//!
//! REAL: the metadata/stat surfaces (`index_info`, `metrics`, `info`,
//! `shadow_len`) hammered from 8 threads while a writer mutates the engine
//! (shadow adds + merges + purges) on the shared FORCED-CPU engine. Pinned:
//! (a) no torn reads — `index_info().n` is ALWAYS one of the legal
//! snapshot values (n0 or n0 + a merged multiple of the batch size), and
//! byte figures stay > 0 whenever n > 0; (b) `metrics` counters move
//! monotonically (queries_total never decreases); (c) no deadlock / no
//! errors across 400 stat calls under mutation.

use crate::cx689::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[test]
fn item_181_concurrent_stats() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 181));

    // Warm one query so queries_total exists.
    engine.search(&vec![0.5f32; dim], 5).expect("warmup");

    let last_queries_total = Arc::new(AtomicU64::new(0));
    let adds = synthetic(64, dim, 14, 1811);

    std::thread::scope(|s| {
        // The mutator.
        {
            let e = Arc::clone(&engine);
            let adds = &adds;
            s.spawn(move || {
                for b in 0..8 {
                    let off = b * 8 * dim;
                    e.add_vectors(&adds[off..off + 8 * dim], dim)
                        .expect("mutator add");
                    if b % 2 == 1 {
                        e.merge_shadow().expect("mutator merge");
                    }
                }
                e.remove_vectors(&[77, 78]).expect("mutator purge");
                e.merge_shadow().expect("mutator final merge");
            });
        }
        // 8 stat-hammer threads rotating over the surfaces.
        for t in 0..8 {
            let e = Arc::clone(&engine);
            let last = Arc::clone(&last_queries_total);
            s.spawn(move || {
                for i in 0..50 {
                    match (t + i) % 4 {
                        0 => {
                            let info = e.index_info().expect("index present");
                            // Legal snapshot values: n0, or n0 + multiples
                            // of 8 (merged batches), up to n0 + 64.
                            assert!(
                                info.n == n
                                    || (info.n > n && (info.n - n) % 8 == 0 && info.n <= n + 64),
                                "t{t}: torn index_info n={} not a legal snapshot",
                                info.n
                            );
                            assert!(info.ann_bytes > 0 && info.rerank_bytes > 0);
                        }
                        1 => {
                            let snap = e.metrics();
                            let qt = read_counter(&snap, "queries_total");
                            let prev = last.load(Ordering::Relaxed);
                            assert!(
                                qt >= prev,
                                "t{t}: queries_total went backwards ({prev} -> {qt})"
                            );
                            last.store(qt.max(prev), Ordering::Relaxed);
                        }
                        2 => {
                            let one = e.info();
                            assert!(one.contains("proxicord v"), "info() torn: {one}");
                        }
                        _ => {
                            let sl = e.shadow_len();
                            assert!(sl <= 64, "torn shadow_len {sl}");
                        }
                    }
                }
            });
        }
    });

    engine.merge_shadow().expect("final merge");
    let info = engine.index_info().unwrap();
    assert_eq!(
        info.n,
        n + 64,
        "mutator landed exactly (purges are tombstones)"
    );
}
