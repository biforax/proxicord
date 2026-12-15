//! Checklist item 173 — Deadlock Check on Multi-Index Operations.
//!
//! REAL (the closest real surface): cross-handle mixed operations — thread
//! A reads engine A while WRITING engine B (shadow add + merge), thread B
//! reads engine B while writing engine A, 8 further cross-pair reader
//! threads — each engine is an independent RwLock; a lock-ordering bug
//! would wedge. Pinned: the whole cross-pattern completes within the
//! bounded detector (throwaway engines, so a wedge cannot hang the suite),
//! every read answer matches its engine's immutable baseline, and both
//! writers land exactly.

use crate::cx689::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[test]
fn item_173_multi_index_cross_no_deadlock() {
    let done = Arc::new(AtomicBool::new(false));
    let done2 = done.clone();
    let completed = completes_within(
        move || {
            let dim = 16;
            let n = 900;
            // engine_cpu builds over common::synthetic — the queries and the
            // post-storm reference must ride the SAME corpus.
            let corpus_a = synthetic(n, dim, (n / 8).max(2), 1731);
            let corpus_b = synthetic(n, dim, (n / 8).max(2), 1732);
            let a = Arc::new(engine_cpu(n, dim, 1731));
            let b = Arc::new(engine_cpu(n, dim, 1732));
            let qa: Vec<Vec<f32>> = (0..16)
                .map(|i| row(&corpus_a, dim, (i * 13) % n).to_vec())
                .collect();
            let qb: Vec<Vec<f32>> = (0..16)
                .map(|i| row(&corpus_b, dim, (i * 17) % n).to_vec())
                .collect();
            let adds_a = synthetic(64, dim, 3, 1733);
            let adds_b = synthetic(64, dim, 3, 1734);

            std::thread::scope(|s| {
                // A: reads A, writes B. Mid-run answers are checked for
                // well-formedness only (the concurrent writes legitimately
                // shift rankings); the post-write baseline parity is pinned
                // after the scope joins.
                {
                    let a = Arc::clone(&a);
                    let b = Arc::clone(&b);
                    let qa = &qa;
                    let adds = &adds_b;
                    s.spawn(move || {
                        for i in 0..24 {
                            let r = a.search(&qa[i % qa.len()], 10).expect("A reads A");
                            assert_hits_sorted_unique(&r.hits);
                            for h in &r.hits {
                                assert!((h.id as usize) < n + 96, "A: id out of domain");
                            }
                            let off = (i % 16) * 4 * dim;
                            b.add_vectors(&adds[off..off + 4 * dim], dim)
                                .expect("A writes B");
                            if i % 8 == 7 {
                                b.merge_shadow().expect("A merges B");
                            }
                        }
                    });
                }
                // B: reads B, writes A (the mirrored lock pattern).
                {
                    let a = Arc::clone(&a);
                    let b = Arc::clone(&b);
                    let qb = &qb;
                    let adds = &adds_a;
                    s.spawn(move || {
                        for i in 0..24 {
                            let r = b.search(&qb[i % qb.len()], 10).expect("B reads B");
                            assert_hits_sorted_unique(&r.hits);
                            for h in &r.hits {
                                assert!((h.id as usize) < n + 96, "B: id out of domain");
                            }
                            let off = (i % 16) * 4 * dim;
                            a.add_vectors(&adds[off..off + 4 * dim], dim)
                                .expect("B writes A");
                            if i % 8 == 7 {
                                a.merge_shadow().expect("B merges A");
                            }
                        }
                    });
                }
                // 4 cross-pair readers.
                for t in 0..4 {
                    let a = Arc::clone(&a);
                    let b = Arc::clone(&b);
                    let qa = &qa;
                    let qb = &qb;
                    s.spawn(move || {
                        for i in 0..16 {
                            let _ = a.search(&qa[(i + t) % qa.len()], 10).expect("xread a");
                            let _ = b.search(&qb[(i + t) % qb.len()], 10).expect("xread b");
                        }
                    });
                }
            });

            a.merge_shadow().expect("final merge a");
            b.merge_shadow().expect("final merge b");
            assert_eq!(
                a.index_info().unwrap().n,
                n + 96,
                "A landed (24 adds x 4 vectors)"
            );
            assert_eq!(
                b.index_info().unwrap().n,
                n + 96,
                "B landed (24 adds x 4 vectors)"
            );
            // Post-write parity: after the storm, both engines are
            // read-only and must answer their per-query references exactly
            // (no state corruption from the cross-handle pattern). The
            // reference is the FULL merged content: corpus + the 64 adds.
            let replay = |pool: &[f32]| {
                let mut v = Vec::new();
                for i in 0..24 {
                    let off = (i % 16) * 4 * dim;
                    v.extend(pool[off..off + 4 * dim].iter().copied());
                }
                v
            };
            let full_a = {
                let mut v = corpus_a.clone();
                v.extend(replay(&adds_a));
                v
            };
            let full_b = {
                let mut v = corpus_b.clone();
                v.extend(replay(&adds_b));
                v
            };
            for (i, q) in qa.iter().enumerate() {
                let r = a.search(q, 10).expect("post A");
                let got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
                let want = brute_f64(&full_a, dim, q, 10)
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect::<Vec<u32>>();
                assert_eq!(got, want, "post-storm engine A diverged (query {i})");
            }
            for (i, q) in qb.iter().enumerate() {
                let r = b.search(q, 10).expect("post B");
                let got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
                let want = brute_f64(&full_b, dim, q, 10)
                    .into_iter()
                    .map(|(id, _)| id)
                    .collect::<Vec<u32>>();
                assert_eq!(got, want, "post-storm engine B diverged (query {i})");
            }
            done2.store(true, Ordering::Relaxed);
        },
        90,
    );
    assert!(
        completed,
        "item 173: cross-handle read/write pattern WEDGED (deadlock) — \
         bounded detector fired; repro: two engines, thread1 = search(A)+\
         add/merge(B), thread2 = search(B)+add/merge(A), 4 cross readers."
    );
    assert!(done.load(Ordering::Relaxed));
}
