//! Checklist item 156 — Concurrent Insert + Delete of Same ID.
//!
//! ADAPTED to the real surfaces: thread A adds vectors (auto-id shadow adds
//! — the explicit-id lane is F-CL-3-deadlocked and pinned at 288/292) while
//! thread B hard-purges the SAME target id 99 (a LIVE build row) in a tight
//! loop. The honest invariants: (a) once id 99 is purged it NEVER resurfaces
//! in any concurrent answer; (b) concurrent adds keep landing with fresh,
//! collision-free ids (the id scan skips tombstones); (c) the whole hammer
//! completes — wrapped in the bounded detector on a THROWAWAY engine so a
//! write-path wedge can never hang the suite (F-CL-3 lesson).

use crate::cx689::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[test]
fn item_156_insert_delete_same_id_hammer() {
    let dim = 16;
    let n = 1200;
    let done = Arc::new(AtomicBool::new(false));
    let ok = Arc::new(AtomicBool::new(false));

    let done2 = done.clone();
    let ok2 = ok.clone();
    let completed = completes_within(
        move || {
            let engine = Arc::new(engine_cpu(n, dim, 156));
            let queries: Vec<Vec<f32>> = (0..16)
                .map(|i| row(&corpus(n, dim, 156), dim, (i * 31) % n).to_vec())
                .collect();
            let adds = synthetic(120, dim, 7, 1561);
            let purge_started = Arc::new(AtomicBool::new(false));

            std::thread::scope(|s| {
                // Thread B: purge id 99 repeatedly (tight loop); flag the
                // first successful purge so readers only assert tombstone
                // coherence from the moment it is observable.
                {
                    let e = Arc::clone(&engine);
                    let flag = Arc::clone(&purge_started);
                    s.spawn(move || {
                        for i in 0..200 {
                            e.remove_vectors(&[99]).expect("purge 99");
                            if i == 0 {
                                flag.store(true, Ordering::Relaxed);
                            }
                        }
                    });
                }
                // Thread A: adds + merges in a loop.
                let e = Arc::clone(&engine);
                let adds = adds.clone();
                s.spawn(move || {
                    for b in 0..15 {
                        let off = b * 8 * dim;
                        e.add_vectors(&adds[off..off + 8 * dim], dim)
                            .expect("insert A");
                        e.merge_shadow().expect("merge A");
                    }
                });
                // Readers: answers must never contain id 99 after the first
                // observable purge, and must stay well-formed throughout.
                let e = Arc::clone(&engine);
                let queries = queries.clone();
                let flag = Arc::clone(&purge_started);
                s.spawn(move || {
                    for i in 0..200 {
                        let purged = flag.load(Ordering::Relaxed);
                        let r = e.search(&queries[i % queries.len()], 10).expect("reader");
                        for h in &r.hits {
                            if purged {
                                assert_ne!(h.id, 99, "purged id 99 resurfaced mid-hammer");
                            }
                            assert!((h.id as usize) < n + 120, "id {} out of domain", h.id);
                        }
                    }
                });
            });

            engine.merge_shadow().expect("final merge");
            // Post-hammer: 99 stays gone; the adds all landed.
            let q = vec![0.5f32; dim];
            let x = engine.exact_search(&q, n + 120).expect("post-hammer exact");
            assert!(
                !x.hits.iter().any(|h| h.id == 99),
                "99 resurfaced post-hammer"
            );
            assert_eq!(
                x.hits.len(),
                n + 120 - 1,
                "live count exact (n + adds - 1 purged)"
            );
            done2.store(true, Ordering::Relaxed);
            ok2.store(true, Ordering::Relaxed);
        },
        90,
    );

    assert!(
        completed,
        "FINDING CANDIDATE (item 156): the concurrent insert+delete hammer \
         did not complete within 90 s — a write-path wedge/deadlock. The \
         detector bounds it so the suite never hangs. If this fires, repro: \
         engine_cpu(1200, 16, 156) + 200x remove_vectors(&[99]) on one \
         thread against 15x add_vectors(8)+merge_shadow on another."
    );
    assert!(ok.load(Ordering::Relaxed) && done.load(Ordering::Relaxed));
}
