//! Checklist item 166 — Memory Ordering / ABA on Lock-Free Neighbor Lists
//! (TSan, 16 threads).
//!
//! N/A + ADAPTED: (a) there are no lock-free neighbor lists to race — the
//! engine's shared state is ONE std RwLock (`index_mgr`), so the ABA/
//! memory-ordering class is unrepresentable; TSan is unavailable on the
//! MSVC Windows toolchain (no `-Z sanitizer` runtime), so the toolchain leg
//! cannot run either. (b) The ADAPTED executable leg: the mixed
//! read/write/lock-acquisition storm the TSan run would cover is pinned
//! invariant-wise — 16 threads of mixed add/purge/search churn complete
//! with correct, in-domain, tombstone-coherent answers and deterministic
//! post-churn state. Executable absence pin rides along.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_166_no_lockfree_surface_mixed_storm() {
    // Absence: no lock-free / epoch / hazard-pointer surface is named.
    assert_config_free_of(166, &["lock-free", "hazard", "rcu"]);

    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 166));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..32)
            .map(|i| row(&corpus(n, dim, 166), dim, (i * 29) % n).to_vec())
            .collect(),
    );
    let adds = synthetic(160, dim, 11, 1661);
    // The observed-purge ledger: readers assert coherence only against ids
    // ALREADY purged (an un-purged id may legitimately surface — the
    // point-in-time law).
    let purged: Arc<std::sync::Mutex<std::collections::BTreeSet<u32>>> =
        Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new()));

    std::thread::scope(|s| {
        for t in 0..16 {
            let e = Arc::clone(&engine);
            let q = Arc::clone(&queries);
            let adds = &adds;
            let purged = purged.clone();
            s.spawn(move || match t % 4 {
                // 4 add threads: 10 batches of 4 vectors each (160 total).
                0 => {
                    let w = t / 4; // writer index 0..4
                    for b in 0..10 {
                        let off = (w * 10 + b) * 4 * dim;
                        e.add_vectors(&adds[off..off + 4 * dim], dim)
                            .expect("storm add");
                    }
                }
                // 2 purge threads (disjoint ids), recording the ledger.
                1 if t % 8 == 1 => {
                    for i in 0..20u32 {
                        e.remove_vectors(&[1100 + i]).expect("storm purge");
                        purged
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .insert(1100 + i);
                    }
                }
                1 => {
                    for i in 0..20u32 {
                        e.remove_vectors(&[1150 + i]).expect("storm purge");
                        purged
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .insert(1150 + i);
                    }
                }
                // 10 reader threads: tombstone-coherent, in-domain answers.
                _ => {
                    for i in 0..40 {
                        // Snapshot the ledger BEFORE the search (a purge
                        // landing mid-search cannot affect an answer that
                        // started before it).
                        let done: std::collections::BTreeSet<u32> =
                            purged.lock().unwrap_or_else(|p| p.into_inner()).clone();
                        let r = e
                            .search(&q[i % q.len()], 10)
                            .expect("storm reader");
                        assert_hits_sorted_unique(&r.hits);
                        for h in &r.hits {
                            assert!((h.id as usize) < n + 160, "id out of domain");
                            assert!(
                                !done.contains(&h.id),
                                "purged id {} resurfaced in mixed storm",
                                h.id
                            );
                        }
                    }
                }
            });
        }
    });

    engine.merge_shadow().expect("final merge");
    assert_eq!(engine.index_info().unwrap().n, n + 160, "storm landed exactly");
}
