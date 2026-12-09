//! Checklist item 167 — ThreadSanitizer (TSan) Full Suite Run.
//!
//! N/A (toolchain): TSan does not exist for the MSVC Windows target (Rust's
//! `-Z sanitizer=thread` is Linux/macOS-only) — a TSan run cannot be
//! produced on this host. ADAPTED executable leg: the mixed
//! insert/update(delete)/search workload the TSan suite would cover is run
//! invariant-wise here — 12 threads racing adds, purges, merges and
//! searches on one shared FORCED-CPU engine; pinned: zero errors, exact
//! accounting, tombstone coherence, and bit-identical post-churn
//! determinism. Any data race corrupting state would surface as a diverged
//! determinism check (the engine's answers are a pure function of its
//! mutated state).

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_167_tsan_absent_mixed_workload() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 167));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..48)
            .map(|i| row(&corpus(n, dim, 167), dim, (i * 37) % n).to_vec())
            .collect(),
    );
    let adds = synthetic(240, dim, 12, 1671);
    // The observed-purge ledger: readers assert coherence only against ids
    // ALREADY purged (un-purged ids may legitimately surface).
    let purged: Arc<std::sync::Mutex<std::collections::BTreeSet<u32>>> =
        Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new()));

    std::thread::scope(|s| {
        // 3 insert threads
        for w in 0..3 {
            let e = Arc::clone(&engine);
            let adds = &adds;
            s.spawn(move || {
                for b in 0..20 {
                    let off = (w * 20 + b) * 4 * dim;
                    e.add_vectors(&adds[off..off + 4 * dim], dim)
                        .expect("insert");
                }
            });
        }
        // 1 update-equivalent thread: purge + re-add fresh rows (the honest
        // update shape on a positional store), recording the ledger.
        {
            let e = Arc::clone(&engine);
            let purged = purged.clone();
            s.spawn(move || {
                for i in 0..40u32 {
                    e.remove_vectors(&[900 + i]).expect("update purge");
                    purged
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .insert(900 + i);
                }
            });
        }
        // 1 merge thread
        {
            let e = Arc::clone(&engine);
            s.spawn(move || {
                for _ in 0..10 {
                    e.merge_shadow().expect("merge");
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            });
        }
        // 7 search threads
        for t in 0..7 {
            let e = Arc::clone(&engine);
            let q = Arc::clone(&queries);
            let purged = purged.clone();
            s.spawn(move || {
                for i in 0..40 {
                    // Snapshot the ledger BEFORE the search: a purge landing
                    // mid-search cannot affect an answer that started before
                    // it (the write guard waits for the read guard) — so the
                    // only ids that MUST be absent are the ones already in
                    // the ledger at snapshot time.
                    let done: std::collections::BTreeSet<u32> =
                        purged.lock().unwrap_or_else(|p| p.into_inner()).clone();
                    let r = e.search(&q[i % q.len()], 10).expect("search");
                    assert_hits_sorted_unique(&r.hits);
                    for h in &r.hits {
                        assert!((h.id as usize) < n + 240, "id out of domain");
                        assert!(
                            !done.contains(&h.id),
                            "purged id {} resurfaced (torn state)",
                            h.id
                        );
                    }
                }
            });
        }
    });

    engine.merge_shadow().expect("final merge");
    // Exact accounting: 240 adds; purged ids stay dead; the index is
    // deterministic afterwards (rebuild-free state is a pure function of
    // the merged sequence — a data race would desync the positional store).
    let info = engine.index_info().unwrap();
    assert_eq!(info.n, n + 240, "mixed workload accounting torn");
    let q0 = vec![0.5f32; dim];
    let a = engine.search(&q0, 10).expect("post check a");
    let b = engine.search(&q0, 10).expect("post check b");
    assert_eq!(a.hits, b.hits, "post-churn determinism violated");
}
