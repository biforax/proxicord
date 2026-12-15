//! Checklist item 154 — Concurrent Readers + Concurrent Deleters.
//!
//! ADAPTED to the real delete surface: hard-purge tombstones
//! (`remove_vectors`) behind the index_mgr WRITE guard, readers on the READ
//! guard. 8 reader threads + 4 deleter threads purging DISTINCT id ranges
//! concurrently on a FORCED-CPU engine. Pinned: (a) no use-after-free style
//! failure — zero reader errors/crashes; (b) tombstone coherence under
//! concurrency — once a purge is OBSERVED (shared ledger of completed
//! purges), that id NEVER resurfaces in any concurrent answer (ids not yet
//! purged may legitimately surface — that is the point-in-time law); (c)
//! answers stay non-empty, sorted, unique, in-domain while the live set
//! shrinks (the pipeline lane filters tombstones AFTER top-k, so a purged
//! top hit may shrink that answer — the exact lane's filter-BEFORE-top-k
//| contract is pinned in the post-purge sweep); (d) the final live count
//! is exact.

use crate::cx689::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

#[test]
fn item_154_readers_plus_concurrent_deleters() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 154));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..40)
            .map(|i| row(&corpus(n, dim, 154), dim, (i * 23) % 800).to_vec())
            .collect(),
    );
    let k = 10;
    let to_purge: Vec<u32> = (0..160u32).map(|i| 1000 + i).collect(); // distinct ranges per deleter
                                                                      // The shared ledger of COMPLETED purges (deleters record; readers rely).
    let purged: Arc<std::sync::Mutex<std::collections::BTreeSet<u32>>> =
        Arc::new(std::sync::Mutex::new(std::collections::BTreeSet::new()));

    let seen_deleted = AtomicUsize::new(0);

    let e_d = engine.clone();
    let purge_clone = to_purge.clone();
    let purged_w = purged.clone();
    let deleters = std::thread::spawn(move || {
        let mut handles = Vec::new();
        for d in 0..4 {
            let e = e_d.clone();
            let ids: Vec<u32> = purge_clone.iter().copied().skip(d * 40).take(40).collect();
            let purged_w = purged_w.clone();
            handles.push(std::thread::spawn(move || {
                for chunk in ids.chunks(10) {
                    e.remove_vectors(chunk).expect("deleter purge");
                    purged_w
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .extend(chunk.iter().copied());
                    std::thread::yield_now();
                }
            }));
        }
        for h in handles {
            h.join().expect("deleter thread must not panic");
        }
    });

    // Reader A: tombstone coherence against the observed-purge ledger,
    // running CONCURRENTLY with the deleter storm (this is the during-storm
    // coverage; ids not yet in the ledger may legitimately surface).
    let reports = {
        let e = engine.clone();
        let q = queries.clone();
        let ledger = purged.clone();
        let storm = std::thread::spawn(move || {
            for i in 0..96 {
                let done: std::collections::BTreeSet<u32> =
                    ledger.lock().unwrap_or_else(|p| p.into_inner()).clone();
                let r = e
                    .search(&q[i % q.len()], k)
                    .unwrap_or_else(|err| panic!("coherence reader errored: {err}"));
                assert_hits_sorted_unique(&r.hits);
                for h in &r.hits {
                    assert!(
                        !done.contains(&h.id),
                        "purged id {} surfaced AFTER its purge (torn tombstone read)",
                        h.id
                    );
                    assert!((h.id as usize) < n, "id {} out of domain", h.id);
                }
            }
        });
        // Reader B: the max-rate sweep rides the SAME storm window.
        let reports = run_readers(engine.clone(), queries, 8, 64, k);
        storm.join().expect("coherence reader thread");
        deleters.join().expect("deleter coordinator");
        reports
    };

    // (d) exact live accounting.
    seen_deleted.fetch_add(to_purge.len(), Ordering::Relaxed);
    let info = engine.index_info().expect("index present");
    assert_eq!(
        info.n, n,
        "hard purge keeps the positional store (tombstones hide)"
    );
    let q = vec![0.5f32; dim];
    let full = engine.exact_search(&q, n).expect("exact full sweep");
    assert_eq!(
        full.hits.len(),
        n - to_purge.len(),
        "live set must be exactly n - purged"
    );
    let returned: std::collections::HashSet<u32> = full.hits.iter().map(|h| h.id).collect();
    for &id in &to_purge {
        assert!(!returned.contains(&id), "purged id {id} resurfaced exactly");
    }

    // (a)/(c) reader discipline: non-empty, sorted, unique, in-domain. The
    // recorded answers were taken DURING the storm (ids purged later may
    // legitimately appear in them — the point-in-time law); tombstone
    // coherence is pinned by reader A's ledger during the storm and by (d)'s
    // post-storm exact sweep.
    for rep in &reports {
        assert!(
            rep.errs.is_empty(),
            "reader errored: {:?}",
            rep.errs.first()
        );
        assert_eq!(rep.ok, 64);
        for ans in &rep.answers {
            assert!(
                !ans.is_empty() && ans.len() <= k,
                "answer length {} outside (0, {k}]",
                ans.len()
            );
            for (id, _) in ans {
                assert!((*id as usize) < n, "id {id} out of domain");
            }
        }
    }
    let _ = seen_deleted.load(Ordering::Relaxed);
}
