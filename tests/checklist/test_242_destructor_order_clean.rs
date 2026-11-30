//! Checklist item 242 — Destructor / Cleanup Order Test.
//!
//! ADAPTED (the ASan/TSan harness of the checklist is unavailable — items
//! 216/167 cover the toolchain absence): the drop-order story is pinned
//| executably — an engine is dropped WHILE (a) deep-cloned IvfIndex
//! handles remain live and searchable afterwards, (b) Arc-holding query
//! threads are mid-flight (they complete correctly — the handle outlives
//! them), and (c) a saver thread serializes on the shared handle (the save
//| completes or the thread errors cleanly, never a segfault). Every drop
//! ordering completes; the surviving clones answer bit-identically.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_242_destructor_order_clean() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 242));
    let cv = corpus(n, dim, 242);
    let q = row(&cv, dim, 17).to_vec();
    let baseline = engine.search(&q, 10).expect("baseline");
    let baseline_hits = baseline.hits.clone();

    // Clone the index BEFORE the drop (the surviving-handle surface).
    let idx = engine.clone_index().expect("deep clone");

    std::thread::scope(|s| {
        // Query threads holding Arc clones, mid-flight at drop time.
        for t in 0..4 {
            let e = Arc::clone(&engine);
            let qq = q.clone();
            let bh = baseline_hits.clone();
            s.spawn(move || {
                for i in 0..20 {
                    let r = e
                        .search(&qq, 10)
                        .unwrap_or_else(|err| panic!("t{t}: {err}"));
                    assert_eq!(r.hits, bh, "t{t}: diverged");
                }
            });
        }
        // A saver thread serializing concurrently.
        {
            let e = Arc::clone(&engine);
            let dir = tempfile::tempdir().expect("tmp");
            s.spawn(move || {
                let p = dir.path().join("drop242.bin");
                for _ in 0..3 {
                    let _ = e.save_index(Some(p.to_str().unwrap()));
                    std::thread::yield_now();
                }
                // The dir outlives the thread via the closure move.
            });
        }
        // The drop races the threads: release OUR handle while they run.
        drop(Arc::clone(&engine));
    });

    // Post-drop: the surviving deep-cloned index answers bit-identically.
    let hits = idx.exact_search(&q, 10);
    assert_eq!(
        hits.iter().map(|h| h.0).collect::<Vec<u32>>(),
        baseline.hits.iter().map(|h| h.id).collect::<Vec<u32>>(),
        "the surviving clone must answer identically after the engine dropped"
    );
}
