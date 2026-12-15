//! Checklist item 180 — Concurrent get_vector(id) + delete(id).
//!
//! ADAPTED to the real surfaces: `row_f32(id)` (the direct vector lookup)
//! hammered concurrently with `remove_vectors([id])` on the SAME id. The
//! engine's documented tombstone design: the positional rerank store KEEPS
//! the vector bytes (row == id alignment is load-bearing), the tombstone
//! hides the id at QUERY time only. Pinned: (a) `row_f32` either returns
//! the ORIGINAL vector bytes or — never torn garbage (the store is
//! immutable under the read guard); (b) queries never return the purged id
//! once purged is observable; (c) the store vector survives (by design) so
//! the positional alignment law holds — documented as the honest contract,
//! not a use-after-free.

use crate::cx689::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[test]
fn item_180_row_lookup_vs_delete() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 180));
    let target = 42u32;
    let original = engine.row_f32(target).expect("row 42 present");
    let original_bits: Vec<u32> = original.iter().map(|f| f.to_bits()).collect();
    let q42 = original.clone();
    let baseline = engine.search(&q42, 10).expect("baseline");
    let baseline_ids: Vec<u32> = baseline.hits.iter().map(|h| h.id).collect();

    let purged = Arc::new(AtomicBool::new(false));
    std::thread::scope(|s| {
        // The purger: remove id 42 in a loop.
        {
            let e = Arc::clone(&engine);
            let flag = Arc::clone(&purged);
            s.spawn(move || {
                for i in 0..100 {
                    e.remove_vectors(&[42]).expect("purge 42");
                    if i == 0 {
                        flag.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
        // The direct-vector lookup hammer: row_f32 must never tear.
        {
            let e = Arc::clone(&engine);
            let bits = original_bits.clone();
            s.spawn(move || {
                for _ in 0..300 {
                    if let Some(v) = e.row_f32(42) {
                        let got: Vec<u32> = v.iter().map(|f| f.to_bits()).collect();
                        assert_eq!(
                            got, bits,
                            "row_f32(42) returned torn bytes concurrent with the purge"
                        );
                    }
                    // After the tombstone: the store retains the row (the
                    // positional alignment law) — Some is the documented
                    // behavior; absence would be a contract break.
                }
            });
        }
        // The query hammer: purged id 42 must never surface once observable.
        {
            let e = Arc::clone(&engine);
            let flag = Arc::clone(&purged);
            let q = q42.clone();
            s.spawn(move || {
                for round in 0..300 {
                    let purged_now = flag.load(Ordering::Relaxed);
                    let r = e.search(&q, 10).expect("query hammer");
                    if purged_now && r.hits.iter().any(|h| h.id == 42) {
                        // FULL diagnostics, then fail: the tombstone for 42
                        // was committed BEFORE the flag was stored, and the
                        // flag was observed BEFORE this search started — so
                        // the search's read guard must have seen the
                        // tombstone. A resurfacing here is either a real
                        // tombstone-visibility defect or a harness memory-
                        // ordering bug; capture everything for the breaker.
                        eprintln!(
                            "DIAGNOSTIC (item 180): round {round} — hits: {:?}; \
                             stats.path: {}; immediate re-search: {:?}",
                            r.hits,
                            r.stats.path,
                            e.search(&q, 10).map(|again| again.hits).map_err(|err| err)
                        );
                        panic!("purged id 42 surfaced mid-purge (flag observed BEFORE the search)");
                    }
                }
            });
        }
    });

    // Post-hammer: 42 is dead in queries; the store row survives by design
    // (positional alignment); the rest of the baseline is untouched. The
    // pipeline lane filters tombstones AFTER top-k, and id 42 was the
    // self-query's own rank-1, so the answer legitimately carries 9 live
    // hits (the exact lane's filter-BEFORE-top-k contract returns k live —
    // checked under items 80/277).
    let post = engine.search(&q42, 10).expect("post");
    assert!(
        !post.hits.iter().any(|h| h.id == 42),
        "42 resurfaced post-hammer"
    );
    assert_eq!(
        post.hits.len(),
        9,
        "the purged self rank-1 shrinks the pipeline answer by one"
    );
    assert!(
        engine.row_f32(42).is_some(),
        "store row retained (positional law)"
    );
    for h in &post.hits {
        assert!(
            h.id == 42 || baseline_ids.contains(&h.id),
            "post answer drifted: id {} was not in the baseline set",
            h.id
        );
    }
}
