//! Checklist item 296 — Index Metadata / Stats Accuracy.
//!
//! ADAPTATION: after 1,000 inserts / 200 updates / 300 deletes the count is
//! not a simple 700 — proxicord's write path is shadow-add + merge and
//! hard-purge tombstones (rows keep their slots; deleted ids are filtered
//! at query time). The honest stats pins: the observability counters
//! (queries_total, vector_deletes, index_builds) match the actions exactly,
//! index_info().n tracks rows, shadow_len tracks pending adds, and
//! tombstoned ids never count toward results.

use crate::common::{build_engine_locked, read_counter, synthetic};

#[test]
fn item_296_stats_accuracy() {
    let dim = 16;
    let n = 1000;
    let e = build_engine_locked(n, dim, 296);

    // Build counter.
    assert_eq!(read_counter(&e.metrics(), "index_builds"), 1);

    // 10 searches -> queries_total exactly 10.
    let q = vec![0.5f32; dim];
    for _ in 0..10 {
        e.search(&q, 5).expect("search");
    }
    assert_eq!(
        read_counter(&e.metrics(), "queries_total"),
        10,
        "queries_total must be exact"
    );

    // 100 shadow inserts -> shadow_len 100; merge -> n 1100.
    let extra = synthetic(100, dim, 10, 2961);
    e.add_vectors(&extra, dim).expect("shadow add");
    assert_eq!(e.shadow_len(), 100, "shadow_len must track pending adds");
    e.merge_shadow().expect("merge");
    assert_eq!(
        e.index_info().map(|i| i.n),
        Some(1100),
        "rows must track merges"
    );
    assert_eq!(e.shadow_len(), 0, "merge must flush the shadow");

    // 300 hard-purges -> vector_deletes exactly 300; deleted ids never
    // counted in results afterwards.
    let purge: Vec<u32> = (0..300u32).collect();
    e.remove_vectors(&purge).expect("purge");
    assert_eq!(
        read_counter(&e.metrics(), "vector_deletes"),
        300,
        "vector_deletes must be exact"
    );
    // Query with a PURGED vector's own row (its exact nearest is itself):
    // every returned id must be live (>= 300).
    let corpus = synthetic(1000, dim, 125, 296);
    for i in [0usize, 149, 299] {
        let dq = &corpus[i * dim..(i + 1) * dim];
        let r = e.exact_search(dq, 10).expect("search purged region");
        assert!(
            !r.hits.iter().any(|h| h.id < 300),
            "a purged id surfaced in results"
        );
    }

    // Double-purge idempotency: the counter counts REAL deletions only.
    e.remove_vectors(&purge).expect("re-purge is a no-op");
    assert_eq!(
        read_counter(&e.metrics(), "vector_deletes"),
        300,
        "re-purging the same ids must not inflate the counter"
    );
}
