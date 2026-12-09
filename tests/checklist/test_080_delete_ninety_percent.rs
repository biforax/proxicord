//! Checklist item 80 — Delete 90% of Index (Tombstone Flood).
//!
//! "Delete 90% of vectors without compaction; verify K=10 still returns 10
//! live results without infinite loops."
//!
//! ADAPTATION to proxicord: tombstones are a query-time id filter (rows
//! stay until a full rebuild — item 86), so there is no traversal to stall:
//! the flood contract is (a) the exact surface's filter-BEFORE-top-k still
//! fills K=10 with live vectors at 90% purge, (b) the pipeline surface
//! answers immediately with only-live results, (c) termination is bounded
//! (no loop exists to hang — pinned with a hard wall-clock bound). Budget:
//! n=1000, purge 900. Status: ADAPTED.

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_080_ninety_percent_flood_still_fills_k_with_live() {
    let d = 16usize;
    let n = 1000usize;
    let mut e = engine_build(n, d, 1080);
    let vectors = corpus(n, d, 1080);

    // Purge 90% (ids 0..900).
    let purged: Vec<u32> = (0..(n * 9 / 10) as u32).collect();
    let purged_set: std::collections::HashSet<u32> = purged.iter().copied().collect();
    e.remove_vectors(&purged).expect("tombstone flood: 90%");

    // The exact surface: filter-before-top-k fills K=10 with LIVE results.
    for qi in [950usize, 990, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.exact_search(&q, 10).expect("exact at 90% flood");
        assert_eq!(
            r.hits.len(),
            10,
            "K=10 must still return 10 live results at 90% purge"
        );
        assert!(
            r.hits.iter().all(|h| !purged_set.contains(&h.id)),
            "no tombstoned id resurfaced"
        );
        // Live self-retrieval stays exact.
        assert_eq!(
            r.hits[0].id, qi as u32,
            "a live row is still rank 1 for its own query"
        );
    }

    // The pipeline surface: immediate, only-live answers (n=1000 rides the
    // exact bruteforce lane; the flood adds zero traversal).
    let t = Instant::now();
    for qi in [905usize, 950, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.search(&q, 10).expect("pipeline at 90% flood");
        assert!(r.hits.iter().all(|h| !purged_set.contains(&h.id)));
    }
    let elapsed = t.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "the 90% flood must terminate promptly (took {elapsed:?})"
    );
}
