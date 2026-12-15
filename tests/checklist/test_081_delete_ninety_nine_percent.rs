//! Checklist item 81 — Delete 99% of Index.
//!
//! "Verify search terminates quickly even when 99% of neighbors are
//! tombstoned."
//!
//! ADAPTATION to proxicord: at a 99% purge there is no neighbor structure
//! left to be tombstoned — the IVF lists still hold all rows (physical
//! removal is item 86's rebuild), and the answer is produced by scanning +
//! filtering, both linear and bounded. Pinned on the PIPELINE lane (n=2000
//! > the exact-lane threshold): with only 20 live ids, search answers
//! immediately, every hit is live, and the exact surface fills K=10 from
//! the 20 survivors. Termination is bounded by wall clock. Status: ADAPTED.

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_081_ninety_nine_percent_flood_terminates_quickly() {
    let d = 16usize;
    let n = 2000usize;
    let mut e = engine_build(n, d, 1081);
    let vectors = corpus(n, d, 1081);

    // Purge 99% (ids 0..1980): 20 live ids remain.
    let purged: Vec<u32> = (0..(n * 99 / 100) as u32).collect();
    let purged_set: std::collections::HashSet<u32> = purged.iter().copied().collect();
    e.remove_vectors(&purged).expect("tombstone flood: 99%");
    let live_count = n - purged.len();
    assert_eq!(live_count, 20);

    // The exact surface fills K=10 from the 20 survivors.
    for qi in [1980usize, 1999] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.exact_search(&q, 10).expect("exact at 99% flood");
        assert_eq!(r.hits.len(), 10, "K=10 must fill from the 20 live ids");
        assert!(r.hits.iter().all(|h| !purged_set.contains(&h.id)));
        assert_eq!(r.hits[0].id, qi as u32, "the live self row is rank 1");
    }

    // The pipeline lane (n=2000 > 1000: the IVF path): terminates quickly,
    // only live ids in the answer.
    let t = Instant::now();
    for qi in [1981usize, 1990, 1999] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.search(&q, 10).expect("pipeline at 99% flood");
        assert!(
            r.hits.iter().all(|h| !purged_set.contains(&h.id)),
            "a tombstoned id resurfaced through the pipeline at 99% purge"
        );
        assert!(
            !r.hits.is_empty(),
            "the live self row must still be reachable"
        );
        assert!(
            r.hits.iter().any(|h| h.id == qi as u32),
            "self id reachable at 99% purge"
        );
    }
    let elapsed = t.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "the 99% flood must terminate quickly (took {elapsed:?})"
    );
}
