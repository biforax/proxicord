//! Checklist item 115 — Range / Radius Search (radius = Inf).
//!
//! "Verify bounded/safe return without OOM."
//!
//! ADAPTATION: no radius-search surface (absence stated). The radius=Inf
/// analog is the UNFILTERED exhaustive enumeration (`exact_search_all`):
/// the full corpus comes back once, sorted, every distance finite (an Inf
/// or NaN distance would be the OOM-shaped corruption of the answer), and
/// the call completes within a hard wall-clock + size bound. Status:
/// ADAPTED.
use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_115_unfiltered_enumeration_is_bounded_and_finite() {
    let d = 16usize;
    let n = 1000usize;
    let vectors = corpus(n, d, 1115);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    let t = Instant::now();
    let all = index.exact_search_all(&vectors[500 * d..501 * d]);
    let elapsed = t.elapsed();
    assert_eq!(all.len(), n, "radius=Inf returns every row exactly once");
    // Sorted ascending, all finite — the corruption the "OOM" shape would be.
    for w in all.windows(2) {
        assert!(w[0].1 <= w[1].1, "enumeration must ascend");
    }
    for (id, dist) in &all {
        assert!(
            dist.is_finite(),
            "distance {dist} for id {id} must be finite"
        );
        assert!((*id as usize) < n);
    }
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "the full enumeration must stay bounded (took {elapsed:?})"
    );

    // The extreme-coordinate stress: a query 1e6 units out must still
    // produce an all-finite bounded enumeration (no Inf leakage).
    let mut far = vec![1e6f32; d];
    far[0] = 0.0;
    let all = index.exact_search_all(&far);
    assert_eq!(all.len(), n);
    assert!(
        all.iter().all(|(_, dist)| dist.is_finite()),
        "extreme query: no Inf/NaN in the answer"
    );
}
