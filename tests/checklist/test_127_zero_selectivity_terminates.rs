//! Checklist item 127 — 0% Selectivity Filter (Matches None).
//!
//! ADAPTATION: proxicord has no filter surface; the honest "matches none"
//! analogs on the REAL engine are (a) k=0 (an empty answer with fast
//! termination, `path == "empty_k0"`) and (b) an index whose every vector
//! has been hard-purged — search must return an empty result set and
//! terminate immediately, never scan forever.

use crate::common::build_engine;
use std::time::Instant;

#[test]
fn item_127_zero_selectivity_terminates() {
    let n = 800;
    let dim = 16;
    let e = build_engine(n, dim, 127);

    // (a) k = 0: the documented empty-answer contract.
    let q = vec![0.5f32; dim];
    let r = e.search(&q, 0).expect("k=0 is valid");
    assert!(r.hits.is_empty(), "k=0 returned hits: {:?}", r.hits);
    assert_eq!(r.stats.path, "empty_k0", "k=0 must take the empty lane");

    // (b) all-rejected: hard-purge EVERY vector, then search. The engine must
    // answer empty immediately — no infinite traversal, no fabricated hits.
    let all: Vec<u32> = (0..n as u32).collect();
    e.remove_vectors(&all).expect("purge all");
    let t0 = Instant::now();
    for k in [1usize, 5, 10] {
        let r = e.search(&q, k).expect("search after full purge");
        assert!(
            r.hits.is_empty(),
            "k={k} returned hits on an all-purged index"
        );
        let r2 = e.exact_search(&q, k).expect("exact after full purge");
        assert!(
            r2.hits.is_empty(),
            "k={k} exact returned hits on an all-purged index"
        );
    }
    assert!(
        t0.elapsed().as_millis() < 5_000,
        "all-rejected search did not terminate quickly: {} ms",
        t0.elapsed().as_millis()
    );
}
