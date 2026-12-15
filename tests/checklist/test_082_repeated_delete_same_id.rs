//! Checklist item 82 — Repeated Delete of Same ID.
//!
//! "Call delete(id) 10 times on the same ID; verify idempotency and accurate
//! live count."
//!
//! Native mapping: `remove_vectors` is idempotent by construction (the
//! tombstone set is a BTreeSet insert), and the engine's observability
//! counter is HONEST — only the FIRST purge of an id increments
//! `vector_deletes` (the API computes `actual = tombstones.len()` delta).
//! Pinned: 10 purges of id 42 → counter says 1, id 42 never resurfaces on
//! any lane, and a purge-then-purge-then-purge of other ids each count
//! exactly once. Extends item 309's double-purge pin to the 10x repetition
//! the item asks for. Status: IMPLEMENTED (extends).

use crate::cx34::*;

fn counter(e: &ProxicordEngine, name: &str) -> u64 {
    e.metrics()
        .counters
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| *v)
        .unwrap_or(0)
}

#[test]
fn item_082_ten_purges_of_one_id_are_idempotent_and_honest() {
    let d = 16usize;
    let n = 100usize;
    let mut e = engine_build(n, d, 1082);
    let vectors = corpus(n, d, 1082);
    let q42 = vectors[42 * d..43 * d].to_vec();

    // Sanity: 42 is live.
    assert_eq!(e.search(&q42, 1).expect("search").hits[0].id, 42);

    // Ten purges of the same id.
    for _ in 0..10 {
        e.remove_vectors(&[42]).expect("purge is idempotent");
    }

    // Idempotency: 42 is gone and stays gone; the live surface is intact.
    for k in [1usize, 10, 100] {
        let r = e.exact_search(&q42, k).expect("exact");
        assert!(
            r.hits.iter().all(|h| h.id != 42),
            "42 must never resurface (k={k})"
        );
        let rp = e.search(&q42, k).expect("pipeline");
        assert!(
            rp.hits.iter().all(|h| h.id != 42),
            "pipeline must honor the tombstone (k={k})"
        );
    }

    // Accurate live count: exactly ONE delete counted across 10 calls.
    assert_eq!(
        counter(&e, "vector_deletes"),
        1,
        "9 of the 10 purges were no-ops"
    );

    // Distinct ids still count individually.
    e.remove_vectors(&[7, 8, 9])
        .expect("purge three distinct ids");
    assert_eq!(
        counter(&e, "vector_deletes"),
        4,
        "3 distinct ids = 3 more honest deletes"
    );
    e.remove_vectors(&[7]).expect("repeat purge");
    assert_eq!(
        counter(&e, "vector_deletes"),
        4,
        "a repeated id never double-counts"
    );

    // The rest of the index is untouched.
    let r = e.exact_search(&q42, 10).expect("exact");
    assert_eq!(r.hits.len(), 10, "live neighbors still answer");
    assert!(r
        .hits
        .iter()
        .all(|h| h.id != 42 && h.id != 7 && h.id != 8 && h.id != 9));
}
