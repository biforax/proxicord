//! Checklist item 69 — Duplicate ID Insertion (Overwrite/Upsert).
//!
//! "Insert ID 42 with vector A, then re-insert ID 42 with vector B; verify A
//! is no longer returned and B is found."
//!
//! ADAPTATION to proxicord (build-once + append-only public id space): there
//! is NO upsert/overwrite. The engine's real contract splits exactly in
//! half: the delete leg HOLDS (after `remove_vectors([42])`, vector A is
//! never returned by any search lane), and the re-insert leg REFUSES BY
//! NAME — `add_vectors_with_ids([B], [42])` fails with
//! "duplicate or deleted vector ID 42" (a strictness by design: tombstoned
//! ids can never be resurrected, so a silent A→B swap under one id is
//! unrepresentable). Vector B lands under a FRESH id instead (the
//! append-only path, pinned here too). Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_069_upsert_half_holds_and_reinsert_refuses_by_name() {
    let d = 16usize;
    let n = 300usize;
    let mut e = engine_build(n, d, 1069);
    let vectors = corpus(n, d, 1069);
    let a = vectors[42 * d..43 * d].to_vec();

    // Before: id 42 is live and self-retrievable.
    let hits = e.search(&a, 5).expect("search");
    assert_eq!(hits.hits[0].id, 42, "A's self-query must return id 42");

    // The delete leg of the upsert contract: A is no longer returned.
    e.remove_vectors(&[42]).expect("purge id 42");
    for k in [5usize, 50] {
        let hits = e.search(&a, k).expect("search after purge");
        assert!(
            hits.hits.iter().all(|h| h.id != 42),
            "purged id 42 must never resurface (k={k})"
        );
    }
    let exact = e.exact_search(&a, 5).expect("exact after purge");
    assert!(
        exact.hits.iter().all(|h| h.id != 42),
        "exact lane must honor the purge"
    );

    // The re-insert leg: vector B under id 42 REFUSES by name.
    let mut b = vec![50.0f32; d];
    b[3] = 1.0;
    let err = e
        .add_vectors_with_ids(&b, &[42], d)
        .expect_err("re-inserting a purged id must refuse");
    assert!(
        err.contains("duplicate or deleted vector ID 42"),
        "the refusal must NAME the id, got: {err}"
    );

    // The append-only alternative: B lands under a fresh id and is found.
    e.add_vectors(&b, d).expect("auto-id add");
    e.merge_shadow().expect("merge");
    let hits = e.search(&b, 10).expect("search for B");
    assert_eq!(
        hits.hits[0].id, n as u32,
        "B's self-query must return its fresh id"
    );
    assert!(hits.hits.iter().all(|h| h.id != 42), "A's id stays gone");
}
