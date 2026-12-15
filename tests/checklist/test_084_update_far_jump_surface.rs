//! Checklist item 84 — Update Vector Position (Far Jump).
//!
//! "Move vector X from cluster A to distant cluster B via update/upsert;
//! verify it is found near B and gone from A."
//!
//! ADAPTATION to proxicord (build-once, no update/upsert): the honest move
//! surface is purge-old-id + insert-under-new-id + merge. Vector B is 1e3
//! units from cluster A (a far jump). Pinned: B is found near cluster B
//! (self-retrieval at the new id, rank 1), the OLD id X is gone from every
//! lane, and queries at X's old position no longer surface X (its tombstone
//! holds). Budget: n=400, far jump to coordinate 1000. Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_084_far_jump_via_purge_and_fresh_id() {
    let d = 16usize;
    let n = 400usize;
    let x = 0usize; // cluster A = the corpus's low cluster
    let mut e = engine_build(n, d, 1084);
    let vectors = corpus(n, d, 1084);
    let xq = vectors[x * d..(x + 1) * d].to_vec();

    // X lives in cluster A.
    assert_eq!(
        e.exact_search(&xq, 1).expect("pre-move").hits[0].id,
        x as u32
    );

    // The "far jump": purge X, insert the new position (1e3 away) under a
    // fresh public id, merge.
    let mut far = vec![1000.0f32; d];
    far[2] = 3.0;
    e.remove_vectors(&[x as u32]).expect("purge X");
    // Insert at the far position under a FRESH id. The auto-id surface is
    // used because the with-ids success path is FINDING F-CL-3 (deadlock,
    // owned by item 288); the auto assigner starts past the active max id,
    // so the fresh id is exactly `n`.
    let new_id = n as u32;
    e.add_vectors(&far, d).expect("insert at the far position");
    e.merge_shadow().expect("merge");

    // Found near B: the far vector's own query returns the new id at rank 1
    // with distance ~0 — nothing near B was disturbed.
    let r = e.exact_search(&far, 5).expect("exact at B");
    assert_eq!(
        r.hits[0].id, new_id,
        "the moved vector is found at its new position"
    );
    assert!(r.hits[0].distance.abs() < 1e-3, "distance ~0 at B");

    // Gone from A: X's id never answers, on any lane.
    for k in [5usize, 50] {
        let ra = e.exact_search(&xq, k).expect("exact at A");
        assert!(
            ra.hits.iter().all(|h| h.id != x as u32),
            "X's id must be gone from A (k={k})"
        );
        let rp = e.search(&xq, k).expect("pipeline at A");
        assert!(
            rp.hits.iter().all(|h| h.id != x as u32),
            "pipeline: X's id gone from A (k={k})"
        );
    }

    // The far position did not leak into cluster A's answers: the gap is
    // ~1e6 squared-distance units, so A's top hits stay local.
    let ra = e.exact_search(&xq, 5).expect("exact at A");
    for h in &ra.hits {
        assert!(
            h.distance < 100.0,
            "A's neighbors must be local (dist {} vs the 1e6-unit gap)",
            h.distance
        );
    }
}
