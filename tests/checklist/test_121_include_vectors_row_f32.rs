//! Checklist item 121 — Return Vectors Flag (include_vectors = true).
//!
//! "Verify returned vectors byte-for-byte match originally inserted
//! vectors."
//!
//! ADAPTATION: there is no include_vectors flag on Query — the engine's
/// vector-return surface is `row_f32_for_id` (the API facade's `row_f32`).
/// The item's contract is pinned ON SEARCH RESULTS: for every hit of a
/// top-10 answer, the returned row reconstructs BIT-EXACTLY the originally
/// inserted vector (F32 rerank store). Extends item 292 (whole-corpus
/// export pin) to the result-rows path. Status: ADAPTED (extends).
use crate::cx34::*;

#[test]
fn item_121_returned_hit_vectors_are_bit_exact() {
    let d = 16usize;
    let n = 300usize;
    let vectors = corpus(n, d, 1121);
    let mut e = engine_build(n, d, 1121);

    for qi in (0..n).step_by(30) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.exact_search(&q, 10).expect("exact search");
        assert_eq!(r.hits.len(), 10);
        for h in &r.hits {
            // "include_vectors" for this hit: byte-for-byte vs the insert.
            let returned = e
                .row_f32(h.id)
                .expect("the hit's vector must be returnable");
            let inserted = &vectors[h.id as usize * d..(h.id as usize + 1) * d];
            assert_eq!(
                returned, inserted,
                "hit {} must return its exact inserted vector (bit-for-bit)",
                h.id
            );
        }
    }
}

#[test]
fn item_121_fresh_ids_survive_a_shadow_merge() {
    // The include_vectors contract across the mutation surface: a
    // shadow-added row returns its exact bytes after merge too.
    let d = 16usize;
    let n = 100usize;
    let mut e = engine_build(n, d, 2121);
    let fresh = vec![3.25f32; d];
    // Auto-id add (the with-ids success path is FINDING F-CL-3, item 288):
    // the fresh row lands at id n.
    e.add_vectors(&fresh, d).expect("shadow add");
    e.merge_shadow().expect("merge");
    let returned = e
        .row_f32(n as u32)
        .expect("the merged row must be returnable");
    assert_eq!(returned, fresh, "the merged row returns its exact bytes");
    let r = e.search(&fresh, 1).expect("search");
    assert_eq!(r.hits[0].id, n as u32);
}
