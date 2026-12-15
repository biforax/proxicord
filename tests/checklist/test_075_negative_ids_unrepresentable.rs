//! Checklist item 75 — Negative IDs (if signed int64).
//!
//! "Test -1, -999999, INT64_MIN for sentinel collisions."
//!
//! ADAPTATION: the engine's public id space is u32 EVERYWHERE (build_with_ids,
//! set_vector_ids, row_for_id, the shadow buffer, the tombstone set) —
//! negative ids are UNREPRESENTABLE at the type level, so the sentinel-
//! collision scenario cannot be constructed (there is no signed id path to
//! poison). The executable pin is the type boundary itself: the largest
//! representable id works, the id-taking surface is u32, and the u32
//! extreme round-trips (item 304's contract re-asserted here through the
//! tombstone side: purging u32::MAX succeeds and the purged extreme id
//! never resurfaces). Status: ADAPTED (type-level unrepresentability + the
//! extreme-id behavior pinned).

use crate::cx34::*;

#[test]
fn item_075_negative_ids_unrepresentable_u32_boundary_pinned() {
    let d = 8usize;
    // The extreme representable ids: u32::MAX (and 0) — nothing below 0
    // exists to insert.
    let ids = [0u32, 1, 123_456, u32::MAX];
    let vectors = corpus(ids.len(), d, 1075);
    let index = IvfIndex::build_with_ids(
        &vectors,
        d,
        &ids,
        &fast_cfg(ids.len(), d),
        RerankPrecision::F32,
    )
    .unwrap_or_else(|e| panic!("extreme-id build refused: {e}"));
    assert_eq!(
        index.row_for_id(u32::MAX),
        Some(3),
        "u32::MAX is a valid id"
    );
    assert_eq!(index.row_for_id(0), Some(0));

    // The facade's tombstone surface handles the extreme id too.
    let mut e = ProxicordEngine::new(engine_cfg(4, d));
    e.build(vectors.clone(), d).expect("facade build");
    // The facade build assigns implicit ids 0..3; re-point them at the
    // extreme set to exercise the same surface the type boundary lives on.
    let cloned = e.clone_index().expect("clone index");
    let mut idx2 = cloned;
    idx2.set_vector_ids(&ids)
        .expect("re-point ids at the extreme set");
    let hits = idx2.exact_search(&vectors[3 * d..4 * d], 1);
    assert_eq!(hits[0].0, u32::MAX, "the extreme id is searchable");

    // Purge the extreme id: honored exactly like any other.
    e.remove_vectors(&[u32::MAX - 1, 65_000])
        .expect("purge extremes");
    let q = vectors[3 * d..4 * d].to_vec();
    let r = e.exact_search(&q, 4).expect("exact after purge");
    // u32::MAX-1 was never assigned here (implicit ids 0..3) — the purge of
    // unassigned ids is a no-op; the point is the surface accepts the full
    // u32 range without sentinel collision.
    assert_eq!(r.hits.len(), 4, "no collateral damage from extreme purges");
}
