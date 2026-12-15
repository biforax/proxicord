//! Checklist item 85 — Update Vector Position (Micro Shift).
//!
//! "Slightly perturb vector X and verify updated distance is returned."
//!
//! ADAPTATION to proxicord (no update): the same purge-old + insert-new-id
//! surface as item 84, with a MICRO perturbation (epsilon = 1e-2 per
//! coordinate, d2 shift = d * 1e-4). Pinned: the re-inserted row is rank 1
//! for the perturbed query at the analytically-exact distance (f32
//! precision at 1e-4 magnitudes is fine), the OLD id stays purged, and the
//! perturbed row's distance to its unperturbed self is exactly the epsilon
//! norm — the engine returns the UPDATED vector's geometry, not a stale
//! copy. Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_085_micro_shift_via_purge_and_fresh_id() {
    let d = 16usize;
    let n = 300usize;
    let x = 50usize;
    let mut e = engine_build(n, d, 1085);
    let vectors = corpus(n, d, 1085);
    let old = vectors[x * d..(x + 1) * d].to_vec();
    let eps = 1e-2f32;
    let mut shifted = old.clone();
    for c in shifted.iter_mut() {
        *c += eps;
    }
    // Analytic shift: d2(old, shifted) = d * eps^2.
    let expect_shift = (d as f32) * eps * eps;

    e.remove_vectors(&[x as u32]).expect("purge X");
    // The with-ids success path is FINDING F-CL-3 (deadlock, item 288) —
    // the honest insert rides the auto-id surface; the auto assigner starts
    // past the active max id, so the fresh id is exactly `n`.
    let new_id = n as u32;
    e.add_vectors(&shifted, d).expect("insert the shifted row");
    e.merge_shadow().expect("merge");

    // The perturbed query returns the UPDATED row at rank 1, and the
    // distance equals the analytic shift.
    let r = e
        .exact_search(&shifted, 3)
        .expect("exact at the shifted position");
    assert_eq!(
        r.hits[0].id, new_id,
        "the shifted row is rank 1 for its own query"
    );
    assert!(
        (r.hits[0].distance.abs()) < 1e-5,
        "self distance must be ~0, got {}",
        r.hits[0].distance
    );

    // The updated geometry is live: distance from the OLD query to the
    // updated row == the analytic shift (not a stale 0.0).
    let r2 = e
        .exact_search(&old, 5)
        .expect("exact from the old position");
    let hit = r2
        .hits
        .iter()
        .find(|h| h.id == new_id)
        .expect("the shifted row must answer");
    assert!(
        (hit.distance - expect_shift).abs() <= 1e-3 * (1.0 + expect_shift),
        "updated distance {} must equal the analytic shift {expect_shift}",
        hit.distance
    );
    assert!(
        r2.hits.iter().all(|h| h.id != x as u32),
        "the old id stays purged after the micro shift"
    );
}
