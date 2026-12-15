//! Checklist item 286 — Misaligned Array Lengths in Batch Insert.
//!
//! 100 vectors with 99 ids (and the inverse) must be refused with strict
//! length-mismatch validation BEFORE the index mutates: a failed batched
//! build leaves no published index; a failed shadow batch leaves the
//! shadow untouched.

use crate::common::{build_engine_locked, synthetic};
use proxicord::api::ProxicordEngine;

#[test]
fn item_286_batch_length_mismatch() {
    let dim = 16;
    let n = 100;
    let data = synthetic(n, dim, 10, 286);

    // build_with_ids: 100 vectors, 99 ids -> refusal, NO index published.
    let mut e = ProxicordEngine::new(crate::common::small_config(n, dim));
    let ids: Vec<u32> = (0..99).collect();
    let err = e
        .build_with_ids(data.clone(), &ids, dim)
        .expect_err("99 ids for 100 vectors must refuse");
    assert!(
        err.contains("ID count must equal vector count") || err.contains("do not match"),
        "named length refusal expected, got: {err}"
    );
    assert!(
        !e.has_index(),
        "a failed batched build must not publish an index"
    );

    // The inverse: 99 vectors, 100 ids.
    let ids: Vec<u32> = (0..100).collect();
    let err = e
        .build_with_ids(data[..99 * dim].to_vec(), &ids, dim)
        .expect_err("100 ids for 99 vectors must refuse");
    assert!(!err.is_empty(), "empty error message");
    assert!(!e.has_index(), "still no index after the second refusal");

    // Shadow add: 100 vectors, 99 ids -> refusal, shadow untouched.
    let e = build_engine_locked(400, dim, 286);
    let before = e.shadow_len();
    let err = e
        .add_vectors_with_ids(&data, &(0..99).collect::<Vec<_>>(), dim)
        .expect_err("shadow length mismatch must refuse");
    assert!(
        err.contains("ids do not match") || err.contains("ids for"),
        "named shadow refusal expected, got: {err}"
    );
    assert_eq!(
        e.shadow_len(),
        before,
        "failed batch must not mutate the shadow"
    );

    // The honest batch still lands after the refusals. The auto-id add path
    // is the non-deadlocking control surface (the with-ids SUCCESS path is
    // the pinned F-CL-3 deadlock finding — see test_288/test_292); the ids
    // here are FRESH (the active index owns identity ids 0..399, and
    // duplicate/existing ids are refused — item 288's contract).
    e.add_vectors(&data, dim).expect("honest batch (auto ids)");
    assert_eq!(e.shadow_len(), before + 100);
}
