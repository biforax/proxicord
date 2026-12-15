//! Checklist item 70 — Duplicate ID Insertion (Reject Mode).
//!
//! "If strict mode exists, verify duplicate ID throws explicit error."
//!
//! Native mapping: the strict mode IS the only mode — every id-assigning
//! surface refuses duplicates with a NAMED error. This file pins the full
//! contract across the three id surfaces (build_with_ids, set_vector_ids,
//! the shadow buffer) plus the recovery property: after every refusal the
//! honest insert still lands (validated BEFORE mutation — the refusals leave
//! nothing half-written). Extends item 288 (which pinned the build + shadow
//! levels) with the set_vector_ids surface and the recovery contract.
//! Status: IMPLEMENTED (extends).

use crate::cx34::*;

#[test]
fn item_070_strict_reject_on_every_id_surface() {
    let d = 16usize;
    let n = 64usize;
    let vectors = corpus(n, d, 1070);

    // Surface 1: build_with_ids with a duplicated id.
    let mut ids: Vec<u32> = (0..n as u32).collect();
    ids[10] = 5; // duplicate with ids[5]
    let err = IvfIndex::build_with_ids(&vectors, d, &ids, &fast_cfg(n, d), RerankPrecision::F32)
        .map(|_| ())
        .expect_err("duplicate id at build must refuse");
    assert!(
        err.to_string().contains("unique"),
        "build refusal must NAME uniqueness, got: {err}"
    );

    // Surface 2: set_vector_ids on an existing index.
    let mut index = build(&vectors, d, &fast_cfg(n, d));
    let err = index
        .set_vector_ids(&ids)
        .map(|_| ())
        .expect_err("duplicate ids in set_vector_ids must refuse");
    assert!(
        err.to_string().contains("duplicate vector ID 5"),
        "set_vector_ids refusal must NAME the id, got: {err}"
    );
    // After the refusal the index still serves with its previous ids.
    let hits = index.exact_search(&vectors[..d], 1);
    assert_eq!(hits[0].0, 0, "the refused remap must not corrupt the index");

    // Surface 3: the shadow buffer — in-batch duplicate.
    let mut e = engine_build(n, d, 2070);
    let fresh = vec![7.5f32; 2 * d];
    let err = e
        .add_vectors_with_ids(&fresh, &[500, 500], d)
        .expect_err("in-batch duplicate must refuse");
    assert!(
        err.contains("duplicate or deleted vector ID 500"),
        "shadow refusal must NAME the id, got: {err}"
    );
    assert_eq!(
        e.shadow_len(),
        0,
        "the refusal must leave nothing half-written"
    );

    // Recovery: the honest insert lands right after every refusal — through
    // the auto-id surface (`add_vectors`), which carries no ids and returns
    // before the emit. NOTE: the WITH-ids honest path is FINDING F-CL-3
    // (api::add_vectors_with_ids reads shadow_len() under its own write
    // guard and deadlocks) — owned and pinned red by item 288; this item's
    // strict-reject contract lives entirely on the refusal legs, which
    // validate before mutation and return safely.
    e.add_vectors(&fresh, d)
        .expect("honest insert after refusals");
    assert_eq!(e.shadow_len(), 2, "the honest batch is intact");
    e.merge_shadow().expect("merge");
    let hits = e.search(&fresh[..d], 3).expect("search");
    assert_eq!(
        hits.hits[0].id, 64,
        "the honest row is live under its auto-assigned id"
    );
}
