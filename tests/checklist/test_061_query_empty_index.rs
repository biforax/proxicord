//! Checklist item 61 — Query Empty Index (N=0).
//!
//! "Query immediately after initialization; expect empty result set, no
//! segfault."
//!
//! ADAPTATION to proxicord (build-once IVF-PQ): there is no
//! initialize-then-accumulate index, so an N=0 index is UNREACHABLE through
//! the public constructors — `IvfIndex::build` on an empty corpus refuses
//! fail-closed with the NAMED `IndexError::EmptyDataset` (same for the
//! streaming build), and every search surface refuses by name before any
//! index exists ("no index built"). The reachable empty-answer path (a fully
//! hard-purged index) is pinned under items 76/127. Status: ADAPTED — the
//! empty-query contract is enforced as a named refusal, never a fabricated
//! empty set, and never a segfault.

use crate::cx34::*;

#[test]
fn item_061_empty_build_refused_by_name() {
    let d = 16usize;
    let cfg = fast_cfg(1, d);

    // Flat build on an empty corpus: the named fail-closed refusal.
    let err = IvfIndex::build(&[], d, &cfg, RerankPrecision::F32)
        .map(|_| ())
        .expect_err("an N=0 build must refuse");
    assert!(
        matches!(err, proxicord::engines::index::IndexError::EmptyDataset)
            && err.to_string().contains("empty dataset"),
        "the N=0 refusal must be the named EmptyDataset error, got: {err}"
    );

    // The streaming builder refuses the same way (same contract, second path).
    let err = IvfIndex::build_streaming_chunked(0, d, &cfg, RerankPrecision::F32, 64, &|_, _| {})
        .map(|_| ())
        .expect_err("an N=0 streaming build must refuse");
    assert!(
        err.to_string().contains("empty dataset"),
        "streaming N=0 refusal must be named, got: {err}"
    );
}

#[test]
fn item_061_search_surfaces_refuse_before_any_index() {
    let d = 16usize;
    // No build has ever run on this engine.
    let mut e = ProxicordEngine::new(engine_cfg(64, d));
    let q = vec![0.5f32; d];

    // The pipeline search surface: named refusal, no segfault.
    let err = e
        .search(&q, 10)
        .expect_err("search must refuse with no index");
    assert!(
        err.contains("no index built"),
        "search refusal must NAME the missing index, got: {err}"
    );

    // The exact surface: same contract.
    let err = e
        .exact_search(&q, 10)
        .expect_err("exact search must refuse with no index");
    assert!(
        err.contains("no index built"),
        "exact refusal must NAME the missing index, got: {err}"
    );

    // k=0 does not bypass the no-index gate (the k==0 short-circuit sits
    // behind the index lookup): the refusal is still named, still clean.
    let err = e.search(&q, 0).expect_err("k=0 with no index must refuse");
    assert!(
        err.contains("no index built"),
        "k=0 refusal must NAME the missing index, got: {err}"
    );

    // And after a real build the same engine answers normally — the refusal
    // left nothing poisoned.
    e.build(corpus(64, d, 61), d)
        .expect("late build must succeed");
    let hits = e.search(&q, 5).expect("search after late build");
    assert_eq!(hits.hits.len(), 5, "a built engine answers");
}
