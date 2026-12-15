//! Checklist item 62 — Delete on Empty Index.
//!
//! "Delete arbitrary ID on N=0; expect graceful no-op or not-found status."
//!
//! ADAPTATION to proxicord: the delete surface is `remove_vectors` (hard
//! purge = tombstone insert), not a graph node deletion. On an engine with no
//! index the purge is a GRACEFUL NO-OP (Ok), the query surfaces refuse by
//! name ("no index built"), and — the important half — the pre-build purge
//! leaves NO poisoned state: `build` resets the tombstone set, so a later
//! build serves the purged id normally. Purging an out-of-range id on a
//! BUILT index is equally a silent no-op (tombstones are an id set, not a
//! row lookup). Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_062_purge_on_empty_engine_is_graceful_noop() {
    let d = 16usize;
    let mut e = ProxicordEngine::new(engine_cfg(64, d));

    // No index built: the purge is accepted (no-op) — no crash, no error.
    e.remove_vectors(&[42, 999_999])
        .expect("purge on empty engine is a no-op");

    // The query surfaces refuse by name while nothing is built.
    let q = vec![0.5f32; d];
    let err = e
        .search(&q, 10)
        .expect_err("search must refuse with no index");
    assert!(err.contains("no index built"), "got: {err}");

    // A build AFTER the purge succeeds — no poisoned state, no crash. The
    // pre-build purge's only trace is the counter; the fresh index serves
    // normally (self-retrieval on a corpus row works).
    e.build(corpus(64, d, 62), d)
        .expect("build after stray purges");
    let vectors = corpus(64, d, 62);
    let q42 = vectors[42 * d..43 * d].to_vec();
    let hits = e.search(&q42, 5).expect("search after build");
    assert_eq!(
        hits.hits[0].id, 42,
        "id 42 is live after the build (the stray purge left no poison)"
    );
}

#[test]
fn item_062_purge_of_unknown_id_on_built_index_is_noop() {
    let d = 16usize;
    let n = 128usize;
    let mut e = engine_build(n, d, 1062);

    // An id outside the index domain: the purge is ACCEPTED (tombstones are
    // an id SET, not a row lookup) and OBSERVED to count as a delete — the
    // pre-registration of a deletion, not a row removal. Pinned as observed;
    // the invariant that matters is that the INDEX is unaffected.
    e.remove_vectors(&[u32::MAX, 500_000])
        .expect("out-of-range purge accepted");
    let snap = e.metrics();
    let deletes = snap
        .counters
        .iter()
        .find(|(name, _)| name == "vector_deletes")
        .map(|(_, v)| *v)
        .unwrap_or(0);
    assert_eq!(
        deletes, 2,
        "each tombstone insert counts once (observed contract)"
    );

    // The index is untouched: full self-retrieval still works.
    let vectors = corpus(n, d, 1062);
    for i in [0usize, 63, n - 1] {
        let q = vectors[i * d..(i + 1) * d].to_vec();
        let hits = e.search(&q, 5).expect("search");
        assert_eq!(
            hits.hits[0].id, i as u32,
            "self-retrieval after a stray purge"
        );
    }
}
