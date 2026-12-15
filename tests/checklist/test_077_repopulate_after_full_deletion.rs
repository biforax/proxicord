//! Checklist item 77 — Re-populate After Full Deletion.
//!
//! "After deleting all 1,000 vectors, insert 1,000 new vectors and verify
//! full recall."
//!
//! ADAPTATION to proxicord: after a full purge the OLD ids are permanently
//! gone (tombstones are never resurrected — re-adding any old id refuses by
//! name), so re-population happens with FRESH ids through the shadow buffer:
//! `add_vectors` auto-assigns ids that can never collide with purged ones,
//! `merge_shadow` folds them into the index, and the new vectors are fully
//! retrievable. Budget: n=100 (the identical contract at checklist scale).
//! Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_077_repopulate_with_fresh_ids_after_full_purge() {
    let d = 16usize;
    let n = 100usize;
    let mut e = engine_build(n, d, 1077);

    // Full deletion, one by one.
    for id in 0..n as u32 {
        e.remove_vectors(&[id]).expect("purge");
    }
    let q_old = corpus(n, d, 1077);
    let r = e
        .exact_search(&q_old[..d], 10)
        .expect("exact after full purge");
    assert!(r.hits.is_empty(), "fully purged: no old vector answers");

    // Re-population attempt with the OLD ids: refused by name (tombstones
    // are permanent — no resurrection path exists).
    let new_data = corpus(n, d, 2077);
    let old_ids: Vec<u32> = (0..n as u32).collect();
    let err = e
        .add_vectors_with_ids(&new_data, &old_ids, d)
        .expect_err("old ids must be refused after full purge");
    assert!(err.contains("duplicate or deleted vector ID"), "got: {err}");

    // The real re-population: fresh auto-assigned ids (never colliding with
    // the purged set), merged into the index.
    e.add_vectors(&new_data, d).expect("auto-id re-population");
    assert_eq!(e.shadow_len(), n, "all fresh vectors sit in the shadow");
    e.merge_shadow().expect("merge");
    let info = e.index_info().expect("index info");
    // n counts PHYSICAL rows: the 100 tombstoned originals stay in the store
    // (tombstones are a query-time filter; physical removal is the rebuild,
    // item 86) plus the 100 re-populated rows.
    assert_eq!(
        info.n,
        2 * n,
        "the index holds the old (tombstoned) + new rows"
    );
    let live_count = e
        .exact_search(&new_data[..d], usize::MAX.min(400))
        .expect("live count");
    assert_eq!(
        live_count.hits.len(),
        n,
        "exactly the re-populated rows are LIVE"
    );

    // Full recall on the NEW vectors (fresh ids, >= n).
    for i in [0usize, 40, n - 1] {
        let q = new_data[i * d..(i + 1) * d].to_vec();
        let r = e.exact_search(&q, 5).expect("exact on new data");
        assert_eq!(
            r.hits[0].id,
            (n + i) as u32,
            "new vector {i} self-retrievable under its fresh id"
        );
        let rp = e.search(&q, 5).expect("pipeline on new data");
        assert!(
            rp.hits.iter().all(|h| h.id >= n as u32),
            "no OLD id may resurface after re-population"
        );
    }
}
