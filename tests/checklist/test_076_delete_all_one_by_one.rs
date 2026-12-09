//! Checklist item 76 — Delete All Elements One-by-One.
//!
//! "Insert 1,000 vectors, delete all 1,000, query index; verify 0 results."
//!
//! ADAPTATION to proxicord: deletion is the hard-purge tombstone surface
//! (`remove_vectors`), applied one id at a time (budget: n=200). Pinned:
//! intermediate states stay exact (only live ids answer, the delete counter
//! tracks every purge), and after the final purge EVERY query surface
//! returns 0 results — the tombstone flood at 100% is a clean empty answer,
//! not a stall and not a fabricated hit. (1,000 is out of the checklist
//! budget; 200 exercises the identical one-by-one contract.) Status:
//! ADAPTED.

use crate::cx34::*;

#[test]
fn item_076_delete_all_one_by_one_ends_empty() {
    let d = 16usize;
    let n = 200usize;
    let mut e = engine_build(n, d, 1076);
    let vectors = corpus(n, d, 1076);

    // Intermediate exactness: purge the first half one at a time; every
    // query between purges contains only live ids.
    for id in 0..(n / 2) as u32 {
        e.remove_vectors(&[id]).expect("one-by-one purge");
        if id % 20 == 0 {
            let q = vectors[(id as usize) * d..(id as usize + 1) * d].to_vec();
            let r = e.exact_search(&q, 10).expect("exact mid-flood");
            assert!(
                r.hits.iter().all(|h| h.id > id),
                "no purged id may resurface mid-flood (purged up to {id})"
            );
        }
    }

    // The honest delete counter: exactly n/2 purges so far.
    let snap = e.metrics();
    let deletes = snap
        .counters
        .iter()
        .find(|(name, _)| name == "vector_deletes")
        .map(|(_, v)| *v)
        .unwrap_or(0);
    assert_eq!(
        deletes,
        (n / 2) as u64,
        "each one-by-one purge must count once"
    );

    // Finish the flood: every remaining id.
    for id in (n / 2) as u32..n as u32 {
        e.remove_vectors(&[id]).expect("one-by-one purge");
    }

    // 0 results on every surface.
    for qi in [0usize, 50, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.search(&q, 10).expect("pipeline search after full flood");
        assert!(
            r.hits.is_empty(),
            "pipeline must answer empty at 100% purge (query {qi})"
        );
        let re = e
            .exact_search(&q, 10)
            .expect("exact search after full flood");
        assert!(
            re.hits.is_empty(),
            "exact must answer empty at 100% purge (query {qi})"
        );
    }
}
