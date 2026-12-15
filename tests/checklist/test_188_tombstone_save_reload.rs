//! Checklist item 188 — Dirty Index Save & Reload (With Tombstones).
//!
//! The write path's real tombstone story: hard-purged ids are persisted in
//! the checksummed `<path>.tomb` sidecar and honored on load — deleted ids
//! remain deleted after reload and never resurface in search or exact
//! search (the sidecar is only written when non-empty).

use crate::common::{build_engine, synthetic};
use proxicord::api::ProxicordEngine;
use std::collections::HashSet;

#[test]
fn item_188_tombstone_save_reload() {
    let n = 1000;
    let dim = 16;
    let corpus = synthetic(n, dim, 125, 188);
    let mut e = ProxicordEngine::new(crate::common::small_config(n, dim));
    e.build(corpus.clone(), dim).expect("build");

    // Delete 30% (ids 0..300).
    let deleted: Vec<u32> = (0..300u32).collect();
    e.remove_vectors(&deleted).expect("purge 30%");

    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx188.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    // The tombstone sidecar exists and is non-empty.
    let tomb = dir.path().join("idx188.bin.tomb");
    assert!(tomb.exists(), "a dirty save must persist the .tomb sidecar");
    assert!(
        std::fs::metadata(&tomb).unwrap().len() > 20,
        "tomb sidecar must carry the deleted-id set"
    );
    // A clean save writes NO sidecar.
    let clean_path = dir.path().join("idx188_clean.bin");
    let clean = build_engine(1000, dim, 1188);
    clean
        .save_index(Some(clean_path.to_str().unwrap()))
        .expect("save clean");
    assert!(
        !clean_path.with_extension("bin.tomb").exists()
            && !dir.path().join("idx188_clean.bin.tomb").exists(),
        "a clean save must not write a tomb sidecar"
    );

    // Reload: deleted ids remain deleted — never resurface.
    let mut e2 = ProxicordEngine::new(crate::common::small_config(n, dim));
    e2.load_index(Some(path.to_str().unwrap())).expect("reload");
    let deleted_set: HashSet<u32> = deleted.into_iter().collect();
    for i in [0usize, 1, 150, 299, 400, 999] {
        let q = &corpus[i * dim..(i + 1) * dim];
        let r = e2.search(q, 50).expect("search after reload");
        assert!(
            !r.hits.iter().any(|h| deleted_set.contains(&h.id)),
            "purged id resurfaced after reload (query {i})"
        );
        let re = e2.exact_search(q, 50).expect("exact after reload");
        assert!(
            !re.hits.iter().any(|h| deleted_set.contains(&h.id)),
            "purged id resurfaced in exact search after reload (query {i})"
        );
    }
    // A deleted vector's own query: its exact nearest neighbor is itself, so
    // the top hit must now be a LIVE id.
    let dq = &corpus[5 * dim..6 * dim];
    let r = e2
        .exact_search(dq, 1)
        .expect("exact self-query on deleted row");
    assert_eq!(r.hits.len(), 1);
    assert!(
        !deleted_set.contains(&r.hits[0].id),
        "self-query on a purged row returned a purged id"
    );
}
