//! Checklist item 208 — Unicode / Spaces in File Path.
//!
//! Save and load through a path with spaces, a rocket emoji and non-ASCII
//! text — the std filesystem layer handles UTF-16 on Windows; the engine
//! must round-trip the artifact intact and answer queries.

use crate::common::synthetic;
use proxicord::api::ProxicordEngine;

#[test]
fn item_208_unicode_path_save_load() {
    let n = 400;
    let dim = 16;
    let corpus = synthetic(n, dim, 50, 208);
    let mut e = ProxicordEngine::new(crate::common::small_config(n, dim));
    e.build(corpus.clone(), dim).expect("build");

    let dir = tempfile::tempdir().expect("tmp");
    let fancy = dir.path().join("my vector index 🚀");
    std::fs::create_dir_all(&fancy).expect("mkdir with spaces + emoji");
    let path = fancy.join("test idx №42.bin");
    e.save_index(Some(path.to_str().unwrap()))
        .expect("save through unicode path");

    let mut fresh = ProxicordEngine::new(crate::common::small_config(n, dim));
    fresh
        .load_index(Some(path.to_str().unwrap()))
        .expect("load through unicode path");
    assert_eq!(fresh.index_info().map(|i| i.n), Some(n));
    let q = &corpus[7 * dim..8 * dim];
    let before = e.search(q, 10).expect("search original");
    let after = fresh.search(q, 10).expect("search reloaded");
    assert_eq!(
        before.hits, after.hits,
        "unicode-path round trip must be lossless"
    );
}
