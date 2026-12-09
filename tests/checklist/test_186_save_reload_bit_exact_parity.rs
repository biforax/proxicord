//! Checklist item 186 — Save and Reload Bit-Exact Parity.
//!
//! ADAPTATION: "SIFT1M" becomes the checklist's standard small corpus (the
//! suite budget forbids a 1M-vector fixture). Pins, on the REAL artifact
//! path:
//! 1. save -> load into a fresh engine -> identical hits (ids AND distances,
//!    F32 rerank store) for a query sweep;
//! 2. the determinism law: two builds of the same (data, config) serialize
//!    BYTE-IDENTICALLY — `to_bytes` writes the build_ms slot ZEROED (no
//!    wall-clock in hashed evidence, src/engines/index.rs);
//! 3. a loaded index reports build_ms() == 0.0 (the stored-zero law).

use crate::common::{small_config, synthetic};
use proxicord::api::ProxicordEngine;
use proxicord::engines::index::IvfIndex;

#[test]
fn item_186_save_reload_bit_exact_parity() {
    let n = 1200;
    let dim = 16;
    let corpus = synthetic(n, dim, 150, 186);

    // Engine-level save -> load -> identical search behavior.
    let mut e = ProxicordEngine::new(small_config(n, dim));
    e.build(corpus.clone(), dim).expect("build");
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx186.bin");
    e.save_index(Some(path.to_str().unwrap())).expect("save");

    let mut e2 = ProxicordEngine::new(small_config(n, dim));
    e2.load_index(Some(path.to_str().unwrap())).expect("load");
    assert_eq!(e2.index_info().map(|i| i.n), Some(n));

    for i in [0usize, 7, 313, 1199, 640] {
        let q = &corpus[i * dim..(i + 1) * dim];
        let before = e.search(q, 10).expect("search before");
        let after = e2.search(q, 10).expect("search after");
        assert_eq!(
            before.hits, after.hits,
            "query {i}: reload changed the hits"
        );
        crate::common::assert_hits_sorted_unique(&after.hits);
    }

    // Determinism law 1: two builds of the same input -> byte-identical
    // artifact bytes (build_ms written ZEROED).
    let cfg = small_config(n, dim);
    let b1 = IvfIndex::build(
        &corpus,
        dim,
        &cfg,
        proxicord::engines::config::RerankPrecision::F32,
    )
    .expect("build 1")
    .to_bytes();
    let b2 = IvfIndex::build(
        &corpus,
        dim,
        &cfg,
        proxicord::engines::config::RerankPrecision::F32,
    )
    .expect("build 2")
    .to_bytes();
    assert_eq!(b1.len(), b2.len(), "artifact length drifted between builds");
    assert!(
        b1 == b2,
        "two builds of the same (data, config) must serialize byte-identically \
         (the build_ms slot is stored ZEROED by the determinism law)"
    );

    // Determinism law 2: a loaded index carries the zeroed build_ms.
    let loaded = IvfIndex::from_bytes(&b1).expect("parse own bytes");
    assert_eq!(
        loaded.build_ms(),
        0.0,
        "the artifact carries NO wall-clock: a loaded index must report build_ms 0.0"
    );
}
