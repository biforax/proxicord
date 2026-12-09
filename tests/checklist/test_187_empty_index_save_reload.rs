//! Checklist item 187 — Empty Index Save & Reload.
//!
//! ADAPTATION: N=0 is refused at BUILD time by name (`IndexError::
//! EmptyDataset`), and saving an engine that never built refuses with
//! "no index built" — so the N=0 artifact does not exist by design. Pin
//! both refusals, then the recovery half of the row: a normal build -> save
//! -> reload -> insert/merge -> query works.

use crate::common::{build_engine, synthetic};
use proxicord::api::ProxicordEngine;
use proxicord::engines::index::IvfIndex;

#[test]
fn item_187_empty_index_save_reload() {
    let dim = 16;
    let mut e = ProxicordEngine::new(crate::common::small_config(64, dim));

    // N=0 build: clean refusal, by name.
    let err = IvfIndex::build(
        &[],
        dim,
        &crate::common::small_config(0, dim),
        proxicord::engines::config::RerankPrecision::F32,
    )
    .map(|_| ())
    .expect_err("N=0 build must refuse");
    assert!(
        matches!(err, proxicord::engines::index::IndexError::EmptyDataset),
        "{err}"
    );

    let err2 = e
        .build(Vec::new(), dim)
        .expect_err("engine N=0 build must refuse");
    assert!(err2.contains("empty dataset"), "{err2}");

    // Saving an index-less engine: clean refusal, no partial file.
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx187.bin");
    let save_err = e
        .save_index(Some(path.to_str().unwrap()))
        .expect_err("no index built");
    assert!(save_err.contains("no index built"), "{save_err}");
    assert!(!path.exists(), "a failed save must not leave a file behind");

    // The recovery half: build -> save -> reload -> shadow-add + merge -> query.
    let e = build_engine(1000, dim, 187);
    e.save_index(Some(path.to_str().unwrap())).expect("save");
    let mut fresh = ProxicordEngine::new(crate::common::small_config(1000, dim));
    fresh
        .load_index(Some(path.to_str().unwrap()))
        .expect("reload");
    let extra = synthetic(100, dim, 12, 1188);
    fresh
        .add_vectors(&extra, dim)
        .expect("shadow add after reload");
    assert_eq!(fresh.shadow_len(), 100);
    fresh.merge_shadow().expect("merge after reload");
    assert_eq!(fresh.index_info().map(|i| i.n), Some(1100));
    let q = &extra[dim..2 * dim];
    let r = fresh.search(q, 5).expect("query after reload+merge");
    assert!(!r.hits.is_empty());
    crate::common::assert_hits_sorted_unique(&r.hits);
}
