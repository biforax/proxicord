//! Checklist item 199 — Atomic Overwrite (save over an existing index).
//!
//! Overwriting an existing artifact must leave a loadable file (rename
//! replaces atomically — never a torn mixture), and must leave no
//! .tmp-<pid> residue behind.

use crate::common::{build_engine, synthetic};
use proxicord::api::ProxicordEngine;

#[test]
fn item_199_atomic_overwrite() {
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("idx199.bin");

    // Artifact A (n=400).
    let a = build_engine(400, 16, 1991);
    a.save_index(Some(path.to_str().unwrap())).expect("save A");
    let a_bytes = std::fs::read(&path).expect("read A");

    // Overwrite with artifact B (n=900, different corpus).
    let b = build_engine(900, 16, 1992);
    b.save_index(Some(path.to_str().unwrap()))
        .expect("save B over A");
    let b_bytes = std::fs::read(&path).expect("read B");

    // The file is exactly one of the two — never a torn mixture.
    assert_ne!(a_bytes, b_bytes, "overwrite must have replaced the bytes");
    let mut loader = ProxicordEngine::new(crate::common::small_config(900, 16));
    loader
        .load_index(Some(path.to_str().unwrap()))
        .expect("overwritten artifact loads");
    assert_eq!(
        loader.index_info().map(|i| i.n),
        Some(900),
        "the NEW artifact must be live"
    );
    let q = &synthetic(900, 16, 113, 1992)[16 * 5..16 * 6];
    let r = loader.search(q, 5).expect("search overwritten index");
    assert!(!r.hits.is_empty());

    // No tmp residue.
    let residue = std::fs::read_dir(&dir)
        .expect("list")
        .filter_map(|r| r.ok())
        .any(|r| r.file_name().to_string_lossy().contains(".tmp-"));
    assert!(!residue, "atomic overwrite must leave no tmp sibling");
}
