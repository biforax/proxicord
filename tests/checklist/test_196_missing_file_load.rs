//! Checklist item 196 — Non-Existent File Path on Load.
//!
//! A missing path must produce the clean io-wrapped error ("storage io: ...")
//! — never a panic, never a fabricated empty index.

use crate::common::build_engine;

#[test]
fn item_196_missing_file_load() {
    let mut e = build_engine(400, 16, 196);
    let dir = tempfile::tempdir().expect("tmp");
    let missing = dir.path().join("does_not_exist.bin");
    let err = e
        .load_index(Some(missing.to_str().unwrap()))
        .expect_err("missing file must refuse");
    assert!(
        err.starts_with("storage io"),
        "the load path must wrap the OS error, got: {err}"
    );
    // The engine is untouched.
    assert!(
        e.index_info().is_some(),
        "refused load must not clobber the engine"
    );
}
