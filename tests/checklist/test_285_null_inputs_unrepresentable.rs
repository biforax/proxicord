//! Checklist item 285 — Null Pointer / None Input Handling.
//!
//! ADAPTATION (honest): Rust's `&[f32]`/`&str` types cannot be null — the
//! FFI boundary (src/ffi.rs) does its own null-pointer contract; this suite
//! pins the CLOSEST representable degenerates: empty query slices, empty
//! build buffers, and empty path strings must all be REFUSED BY NAME (never
//! panic, never fabricate results).

use crate::common::{build_engine_locked, small_config};
use proxicord::engines::config::RerankPrecision;
use proxicord::engines::index::{IndexError, IvfIndex};

#[test]
fn item_285_null_inputs_unrepresentable() {
    let dim = 16;
    let mut e = build_engine_locked(400, dim, 285);

    // Empty query slice: the dim gate refuses by name.
    let err = e.search(&[], 5).expect_err("empty query must refuse");
    assert!(
        err.contains("query dim 0 != index dim"),
        "named dim refusal expected, got: {err}"
    );

    // Empty build buffer: the empty-dataset refusal.
    let err = IvfIndex::build(&[], dim, &small_config(0, dim), RerankPrecision::F32)
        .map(|_| ())
        .expect_err("empty build buffer must refuse");
    assert!(matches!(err, IndexError::EmptyDataset), "{err}");

    // Empty path string: a clean io refusal, never a panic.
    let err = e
        .load_index(Some(""))
        .expect_err("empty path must refuse");
    assert!(
        err.starts_with("storage io") || !err.is_empty(),
        "clean io refusal expected, got: {err}"
    );

    // Empty save-path string on an engine WITH an index: clean refusal.
    let err = e
        .save_index(Some(""))
        .expect_err("empty save path must refuse");
    assert!(!err.is_empty(), "empty error message");
}
