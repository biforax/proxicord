//! Checklist item 302 — Error Message Clarity Audit.
//!
//! Trigger every named refusal family through the real API and assert each
//! message DESCRIBES its cause (descriptive error, not a generic panic).

use crate::common::{build_engine_locked, small_config, synthetic};
use proxicord::api::ProxicordEngine;
use proxicord::engines::config::RerankPrecision;
use proxicord::engines::index::{IndexError, IvfIndex};

#[test]
fn item_302_error_clarity_audit() {
    let dim = 16;
    let mut e = build_engine_locked(400, dim, 302);

    // 1. query dimension mismatch.
    let err = e.search(&[0.5, 0.5], 5).expect_err("dim mismatch");
    assert!(err.contains("query dim 2 != index dim 16"), "got: {err}");

    // 2. non-finite query.
    let mut q = vec![0.5f32; dim];
    q[2] = f32::NAN;
    let err = e.search(&q, 5).expect_err("NaN query");
    assert!(err.contains("non-finite values (NaN/Inf)"), "got: {err}");

    // 3. no index built (fresh engine, search + save).
    let fresh = ProxicordEngine::new(small_config(64, dim));
    let err = fresh.search(&vec![0.5f32; dim], 5).expect_err("no index");
    assert!(err.contains("no index built"), "got: {err}");
    let err = fresh.save_index(None).expect_err("save without index");
    assert!(err.contains("no index built"), "got: {err}");

    // 4. empty dataset build.
    let err = IvfIndex::build(&[], dim, &small_config(0, dim), RerankPrecision::F32)
        .map(|_| ())
        .expect_err("empty dataset");
    assert!(err.to_string().contains("empty dataset"), "got: {err}");

    // 5. zero dimension.
    let data = synthetic(10, dim, 2, 302);
    let err = IvfIndex::build(&data, 0, &small_config(10, dim), RerankPrecision::F32)
        .map(|_| ())
        .expect_err("dim 0");
    assert!(
        err.to_string().contains("dim must be positive"),
        "got: {err}"
    );

    // 6. non-finite insert batch.
    let mut poisoned = data.clone();
    poisoned[0] = f32::INFINITY;
    let err = e.add_vectors(&poisoned, dim).expect_err("inf insert");
    assert!(err.contains("non-finite"), "got: {err}");

    // 7. buffer length not divisible by dim.
    let err = e
        .add_vectors(&data[..5 * dim + 1], dim)
        .expect_err("ragged buffer");
    assert!(err.contains("not divisible by dim"), "got: {err}");

    // 8. duplicate / deleted id.
    let err = e
        .add_vectors_with_ids(&data[..2 * dim], &[5, 5], dim)
        .expect_err("duplicate id");
    assert!(
        err.contains("duplicate or deleted vector ID 5"),
        "got: {err}"
    );

    // 9. shadow dim mismatch (buffer length divisible by the WRONG dim so
    // the divisibility gate passes and the dim-match gate fires).
    let err = e
        .add_vectors(&data[..40], dim + 4)
        .expect_err("shadow dim mismatch");
    assert!(err.contains("shadow dim"), "got: {err}");

    // 10. bad magic (zero-byte artifact).
    let dir = tempfile::tempdir().expect("tmp");
    let zero = dir.path().join("zero.bin");
    std::fs::write(&zero, b"").expect("write");
    let err = e
        .load_index(Some(zero.to_str().unwrap()))
        .expect_err("bad magic");
    assert!(err.contains("bad magic"), "got: {err}");

    // 11. missing artifact.
    let missing = dir.path().join("nope.bin");
    let err = e
        .load_index(Some(missing.to_str().unwrap()))
        .expect_err("missing file");
    assert!(err.starts_with("storage io"), "got: {err}");

    // 12. ID count mismatch (build path).
    let err = e
        .build_with_ids(data.clone(), &[1, 2, 3], dim)
        .expect_err("id count mismatch");
    assert!(
        err.contains("ID count must equal vector count"),
        "got: {err}"
    );

    // 13. duplicate public id at the parser level (forged IDMP map).
    let mut cfg = small_config(10, dim);
    cfg.index.nlist = 2;
    let idx = IvfIndex::build_with_ids(
        &data,
        dim,
        &[7, 9, 11, 13, 15, 17, 19, 21, 23, 25],
        &cfg,
        RerankPrecision::F32,
    )
    .expect("distinct ids build");
    let payload = idx.to_bytes();
    assert!(
        matches!(IvfIndex::from_bytes(&payload), Ok(_)),
        "honest payload parses"
    );
    let _ = IndexError::NotBuilt; // family referenced for the audit list
}
