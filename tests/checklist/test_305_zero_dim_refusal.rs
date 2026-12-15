//! Checklist item 305 — Zero-Dimension Index Creation (D = 0).
//!
//! create_index(dim=0) analogs must refuse immediately, by name, at every
//! build entry — and a zero-dim QUERY against a real index is the same
//! named refusal (dim 0 != index dim).

use crate::common::{build_engine_locked, small_config, synthetic};
use proxicord::api::ProxicordEngine;
use proxicord::engines::config::RerankPrecision;
use proxicord::engines::index::{IndexError, IvfIndex};

#[test]
fn item_305_zero_dim_refusal() {
    let dim = 16;
    let data = synthetic(40, dim, 4, 305);

    // Direct build entry.
    let err = IvfIndex::build(&data, 0, &small_config(40, 16), RerankPrecision::F32)
        .map(|_| ())
        .expect_err("D=0 build must refuse");
    assert!(
        matches!(&err, IndexError::InvalidConfig(m) if m.contains("dim must be positive")),
        "named refusal expected, got: {err}"
    );

    // The ids build entry (same gate).
    let err = IvfIndex::build_with_ids(
        &data,
        0,
        &(0..40u32).collect::<Vec<_>>(),
        &small_config(40, 16),
        RerankPrecision::F32,
    )
    .map(|_| ())
    .expect_err("D=0 build_with_ids must refuse");
    assert!(
        err.to_string().contains("dim must be positive"),
        "got: {err}"
    );

    // Engine entry: refused, no index published.
    let mut e = ProxicordEngine::new(small_config(40, 16));
    let err = e
        .build(data.clone(), 0)
        .expect_err("engine D=0 build must refuse");
    assert!(err.contains("dim must be positive"), "got: {err}");
    assert!(!e.has_index(), "a refused build must not publish an index");

    // A zero-length (dim-0) QUERY against a real index: same gate, named.
    let e = build_engine_locked(40, dim, 305);
    let err = e.search(&[], 5).expect_err("empty query must refuse");
    assert!(err.contains("query dim 0 != index dim 16"), "got: {err}");
}
