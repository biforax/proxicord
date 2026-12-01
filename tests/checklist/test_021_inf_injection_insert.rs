//! Checklist item 21 — Inf Injection on Insert.
//!
//! "Attempt to insert a vector containing Inf and verify rejection."
//!
//! Adaptation to proxicord: same surface as item 20 — the build-time
//! validator refuses +/-Inf with the named "vector batch contains
//! non-finite values" error. Pinned for +Inf, -Inf, and a mixed batch, at
//! several row positions. Status: IMPLEMENTED (the validator refuses;
//! observed and pinned).

use crate::px_common::*;

#[test]
fn plus_inf_in_any_row_is_refused_by_name() {
    let d = 16usize;
    let n = 64usize;
    let vectors = corpus(n, d, 21001);
    let cfg = fast_cfg(n, d);
    for row_i in [0usize, n / 2, n - 1] {
        let mut poisoned = vectors.clone();
        poisoned[row_i * d + 2] = f32::INFINITY;
        let err = match IvfIndex::build(&poisoned, d, &cfg, RerankPrecision::F32) {
            Err(e) => e,
            Ok(_) => panic!("row {row_i}: a +Inf row must be rejected at build time"),
        };
        assert!(
            err.to_string().contains("non-finite"),
            "row {row_i}: refusal must name the defect: {err}"
        );
    }
}

#[test]
fn minus_inf_and_mixed_batches_are_refused_by_name() {
    let d = 8usize;
    let n = 32usize;
    let vectors = corpus(n, d, 21002);
    let cfg = fast_cfg(n, d);

    // -Inf.
    let mut neg = vectors.clone();
    neg[(n / 2) * d] = f32::NEG_INFINITY;
    let err = match IvfIndex::build(&neg, d, &cfg, RerankPrecision::F32) {
        Err(e) => e,
        Ok(_) => panic!("a -Inf row must be rejected"),
    };
    assert!(err.to_string().contains("non-finite"), "got: {err}");

    // Mixed batch: one +Inf row, one -Inf row, one NaN row.
    let mut mixed = vectors.clone();
    mixed[0] = f32::INFINITY;
    mixed[n * d - 1] = f32::NEG_INFINITY;
    mixed[d] = f32::NAN;
    let err = match IvfIndex::build(&mixed, d, &cfg, RerankPrecision::F32) {
        Err(e) => e,
        Ok(_) => panic!("a mixed non-finite batch must be rejected"),
    };
    assert!(err.to_string().contains("non-finite"), "got: {err}");
}
