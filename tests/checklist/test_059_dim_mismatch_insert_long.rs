//! Checklist item 59 — Dimension Mismatch on Insert (Too Long).
//!
//! "Pass D+1 vector and verify clean error without buffer overflow."
//!
//! Adaptation to proxicord: a buffer of n*(D+1) floats handed to
//! `IvfIndex::build` with dim D must be refused BY NAME (the divisibility
//! validator) — never read past the intended rows, never panic. Status:
//! IMPLEMENTED.

use crate::px_common::*;

#[test]
fn too_long_buffer_is_refused_by_name() {
    let d = 16usize;
    let n = 8usize;
    let vectors = corpus(n, d + 1, 59001); // n rows of D+1
    let cfg = fast_cfg(n, d);
    let err = match IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32) {
        Err(e) => e,
        Ok(_) => panic!(
            "a {}-float buffer claiming dim {d} must be refused",
            vectors.len()
        ),
    };
    let msg = err.to_string();
    assert!(
        msg.contains("not divisible") || msg.contains("length"),
        "the refusal must NAME the buffer-length defect, got: {msg}"
    );
}

#[test]
fn too_long_buffer_at_boundary_dims_is_refused_cleanly() {
    for d in [7usize, 63, 1536] {
        let n = 4usize;
        let vectors = vec![0.5f32; n * (d + 1)];
        let cfg = fast_cfg(n, d);
        let result = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32);
        assert!(
            result.is_err(),
            "dim {d}: a {}-float buffer claiming dim {d} must be refused",
            vectors.len()
        );
        let err = match result {
            Err(e) => e,
            Ok(_) => unreachable!("the refusal was asserted above"),
        };
        assert!(
            err.to_string().contains("not divisible"),
            "dim {d}: refusal must name the divisibility defect, got: {err}"
        );
    }
}

#[test]
fn a_single_extra_float_is_refused() {
    // n*(D+1) is not divisible by D for any n — even ONE extra float in
    // the buffer must be refused, not silently folded into a row.
    let d = 8usize;
    let vectors = vec![1.0f32; d + 1];
    let cfg = fast_cfg(1, d);
    assert!(IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32).is_err());
}
