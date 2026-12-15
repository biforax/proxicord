//! Checklist item 58 — Dimension Mismatch on Insert (Too Short).
//!
//! "Pass D-1 vector and verify clean error without buffer over-read."
//!
//! Adaptation to proxicord: the engine takes a flat row-major buffer
//! against a declared dim, so "a D-1 vector" is a buffer of n*(D-1) floats
//! handed to `IvfIndex::build` with dim D. The build-time validator must
//! refuse it BY NAME ("buffer length ... is not divisible by dim ...")
//! before any training reads the bytes — never an over-read, never a
//! panic. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn too_short_buffer_is_refused_by_name() {
    let d = 16usize;
    let n = 8usize;
    let vectors = corpus(n, d - 1, 58001); // n rows of D-1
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
fn too_short_buffer_at_boundary_dims_is_refused_cleanly() {
    for d in [8usize, 64, 129] {
        let n = 4usize;
        let vectors = vec![0.5f32; n * (d - 1)];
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
fn the_clean_counterpart_still_builds() {
    // The same corpus with the CORRECT total length builds and answers —
    // the refusal is about the declared geometry, not the values.
    let d = 8usize;
    let n = 8usize;
    let vectors = corpus(n, d, 58002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let hits = index.exact_search(row(&vectors, d, 0), 1);
    assert_eq!(hits[0].0, 0);
    assert_eq!(hits[0].1, 0.0);
}
