//! Checklist item 20 — NaN Injection on Insert.
//!
//! "Attempt to insert a vector containing NaN and verify rejection."
//!
//! Adaptation to proxicord: the engine builds from a flat Vec<f32> — the
//! "insert" is corpus data handed to `IvfIndex::build`. The build-time
//! validator refuses the whole batch fail-closed with a NAMED error
//! ("vector batch contains non-finite values") — matching the fail-closed
//! philosophy (a silent accept would poison k-means/PQ training). Pinned
//! with the NaN in the first, middle, and last row, and verified that the
//! refusal happens before any search surface exists. Status: IMPLEMENTED
//! (the validator refuses; observed and pinned).

use crate::px_common::*;

#[test]
fn nan_in_any_row_is_refused_by_name() {
    let d = 16usize;
    let n = 64usize;
    let vectors = corpus(n, d, 20001);
    let cfg = fast_cfg(n, d);

    for row_i in [0usize, n / 2, n - 1] {
        let mut poisoned = vectors.clone();
        poisoned[row_i * d + (row_i % d)] = f32::NAN;
        let err = match IvfIndex::build(&poisoned, d, &cfg, RerankPrecision::F32) {
            Err(e) => e,
            Ok(_) => panic!("row {row_i}: a NaN row must be rejected at build time"),
        };
        let msg = err.to_string();
        assert!(
            msg.contains("non-finite"),
            "row {row_i}: the refusal must NAME the non-finite defect, got: {msg}"
        );
    }
}

#[test]
fn nan_rejection_happens_before_training_side_effects() {
    // A NaN corpus must be refused as well at the minimal size, and a valid
    // corpus built afterwards is unaffected (the refusal is stateless —
    // nothing was trained on the poisoned bytes).
    //
    // NOTE (FINDING F-CL-1, see MANIFEST.md — belongs to the lifecycle
    // category's single-element range): a clean n=1 corpus with the
    // shape-derived config PANICS in src/utils/math.rs:181
    // ("assertion failed: n >= nlist") because `IvfIndex::build`'s nlist
    // auto-scale clamps at a minimum of 2 while n=1 cannot support two
    // lists. The n=2 corpus below is the smallest clean control; the n=1
    // panic is documented, repro'd, and owned by the lifecycle items.
    let d = 8usize;
    let cfg = fast_cfg(2, d);
    let mut poisoned = vec![1.0f32; 2 * d];
    poisoned[3] = f32::NAN;
    let err = match IvfIndex::build(&poisoned, d, &cfg, RerankPrecision::F32) {
        Err(e) => e,
        Ok(_) => panic!("a NaN corpus must be refused at build time"),
    };
    assert!(err.to_string().contains("non-finite"), "got: {err}");

    let ok_vectors = vec![1.5f32; 2 * d];
    let index = IvfIndex::build(&ok_vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("a clean corpus must build: {e}"));
    // The query here is a clean row (the poisoned bytes were never admitted
    // anywhere).
    let hits = index.exact_search(&ok_vectors[..d], 1);
    assert_eq!(hits[0].0, 0);
    assert_eq!(hits[0].1, 0.0);
}
