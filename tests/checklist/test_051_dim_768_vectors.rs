//! Checklist item 51 — 768-Dimensional Vectors (D=768).
//!
//! "Standard BERT/mpnet embedding size check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=768 (n=64 keeps the
//! build bounded). Not in the stress suite's boundary list: the full
//! probe. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_768_boundary_probe() {
    dim_boundary_probe(768, 64, 51001);
}

#[test]
fn dim_768_self_distance_is_exactly_zero() {
    let d = 768usize;
    let n = 64usize;
    let vectors = corpus(n, d, 51002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    for i in [0usize, n / 2, n - 1] {
        assert_eq!(
            index.rerank().dist(i as u32, row(&vectors, d, i)),
            0.0,
            "dim 768: self distance must be exactly 0.0"
        );
    }
}
