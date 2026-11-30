//! Checklist item 53 — 1536-Dimensional Vectors (D=1536).
//!
//! "Standard OpenAI ada-002 / text-embedding-3-small size check."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=1536 (n=64; OPQ
//! disabled for a bounded build). Not in the stress suite's boundary list:
//! the full probe. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_1536_boundary_probe() {
    dim_boundary_probe(1536, 64, 53001);
}

#[test]
fn dim_1536_self_distance_is_exactly_zero() {
    let d = 1536usize;
    let n = 64usize;
    let vectors = corpus(n, d, 53002);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    for i in [0usize, n / 2, n - 1] {
        assert_eq!(
            index.rerank().dist(i as u32, row(&vectors, d, i)),
            0.0,
            "dim 1536: self distance must be exactly 0.0"
        );
    }
}
