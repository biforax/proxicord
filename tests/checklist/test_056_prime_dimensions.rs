//! Checklist item 56 — Prime Number Dimensions (D=137, D=509, D=1021).
//!
//! "Force unaligned tail processing across multiple SIMD widths."
//!
//! Adaptation to proxicord: `IvfIndex::build` at each prime dim. A prime
//! dim forces the PQ subquantizer width down to 1 (the shape-derived
//! subdim search finds no divisor > 1), so every coordinate is its own
//! subquantizer AND every SIMD loop runs with a tail remainder — the
//! adversarial geometry the item asks for. The full probe runs per prime
//! (n=64 keeps each build bounded). Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn prime_dim_137_boundary_probe() {
    dim_boundary_probe(137, 64, 56001);
}

#[test]
fn prime_dim_509_boundary_probe() {
    dim_boundary_probe(509, 64, 56002);
}

#[test]
fn prime_dim_1021_boundary_probe() {
    dim_boundary_probe(1021, 64, 56003);
}

#[test]
fn prime_dims_force_the_single_subquantizer_geometry() {
    // The adversarial geometry the item forces, made explicit: a prime dim
    // has no divisor in [1, d/8], so the shape-derived geometry collapses
    // to ONE subquantizer (m = 1) covering the whole vector —
    // `quant.subdim` == d — and every SIMD loop still runs with a tail
    // remainder at that width. The tail-dominance check must hold at each
    // prime width regardless of the PQ geometry (the rerank store is raw
    // F32).
    for d in [137usize, 509, 1021] {
        let cfg = L2Config::from_shape(64, d);
        assert_eq!(
            cfg.quant.subdim, d,
            "dim {d}: a prime dim must resolve to one full-width subquantizer \
             (subdim == d, i.e. m == 1), got subdim {}",
            cfg.quant.subdim
        );
        let mut vectors: Vec<f32> = Vec::new();
        let mut a = vec![0.01f32; d];
        a[d - 1] = 0.0;
        let mut b = vec![0.01f32; d];
        b[d - 1] = 7.0;
        vectors.extend_from_slice(&a);
        vectors.extend_from_slice(&b);
        let index = build(&vectors, d, &cfg);
        let d2 = index.rerank().dist(0, row(&vectors, d, 1));
        assert!(
            (d2 - 49.0).abs() <= 1e-4,
            "prime dim {d}: last-lane-only difference d2 = {d2}, must be 49.0"
        );
    }
}
