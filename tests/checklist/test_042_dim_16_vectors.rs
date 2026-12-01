//! Checklist item 42 — 16-Dimensional Vectors (D=16).
//!
//! "Exact 512-bit AVX-512 register width boundary."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=16 — one full AVX2
//! double-register / half AVX-512 register, no tail. Not in the stress
//! suite's boundary list: the full probe plus an all-pairs exact-value
//! battery and the subdim geometry check (16 divides cleanly by the
//! shape-derived subquantizer width). Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_16_boundary_probe() {
    dim_boundary_probe(16, 256, 42001);
}

#[test]
fn dim_16_all_pairs_match_the_f64_reference() {
    let d = 16usize;
    let n = 12usize;
    let mut s = 42002u64;
    let vectors: Vec<f32> = (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            lcg(&mut s) * 5.0
        })
        .collect();
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    for i in 0..n {
        for j in 0..n {
            let d2 = index.rerank().dist(i as u32, row(&vectors, d, j));
            let ref_d = l2sq_f64(row(&vectors, d, i), row(&vectors, d, j));
            assert!(
                (d2 as f64 - ref_d).abs() <= 1e-5 * (1.0 + ref_d.abs()),
                "dim 16: d2({i},{j}) = {d2} vs {ref_d}"
            );
        }
    }
}
