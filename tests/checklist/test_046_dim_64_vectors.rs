//! Checklist item 46 — 64-Dimensional Vectors (D=64).
//!
//! "Exact 256-byte alignment test."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=64 — exactly 16
//! AVX2 registers / 256 bytes. stress_suite covers dim 64 with
//! SELF-RETRIEVAL only — this item EXTENDS with the full probe plus the
//! all-lanes value battery. Status: IMPLEMENTED (extends, does not
//! duplicate).

use crate::px_common::*;

#[test]
fn dim_64_boundary_probe() {
    dim_boundary_probe(64, 128, 46001);
}

#[test]
fn dim_64_all_pairs_match_the_f64_reference() {
    let d = 64usize;
    let n = 8usize;
    let mut s = 46002u64;
    let vectors: Vec<f32> = (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            lcg(&mut s) * 2.0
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
                "dim 64: d2({i},{j}) = {d2} vs {ref_d}"
            );
        }
    }
}
