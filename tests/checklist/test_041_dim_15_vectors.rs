//! Checklist item 41 — 15-Dimensional Vectors (D=15).
//!
//! "Exact 512-bit AVX-512 register width minus one."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=15 (three AVX2
//! registers + a 7-wide tail; AVX-512 minus one). Not in the stress
//! suite's boundary list: the full probe runs here (build, self-retrieval,
//! parity, f64 fidelity) plus an all-pairs exact-value battery. Status:
//! IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_15_boundary_probe() {
    dim_boundary_probe(15, 128, 41001);
}

#[test]
fn dim_15_tail_values_are_exact() {
    let d = 15usize;
    let n = 12usize;
    let mut s = 41002u64;
    let vectors: Vec<f32> = (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            lcg(&mut s) * 3.0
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
                "dim 15: d2({i},{j}) = {d2} vs {ref_d}"
            );
        }
    }
}
