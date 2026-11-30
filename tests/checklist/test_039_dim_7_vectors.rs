//! Checklist item 39 — 7-Dimensional Vectors (D=7).
//!
//! "Test tail-loop handling below 128-bit SSE register width."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=7 (two SSE lanes +
//! a 3-wide tail). EXTENDS the stress_suite pin (dim 7 self-retrieval
//! only): the full probe plus an exact-value battery over an
//! asymmetric-pattern corpus (distinct values per coordinate so a
//! tail-loop bug that drops or duplicates lanes shifts the value). Status:
//! IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_7_boundary_probe() {
    dim_boundary_probe(7, 256, 39001);
}

#[test]
fn dim_7_tail_values_are_exact() {
    let d = 7usize;
    let n = 16usize;
    let mut s = 39002u64;
    let vectors: Vec<f32> = (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            lcg(&mut s) * 4.0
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
                "dim 7: d2({i},{j}) = {d2} vs f64 reference {ref_d} — \
                 a dropped/duplicated tail lane would shift this value"
            );
        }
    }
}
