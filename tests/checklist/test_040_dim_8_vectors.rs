//! Checklist item 40 — 8-Dimensional Vectors (D=8).
//!
//! "Exact 256-bit AVX2 register width boundary."
//!
//! Adaptation to proxicord: `IvfIndex::build` with dim=8 — one full AVX2
//! register per vector, no tail. EXTENDS the stress suite (dim 8 is not in
//! its boundary list at all): the full probe plus an exact-value battery
//! (all 16x16 pairs) and a full-corpus answer (k = n) with a value check.
//! Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn dim_8_boundary_probe() {
    dim_boundary_probe(8, 256, 40001);
}

#[test]
fn dim_8_all_pairs_match_the_f64_reference() {
    let d = 8usize;
    let n = 16usize;
    let mut s = 40002u64;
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
                "dim 8: d2({i},{j}) = {d2} vs {ref_d}"
            );
        }
    }
    // Full-corpus answer (k = n): the exact-scan contract, ascending.
    let q = row(&vectors, d, 0).to_vec();
    let bf = index.exact_search(&q, n);
    assert_eq!(bf.len(), n);
    assert_self_rank1(&bf, 0);
    for w in bf.windows(2) {
        assert!(w[0].1 <= w[1].1);
    }
}
