//! Checklist item 7 — Opposite Vectors (Cosine).
//!
//! "Query V and -V and verify cosine distance is 2.0 (similarity -1.0)."
//!
//! Adaptation to proxicord: cosine is not first-class. For UNIT vectors,
//! ||v-(-v)||^2 = 4 = 2 - 2*cos, so cos = -1.0 and cosine distance = 2.0.
//! The pin: the engine's measured d2(v, -v) is 4.0 within epsilon on unit
//! vectors, at the AVX2 boundary dim 8 and an odd tail dim 17. Status:
//! ADAPTED (normalized vectors + L2 equivalence, documented).

use crate::px_common::*;

fn opposite_d2(d: usize, seed: u64) {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(d);
    for _ in 0..d {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        v.push(lcg(&mut s) * 2.0);
    }
    // Normalize, then build the negation.
    let norm = (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>()).sqrt();
    for x in v.iter_mut() {
        *x = (*x as f64 / norm) as f32;
    }
    let neg: Vec<f32> = v.iter().map(|x| -x).collect();

    let vectors: Vec<f32> = [v.clone(), neg.clone()].concat();
    let cfg = fast_cfg(2, d);
    let index = build(&vectors, d, &cfg);
    let d2 = index.rerank().dist(0, &neg);
    assert!(
        (d2 - 4.0).abs() <= 1e-3,
        "dim {d}: d2(v, -v) = {d2}, must be 4.0 (cosine distance 2.0, similarity -1.0)"
    );
    let d2_self = index.rerank().dist(0, &v);
    assert_eq!(d2_self, 0.0, "dim {d}: self d2 must be 0.0");
}

#[test]
fn opposite_unit_vectors_at_avx2_width() {
    opposite_d2(8, 7001);
}

#[test]
fn opposite_unit_vectors_at_a_tail_dim() {
    opposite_d2(17, 7002);
}
