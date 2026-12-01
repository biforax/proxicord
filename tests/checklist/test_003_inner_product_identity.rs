//! Checklist item 3 — Inner Product Identity.
//!
//! "Verify dot product against an all-ones vector equals the sum of
//! elements."
//!
//! Adaptation to proxicord: inner product is not a first-class metric; only
//! squared L2 is computed. The identity is recovered through the L2
//! expansion d2(v, w) = |v|^2 + |w|^2 - 2*v.w, so for the all-ones query:
//! v.1 = (|v|^2 + d - d2(v, 1)) / 2 = sum(v). The pin: the engine's measured
//! d2(v, ones) must satisfy this identity for every probed row — a genuine
//! check of the engine's L2 algebra. Status: ADAPTED (IP derived from the
//! L2 the engine computes; no separate IP metric exists).

use crate::px_common::*;

#[test]
fn inner_product_via_all_ones_matches_element_sum() {
    let d = 64usize;
    let n = 128usize;
    let vectors = uniform(n, d, 3001, 2.0);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    let ones = vec![1.0f32; d];
    let ones_sq = d as f64; // |ones|^2 = d

    for i in 0..n {
        let v = row(&vectors, d, i);
        let d2 = index.rerank().dist(i as u32, &ones);
        assert!(d2.is_finite(), "d2(v, ones) must be finite");
        let v_sq: f64 = v.iter().map(|x| (*x as f64) * (*x as f64)).sum();
        let direct_sum: f64 = v.iter().map(|x| *x as f64).sum();
        // v.1 = (|v|^2 + |1|^2 - d2) / 2
        let ip = (v_sq + ones_sq - d2 as f64) / 2.0;
        let tol = 1e-3 * (1.0 + direct_sum.abs());
        assert!(
            (ip - direct_sum).abs() <= tol,
            "row {i}: derived IP {ip} vs sum {direct_sum} (d2 = {d2}) — \
             the engine's L2 must satisfy the dot-product identity"
        );
    }
}

#[test]
fn inner_product_identity_at_the_simd_boundary_dim() {
    // d = 8: the AVX2 register width — lane ordering must not corrupt the
    // expansion identity.
    let d = 8usize;
    let n = 64usize;
    let vectors = uniform(n, d, 3002, 3.0);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let ones = vec![1.0f32; d];
    for i in 0..n {
        let v = row(&vectors, d, i);
        let d2 = index.rerank().dist(i as u32, &ones);
        let v_sq: f64 = v.iter().map(|x| (*x as f64) * (*x as f64)).sum();
        let direct_sum: f64 = v.iter().map(|x| *x as f64).sum();
        let ip = (v_sq + d as f64 - d2 as f64) / 2.0;
        assert!(
            (ip - direct_sum).abs() <= 1e-3 * (1.0 + direct_sum.abs()),
            "row {i}: derived IP {ip} vs sum {direct_sum}"
        );
    }
}
