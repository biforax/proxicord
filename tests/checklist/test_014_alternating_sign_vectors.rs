//! Checklist item 14 — Alternating Sign Vectors.
//!
//! "Test [+1, -1, +1, -1...] vs [-1, +1, -1, +1...] for SIMD lane alignment
//! bugs."
//!
//! Adaptation to proxicord: the exact squared distance between the two
//! alternating patterns is 4*d (every coordinate differs by 2). If a SIMD
//! reduction ever mixes lanes between the operands, the value collapses
//! toward 0 or d — the exact value is the discriminator. Pinned at the
//! AVX2 width (8), the AVX-512 width (16), and an odd tail (17). Status:
//! IMPLEMENTED (L2 native; the value check is the lane-alignment pin).

use crate::px_common::*;

fn alternating_pair_corpus(d: usize) -> Vec<f32> {
    let mut a = Vec::with_capacity(d);
    let mut b = Vec::with_capacity(d);
    for i in 0..d {
        if i % 2 == 0 {
            a.push(1.0);
            b.push(-1.0);
        } else {
            a.push(-1.0);
            b.push(1.0);
        }
    }
    [a, b].concat()
}

#[test]
fn alternating_sign_distance_is_exactly_4d() {
    for d in [8usize, 16, 17] {
        let vectors = alternating_pair_corpus(d);
        let cfg = fast_cfg(2, d);
        let index = build(&vectors, d, &cfg);
        let expect = 4.0f32 * d as f32;
        let d2 = index.rerank().dist(0, row(&vectors, d, 1));
        assert!(
            (d2 - expect).abs() <= 1e-4 * expect,
            "dim {d}: d2(+1,-1 pattern, -1,+1 pattern) = {d2}, must be {expect} — \
             a lane-mixing SIMD bug would collapse this value"
        );
        // Self distances are exactly 0 on both rows.
        assert_eq!(index.rerank().dist(0, row(&vectors, d, 0)), 0.0);
        assert_eq!(index.rerank().dist(1, row(&vectors, d, 1)), 0.0);
    }
}

#[test]
fn alternating_amplitude_family_ranks_exactly() {
    // A family of alternating patterns with growing amplitudes: distances
    // between members must match the external f64 reference and order
    // strictly by amplitude difference.
    let d = 8usize;
    let amps = [1.0f32, 2.0, 3.0, 5.0];
    let mut vectors: Vec<f32> = Vec::new();
    for amp in amps {
        for i in 0..d {
            let sign = if i % 2 == 0 { amp } else { -amp };
            vectors.push(sign);
        }
    }
    let n = amps.len();
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    for i in 0..n {
        for j in 0..n {
            let d2 = index.rerank().dist(i as u32, row(&vectors, d, j));
            let ref_d = l2sq_f64(row(&vectors, d, i), row(&vectors, d, j));
            assert!(
                (d2 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "alternating family d2({i},{j}) = {d2} vs reference {ref_d}"
            );
        }
    }
}
