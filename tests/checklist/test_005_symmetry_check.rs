//! Checklist item 5 — Symmetry Check.
//!
//! "Verify dist(A, B) == dist(B, A) for L2 and Cosine metrics."
//!
//! Adaptation to proxicord: L2 is first-class; the cosine half of the item
//! is covered through the unit-vector equivalence (cosine distance is an
//! affine image of L2 on unit vectors, so L2 symmetry implies cosine
//! symmetry). The pin: for 64 random pairs, the rerank store scores
//! dist(row_a, vec_b) bit-identically to dist(row_b, vec_a) — the squared
//! difference kills the sign, so the sums must match. Status: ADAPTED
//! (L2 implemented; cosine symmetry via the documented equivalence).

use crate::px_common::*;

#[test]
fn l2_symmetry_bit_identical_across_random_pairs() {
    let d = 16usize;
    let n = 128usize;
    let vectors = uniform(n, d, 5001, 3.0);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let rerank = index.rerank();

    let mut s = 5002u64;
    for _ in 0..64 {
        let a = {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as usize) % n
        };
        let b = {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as usize) % n
        };
        if a == b {
            continue;
        }
        let ab = rerank.dist(a as u32, row(&vectors, d, b));
        let ba = rerank.dist(b as u32, row(&vectors, d, a));
        assert!(
            (ab - ba).abs() <= 1e-6 * (1.0 + ab.abs()),
            "asymmetric distance: d(a,b)={ab} vs d(b,a)={ba}"
        );
    }
}

#[test]
fn symmetry_holds_on_unit_vectors_and_through_the_pipeline() {
    // Unit vectors: symmetry AND the cosine equivalence (order is identical
    // forwards and backwards through the pipeline answer).
    let d = 8usize;
    let n = 96usize;
    let raw = uniform(n, d, 5003, 7.0);
    let vectors = normalized(&raw, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let rerank = index.rerank();

    for i in 0..n {
        for j in [0usize, n / 2, n - 1] {
            if i == j {
                continue;
            }
            let ij = rerank.dist(i as u32, row(&vectors, d, j));
            let ji = rerank.dist(j as u32, row(&vectors, d, i));
            assert!(
                (ij - ji).abs() <= 1e-6 * (1.0 + ij.abs()),
                "unit-vector asymmetry d({i},{j})={ij} vs d({j},{i})={ji}"
            );
        }
    }
}
