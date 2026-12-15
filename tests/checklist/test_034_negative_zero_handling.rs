//! Checklist item 34 — Negative Zero (-0.0) Handling.
//!
//! "Verify -0.0 produces identical hashes, norms, and distances as +0.0."
//!
//! Adaptation to proxicord: there are no exposed hashes; norms and
//! distances are the observable surfaces. In IEEE-754, (+0) - (-0) = +0
//! and (-0) - (+0) = +0, so every squared distance involving -0.0 equals
//! the +0.0 one bit-for-bit. The pins: (a) a corpus with -0.0 sprinkled in
//! zero coordinates produces distances BIT-IDENTICAL to the +0.0 twin
//! corpus, and self-distances are exactly 0.0; (b) within one index, the
//! +0-row and the -0-row are exact duplicates at distance 0.0 from each
//! other. Status: IMPLEMENTED (f32 arithmetic pinned through the engine).

use crate::px_common::*;

#[test]
fn negative_zero_distances_are_bit_identical_to_positive_zero() {
    let d = 16usize;
    let n = 64usize;
    let mut s = 34001u64;
    let base: Vec<f32> = (0..n * d)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = lcg(&mut s) * 2.0;
            // ~30% of coordinates become +0.0 exactly.
            if r.abs() < 0.3 {
                0.0
            } else {
                r
            }
        })
        .collect();
    // Twin corpus: every exact 0.0 becomes -0.0 (bit flip only).
    let twin: Vec<f32> = base
        .iter()
        .map(|x| if *x == 0.0 { -0.0f32 } else { *x })
        .collect();

    let cfg = fast_cfg(n, d);
    let index = build(&base, d, &cfg);
    let index_neg = build(&twin, d, &cfg);

    let mut s2 = 34002u64;
    for _ in 0..32 {
        s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s2 >> 33) as usize) % n;
        for probe_row in [0usize, n / 2] {
            let d2_pos = index.rerank().dist(probe_row as u32, row(&base, d, qi));
            let d2_neg = index_neg.rerank().dist(probe_row as u32, row(&twin, d, qi));
            assert_eq!(
                d2_pos, d2_neg,
                "-0.0 corpus must produce bit-identical distances to the +0.0 twin"
            );
        }
    }

    // Self distances in the -0.0 corpus are exactly +0.0 (never -0.0).
    for i in [0usize, n / 2, n - 1] {
        let d2 = index_neg.rerank().dist(i as u32, row(&twin, d, i));
        assert_eq!(d2, 0.0);
        assert!(
            !d2.is_sign_negative(),
            "a squared distance can never be -0.0"
        );
    }
}

#[test]
fn plus_zero_and_minus_zero_rows_are_exact_duplicates_in_one_index() {
    let d = 4usize;
    let mut vectors: Vec<f32> = Vec::new();
    vectors.extend_from_slice(&[0.0, 1.0, 0.0, 2.0]); // row 0 (+0)
    vectors.extend_from_slice(&[-0.0, 1.0, -0.0, 2.0]); // row 1 (-0 twin)
    vectors.extend_from_slice(&[1.0, 1.0, 1.0, 1.0]); // row 2 (distinct)
    let n = 3usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    // (+0 row) vs (-0 row): d2 must be exactly 0.0 in both directions.
    let d2_01 = index.rerank().dist(0, row(&vectors, d, 1));
    let d2_10 = index.rerank().dist(1, row(&vectors, d, 0));
    assert_eq!(d2_01, 0.0, "(+0)-vs-(-0) distance must be exactly 0.0");
    assert_eq!(d2_10, 0.0, "(-0)-vs-(+0) distance must be exactly 0.0");

    // The zero query sees: the distinct row first (d2 = 4), then the two
    // zero-twin rows tied at d2 = 5 (= 1^2 + 2^2), resolved by ascending id
    // on the exact surface. The tie order is unaffected by the sign of the
    // zero coordinates.
    let hits = index.exact_search(&[0.0, 0.0, 0.0, 0.0], n);
    assert_eq!(hits[0].0, 2, "the distinct row (d2 = 4) must be nearest");
    assert_eq!(hits[0].1, 4.0);
    assert_eq!(hits[1].0, 0, "the (+0) twin ties with the (-0) twin, by id");
    assert_eq!(hits[1].1, 5.0);
    assert_eq!(hits[2].0, 1, "the (-0) twin sits right after its (+0) twin");
    assert_eq!(hits[2].1, 5.0);
    // The (+0) and (-0) twins' distances to the zero query are bit-equal.
    assert_eq!(hits[1].1, hits[2].1);
}
