//! Checklist item 234 — Vector Alignment Audit.
//!
//! ADAPTED (safe Rust cannot express arbitrary byte alignment: every
//! &[f32] slice is at least 4-byte aligned by construction; 32/64-byte
//! guarantees are an allocator-private detail). The executable audit pins
//! what the alignment question hunts — misaligned/overrun row access: (a)
//! row geometry tiles exactly at every dim class (odd dims included: the
//! worst stride cases); (b) the layout verifier passes; (c) a FULL-corpus
//! distance sweep at the nastiest dim classes (17, 31, 63 — strided tails
//! in every SIMD width) yields finite, non-negative distances for every
//! row; (d) raw-row round trips stay bit-exact.

use crate::cx689::*;

#[test]
fn item_234_alignment_audit() {
    for &dim in &[8usize, 17, 31, 63] {
        let n = 96;
        let index = ix_build(&corpus(n, dim, 234), dim, &fast_cfg(n, dim));
        let store = index.rerank();
        store
            .verify_layout()
            .unwrap_or_else(|e| panic!("dim {dim}: layout verify failed: {e}"));
        assert_eq!(
            store.row_bytes() * n,
            store.bytes(),
            "dim {dim}: row tiling broken"
        );
        let element = store.element_bytes();
        assert!(
            store.row_bytes() % element == 0,
            "dim {dim}: row stride {} not a multiple of the element size {element}",
            store.row_bytes()
        );
        let cv = corpus(n, dim, 234);
        let q = row(&cv, dim, 7).to_vec();
        for i in 0..(n as u32) {
            let d = store.dist(i, &q);
            assert!(
                d.is_finite() && d >= 0.0,
                "dim {dim} row {i}: distance {d} (misaligned/overrun signature)"
            );
            let got = store.row_f32(i);
            let want = &cv[i as usize * dim..(i as usize + 1) * dim];
            for (g, w) in got.iter().zip(want.iter()) {
                assert_eq!(g.to_bits(), w.to_bits(), "dim {dim} row {i}: byte drift");
            }
        }
    }
}
