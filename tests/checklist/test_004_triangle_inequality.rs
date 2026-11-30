//! Checklist item 4 — Triangle Inequality Check.
//!
//! "Verify dist(A, C) <= dist(A, B) + dist(B, C) across 1,000 random
//! triplets."
//!
//! Adaptation to proxicord: squared L2 is returned, so the inequality is
//! asserted on true L2 (sqrt of the engine's distance) with an epsilon for
//! f32 rounding. 1,000 triplets drawn deterministically over a corpus of
//! 128 rows; distances come from the exact rerank store (not an
//! approximation). Status: IMPLEMENTED (L2 is native and a metric).

use crate::px_common::*;

#[test]
fn triangle_inequality_holds_across_1000_triplets() {
    let d = 8usize;
    let n = 128usize;
    let vectors = uniform(n, d, 4001, 4.0);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let rerank = index.rerank();

    let mut s = 4002u64;
    let d2 = |a: usize, b: usize| rerank.dist(a as u32, row(&vectors, d, b));
    for t in 0..1000usize {
        let a = {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as usize) % n
        };
        let b = {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as usize) % n
        };
        let c = {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as usize) % n
        };
        let (ab, bc, ac) = (d2(a, b), d2(b, c), d2(a, c));
        assert!(
            ab.is_finite() && bc.is_finite() && ac.is_finite(),
            "triplet {t}: distances must be finite"
        );
        // True L2 satisfies the triangle inequality: |a-c| <= |a-b| + |b-c|.
        let (ab_l2, bc_l2, ac_l2) = (ab.sqrt(), bc.sqrt(), ac.sqrt());
        assert!(
            ac_l2 <= ab_l2 + bc_l2 + 1e-3,
            "triplet {t}: triangle inequality violated: d(a,c)={ac_l2} > \
             d(a,b)={ab_l2} + d(b,c)={bc_l2}"
        );
    }
}
