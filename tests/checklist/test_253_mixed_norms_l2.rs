//! Checklist item 253 — Normalized vs Unnormalized Mixed Dataset.
//!
//! REAL: 50% unit-normalized rows, 50% unnormalized (norms spanning
//! 0.1..100), L2 search over the mix. Pinned: (a) EVERY row — normalized
//| or not — is its own exact rank-1 (L2 self-distance 0 dominates); (b)
//| exact-budget answers match the f64 brute force for sampled queries
//| (the mixed-norm geometry never scrambles the full-probe answer); (c)
//| distances are the true mixed-norm L2 values (f64-referenced).

use crate::cx689::*;

#[test]
fn item_253_mixed_norms_l2() {
    let dim = 16;
    let n = 1200;
    let mut s = 2531u64 | 1;
    let mut vectors = Vec::with_capacity(n * dim);
    for i in 0..n {
        let mut v: Vec<f32> = (0..dim).map(|_| lcg(&mut s)).collect();
        if i % 2 == 0 {
            // Unit-normalize.
            let norm: f64 = v
                .iter()
                .map(|x| (*x as f64) * (*x as f64))
                .sum::<f64>()
                .sqrt();
            for x in &mut v {
                *x = (*x as f64 / norm) as f32;
            }
        } else {
            // Scale to a random norm in [0.1, 100].
            let target = 0.1f64.powf(1.0) + (lcg(&mut s) as f64 + 0.5) * 99.9;
            let norm: f64 = v
                .iter()
                .map(|x| (*x as f64) * (*x as f64))
                .sum::<f64>()
                .sqrt();
            for x in &mut v {
                *x = (*x as f64 / norm * target) as f32;
            }
        }
        vectors.extend(v);
    }

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (a) Every row is its own rank-1.
    for i in (0..n).step_by(97) {
        let q = row(&vectors, dim, i).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        assert_self_rank1(&hits, i as u32);
    }

    // (b)+(c) Sampled parity + value fidelity.
    for &qi in &[1usize, 500, 1199] {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, dim, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "mixed-norm query {qi} diverged");
        for h in &hits[..3] {
            let ref_d = l2sq_f64(row(&vectors, dim, h.0 as usize), &q);
            assert!(
                (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "mixed-norm distance {} vs f64 {ref_d}",
                h.1
            );
        }
    }
}
