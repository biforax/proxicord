//! Checklist item 267 — Negative Coordinate Heavy Datasets.
//!
//! REAL: corpus centered at [-50, -50, ...] (all-negative-dominant
//| coordinates). Pinned: (a) self rank 1 across sampled rows; (b)
//| exact-budget answers match the f64 brute force; (c) distances are the
//| true negative-space values (f64-referenced) and never NaN.

use crate::cx689::*;

#[test]
fn item_267_negative_coordinate_corpus() {
    let dim = 16;
    let n = 1200;
    let mut s = 2671u64 | 1;
    let vectors: Vec<f32> = (0..n * dim)
        .map(|_| -50.0 + lcg(&mut s) * 4.0) // [-54, -46): all-negative space
        .collect();

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    for i in (0..n).step_by(113) {
        let q = row(&vectors, dim, i).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        assert_self_rank1(&hits, i as u32);
        for (_, d) in &hits {
            assert!(d.is_finite(), "negative-space distance NaN/Inf");
        }
    }

    for &qi in &[0usize, n / 2, n - 1] {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, dim, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "negative-space query {qi} diverged");
        let ref_d = l2sq_f64(row(&vectors, dim, hits[0].0 as usize), &q);
        assert!(
            (hits[0].1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "distance {} vs f64 {ref_d}",
            hits[0].1
        );
    }
}
