//! Checklist item 254 — Quantization Collapse Stress (Bimodal Data).
//!
//! REAL: extreme outliers in 2 dimensions ([1000.0, 0.001, ...] for 100
//| rows) against a dense small-value body — the PQ codebook stretch that
//| could collapse the small-mode resolution. Pinned: (a) the exact-budget
//| pipeline (every list probed + F32 rerank over the whole corpus) still
//| matches brute force EXACTLY — quantization collapse cannot corrupt a
//| full probe; (b) partial-budget recall is REPORTED (the observable
//| collapse magnitude) and bounded below (0.3 on this corpus); (c) no
//| NaN/Inf in any answer.

use crate::cx689::*;

#[test]
fn item_254_bimodal_quantization_collapse() {
    let dim = 16;
    let n_body = 1100;
    let n_out = 100;
    let n = n_body + n_out;

    let mut s = 2541u64 | 1;
    let mut vectors = Vec::with_capacity(n * dim);
    for _ in 0..n_body {
        for j in 0..dim {
            vectors.push(lcg(&mut s) * 0.5);
        }
    }
    for _ in 0..n_out {
        for j in 0..dim {
            vectors.push(if j < 2 {
                1000.0 + lcg(&mut s)
            } else {
                0.001 + lcg(&mut s) * 1e-4
            });
        }
    }

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (a) Exact-budget parity for body AND outlier queries.
    for &qi in &[0usize, n_body / 2, n_body, n - 1] {
        let q = vectors[qi * dim..(qi + 1) * dim].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        for (_, d) in &hits {
            assert!(d.is_finite(), "non-finite distance under bimodal data");
        }
        let truth = brute_f64(&vectors, dim, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "bimodal query {qi}: exact-budget diverged");
    }

    // (b) Partial-budget recall reported + bounded below.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let mut recalls = Vec::new();
    for qi in (0..n_body).step_by(110) {
        let q = vectors[qi * dim..(qi + 1) * dim].to_vec();
        let (hits, _stats) = engine
            .search(&index, &q, 10, &bal, ExecutionPath::Balanced)
            .expect("bimodal balanced search");
        let truth = brute_f64(&vectors, dim, &q, 10);
        recalls.push(recall_at(
            &hits,
            &truth.iter().map(|t| t.0).collect::<Vec<_>>(),
        ));
    }
    let min_r = recalls.iter().cloned().fold(1.0f64, f64::min);
    println!("item 254: partial-budget body recalls={recalls:?} (min {min_r})");
    assert!(
        min_r >= 0.3,
        "body recall collapsed to {min_r} under bimodal outliers"
    );
}
