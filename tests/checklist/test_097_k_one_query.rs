//! Checklist item 97 — K = 1 Query.
//!
//! "Verify top-1 matches recall@1 baseline."
//!
//! Native mapping: K=1 on 25 sampled queries — the top hit must BE the
//! exact-scan top hit (recall@1 == 1.0 on the exact budget) with the f64
//! truth's distance, on both the pipeline and the facade surface. Status:
//! IMPLEMENTED.

use crate::cx34::*;

#[test]
fn item_097_k1_matches_the_exact_baseline() {
    let d = 16usize;
    let n = 600usize;
    let vectors = corpus(n, d, 1097);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    for qi in (0..n).step_by(24) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        // Pipeline K=1.
        let hits = search_exact(&index, &engine, &budget, &q, 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, qi as u32, "self must be top-1 (query row {qi})");
        // The engine's own exact scan agrees.
        let exact = index.exact_search(&q, 1);
        assert_eq!(exact[0].0, qi as u32);
        // The f64 truth agrees, and the distance is faithful.
        let truth = brute_f64(&vectors, d, &q, 1);
        assert_eq!(truth[0].0, qi as u32, "f64 baseline top-1 (query {qi})");
        assert!(
            (hits[0].1 as f64 - truth[0].1 as f64).abs() <= 1e-4,
            "top-1 distance {} vs f64 {}",
            hits[0].1,
            truth[0].1
        );
    }
}

#[test]
fn item_097_k1_on_the_facade_lane() {
    let d = 16usize;
    let n = 300usize;
    let mut e = engine_build(n, d, 2097);
    let vectors = corpus(n, d, 2097);
    for qi in [0usize, 120, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.search(&q, 1).expect("facade K=1");
        assert_eq!(r.hits.len(), 1);
        assert_eq!(r.hits[0].id, qi as u32, "facade top-1 must be the self row");
        assert!(r.hits[0].distance.abs() < 1e-3, "self distance ~0");
    }
}
