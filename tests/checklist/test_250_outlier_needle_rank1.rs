//! Checklist item 250 — Outlier Needle Test.
//!
//! REAL (bounded): 1500 vectors inside the unit sphere [-1, 1] plus ONE
//! vector at [1000, 1000, ...]; query the outlier vector — it must be rank
//| #1 (distance 0.0), with the exact-budget answer matching brute force.

use crate::cx689::*;

#[test]
fn item_250_outlier_needle_rank1() {
    let dim = 16;
    let n_body = 1500;
    let n = n_body + 1;
    let mut vectors = uniform(n_body, dim, 2501, 1.0);
    let outlier: Vec<f32> = vec![1000.0; dim];
    vectors.extend(outlier.iter().copied());
    let outlier_id = n_body as u32;

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());

    // Rank-1 pin (exact budget AND the shipped balanced lane).
    let budget = exact_budget(built, n);
    let hits = search_exact(&index, &engine, &budget, &outlier, 10);
    assert_eq!(hits[0].0, outlier_id, "the outlier must be its own rank 1");
    assert!(hits[0].1.abs() < 1e-3, "outlier self distance must be ~0");

    // Parity: top-10 == brute force (the needle distorts the PQ geometry —
    // the full probe + F32 rerank must still answer exactly).
    let truth = brute_f64(&vectors, dim, &outlier, 10);
    let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
    let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
    assert_eq!(got, want, "needle query diverged from brute force");

    // The engine's balanced lane also ranks the needle first.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let (bal_hits, _stats) = engine
        .search(&index, &outlier, 10, &bal, ExecutionPath::Balanced)
        .expect("balanced needle query");
    assert_eq!(
        bal_hits[0].0, outlier_id,
        "balanced-lane needle lost rank 1"
    );
}
