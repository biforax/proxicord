//! Checklist item 251 — Reverse Outlier Needle Test.
//!
//! REAL (bounded): 1500 vectors at [1000, 1000, ...] and ONE vector at the
//! origin; query [0, 0, ...] — the single origin row must be rank #1,
//! with exact-budget parity against brute force.

use crate::cx689::*;

#[test]
fn item_251_reverse_outlier_needle() {
    let dim = 16;
    let n_body = 1500;
    let n = n_body + 1;
    let mut vectors = vec![1000.0f32; n_body * dim];
    let origin = vec![0.0f32; dim];
    vectors.extend(origin.iter().copied());
    let needle_id = n_body as u32;

    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());

    let budget = exact_budget(built, n);
    let hits = search_exact(&index, &engine, &budget, &origin, 10);
    assert_eq!(hits[0].0, needle_id, "the origin needle must be rank 1");
    assert!(hits[0].1.abs() < 1e-3, "needle self distance must be ~0");
    // Every other hit is a far body row (huge distances, finite).
    for (id, dist) in &hits[1..] {
        assert!(
            dist.is_finite() && *dist > 1e6,
            "body hit ({id}, {dist}) unexpected"
        );
    }

    let truth = brute_f64(&vectors, dim, &origin, 10);
    let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
    let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
    assert_eq!(got, want, "reverse needle diverged from brute force");

    // The balanced lane keeps the needle at rank 1 too.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let (bal_hits, _stats) = engine
        .search(&index, &origin, 10, &bal, ExecutionPath::Balanced)
        .expect("balanced needle query");
    assert_eq!(bal_hits[0].0, needle_id, "balanced-lane needle lost rank 1");
}
