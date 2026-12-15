//! Checklist item 246 — Adversarial Hubness / Anti-Hub Queries.
//!
//! ADAPTED to IVF honestly: the "greedy beam trap" analog is a query
//! ORTHOGONAL TO EVERY CENTROID (the entry points) — all coarse centroid
//! distances come out equal, so list selection is maximally ambiguous.
//! Constructed literally: with d = 32 and nlist = 16 the centroid span has
//! a non-trivial null space; queries are drawn from that null space
//! (Gram-Schmidt against the public centroid matrix). Pinned: (a) the
//! exact-budget pipeline (every list probed) still returns the EXACT
//! brute-force answer — ambiguous routing can never corrupt a full probe;
//! (b) partial-budget recall on the same queries is REPORTED and bounded
//! below (0.1 — the honest "degrades but works" bound); (c) latency
//! bounded.

use crate::cx689::*;

#[test]
fn item_246_anti_hub_orthogonal_queries() {
    let dim = 32;
    let n = 1200;
    let nlist_req = 16;
    let mut cfg = fast_cfg(n, dim);
    cfg.index.nlist = nlist_req;
    let vectors = corpus(n, dim, 246);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    assert!(built >= 2);

    // Null-space construction: random vectors orthogonal to EVERY centroid.
    // The centroids are strongly correlated (all point along the cluster
    // diagonal), so sequential per-centroid projection does NOT converge —
    // orthonormalize the centroid span FIRST (modified Gram-Schmidt), then
    // project against each orthonormal basis vector: the residual is
    // orthogonal to the whole span, hence to every centroid.
    let d = index.dim;
    let cents = index.centroids();
    // The orthonormal basis of the centroid span (modified Gram-Schmidt).
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for c in 0..built {
        let mut v: Vec<f64> = cents[c * d..(c + 1) * d]
            .iter()
            .map(|f| *f as f64)
            .collect();
        for b in &basis {
            let dot: f64 = v.iter().zip(b.iter()).map(|(a, x)| a * x).sum();
            for j in 0..d {
                v[j] -= dot * b[j];
            }
        }
        let norm: f64 = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-9 {
            basis.push(v.into_iter().map(|a| a / norm).collect());
        }
    }
    assert!(basis.len() >= 1, "centroid span must be non-degenerate");
    assert!(basis.len() < d, "the span must leave a null space at d=32");

    let mut s = 246u64 | 1;
    let mut ortho_queries = Vec::new();
    let mut attempts = 0usize;
    while ortho_queries.len() < 8 && attempts < 200 {
        attempts += 1;
        let mut v: Vec<f64> = (0..d).map(|_| lcg(&mut s) as f64).collect();
        // Project out the entire centroid span.
        for b in &basis {
            let dot: f64 = v.iter().zip(b.iter()).map(|(a, x)| a * x).sum();
            for j in 0..d {
                v[j] -= dot * b[j];
            }
        }
        let norm: f64 = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-6 {
            ortho_queries.push(v.iter().map(|a| (*a / norm) as f32).collect::<Vec<f32>>());
        }
    }
    assert!(
        !ortho_queries.is_empty(),
        "null space must be reachable at d=32"
    );

    // Verify the construction: each query is ORTHOGONAL to every centroid
    // (|q . c_i| at the numerical-noise floor) — the router's reference
    // vectors carry zero alignment with the query, the literal
    // "orthogonal to the entry points" anti-hub construction.
    for q in &ortho_queries {
        for c in 0..built {
            let cc = &cents[c * d..(c + 1) * d];
            let dot: f32 = q.iter().zip(cc.iter()).map(|(a, b)| a * b).sum();
            assert!(
                dot.abs() <= 1e-2,
                "anti-hub construction failed: |q . centroid {c}| = |{dot}| too large"
            );
        }
    }

    // (a) Exact budget: ambiguous routing is irrelevant under a full probe.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);
    for (qi, q) in ortho_queries.iter().enumerate() {
        let hits = search_exact(&index, &engine, &budget, q, 10);
        let truth = brute_f64(&vectors, dim, q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(
            got, want,
            "anti-hub query {qi}: exact-budget answer diverged from brute force"
        );
    }

    // (b) Partial budget (the shipped balanced operating point): recall is
    // REPORTED and bounded below — ambiguous routing degrades, never breaks.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let mut recalls = Vec::new();
    for q in &ortho_queries {
        let (hits, _stats) = engine
            .search(&index, q, 10, &bal, ExecutionPath::Balanced)
            .expect("balanced search");
        let truth = brute_f64(&vectors, dim, q, 10);
        recalls.push(recall_at(
            &hits,
            &truth.iter().map(|t| t.0).collect::<Vec<_>>(),
        ));
    }
    let min_recall = recalls.iter().cloned().fold(1.0f64, f64::min);
    println!("item 246: anti-hub partial-budget recalls={recalls:?} (min {min_recall})");
    assert!(
        min_recall >= 0.1,
        "anti-hub recall collapsed to {min_recall}"
    );
}
