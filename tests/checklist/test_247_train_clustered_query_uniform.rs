//! Checklist item 247 — Distribution Shift (Train on Gaussian, Query on
//! Uniform).
//!
//! ADAPTED: build on the clustered (Gaussian-ish) house corpus; query with
//! completely out-of-distribution UNIFORM noise over the same bounding
//! box. Pinned: (a) exact-budget (full probe) answers match brute force —
//! OOD queries can never corrupt an exhaustive scan; (b) partial-budget
//! recall on OOD queries is REPORTED and bounded below (0.05); (c) OOD
//! latency stays bounded (no pathological scan).

use crate::cx689::*;

#[test]
fn item_247_train_clustered_query_uniform() {
    let dim = 16;
    let n = 1200;
    let vectors = corpus(n, dim, 247); // 8 diagonal clusters
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());

    // Out-of-distribution queries: uniform noise over the corpus bounding
    // box (the clusters live at c*10 with c in 0..8).
    let mut s = 2471u64 | 1;
    let ood: Vec<Vec<f32>> = (0..40)
        .map(|_| (0..dim).map(|_| lcg(&mut s) * 90.0 - 5.0).collect())
        .collect();

    // (a) Full probe: exact parity.
    let budget = exact_budget(built, n);
    for (qi, q) in ood.iter().enumerate().take(12) {
        let hits = search_exact(&index, &engine, &budget, q, 10);
        let truth = brute_f64(&vectors, dim, q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "OOD query {qi}: exact-budget diverged");
    }

    // (b) Partial budget: recall reported + bounded below.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let t0 = std::time::Instant::now();
    let mut recalls = Vec::new();
    for q in &ood {
        let (hits, _stats) = engine
            .search(&index, q, 10, &bal, ExecutionPath::Balanced)
            .expect("OOD balanced search");
        let truth = brute_f64(&vectors, dim, q, 10);
        recalls.push(recall_at(
            &hits,
            &truth.iter().map(|t| t.0).collect::<Vec<_>>(),
        ));
    }
    let wall = t0.elapsed().as_secs_f64();
    let min_r = recalls.iter().cloned().fold(1.0f64, f64::min);
    let avg_r = recalls.iter().sum::<f64>() / recalls.len() as f64;
    println!("item 247: OOD recall avg={avg_r:.3} min={min_r:.3}; 40 queries in {wall:.2}s");
    assert!(min_r >= 0.05, "OOD partial recall collapsed to {min_r}");
    assert!(wall < 30.0, "OOD scan latency pathological ({wall}s)");
}
