//! Checklist item 265 — Uniform Cold Query Traffic.
//!
//! REAL: 200 queries of completely UNSEEN random noise (seed disjoint from
//| the corpus seed — every query is cold). Pinned: (a) zero errors, all
//| answers well-formed; (b) sampled answers match brute force at the
//| exact budget; (c) worst-case p99 latency bounded (200 ms guard; the
//| measured p50/p99 REPORTED); (d) partial-budget recall on cold traffic
//| REPORTED and bounded below (0.1).

use crate::cx689::*;

#[test]
fn item_265_uniform_cold_traffic() {
    let dim = 16;
    let n = 1200;
    let vectors = corpus(n, dim, 265); // seed 265
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // Cold queries: seed 265999, fully disjoint generation.
    let mut s = 265_999u64 | 1;
    let cold: Vec<Vec<f32>> = (0..200)
        .map(|_| (0..dim).map(|_| lcg(&mut s) * 80.0).collect())
        .collect();

    // (b) Sampled exact parity.
    for qi in (0..200).step_by(37) {
        let hits = search_exact(&index, &engine, &budget, &cold[qi], 10);
        let truth = brute_f64(&vectors, dim, &cold[qi], 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "cold query {qi} diverged");
    }

    // (a)+(c) Latency shape + wellformedness.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let mut lat = Vec::new();
    let mut recalls = Vec::new();
    for (qi, q) in cold.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let (hits, _stats) = engine
            .search(&index, q, 10, &bal, ExecutionPath::Balanced)
            .expect("cold query");
        lat.push(t0.elapsed().as_secs_f64() * 1000.0);
        for w in hits.windows(2) {
            assert!(w[0].1 <= w[1].1);
        }
        if qi % 40 == 0 {
            let truth = brute_f64(&vectors, dim, q, 10);
            recalls.push(recall_at(
                &hits,
                &truth.iter().map(|t| t.0).collect::<Vec<_>>(),
            ));
        }
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lat[100];
    let p99 = lat[(lat.len() as f64 * 0.99) as usize];
    let avg_r = recalls.iter().sum::<f64>() / recalls.len() as f64;
    println!("item 265: cold p50={p50:.2}ms p99={p99:.2}ms recall(avg sampled)={avg_r:.3}");
    assert!(p99 < 200.0, "cold-query p99 pathological: {p99}ms");
    assert!(avg_r >= 0.1, "cold-traffic recall collapsed: {avg_r}");
}
