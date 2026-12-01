//! Checklist item 258 — 2M / 5M / 10M Scale-Up Step Test.
//!
//! N/A at suite budget (the 2M+ fixtures are hundreds of MB and minutes of
//| build — far over the bounded suite) + the honest bounded proxy: the
//| largest in-budget step (n = 4000, the suite's biggest build) is pinned
//| for correctness (exact-budget parity) and REPORTED for latency/QPS —
//| the logarithmic-degradation claim itself is un-measurable at this
//| scale and is NOT faked.

use crate::cx689::*;

#[test]
fn item_258_scale_up_bounded_proxy() {
    let dim = 16;
    let n = 4000;
    let vectors = corpus(n, dim, 258);
    let cfg = fast_cfg(n, dim);
    let t0 = std::time::Instant::now();
    let index = build(&vectors, dim, &cfg);
    let build_s = t0.elapsed().as_secs_f64();
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());

    // Correctness at the scale step: sampled exact-budget parity.
    let budget = exact_budget(built, n);
    for &qi in &[0usize, n / 2, n - 1] {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_self_rank1(&hits, qi as u32);
    }

    // Latency/QPS report over 1000 queries (the shipped balanced lane).
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let t1 = std::time::Instant::now();
    let mut lat = Vec::new();
    for i in 0..1000 {
        let q = row(&vectors, dim, (i * 17) % n).to_vec();
        let ts = std::time::Instant::now();
        let (hits, _stats) = engine
            .search(&index, &q, 10, &bal, ExecutionPath::Balanced)
            .expect("scale-step query");
        lat.push(ts.elapsed().as_secs_f64() * 1000.0);
        assert!(!hits.is_empty());
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let wall = t1.elapsed().as_secs_f64();
    println!(
        "item 258: n={n} build={build_s:.2}s; 1000 queries p50={:.2}ms p99={:.2}ms qps={:.0} \
         (reported — the 2M+ legs are N/A at suite budget)",
        lat[500],
        lat[(lat.len() as f64 * 0.99) as usize],
        1000.0 / wall
    );
    assert!(
        lat[(lat.len() as f64 * 0.99) as usize] < 100.0,
        "scale-step p99 pathological"
    );
}
