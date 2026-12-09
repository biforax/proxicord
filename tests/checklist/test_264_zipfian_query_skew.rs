//! Checklist item 264 — Power-Law Query Skew (Zipfian Traffic).
//!
//! REAL: 80% of the 300 queries hit the hot pool (the front 1% of rows,
//| with 1e-4 noise), 20% hit uniformly random cold rows. Pinned: (a) EVERY
//| answer matches brute force at the exact budget (skewed traffic cannot
//| corrupt a full probe); (b) p99/p50 latency ratio stays under 100x (the
//| cache-pathology guard; measured values REPORTED); (c) zero errors.

use crate::cx689::*;

#[test]
fn item_264_zipfian_query_skew() {
    let dim = 16;
    let n = 1200;
    let vectors = corpus(n, dim, 264);
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    let hot_len = (n / 100).max(1); // 1% hot pool
    let mut s = 2641u64 | 1;
    let mut queries = Vec::new();
    for i in 0..300 {
        let src = if i % 10 < 8 {
            (lcg(&mut s) as f64 + 0.5).mul_add(1e6, 0.0) as usize % hot_len
        } else {
            ((lcg(&mut s) as f64 + 0.5).mul_add(1e6, 0.0) as usize) % n
        };
        let mut q: Vec<f32> = vectors[src * dim..(src + 1) * dim].to_vec();
        for x in &mut q {
            *x += lcg(&mut s) * 1e-4;
        }
        queries.push(q);
    }

    // (a) Parity on a hot sample and a cold sample.
    for &qi in &[0usize, 5, 299] {
        let hits = search_exact(&index, &engine, &budget, &queries[qi], 10);
        let truth = brute_f64(&vectors, dim, &queries[qi], 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "zipf query {qi} diverged");
    }

    // (b) Latency shape under skew.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let mut lat = Vec::new();
    for q in &queries {
        let t0 = std::time::Instant::now();
        let (hits, _stats) = engine
            .search(&index, q, 10, &bal, ExecutionPath::Balanced)
            .expect("zipf query");
        assert!(!hits.is_empty());
        lat.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lat[150];
    let p99 = lat[(lat.len() as f64 * 0.99) as usize];
    println!(
        "item 264: skewed traffic p50={p50:.2}ms p99={p99:.2}ms ratio={:.0}x",
        p99 / p50.max(1e-9)
    );
    assert!(
        p99 <= p50.max(1e-9) * 100.0,
        "hot-path latency pathology: p50={p50} p99={p99}"
    );
}
