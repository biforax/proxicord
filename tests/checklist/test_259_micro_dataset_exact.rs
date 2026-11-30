//! Checklist item 259 — Micro-Dataset Scale-Down (N = 10, 50, 100, 500).
//!
//! REAL: at every micro size the index must be EXACT (micro indexes ride
//| the engine's <= 1000-row exact brute-force lane, and the IVF exact
//| budget covers the whole corpus). Pinned per size: (a) the engine search
//| returns exactly min(k, n) hits matching brute force (id sets); (b) the
//| IvfIndex exact-budget pipeline matches brute force; (c) per-query
//| latency REPORTED (the "slower than brute force" question — the engine
//| IS the brute force here, so overhead parity is structural).

use crate::cx689::*;

#[test]
fn item_259_micro_dataset_exact() {
    let dim = 16;
    for &n in &[10usize, 50, 100, 500] {
        let vectors = corpus(n, dim, 2590 + n as u64);
        let cfg = fast_cfg(n, dim);
        let index = build(&vectors, dim, &cfg);
        let built = nlist_built(&index, dim);
        let engine = RetrievalEngine::new(cfg.pipeline.clone());
        let budget = exact_budget(built, n);
        let k = 10.min(n);

        // (a) Engine-facade exactness (via a ProxicordEngine mirror).
        let mut e = ProxicordEngine::new(small_config(n, dim));
        e.build(vectors.clone(), dim).expect("micro build");
        let q = row(&vectors, dim, n / 2).to_vec();
        let r = e.search(&q, k).expect("micro search");
        assert_eq!(r.hits.len(), k);
        let truth = brute_f64(&vectors, dim, &q, k);
        let got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "n={n}: engine answer diverged from brute force");

        // (b) IVF exact-budget parity.
        let hits = search_exact(&index, &engine, &budget, &q, k);
        let got2: Vec<u32> = hits.iter().map(|h| h.0).collect();
        assert_eq!(got2, want, "n={n}: exact-budget diverged");

        // (c) Latency report.
        let t0 = std::time::Instant::now();
        for i in 0..50 {
            let qq = row(&vectors, dim, i % n).to_vec();
            let _ = e.search(&qq, k).expect("micro battery");
        }
        let per_q = t0.elapsed().as_secs_f64() * 1000.0 / 50.0;
        println!("item 259: n={n} per-query={per_q:.3}ms");
    }
}
