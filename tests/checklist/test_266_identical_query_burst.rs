//! Checklist item 266 — Repeated Identical Query Burst.
//!
//! REAL: the EXACT same query 1000 times back-to-back (cache-warm path).
//| Pinned: (a) deterministic output — every one of the 1000 answers is
//| BIT-IDENTICAL (id order + distance bits); (b) zero errors; (c) p50/p99
//| REPORTED with a bounded p99 (200 ms guard).

use crate::cx689::*;

#[test]
fn item_266_identical_query_burst() {
    let dim = 16;
    let n = 1200;
    let vectors = corpus(n, dim, 266);
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    let q = row(&vectors, dim, 617).to_vec();
    let reference = search_exact(&index, &engine, &budget, &q, 10);
    let ref_bits: Vec<(u32, u32)> = reference.iter().map(|(id, d)| (*id, d.to_bits())).collect();

    let bal = cfg.path_budget(ExecutionPath::Balanced);
    let mut lat = Vec::new();
    for i in 0..1000 {
        let t0 = std::time::Instant::now();
        let (hits, _stats) = engine
            .search(&index, &q, 10, &bal, ExecutionPath::Balanced)
            .unwrap_or_else(|e| panic!("burst query {i} errored: {e}"));
        lat.push(t0.elapsed().as_secs_f64() * 1000.0);
        let bits: Vec<(u32, u32)> = hits.iter().map(|(id, d)| (*id, d.to_bits())).collect();
        assert_eq!(bits, ref_bits, "burst query {i}: answer NOT bit-identical");
    }
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "item 266: 1000 identical queries p50={:.2}ms p99={:.2}ms",
        lat[500],
        lat[(lat.len() as f64 * 0.99) as usize]
    );
    assert!(
        lat[(lat.len() as f64 * 0.99) as usize] < 200.0,
        "warm-path p99 pathological"
    );
}
