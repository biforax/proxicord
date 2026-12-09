//! Checklist item 64 — Index Size Smaller Than K (N=5, K=50).
//!
//! "Verify exactly 5 results are returned without padding garbage."
//!
//! ADAPTATION: native mapping — the min(k, n) contract. N=5 builds (the
//! nlist auto-scale adapts), and K=50 on every surface (exact scan, exact-
//! budget pipeline, engine facade) returns EXACTLY 5 hits — the full id
//! domain 0..5, ascending distances, no padding, no fabricated ids.

use crate::cx34::*;

#[test]
fn item_064_n5_k50_returns_exactly_n() {
    let d = 16usize;
    let n = 5usize;
    let k = 50usize;
    let vectors = corpus(n, d, 1064);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = vectors[..d].to_vec();

    // Exact scan: exactly min(k, n) = 5 well-formed hits.
    let hits = index.exact_search(&q, k);
    assert_eq!(
        hits.len(),
        n,
        "K={k} on N={n} must return exactly {n} results"
    );
    assert_wellformed(&hits, n, n);
    let ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
    let mut sorted_ids = ids.clone();
    sorted_ids.sort_unstable();
    assert_eq!(
        sorted_ids,
        vec![0, 1, 2, 3, 4],
        "the answer must be the whole id domain, no padding"
    );

    // Exact-budget pipeline: the same contract.
    let hits = search_exact(&index, &engine, &budget, &q, k);
    assert_eq!(
        hits.len(),
        n,
        "pipeline K={k} on N={n} must return exactly {n} results"
    );
    assert_wellformed(&hits, n, n);

    // Engine facade (n=5 rides the exact bruteforce lane): same contract.
    let mut e = ProxicordEngine::new(engine_cfg(n, d));
    e.build(vectors.clone(), d).expect("build");
    let r = e.search(&q, k).expect("facade search");
    assert_eq!(
        r.hits.len(),
        n,
        "facade K={k} on N={n} must return exactly {n} results"
    );
    for w in r.hits.windows(2) {
        assert!(w[0].distance <= w[1].distance, "facade answer must ascend");
    }

    // Distances match the f64 reference for every returned row.
    for (id, dist) in index.exact_search(&q, k) {
        let ref_d = l2sq_f64(row(&vectors, d, id as usize), &q);
        assert!(
            (dist as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "distance {dist} vs f64 reference {ref_d} for id {id}"
        );
    }
}
