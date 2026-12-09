//! Checklist item 65 — Index Size Equals K (N=10, K=10).
//!
//! "Verify all 10 elements are returned."
//!
//! Native mapping: K=N is the min(k, n) boundary from the other side. Every
//! surface returns the complete id domain, ascending, distance-faithful, and
//! the answer set EQUALS the f64 brute-force top-10 (which is the whole
//! corpus).

use crate::cx34::*;

#[test]
fn item_065_n10_k10_returns_every_element() {
    let d = 16usize;
    let n = 10usize;
    let k = 10usize;
    let vectors = corpus(n, d, 1065);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = vectors[7 * d..8 * d].to_vec();

    // Exact scan: all 10, well-formed.
    let hits = index.exact_search(&q, k);
    assert_eq!(hits.len(), n, "K=N must return all N elements");
    assert_wellformed(&hits, n, n);
    let mut ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        (0..n as u32).collect::<Vec<u32>>(),
        "the answer IS the corpus"
    );

    // Exact-budget pipeline: identical set.
    let hits = search_exact(&index, &engine, &budget, &q, k);
    assert_eq!(hits.len(), n);
    let mut pipe_ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
    pipe_ids.sort_unstable();
    assert_eq!(pipe_ids, (0..n as u32).collect::<Vec<u32>>());

    // Distance fidelity against f64 for the full answer.
    for (id, dist) in index.exact_search(&q, k) {
        let ref_d = l2sq_f64(row(&vectors, d, id as usize), &q);
        assert!(
            (dist as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
            "distance {dist} vs f64 {ref_d} for id {id}"
        );
    }
}

#[test]
fn item_065_n_equals_k_over_three_queries() {
    let d = 16usize;
    let n = 10usize;
    let k = 10usize;
    let vectors = corpus(n, d, 2065);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    // Every query sees the whole corpus — the full-domain contract holds for
    // any query, not just a lucky one.
    for qi in [0usize, 4, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = index.exact_search(&q, k);
        assert_eq!(hits.len(), n, "query row {qi}: K=N must return all N");
        assert_wellformed(&hits, n, n);
        assert_eq!(hits[0].0, qi as u32, "self is rank 1");
        assert!(hits[0].1.abs() < 1e-3, "self distance ~0");
    }
}
