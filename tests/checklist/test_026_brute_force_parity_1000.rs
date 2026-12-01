//! Checklist item 26 — Brute-Force Parity (1,000 Vectors).
//!
//! "Verify 100% recall@100 against exact flat scan on 1,000 random
//! vectors."
//!
//! Adaptation to proxicord: n=1000 (the small-dataset brute-force
//! threshold), k=100 < n. Under an exact budget (every list probed, the
//! whole corpus reranked) the pipeline must reproduce the exact scan's
//! top-100 id SET 10/10 queries, and hold recall >= 0.99 vs the external
//! f64 brute force. Status: IMPLEMENTED.

use crate::px_common::*;

#[test]
fn recall_at_100_on_1000_rows_matches_the_exact_scan() {
    let d = 16usize;
    let n = 1000usize;
    let k = 100usize;
    let vectors = corpus(n, d, 26001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let mut s = 26002u64;
    for rep in 0..10 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s >> 33) as usize) % n;
        let q = row(&vectors, d, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, k);
        assert_wellformed(&hits, k, n);

        let bf = index.exact_search(&q, k);
        let got: std::collections::HashSet<u32> = hits.iter().map(|h| h.0).collect();
        let want: std::collections::HashSet<u32> = bf.iter().map(|h| h.0).collect();
        assert_eq!(
            got, want,
            "rep {rep}: exact-budget pipeline must reproduce the exact scan's top-100"
        );

        let truth = brute_f64(&vectors, d, &q, k);
        let r = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        assert!(
            r >= 0.99,
            "rep {rep}: recall@100 vs external f64 brute force must be >= 0.99, got {r}"
        );
    }
}
