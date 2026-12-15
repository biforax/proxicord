//! Checklist item 276 — Graph Reachability Audit.
//!
//! N/A (no graph/BFS entry point) + the honest IVF invariant: REACHABILITY
//| THROUGH THE LISTS — with every list probed and the whole corpus
//| reranked, EVERY live row must be reachable: k = n on the exact budget
//| returns exactly the full id domain (no unreachable row exists). Pinned
//| on a pipeline engine (n = 1200, over the brute-force lane threshold).

use crate::cx689::*;

#[test]
fn item_276_full_reachability() {
    let dim = 16;
    let n = 1200;
    let vectors = corpus(n, dim, 276);
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // A probe query at the centroid mean (any query works: every list is
    // probed, the whole corpus reranked).
    let q = vec![40.0f32; dim]; // inside the cluster band
    let hits = search_exact(&index, &engine, &budget, &q, n);
    assert_eq!(hits.len(), n, "k=n must return the whole corpus");
    let mut got: Vec<u32> = hits.iter().map(|h| h.0).collect();
    let mut want: Vec<u32> = (0..n as u32).collect();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(
        got, want,
        "REACHABILITY HOLE: some rows are unreachable \
        through the probed lists"
    );
    for w in hits.windows(2) {
        assert!(w[0].1 <= w[1].1, "the full answer must stay sorted");
    }
}
