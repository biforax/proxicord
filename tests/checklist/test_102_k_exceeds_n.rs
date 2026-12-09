//! Checklist item 102 — K > N Query.
//!
//! "Request K = 500 on an index with N = 120; verify 120 sorted results
//! returned."
//!
//! Native mapping: the min(k, n) contract at the checklist's exact numbers.
//! K=500 on N=120 returns all 120 — sorted, unique, the complete id domain,
//! and the ordering matches the f64 ground truth. Status: IMPLEMENTED.

use crate::cx34::*;

#[test]
fn item_102_k500_on_n120_returns_all_sorted() {
    let d = 16usize;
    let n = 120usize;
    let k = 500usize;
    let vectors = corpus(n, d, 1102);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = vectors[60 * d..61 * d].to_vec();

    // Pipeline lane: exactly 120.
    let hits = search_exact(&index, &engine, &budget, &q, k);
    assert_eq!(hits.len(), n, "K=500 on N=120 must return 120 results");
    assert_sorted_unique(&hits);
    let mut ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
    ids.sort_unstable();
    assert_eq!(
        ids,
        (0..n as u32).collect::<Vec<u32>>(),
        "the answer is the whole corpus"
    );

    // The ordering matches the f64 ground truth (whole-corpus ranking).
    let truth = brute_f64(&vectors, d, &q, n);
    let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
    let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
    assert_eq!(
        got, want,
        "the K>N ordering must equal the f64 full ranking"
    );

    // Facade lane (n=120 rides the exact lane): same contract.
    let mut e = ProxicordEngine::new(engine_cfg(n, d));
    e.build(vectors.clone(), d).expect("build");
    let r = e.search(&q, k).expect("facade K>N");
    assert_eq!(r.hits.len(), n);
    for w in r.hits.windows(2) {
        assert!(w[0].distance <= w[1].distance);
    }
}
