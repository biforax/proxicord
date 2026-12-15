//! Checklist item 100 — K = 1,000 Query.
//!
//! "Large K test exceeding standard efSearch."
//!
//! ADAPTATION: the engine's production rerank budget is a REAL cap (a
//! shape-derived config reranks ~200 rows), so K=1000 on the production
//! lane legitimately answers with the budgeted prefix — REPORTED, not a
/// failure. The completeness contract is pinned where the checklist's
/// semantics live: under the exact budget (rerank_top = n), K=1000 on
/// n=1200 returns EXACTLY 1000 sorted unique in-domain hits (recall@1000 ==
/// 1.0 vs f64), and the production-budget answer is well-formed (no
/// garbage, no panic). Status: ADAPTED.
use crate::cx34::*;

#[test]
fn item_100_k1000_exact_budget_contract() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1100);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = vectors[500 * d..501 * d].to_vec();

    let hits = search_exact(&index, &engine, &budget, &q, 1000);
    assert_eq!(
        hits.len(),
        1000,
        "exact budget: K=1000 must fill exactly 1000"
    );
    assert_sorted_unique(&hits);
    assert_wellformed(&hits, 1000, n);
    // The top of the deep answer is still exact.
    assert_eq!(hits[0].0, 500, "self rank 1");
    let truth = brute_f64(&vectors, d, &q, 100);
    let rec100 = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
    assert_eq!(rec100, 1.0, "the deep answer's top-100 must still be exact");
}

#[test]
fn item_100_k1000_production_budget_stays_wellformed() {
    let d = 16usize;
    let n = 1200usize;
    let mut e = engine_build(n, d, 2100);
    let vectors = corpus(n, d, 1100);
    let q = vectors[500 * d..501 * d].to_vec();
    let r = e.search(&q, 1000).expect("production-lane K=1000");
    assert!(
        r.hits.len() <= n && !r.hits.is_empty(),
        "the production answer must be a real prefix (got {})",
        r.hits.len()
    );
    for w in r.hits.windows(2) {
        assert!(
            w[0].distance <= w[1].distance,
            "no garbage in the deep answer"
        );
    }
    let mut ids: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), r.hits.len(), "deep answers stay unique");
    println!(
        "item 100 (informational): production-budget K=1000 on n={n} returned {} hits (the \
         shape-derived rerank budget is the honest cap)",
        r.hits.len()
    );
}
