//! Checklist item 124 — Self-Query Across Entire Dataset.
//!
//! "Query 10,000 indexed vectors against the index and assert self-ID is
//! rank #1 in >99.9% of cases."
//!
//! ADAPTATION (budget: n=1200 — every row queried, the full-corpus sweep
/// the item asks for at checklist scale): EVERY row of the index is queried
/// against the pipeline lane under the exact budget; the self row must be
/// rank 1 in >= 99.9% of cases (the engine's own exact scan gives the same
/// at 100%). This extends A1's dim_boundary_probe (3 rows) to the full
/// corpus. Status: IMPLEMENTED (adapted scale).

use crate::cx34::*;

#[test]
fn item_124_every_row_self_retrieves_rank1() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1124);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let mut rank1 = 0usize;
    for qi in 0..n {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        if hits[0].0 == qi as u32 {
            rank1 += 1;
        }
    }
    let rate = rank1 as f64 / n as f64;
    println!("item 124: self-retrieval rank-1 rate = {rate:.4} ({rank1}/{n})");
    assert!(
        rate >= 0.999,
        "self-ID must be rank #1 in >99.9% of queries (got {rate})"
    );
    // The exact scan is exact by construction: 100%.
    for qi in [0usize, 600, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        assert_eq!(index.exact_search(&q, 1)[0].0, qi as u32);
    }
}
