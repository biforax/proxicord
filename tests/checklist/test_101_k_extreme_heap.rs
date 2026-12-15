//! Checklist item 101 — K = 10,000 Query.
//!
//! "Extreme K test to check result heap allocation and sorting speed."
//!
//! ADAPTATION: K=10000 > n on every checklist corpus — the engine's min(k,
//! n) contract caps the answer (no K-sized allocation happens: the result
//! heap is bounded by the pool, and `exact_search`'s keep = min(k, n)).
//! Pinned: K=10000 on the n=800 facade lane returns EXACTLY 800 sorted
//! unique in-domain hits (the whole corpus) within a hard time bound, and
//! on the n=1200 pipeline lane under the exact budget returns exactly n.
//! Status: ADAPTED (the K-sized allocation risk is structurally absent —
//! the cap is the pin).

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_101_k10000_capped_at_n_without_blowup() {
    let d = 16usize;
    let n = 800usize;
    let mut e = engine_build(n, d, 1101);
    let vectors = corpus(n, d, 1101);
    let q = vectors[40 * d..41 * d].to_vec();

    let t = Instant::now();
    let r = e.search(&q, 10_000).expect("extreme K must answer");
    let elapsed = t.elapsed();
    assert_eq!(
        r.hits.len(),
        n,
        "K=10000 on N=800 returns exactly the whole corpus"
    );
    assert_sorted_unique(
        &r.hits
            .iter()
            .map(|h| (h.id, h.distance))
            .collect::<Vec<_>>(),
    );
    for h in &r.hits {
        assert!(
            h.id < n as u32 && h.distance.is_finite(),
            "no garbage at extreme K"
        );
    }
    assert_eq!(r.hits[0].id, 40, "the self row is still rank 1");
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "extreme-K sorting must stay fast (took {elapsed:?})"
    );

    // Pipeline lane under the exact budget: the same cap at n=1200.
    let n2 = 1200usize;
    let vectors2 = corpus(n2, d, 2101);
    let cfg = fast_cfg(n2, d);
    let index = build(&vectors2, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n2);
    let hits = search_exact(
        &index,
        &engine,
        &budget,
        &vectors2[600 * d..601 * d],
        10_000,
    );
    assert_eq!(hits.len(), n2, "exact budget K=10000 caps at N");
    assert_sorted_unique(&hits);
}
