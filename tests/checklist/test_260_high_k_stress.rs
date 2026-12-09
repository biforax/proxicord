//! Checklist item 260 — High-K + High-efSearch Stress (K = 500).
//!
//! ADAPTED to IVF: there is no efSearch knob — the budget pair
//! (nprobe, rerank_top) IS the beam; the high-K stress is k = 500 under a
//| wide budget (nprobe = every list, rerank = the whole corpus). Pinned:
//| (a) the n=800 engine's exact small lane returns EXACTLY 500 hits,
//| sorted, unique, == brute-force top-500; (b) the pipeline engine (n =
//| 2000) at the exact budget returns exactly 500 hits == brute force; (c)
//| the answer is a PREFIX of a wider k answer (k=500 ⊆ k=800 as sets).

use crate::cx689::*;

#[test]
fn item_260_high_k_stress() {
    let dim = 16;

    // (a) The n=800 engine (bruteforce_small lane).
    let n1 = 800;
    let mut e1 = ProxicordEngine::new(small_config(n1, dim));
    e1.build(corpus(n1, dim, 2601), dim).expect("build 800");
    let q1 = vec![0.3f32; dim];
    let r = e1.search(&q1, 500).expect("k=500");
    assert_eq!(r.hits.len(), 500);
    assert_hits_sorted_unique(&r.hits);
    let truth = brute_f64(&corpus(n1, dim, 2601), dim, &q1, 500);
    let got: Vec<u32> = r.hits.iter().map(|h| h.id).collect();
    let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
    assert_eq!(
        got, want,
        "k=500 on the exact lane diverged from brute force"
    );

    // (b) The pipeline engine at n=2000 with the exact budget.
    let n2 = 2000;
    let vectors = corpus(n2, dim, 2602);
    let cfg = fast_cfg(n2, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let re = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n2);
    let q2 = row(&vectors, dim, 1234).to_vec();
    let hits = search_exact(&index, &re, &budget, &q2, 500);
    assert_eq!(hits.len(), 500, "the exact budget must fill k=500");
    for w in hits.windows(2) {
        assert!(w[0].1 <= w[1].1);
    }
    let truth2 = brute_f64(&vectors, dim, &q2, 500);
    let got2: Vec<u32> = hits.iter().map(|h| h.0).collect();
    let want2: Vec<u32> = truth2.iter().map(|t| t.0).collect();
    assert_eq!(
        got2, want2,
        "k=500 on the pipeline diverged from brute force"
    );

    // (c) Prefix property: the k=500 answer is inside the k=800 answer.
    let hits800 = search_exact(&index, &re, &budget, &q2, 800);
    let set500: std::collections::HashSet<u32> = got2.iter().copied().collect();
    let set800: std::collections::HashSet<u32> = hits800.iter().map(|h| h.0).collect();
    assert!(
        set500.is_subset(&set800),
        "the k=500 answer must be a subset of the k=800 answer"
    );
}
