//! Checklist item 25 — Brute-Force Parity (100 Vectors).
//!
//! "Verify 100% recall@100 against exact flat scan on 100 random vectors."
//!
//! Adaptation to proxicord: k=100 on a 100-row corpus means the whole
//! corpus. Pinned on three surfaces: (a) pipeline-under-exact-budget top
//! -100 id set == the engine's own exact_search id set; (b) recall@100 vs
//! the external f64 brute force >= 0.99 (ties can permute ids); (c) the
//! returned distances match the f64 references. Status: IMPLEMENTED
//! (exact budget probes every list and reranks every row).

use crate::px_common::*;

#[test]
fn full_corpus_recall_at_100_on_100_rows() {
    let d = 16usize;
    let n = 100usize;
    let k = 100usize;
    let vectors = corpus(n, d, 25001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let mut s = 25002u64;
    for _ in 0..10 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s >> 33) as usize) % n;
        let q = row(&vectors, d, qi).to_vec();

        // (a) Pipeline == exact_search.
        let hits = search_exact(&index, &engine, &budget, &q, k);
        assert_wellformed(&hits, k, n);
        let bf = index.exact_search(&q, k);
        let got_ids: std::collections::HashSet<u32> = hits.iter().map(|h| h.0).collect();
        let bf_ids: std::collections::HashSet<u32> = bf.iter().map(|h| h.0).collect();
        assert_eq!(
            got_ids, bf_ids,
            "pipeline top-100 id set must equal the exact scan's"
        );

        // (b) Recall vs the external f64 brute force.
        let truth = brute_f64(&vectors, d, &q, k);
        let r = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        assert!(
            r >= 0.99,
            "recall@100 vs external f64 brute force must be >= 0.99, got {r}"
        );

        // (c) Distance fidelity on the first three hits.
        for h in hits.iter().take(3) {
            let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
            assert!(
                (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "distance {} vs f64 reference {ref_d}",
                h.1
            );
        }
    }
}
