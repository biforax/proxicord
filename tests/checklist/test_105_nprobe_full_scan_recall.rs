//! Checklist item 105 — efSearch = N (Full Graph Scan).
//!
//! "Set efSearch equal to dataset size; verify recall approaches 100.0%."
//!
//! ADAPTATION: the full-scan equivalent is probing EVERY list (nprobe =
//! nlist) with the full rerank budget — the engine's exact_budget. Pinned:
//! recall@10 == 1.0 on 20 queries over an n=1200 corpus (69 lists), and
//! the answer equals the engine's own exact scan set-for-set. Status:
//! IMPLEMENTED (adapted scale).

use crate::cx34::*;

#[test]
fn item_105_full_probe_recall_is_exact() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1105);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n); // nprobe = nlist, rerank = n

    for qi in (0..n).step_by(60) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        let truth = brute_f64(&vectors, d, &q, 10);
        assert_eq!(
            recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>()),
            1.0,
            "full-probe recall@10 must be 100% (query {qi})"
        );
        // Set equality with the engine's own exhaustive scan.
        let exact: Vec<u32> = index.exact_search(&q, 10).iter().map(|h| h.0).collect();
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        assert_eq!(
            got, exact,
            "full-probe answer == the exact scan (query {qi})"
        );
    }
}
