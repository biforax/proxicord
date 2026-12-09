//! Checklist item 99 — K = 100 Query.
//!
//! "Standard top-100 check."
//!
//! Native mapping: K=100 under the exact budget (n=1000, rerank_top = n so
//! the whole corpus rides the exact axis): recall@100 == 1.0 vs the f64
//! baseline over 10 queries, answers well-formed, and the deep answer
//! stays sorted + unique end to end. Status: IMPLEMENTED.

use crate::cx34::*;

#[test]
fn item_099_k100_recall1_and_wellformed() {
    let d = 16usize;
    let n = 1000usize;
    let vectors = corpus(n, d, 1099);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    for qi in (0..n).step_by(111) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 100);
        assert_eq!(hits.len(), 100, "K=100 fills exactly 100");
        assert_sorted_unique(&hits);
        assert_wellformed(&hits, 100, n);
        let truth = brute_f64(&vectors, d, &q, 100);
        let rec = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        assert_eq!(
            rec, 1.0,
            "top-100 must be exact under the exact budget (query {qi})"
        );
        // The deep answer's distances still ascend strictly to the f64
        // values (sampled fidelity at the boundary ranks).
        for (rank, (hit_id, dist)) in hits.iter().enumerate().take(100).skip(90) {
            let ref_d = l2sq_f64(row(&vectors, d, *hit_id as usize), &q);
            assert!(
                (*dist as f64 - ref_d).abs() <= 1e-3 * (1.0 + ref_d.abs()),
                "deep-rank distance {dist} vs f64 {ref_d}"
            );
        }
    }
}
