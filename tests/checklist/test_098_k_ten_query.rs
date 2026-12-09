//! Checklist item 98 — K = 10 Query.
//!
//! "Standard top-10 check."
//!
//! Native mapping: K=10 is the house standard — recall@10 == 1.0 vs the f64
//! baseline over 25 sampled queries under the exact budget, answers
//! well-formed (sorted, unique, in-domain, finite), distance values
//! f64-faithful, and the facade lane agrees. Status: IMPLEMENTED.

use crate::cx34::*;

#[test]
fn item_098_k10_recall1_and_wellformed() {
    let d = 16usize;
    let n = 600usize;
    let vectors = corpus(n, d, 1098);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    for qi in (0..n).step_by(24) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_sorted_unique(&hits);
        assert_wellformed(&hits, 10, n);
        let truth = brute_f64(&vectors, d, &q, 10);
        let rec = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        assert_eq!(
            rec, 1.0,
            "top-10 must be exact under the exact budget (query {qi})"
        );
        // Distance fidelity for the whole answer.
        for (id, dist) in &hits {
            let ref_d = l2sq_f64(row(&vectors, d, *id as usize), &q);
            assert!(
                (*dist as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "distance {dist} vs f64 {ref_d} (id {id})"
            );
        }
    }
}

#[test]
fn item_098_k10_on_the_facade_lane() {
    let d = 16usize;
    let n = 300usize;
    let mut e = engine_build(n, d, 2098);
    let vectors = corpus(n, d, 2098);
    for qi in [0usize, 150, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let r = e.search(&q, 10).expect("facade K=10");
        assert_eq!(r.hits.len(), 10, "K=10 fills exactly 10");
        for w in r.hits.windows(2) {
            assert!(w[0].distance <= w[1].distance, "facade top-10 ascends");
        }
        assert_eq!(r.hits[0].id, qi as u32, "self rank 1");
    }
}
