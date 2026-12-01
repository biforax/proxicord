//! Checklist item 108 — Result Ordering Verification.
//!
//! "Assert results[i].distance <= results[i+1].distance for every single
//! returned result list."
//!
//! Native mapping: the ascending-distance invariant across every surface
//! (exact scan, exact-budget pipeline, facade pipeline, facade exact) x the
//! K ladder {1, 5, 10, 100} x 15 queries — every single returned list is
//! checked pairwise. Status: IMPLEMENTED.

use crate::cx34::*;

fn assert_ascending(hits: &[(u32, f32)]) {
    for w in hits.windows(2) {
        assert!(
            w[0].1 <= w[1].1,
            "ordering violated: {} > {} (ids {} then {})",
            w[0].1,
            w[1].1,
            w[0].0,
            w[1].0
        );
    }
}

#[test]
fn item_108_every_answer_ascending_on_every_surface() {
    let d = 16usize;
    let n = 600usize;
    let vectors = corpus(n, d, 1108);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let mut facade = ProxicordEngine::new(engine_cfg(n, d));
    facade.build(vectors.clone(), d).expect("facade build");

    for qi in (0..n).step_by(40) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        for k in [1usize, 5, 10, 100] {
            // Exact scan.
            assert_ascending(&index.exact_search(&q, k));
            // Exact-budget pipeline.
            assert_ascending(&search_exact(&index, &engine, &budget, &q, k));
            // Facade pipeline + exact.
            let r = facade.search(&q, k).expect("facade");
            let as_tuples: Vec<(u32, f32)> =
                r.hits.iter().map(|h| (h.id, h.distance)).collect();
            assert_ascending(&as_tuples);
            let re = facade.exact_search(&q, k).expect("facade exact");
            let as_tuples: Vec<(u32, f32)> =
                re.hits.iter().map(|h| (h.id, h.distance)).collect();
            assert_ascending(&as_tuples);
        }
    }
}
