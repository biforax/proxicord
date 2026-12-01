//! Checklist item 11 — Zero Vector Query (Cosine).
//!
//! "Query [0, 0, ..., 0] and verify graceful handling of 0/0 division (no
//! NaN/Inf)."
//!
//! Adaptation to proxicord: cosine is not first-class, and the 0/0 hazard
//! cannot arise — cosine needs normalized queries and the zero vector has
//! no direction; the engine computes L2, where d2(0, w) = |w|^2 is a plain
//! sum of squares and is always finite for finite data. The pin: the zero
//! query produces zero NaN/Inf distances, full-k answers, and exact parity
//! with the external brute force. Status: ADAPTED (0/0 division has no
//! analog in the engine's L2 math; the no-NaN/no-Inf property is pinned).

use crate::px_common::*;

#[test]
fn zero_query_has_no_nan_or_inf_and_matches_brute_force() {
    let d = 16usize;
    let n = 128usize;
    let vectors = uniform(n, d, 12001, 2.0);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let zero = vec![0.0f32; d];
    let hits = search_exact(&index, &engine, &budget, &zero, n);
    assert_eq!(hits.len(), n, "the full corpus must be answerable");
    for (id, dist) in &hits {
        assert!((*id as usize) < n);
        assert!(
            dist.is_finite(),
            "zero query must never produce NaN/Inf distances, got {dist}"
        );
    }
    for w in hits.windows(2) {
        assert!(w[0].1 <= w[1].1, "answer must ascend");
    }

    // Parity with the external f64 brute force for the top-20.
    let truth = brute_f64(&vectors, d, &zero, 20);
    let got_ids: Vec<u32> = hits.iter().take(20).map(|h| h.0).collect();
    let truth_ids: Vec<u32> = truth.iter().map(|t| t.0).collect();
    assert_eq!(
        got_ids, truth_ids,
        "zero query must match the external f64 brute force (ties by id)"
    );
}
