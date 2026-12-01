//! Checklist item 10 — Zero Vector Query (L2).
//!
//! "Query [0, 0, ..., 0] and verify valid nearest neighbors without NaNs."
//!
//! Adaptation to proxicord: L2 is native — a zero query is legal and the
//! nearest neighbors are exactly the minimum-norm rows. The pin: the zero
//! query returns finite, ascending distances whose top-1 is the external
//! minimum-norm row, with per-hit distances matching an external f64
//! reference. Status: IMPLEMENTED (L2 is native; no NaN is possible since
//! d2(0, w) = |w|^2 is a sum of squares).

use crate::px_common::*;

#[test]
fn zero_query_returns_minimum_norm_rows_without_nans() {
    let d = 16usize;
    let n = 256usize;
    // Varying norms (uniform scale) so the minimum-norm row is unique.
    let vectors = uniform(n, d, 11001, 3.0);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let zero = vec![0.0f32; d];
    let hits = search_exact(&index, &engine, &budget, &zero, 10);
    assert_wellformed(&hits, 10, n);

    // External ground truth: ascending squared norm, ties by id.
    let mut truth: Vec<(u32, f64)> = (0..n)
        .map(|i| {
            let norm_sq: f64 = row(&vectors, d, i)
                .iter()
                .map(|x| (*x as f64) * (*x as f64))
                .sum();
            (i as u32, norm_sq)
        })
        .collect();
    truth.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let truth_ids: Vec<u32> = truth.iter().take(10).map(|t| t.0).collect();
    let got_ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
    assert_eq!(
        got_ids, truth_ids,
        "zero query must return the minimum-norm rows in norm order"
    );
    for (h, t) in hits.iter().zip(truth.iter().take(10)) {
        assert!(
            (h.1 as f64 - t.1).abs() <= 1e-4 * (1.0 + t.1.abs()),
            "zero-query distance {} vs norm reference {}",
            h.1,
            t.1
        );
    }
}

#[test]
fn zero_query_at_boundary_dims_stays_finite() {
    for d in [1usize, 2, 3, 8, 16] {
        let n = 64usize;
        let vectors = corpus(n, d, 11002 + d as u64);
        let cfg = fast_cfg(n, d);
        let index = build(&vectors, d, &cfg);
        let engine = RetrievalEngine::new(cfg.pipeline.clone());
        let budget = exact_budget(nlist_built(&index, d), n);
        let zero = vec![0.0f32; d];
        let hits = search_exact(&index, &engine, &budget, &zero, 8);
        assert_wellformed(&hits, 8, n);
        // Every returned distance equals the row's squared norm (d2(0, w)).
        for (id, dist) in &hits {
            let norm_sq: f32 = row(&vectors, d, *id as usize)
                .iter()
                .map(|x| x * x)
                .sum();
            assert!(
                (dist - norm_sq).abs() <= 1e-3 * (1.0 + norm_sq.abs()),
                "dim {d}: zero-query distance {dist} vs squared norm {norm_sq}"
            );
        }
    }
}
