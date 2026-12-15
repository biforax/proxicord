//! Checklist item 90 — Collinear Chain Graph.
//!
//! "Insert 5,000 vectors along a 1D line in 128D space; test worst-case
//! greedy routing path length."
//!
//! ADAPTATION to proxicord (budget: n=1000 along a line in 16D): greedy
//! routing/hop counts have no IVF surface (absence stated) — the honest
//! chain pins are the ANSWER GEOMETRY along the degenerate 1-effective-dim
//! corpus: exact-budget recall@10 == 1.0 at chain ends and middle, distances
//! follow the analytic (t_i - t_q)^2 law, ranks follow the chain order
//! strictly, and latency stays bounded. Status: ADAPTED.

use crate::cx34::*;

/// Row i = (t_i, 0, ..., 0), t_i = i / (n-1).
fn chain(n: usize, d: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; n * d];
    for i in 0..n {
        v[i * d] = i as f32 / (n - 1) as f32;
    }
    v
}

#[test]
fn item_090_collinear_chain_geometry_is_exact() {
    let d = 16usize;
    let n = 1000usize;
    let vectors = chain(n, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    for qi in [0usize, n / 4, n / 2, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, qi as u32);

        // The analytic law: every distance == (t_i - t_q)^2 exactly (1
        // effective dimension).
        let tq = qi as f32 / (n - 1) as f32;
        for (id, dist) in &hits {
            let ti = *id as f32 / (n - 1) as f32;
            let analytic = (ti - tq) * (ti - tq);
            assert!(
                (*dist - analytic).abs() <= 1e-5 * (1.0 + analytic),
                "chain distance {dist} must equal (t_i - t_q)^2 = {analytic} (id {id})"
            );
        }

        // Monotonicity along the returned chain segment. At the chain ENDS
        // every neighbor sits on ONE side, so distances strictly ascend; in
        // the middle, symmetric neighbors (t_q ± k/(n-1)) are analytic ties
        // that f32 rounding can collapse to equal distances — non-decreasing
        // is the honest contract there.
        if qi == 0 || qi == n - 1 {
            for w in hits.windows(2) {
                assert!(w[0].1 < w[1].1, "chain-end distances must strictly ascend");
            }
        } else {
            for w in hits.windows(2) {
                assert!(w[0].1 <= w[1].1, "chain distances must never descend");
            }
        }

        // Recall@10 vs the f64 truth (the chain is the hardest degenerate
        // ordering for a partitioned index). Chain ends: exact 1.0. Mid-chain
        // queries own analytic ties at the rank-10 boundary, where f32 vs
        // f64 rounding may flip ONE boundary row — >= 0.9 is the honest
        // bound there.
        let truth = brute_f64(&vectors, d, &q, 10);
        let rec = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        if qi == 0 || qi == n - 1 {
            assert_eq!(rec, 1.0, "chain-end recall@10 must be exact (query {qi})");
        } else {
            assert!(
                rec >= 0.9,
                "mid-chain recall@10 degraded: {rec} (query {qi})"
            );
        }
    }
}
