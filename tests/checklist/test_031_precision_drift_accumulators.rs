//! Checklist item 31 — Precision Drift on Accumulators.
//!
//! "Compare float32 vs float64 distance accumulation on 1,536-dim vectors."
//!
//! Adaptation to proxicord: the engine's rerank distances are f32
//! accumulations over the F32 store. At d=1536 the drift between a naive
//! f32 sequential accumulator and an f64 reference is real but must stay
//! small relative to the magnitude, and must NOT scramble neighbor
//! ordering on well-separated data. The pins: (a) engine distance within
//! 5e-4 relative of BOTH the f64 reference and the naive f32 sequential
//! reference; (b) the engine's neighbor ORDER equals the f64 reference's
//! order. Status: IMPLEMENTED (f32 vs f64 accumulation compared through
//! the engine's own distance surface).

use crate::px_common::*;

#[test]
fn d1536_accumulation_stays_within_drift_bounds_and_order_holds() {
    let d = 1536usize;
    let n = 64usize; // tiny corpus: the OPQ floor skips the rotation, build is bounded
    let vectors = corpus(n, d, 31001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    let mut s = 31002u64;
    for _ in 0..10 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s >> 33) as usize) % n;
        let q = row(&vectors, d, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 8);
        assert_wellformed(&hits, 8, n);
        assert_self_rank1(&hits, qi as u32);

        // f64 ground truth over the whole corpus.
        let mut truth: Vec<(u32, f64)> = (0..n)
            .map(|i| (i as u32, l2sq_f64(row(&vectors, d, i), &q)))
            .collect();
        truth.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let truth_ids: Vec<u32> = truth.iter().map(|t| t.0).take(8).collect();
        let got_ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
        assert_eq!(
            got_ids, truth_ids,
            "f32 accumulation drift must not scramble the neighbor order at d=1536"
        );

        for (h, t) in hits.iter().zip(truth.iter().take(8)) {
            let f32_seq = l2sq_f32_seq(row(&vectors, d, h.0 as usize), &q);
            assert!(
                (h.1 as f64 - t.1).abs() <= 5e-4 * (1.0 + t.1.abs()),
                "engine distance {} vs f64 reference {} (relative drift too large)",
                h.1,
                t.1
            );
            assert!(
                (h.1 - f32_seq).abs() <= 5e-4 * (1.0 + f32_seq.abs()),
                "engine distance {} vs naive f32 accumulation {} (reduction drift too large)",
                h.1,
                f32_seq
            );
        }
    }
}
