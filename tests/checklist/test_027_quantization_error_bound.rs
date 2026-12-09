//! Checklist item 27 — Quantization Error Bound (if SQ/PQ used).
//!
//! "Verify quantized distance correlates within expected error bounds of
//! exact float32 distance."
//!
//! Adaptation to proxicord: this IS an IVF-PQ8 engine, but the ADC scan
//! and its LUT are internal — no public surface returns the quantized
//! distance itself. The correlation is measured through the one public
//! observable the PQ error controls: the PQ scan's ORDERING of the
//! candidate pool. The probe coverage is taken out of the equation by
//! probing EVERY list (the quantization error, not IVF recall, is under
//! test): with a pool-limited rerank (`rerank_top` = 30 of 1000), the
//! exact stage scores only the PQ-top-30, so the recall of the exact
//! top-10 inside that pool measures how well the 8-bit quantized
//! distances correlate with the exact float32 distances near the head.
//! The pin: worst-case recall@10 within the PQ-top-30 pool >= 0.8 (PQ8
//! noise may perturb the order but must not scramble it), with a control
//! at pool = n (recall = 1.0). Status: ADAPTED (correlation measured as
//! pool recall — PQ codes themselves are internal).

use crate::px_common::*;

#[test]
fn pq_pool_ranking_correlates_with_the_exact_distances() {
    let d = 16usize;
    let n = 1000usize;
    let vectors = corpus(n, d, 27001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let built = nlist_built(&index, d);
    let exact = exact_budget(built, n);
    // Every list probed; the exact stage scores only the PQ-top-30.
    let pool30 = PathBudget {
        rerank_top: 30,
        ..exact_budget(built, n)
    };
    // A wider pool as a second rung.
    let pool100 = PathBudget {
        rerank_top: 100,
        ..exact_budget(built, n)
    };

    let mut s = 27002u64;
    let mut worst30 = 1.0f64;
    let mut worst100 = 1.0f64;
    for _ in 0..20 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s >> 33) as usize) % n;
        let q = row(&vectors, d, qi).to_vec();
        let truth = index.exact_search(&q, 10);
        let truth_ids: Vec<u32> = truth.iter().map(|t| t.0).collect();

        // Control: pool = n (every vector exactly scored) must be perfect.
        let ctrl = search_exact(&index, &engine, &exact, &q, 10);
        assert_eq!(
            recall_at(&ctrl, &truth_ids),
            1.0,
            "full-pool recall@10 must be 1.0"
        );

        // PQ-top-30 pool: the quantization error's observable footprint.
        let got30 = search_exact(&index, &engine, &pool30, &q, 10);
        worst30 = worst30.min(recall_at(&got30, &truth_ids));

        // PQ-top-100 pool: a wider net must do at least as well.
        let got100 = search_exact(&index, &engine, &pool100, &q, 10);
        worst100 = worst100.min(recall_at(&got100, &truth_ids));
    }
    assert!(
        worst30 >= 0.8,
        "PQ8 must correlate with the exact distances near the head: worst-case \
         recall@10 within the PQ-top-30 pool is {worst30} < 0.8 (FINDING: quantized \
         ordering scrambled on a clustered corpus)"
    );
    assert!(
        worst100 >= 0.95,
        "PQ-top-100 pool must contain almost the whole exact top-10: worst case \
         {worst100} < 0.95 (FINDING: quantized ordering scrambled)"
    );
}
