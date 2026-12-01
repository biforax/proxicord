//! Checklist item 13 — All-Negative Vectors.
//!
//! "Index and query vectors containing exclusively negative floats."
//!
//! Adaptation to proxicord: the engine builds from a flat f32 buffer —
//! "index" = corpus rows. The pin: an exclusively-negative corpus ([-100,
//! -1]) builds; self-retrieval holds; recall@10 against the external f64
//! brute force is 1.0 under an exact budget; distances match the f64
//! reference. Status: IMPLEMENTED (L2 is sign-agnostic).

use crate::px_common::*;

#[test]
fn all_negative_corpus_builds_and_retrieves_exactly() {
    let d = 16usize;
    let n = 256usize;
    // Exclusively negative values in [-100, -1].
    let mut s = 14001u64;
    let vectors: Vec<f32> = (0..n * d)
        .map(|_| -(1.0 + lcg(&mut s).abs() * 99.0))
        .collect();
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // Self-retrieval on three rows.
    for i in [0usize, n / 2, n - 1] {
        let hits = search_exact(&index, &engine, &budget, row(&vectors, d, i), 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, i as u32);
    }

    // Full recall parity with the external brute force on 8 queries.
    let mut s2 = 14002u64;
    for _ in 0..8 {
        s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s2 >> 33) as usize) % n;
        let q = row(&vectors, d, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, d, &q, 10);
        let r = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        assert!(
            r >= 0.99,
            "recall@10 vs external brute force must be ~1.0, got {r}"
        );
        for h in hits.iter().take(3) {
            let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
            assert!(
                (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "negative-corpus distance {} vs f64 reference {ref_d}",
                h.1
            );
        }
    }
}
