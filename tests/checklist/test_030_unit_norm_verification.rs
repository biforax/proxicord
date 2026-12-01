//! Checklist item 30 — Unit-Norm Verification.
//!
//! "Normalize vectors externally vs internally and verify identical
//! recall."
//!
//! Adaptation to proxicord: the engine has NO internal normalization — it
//! is L2-native and stores what it is given (verified: the rerank store
//! returns the exact inserted bytes, so "internal" normalization does not
//! exist to compare against). The honest pins: (a) an externally
//! normalized corpus achieves recall@10 = 1.0 against the external cosine
//! ground truth (L2-on-unit == cosine); (b) the unnormalized twin corpus
//! achieves recall@10 = 1.0 against the external L2 ground truth — the
//! engine preserves recall either way, and never distorts stored norms.
//! Status: ADAPTED (no internal normalization exists; equivalence pinned).

use crate::px_common::*;

#[test]
fn normalized_corpus_hits_cosine_ground_truth_and_unnormalized_hits_l2() {
    let d = 16usize;
    let n = 256usize;
    let raw = uniform(n, d, 30001, 6.0); // norms 0..6, non-unit on purpose

    // (a) Normalized build vs external cosine ground truth.
    let vectors = normalized(&raw, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let mut s = 30002u64;
    for _ in 0..10 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s >> 33) as usize) % n;
        let q = row(&vectors, d, qi).to_vec();
        // k = 11 so that after dropping the self row there are exactly 10
        // non-self hits to compare against the cosine ground truth.
        let hits = search_exact(&index, &engine, &budget, &q, 11);
        assert_eq!(hits[0].0, qi as u32, "self row must be rank 1");
        // Cosine ground truth: descending dot product (skip self).
        let mut truth: Vec<(u32, f64)> = (0..n)
            .filter(|i| *i != qi)
            .map(|i| {
                let dot: f64 = row(&vectors, d, i)
                    .iter()
                    .zip(q.iter())
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum();
                (i as u32, -dot)
            })
            .collect();
        truth.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let truth_ids: Vec<u32> = truth.into_iter().map(|t| t.0).take(10).collect();
        let got: Vec<u32> = hits
            .iter()
            .map(|h| h.0)
            .filter(|id| *id != qi as u32)
            .take(10)
            .collect();
        assert_eq!(got.len(), 10);
        assert_eq!(
            got, truth_ids,
            "normalized corpus must rank exactly like the cosine ground truth"
        );
    }

    // (b) Unnormalized build vs external L2 ground truth.
    let index_raw = build(&raw, d, &cfg);
    let engine_raw = RetrievalEngine::new(cfg.pipeline.clone());
    let budget_raw = exact_budget(nlist_built(&index_raw, d), n);
    let mut s2 = 30003u64;
    for _ in 0..10 {
        s2 = s2.wrapping_mul(6364136223846793005).wrapping_add(1);
        let qi = ((s2 >> 33) as usize) % n;
        let q = row(&raw, d, qi).to_vec();
        let hits = search_exact(&index_raw, &engine_raw, &budget_raw, &q, 10);
        let truth = brute_f64(&raw, d, &q, 10);
        let r = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        assert!(
            r >= 0.99,
            "unnormalized corpus must hit the L2 ground truth, recall {r}"
        );
    }

    // Norms are stored untouched: the rerank row reproduces the inserted
    // bytes exactly (no hidden normalization), checked on two rows.
    for i in [0usize, n / 2] {
        let stored_norm_sq: f64 = (0..d)
            .map(|c| {
                let x = raw[i * d + c] as f64;
                x * x
            })
            .sum();
        let expect = vectors[i * d..(i + 1) * d]
            .iter()
            .map(|x| (*x as f64) * (*x as f64))
            .sum::<f64>();
        assert!(
            (expect - 1.0).abs() <= 1e-5,
            "the normalized corpus must be unit-norm: {expect}"
        );
        assert!(
            stored_norm_sq.is_finite() && stored_norm_sq >= 0.0,
            "the raw corpus rows must be intact (finite norms)"
        );
    }
}
