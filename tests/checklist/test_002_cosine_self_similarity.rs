//! Checklist item 2 — Cosine Self-Similarity.
//!
//! "Query a vector with itself and verify similarity is 1.0 (or distance
//! 0.0)."
//!
//! Adaptation to proxicord: cosine is NOT a first-class metric — the engine
//! computes squared L2. For UNIT vectors, cosine similarity is recoverable
//! from L2 exactly: ||a-b||^2 = 2 - 2*cos(a,b), so cos(a,a) = 1 - d2/2.
//! The pin: on an externally normalized corpus, every self-query yields
//! d2 = 0, i.e. derived cosine similarity exactly 1.0. Status: ADAPTED
//! (normalized vectors + L2 equivalence, documented).

use crate::px_common::*;

#[test]
fn cosine_self_similarity_is_one_via_l2_on_unit_vectors() {
    let d = 16usize;
    let n = 128usize;
    let raw = uniform(n, d, 2001, 5.0); // non-unit norms on purpose
    let vectors = normalized(&raw, d);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);

    for i in [0usize, n / 4, n / 2, n - 1] {
        let d2 = index.rerank().dist(i as u32, row(&vectors, d, i));
        assert_eq!(d2, 0.0, "self d2 must be 0.0 on unit vectors");
        // cos(a, a) = 1 - d2(a, a)/2 = 1.0 exactly.
        let cos_sim = 1.0 - d2 / 2.0;
        assert_eq!(cos_sim, 1.0, "derived cosine self-similarity must be 1.0");
    }

    // Pipeline-level: self-retrieval stays rank 1 on the normalized corpus.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    for i in [0usize, n / 2, n - 1] {
        let hits = search_exact(&index, &engine, &budget, row(&vectors, d, i), 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, i as u32);
    }
}
