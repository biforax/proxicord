//! Shared fixtures for checklist author-range items 61-95 (Index Lifecycle,
//! Graph Topology & Edge States) and 96-125 (Query Parameters & Search
//! Mechanics).
//!
//! Re-exports the house fixtures from `px_common.rs` (the A1 range's seeded
//! LCG corpora, exact budgets and f64 references) so every item file needs a
//! single import, and adds the ENGINE-level helpers the lifecycle rows use
//! (the `ProxicordEngine` facade with its tombstone/shadow mutation surface).
//! Deterministic; no engine source is touched.

#![allow(dead_code)]

// The house retrieval-level fixtures (corpora, budgets, references).
pub use crate::px_common::{
    assert_self_rank1, assert_wellformed, brute_f64, build, corpus, exact_budget, fast_cfg, lcg,
    l2sq_f32_seq, l2sq_f64, nlist_built, normalized, recall_at, row, search_exact, uniform,
    ExecutionPath, IvfIndex, L2Config, PathBudget, Query, RerankPrecision, RetrievalEngine,
};

// The engine facade + its mutation surface.
pub use proxicord::api::ProxicordEngine;

/// The checklist's standard ENGINE build config: small nlist + short k-means
/// (fast, deterministic builds) and an F32 exact rerank store so id/vector
/// pins stay bit-exact. n <= 1000 engines ride the `bruteforce_small` exact
/// lane (geometry-independent); larger engines ride the IVF pipeline.
pub fn engine_cfg(n: usize, d: usize) -> L2Config {
    let mut cfg = L2Config::default();
    cfg.index.nlist = 16;
    cfg.index.train_sample = n.min(512);
    cfg.index.kmeans_iters = 3;
    cfg.index.pq_iters = 3;
    cfg.quant.rerank_precision = RerankPrecision::F32;
    cfg.quant.pq_residual = false;
    cfg.index.spill = 1;
    let _ = n;
    cfg
}

/// Build an engine-backed index over the clustered LCG corpus (the API-level
/// lifecycle pins all start here; implicit public ids 0..n-1).
pub fn engine_build(n: usize, d: usize, seed: u64) -> ProxicordEngine {
    let mut e = ProxicordEngine::new(engine_cfg(n, d));
    e.build(corpus(n, d, seed), d)
        .unwrap_or_else(|err| panic!("checklist engine build must succeed: {err}"));
    e
}

/// Hits sorted ascending by distance, zero duplicate ids (checklist 108/109
/// contract, used by the query-parameter rows).
pub fn assert_sorted_unique(hits: &[(u32, f32)]) {
    for w in hits.windows(2) {
        assert!(
            w[0].1 <= w[1].1,
            "answer must ascend: {} > {}",
            w[0].1,
            w[1].1
        );
    }
    let mut ids: Vec<u32> = hits.iter().map(|h| h.0).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), hits.len(), "duplicate ids inside one answer");
}
