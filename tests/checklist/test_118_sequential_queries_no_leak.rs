//! Checklist item 118 — Visited-Set Bitset Reset Check.
//!
//! "Run 1,000 sequential queries on the same worker thread to ensure
//! visited-node bitsets/tables don't leak state across queries."
//!
//! ADAPTATION: the engine's graph is IVF (no visited bitset), but it DOES
/// keep per-thread reusable scratch state (`SEARCH_SCRATCH` — order/
/// candidate buffers taken and restored around every query). That scratch
/// is the real state-leak surface. Pinned: 1,000 sequential queries on one
/// thread over the n=1200 pipeline lane — the repeated bookend query
/// (first and last) returns the BIT-IDENTICAL answer, every answer stays
/// well-formed, and 3 spot queries match a fresh-engine reference (the
/// scratch never carries stale candidates). Status: ADAPTED.
use crate::cx34::*;

#[test]
fn item_118_thousand_sequential_queries_no_state_leak() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1118);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // The bookend query: asked first and asked last.
    let q0 = vectors[500 * d..501 * d].to_vec();
    let first = search_exact(&index, &engine, &budget, &q0, 10);

    // 1,000 sequential queries on this thread, cycling the corpus.
    for i in 0..1000usize {
        let qi = (i * 7) % n;
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, qi as u32);
    }

    // The bookend answer is bit-identical: no scratch leaked between 1,000
    // queries.
    let last = search_exact(&index, &engine, &budget, &q0, 10);
    assert_eq!(
        first, last,
        "the same query after 999 others must answer identically"
    );

    // Fresh-engine parity: the 1,000-query session must match a cold build.
    let fresh_index = build(&vectors, d, &cfg);
    let fresh_engine = RetrievalEngine::new(cfg.pipeline.clone());
    for qi in [0usize, 600, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let warm = search_exact(&index, &engine, &budget, &q, 10);
        let cold = search_exact(&fresh_index, &fresh_engine, &budget, &q, 10);
        assert_eq!(
            warm, cold,
            "the warm session must match the fresh engine (query {qi})"
        );
    }
}
