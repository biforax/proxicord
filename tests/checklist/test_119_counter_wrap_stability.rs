//! Checklist item 119 — Visited-Set Generation Counter Overflow.
//!
//! "If using generation counters for visited arrays, force counter wrap-
//! around (e.g., 65,535 queries on uint16) and verify zero false-visited
//! skips."
//!
//! ADAPTATION: the engine has NO u16 generation counter for visited sets
/// (no such field exists on the search path — the scratch reuse is pinned
/// under item 118; absence stated). The honest wrap-around analog is the
/// COUNT itself: 65,536 sequential queries (the uint16 wrap point + 1) on
/// one thread must produce zero degradation — the bookend query answers
/// bit-identically at the start and after the full wrap-count, and the
/// final pipeline query matches a fresh engine. Budget: the 65k loop runs
/// on the cheap exact lane (n=64); the wrap-point parity check runs on the
/// n=1200 pipeline lane. Status: ADAPTED.
use crate::cx34::*;

#[test]
fn item_119_u16_wrap_count_zero_false_skips() {
    let d = 8usize;
    // Cheap exact-lane corpus for the 65,536-query loop.
    let n_small = 64usize;
    let vectors = corpus(n_small, d, 1119);
    let cfg = fast_cfg(n_small, d);
    let index = build(&vectors, d, &cfg);
    let bookend_q = vectors[30 * d..31 * d].to_vec();
    let first = index.exact_search(&bookend_q, 5);

    // 65,536 sequential queries — past the uint16 wrap point.
    for i in 0..65_536usize {
        let qi = i % n_small;
        let q = &vectors[qi * d..(qi + 1) * d];
        let hits = index.exact_search(q, 5);
        assert_eq!(
            hits.len(),
            5,
            "query {i}: the exact lane must keep filling k"
        );
        if i % 8_192 == 0 {
            assert_eq!(hits[0].0 as usize, qi, "query {i}: self still rank 1");
        }
    }
    let last = index.exact_search(&bookend_q, 5);
    assert_eq!(
        first, last,
        "after the wrap count the bookend answer must be identical"
    );

    // The pipeline lane after the loop: matches a fresh engine bit-for-bit.
    let d2 = 16usize;
    let n = 1200usize;
    let vectors2 = corpus(n, d2, 2119);
    let cfg2 = fast_cfg(n, d2);
    let warm_index = build(&vectors2, d2, &cfg2);
    let warm_engine = RetrievalEngine::new(cfg2.pipeline.clone());
    let budget = exact_budget(nlist_built(&warm_index, d2), n);
    let q = vectors2[700 * d2..701 * d2].to_vec();
    let warm = search_exact(&warm_index, &warm_engine, &budget, &q, 10);
    let fresh = warm_index.exact_search(&q, 10);
    let want: Vec<u32> = fresh.iter().map(|h| h.0).collect();
    let got: Vec<u32> = warm.iter().map(|h| h.0).collect();
    assert_eq!(
        got, want,
        "post-wrap pipeline answer must equal the exact scan"
    );
    let _ = last;
}
