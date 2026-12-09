//! Checklist item 67 — Build From Scratch vs Incremental Insert.
//!
//! "Compare recall and latency of bulk-built index vs 1-by-1 incremental
//! inserts on 50k vectors."
//!
//! ADAPTATION to proxicord (build-once engine, no incremental inserts): the
//! real bulk-vs-incremental axis is `IvfIndex::build` (bulk, whole-buffer)
//! vs `IvfIndex::build_streaming_chunked` (row-by-row streaming fetch — the
//! incremental path that EXISTS, used by the determinism tests). 50k is out
//! of the checklist budget — n=600. Pinned: bulk and both streaming chunk
//! sizes (64 / 512) produce BIT-IDENTICAL answers (ids AND distances) and
//! equal byte footprints; build latencies REPORTED, not asserted (host
//! noise). Status: ADAPTED.

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_067_bulk_vs_streaming_bit_identical() {
    let d = 16usize;
    let n = 600usize;
    let vectors = corpus(n, d, 1067);
    let cfg = fast_cfg(n, d);

    let t_bulk = Instant::now();
    let bulk = build(&vectors, d, &cfg);
    let bulk_ms = t_bulk.elapsed().as_millis();

    let t_s64 = Instant::now();
    let s64 = IvfIndex::build_streaming_chunked(n, d, &cfg, RerankPrecision::F32, 64, &|r, out| {
        out.copy_from_slice(row(&vectors, d, r));
    })
    .unwrap_or_else(|e| panic!("streaming build (chunk 64) refused: {e}"));
    let s64_ms = t_s64.elapsed().as_millis();

    let s512 =
        IvfIndex::build_streaming_chunked(n, d, &cfg, RerankPrecision::F32, 512, &|r, out| {
            out.copy_from_slice(row(&vectors, d, r));
        })
        .unwrap_or_else(|e| panic!("streaming build (chunk 512) refused: {e}"));

    // Determinism law: chunk size must not change the artifact.
    assert_eq!(
        bulk.rerank().bytes(),
        s64.rerank().bytes(),
        "streaming chunk 64 must produce the same byte footprint as bulk"
    );
    assert_eq!(
        s64.rerank().bytes(),
        s512.rerank().bytes(),
        "chunk size must not change the footprint"
    );

    // The answer contract: identical ids AND distances on sampled queries.
    for qi in [0usize, 111, n / 2, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let a = bulk.exact_search(&q, 10);
        let b = s64.exact_search(&q, 10);
        let c = s512.exact_search(&q, 10);
        assert_eq!(
            a, b,
            "bulk vs streaming(chunk 64) must be bit-identical (query row {qi})"
        );
        assert_eq!(
            b, c,
            "chunk 64 vs chunk 512 must be bit-identical (query row {qi})"
        );
        assert_self_rank1(&a, qi as u32);
    }

    // Recall parity through the pipeline lane as well.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&bulk, d), n);
    let q = vectors[200 * d..201 * d].to_vec();
    let hits_bulk = search_exact(&bulk, &engine, &budget, &q, 10);
    let hits_stream = search_exact(&s64, &engine, &budget, &q, 10);
    assert_eq!(
        hits_bulk, hits_stream,
        "pipeline answers must match across build paths"
    );

    // Latency REPORTED (never asserted — the checklist's latency comparison
    // is host-noise dominated at this scale).
    println!(
        "item 67 build latencies (debug profile, informational): bulk={bulk_ms}ms streaming64={s64_ms}ms"
    );
    assert!(
        bulk_ms < 60_000 && s64_ms < 60_000,
        "builds must stay bounded"
    );
}
