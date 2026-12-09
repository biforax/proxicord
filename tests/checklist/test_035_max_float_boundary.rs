//! Checklist item 35 — Max-Float Boundary (FLT_MAX).
//!
//! "Test distance calculation resilience near 3.4e38 without crashing."
//!
//! Adaptation to proxicord: the engine builds from a flat f32 buffer; near
//! f32::MAX the squared difference (MAX - MAX/2)^2 overflows to +Inf — a
//! mathematically FORCED overflow, not an engine bug. The pinned sane
//! behavior: the build must not panic; self distances are exactly 0.0
//! (diff 0 squares to 0 — no overflow path); cross distances are +Inf or
//! huge-finite, NEVER NaN (a NaN would mean Inf-Inf inside the
//! accumulator — that is a FINDING); the ordering puts the self row first
//! and the moderate-magnitude query still ranks moderate rows correctly
//! with the MAX row last. Status: ADAPTED (pin observed f32 semantics:
//! finite-or-Inf allowed where forced; NaN/panic = FINDING).

use crate::px_common::*;

#[test]
fn flt_max_corpus_does_not_panic_and_never_produces_nan() {
    let d = 8usize;
    let mut vectors: Vec<f32> = Vec::new();
    vectors.extend(std::iter::repeat(f32::MAX).take(d)); // row 0
    vectors.extend(std::iter::repeat(f32::MAX / 2.0).take(d)); // row 1
    vectors.extend(std::iter::repeat(1.0f32).take(d)); // row 2
    let n = 3usize;
    let cfg = fast_cfg(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("FLT_MAX corpus: the build must not panic; refused: {e}"));
    let rerank = index.rerank();

    // Self distances: exactly 0.0.
    for i in 0..n {
        let d2 = rerank.dist(i as u32, row(&vectors, d, i));
        assert!(
            d2.is_finite() && d2 == 0.0,
            "self distance {d2} must be 0.0"
        );
    }

    // Cross distances: forced +Inf (MAX vs MAX/2 differs by MAX/2 per
    // coordinate, squaring overflows) or huge-finite — never NaN.
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let d2 = rerank.dist(i as u32, row(&vectors, d, j));
            assert!(
                !d2.is_nan(),
                "FINDING: d2({i},{j}) is NaN near FLT_MAX — the accumulator hit Inf-Inf"
            );
            assert!(d2 > 0.0, "d2({i},{j}) = {d2}");
        }
    }

    // Exact surface: self row first at 0.0, the rest ordered, non-NaN.
    let bf = index.exact_search(row(&vectors, d, 0), n);
    assert_eq!(bf[0].0, 0);
    assert_eq!(bf[0].1, 0.0);
    for (id, dist) in bf.iter().skip(1) {
        assert!(!dist.is_nan(), "exact-surface distance for {id} is NaN");
    }
}

#[test]
fn moderate_query_still_ranks_moderate_rows_with_flt_max_row_present() {
    let d = 8usize;
    let n = 16usize;
    let mut vectors = corpus(n, d, 35001);
    // Row 0 becomes an FLT_MAX-scale row.
    for x in vectors.iter_mut().take(d) {
        *x = f32::MAX;
    }
    let cfg = fast_cfg(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("mixed FLT_MAX corpus: build refused: {e}"));
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // A moderate query must rank the moderate rows sensibly; the MAX row
    // sits at forced-Inf distance. OBSERVED sane behavior (pinned): the
    // exact stage DROPS Inf-scoring rows from the answer (they cannot be
    // ranked meaningfully), so the answer carries n-1 or n hits — every
    // returned distance finite and ascending, the self row first, and the
    // MAX row either absent or last. A NaN anywhere is a FINDING.
    let q = row(&vectors, d, 8).to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, n);
    assert!(
        hits.len() == n - 1 || hits.len() == n,
        "the answer must carry n-1 (MAX row dropped as Inf) or n hits, got {}",
        hits.len()
    );
    for w in hits.windows(2) {
        assert!(w[0].1 <= w[1].1, "answer must ascend");
    }
    for (id, dist) in &hits {
        assert!((*id as usize) < n);
        assert!(
            !dist.is_nan(),
            "FINDING: a NaN distance leaked into the answer near FLT_MAX"
        );
    }
    assert_eq!(hits[0].0, 8, "the self row must be rank 1");
    match hits.last() {
        Some((0, _)) => {} // MAX row last (finite-but-huge case)
        Some(_) => assert_eq!(
            hits.len(),
            n - 1,
            "the MAX row must be either last or dropped, got tail {:?}",
            hits.last()
        ),
        None => panic!("empty answer"),
    }
}
