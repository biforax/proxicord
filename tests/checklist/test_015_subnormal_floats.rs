//! Checklist item 15 — Subnormal / Denormalized Floats.
//!
//! "Insert 1e-40 values to test for SIMD flush-to-zero discrepancies."
//!
//! Adaptation to proxicord: the engine builds from a flat f32 buffer; 1e-40
//! is subnormal in f32 (below ~1.18e-38). The OBSERVED sane behavior is
//! pinned: the build succeeds, no distance is NaN, the self distance is
//! 0.0, subnormal-vs-subnormal distances collapse to at most a tiny value
//! (underflow to 0.0 is legal f32 semantics, flushed or not), and
//! subnormal rows rank correctly against normal-magnitude rows (their
//! distance to a 1.0 row is d * 1.0 because 1.0 - 1e-40 rounds to 1.0 in
//! f32). A panic or NaN here is a FINDING. Status: ADAPTED (pin observed
//! f32 semantics; FTZ-vs-not is left open by design).

use crate::px_common::*;

#[test]
fn subnormal_corpus_builds_and_stays_sane() {
    let d = 8usize;
    // Rows 0..8: subnormal patterns k*1e-40; row 8: all 1.0; row 9: all 2.0.
    let mut vectors: Vec<f32> = Vec::new();
    for k in 0..8usize {
        for _ in 0..d {
            vectors.push((k + 1) as f32 * 1e-40);
        }
    }
    vectors.extend(std::iter::repeat(1.0f32).take(d));
    vectors.extend(std::iter::repeat(2.0f32).take(d));
    let n = 10usize;
    let cfg = fast_cfg(n, d);
    // The build itself must not panic; a named refusal would also be sane
    // (fail-closed) but the observed behavior is acceptance.
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("subnormal corpus: build refused: {e}"));
    let rerank = index.rerank();

    // Self distances: exactly 0.0.
    for i in 0..n {
        let d2 = rerank.dist(i as u32, row(&vectors, d, i));
        assert!(d2.is_finite(), "row {i}: self distance {d2} not finite");
        assert_eq!(d2, 0.0, "row {i}: self distance must be exactly 0.0");
    }

    // Subnormal vs subnormal: the squared difference underflows — the
    // distance must be non-negative, finite, and at most a tiny value.
    let tiny = 1e-30f32;
    for i in 0..8usize {
        for j in 0..8usize {
            if i == j {
                continue;
            }
            let d2 = rerank.dist(i as u32, row(&vectors, d, j));
            assert!(
                d2.is_finite() && d2 >= 0.0 && d2 <= tiny,
                "subnormal-vs-subnormal d2({i},{j}) = {d2}: must be finite, \
                 non-negative, and <= {tiny} (underflow to 0.0 is legal)"
            );
        }
    }

    // Ordering: any subnormal row is closer to another subnormal row than
    // to the 1.0 row (whose distance is d * 1.0 since 1.0 - 1e-40 = 1.0).
    let d2_to_normal = rerank.dist(0, row(&vectors, d, 8));
    let expect = d as f32; // (1.0 - 1e-40)^2 * d = 1.0 * d
    assert!(
        (d2_to_normal - expect).abs() <= 1e-4 * expect,
        "d2(subnormal row, 1.0-row) = {d2_to_normal}, must be {expect}"
    );
    assert!(
        d2_to_normal > tiny,
        "the normal-magnitude row must be strictly farther than any \
         subnormal-vs-subnormal distance"
    );
}

#[test]
fn subnormal_rows_rank_before_normal_rows_for_a_subnormal_query() {
    let d = 8usize;
    let mut vectors: Vec<f32> = Vec::new();
    for _ in 0..4usize {
        vectors.extend(std::iter::repeat(3e-40f32).take(d)); // rows 0..3
    }
    vectors.extend(std::iter::repeat(1.0f32).take(d)); // row 4
    let n = 5usize;
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let q = vec![3e-40f32; d];
    let hits = search_exact(&index, &engine, &budget, &q, n);
    // All distances finite; the subnormal rows (distance 0) come first.
    for (id, dist) in &hits {
        assert!(dist.is_finite(), "distance {dist} not finite");
        if *dist > 1e-30 {
            assert!(*id >= 4, "only normal-magnitude rows may be farther");
        }
    }
    assert!(hits[n - 1].1 > 1e-20, "the 1.0 row must be the farthest");
}
