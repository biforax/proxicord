//! Checklist item 28 — Re-ranking Accuracy.
//!
//! "If using coarse quantization + exact re-rank, verify top-1 matches
//! exact float32 scan on known hard queries."
//!
//! Adaptation to proxicord: this is the engine's core design (ADC PQ8 scan
//! -> exact F32 rerank). "Hard queries" = corpus rows resampled at cluster
//! boundaries (midpoints between two cluster centers + noise) where the
//! coarse assignment is ambiguous. The pins: (a) under an exact budget,
//! top-1 == exact-scan top-1 on every hard query; (b) the rerank distances
//! for the returned ids are the exact float32 distances (f64-referenced).
//! Status: IMPLEMENTED (the rerank stage is first-class).

use crate::px_common::*;

#[test]
fn hard_boundary_queries_keep_exact_top1_under_exact_budget() {
    let d = 16usize;
    let n = 1000usize;
    let vectors = corpus(n, d, 28001);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);

    // Hard queries: midpoints between distinct cluster centers (clusters c
    // sit at c*10 per coordinate) with tiny noise.
    let mut s = 28002u64;
    for pair in [(0usize, 1usize), (1, 2), (3, 4), (5, 6), (6, 7)] {
        let mut q = vec![0.0f32; d];
        for c in q.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *c = lcg(&mut s) * 0.2;
        }
        let (lo, hi) = pair;
        for c in q.iter_mut() {
            *c += (lo as f32 + hi as f32) / 2.0 * 10.0;
        }
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        let bf = index.exact_search(&q, 10);
        assert_eq!(
            hits[0].0, bf[0].0,
            "hard query between clusters {lo}/{hi}: reranked top-1 must match the \
             exact f32 scan top-1 ({} vs {})",
            hits[0].0, bf[0].0
        );
        // Rerank distances are the exact float32 distances.
        for h in hits.iter().take(5) {
            let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
            assert!(
                (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "rerank distance {} vs exact reference {ref_d}",
                h.1
            );
        }
    }
}

#[test]
fn rerank_distances_are_exact_for_corpus_row_queries() {
    let d = 8usize;
    let n = 256usize;
    let vectors = corpus(n, d, 28003);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    for qi in [0usize, 37, 128, 255] {
        let q = row(&vectors, d, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_self_rank1(&hits, qi as u32);
        for h in &hits {
            let ref_d = l2sq_f64(row(&vectors, d, h.0 as usize), &q);
            assert!(
                (h.1 as f64 - ref_d).abs() <= 1e-4 * (1.0 + ref_d.abs()),
                "rerank distance {} vs exact {ref_d} (query row {qi})",
                h.1
            );
        }
    }
}
