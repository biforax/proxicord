//! Checklist item 68 — Duplicate Vector Insertion (Different IDs).
//!
//! "Insert exact same vector 500 times with unique IDs; verify all 500 are
//! retrievable when K=500."
//!
//! Native mapping: n=500 identical rows, implicit ids 0..499. K=500 returns
//! ALL 500 rows — for an identical query every distance is exactly 0.0, so
//! the documented exact-tie rule (ascending id, item 22) orders the whole
//! answer deterministically. Extends stress_suite's identical-corpus pin
//! (n=256, k=10) to the full-corpus retrieval the item asks for. Status:
//! IMPLEMENTED (extends).

use crate::cx34::*;
use std::time::Instant;

#[test]
fn item_068_500_identical_rows_all_retrievable_at_k500() {
    let d = 16usize;
    let n = 500usize;
    let vectors = vec![2.5f32; n * d];
    let mut cfg = fast_cfg(n, d);
    cfg.index.kmeans_iters = 2; // a constant corpus converges immediately
    cfg.index.pq_iters = 2;
    let t0 = Instant::now();
    let index = build(&vectors, d, &cfg);
    let build_ms = t0.elapsed().as_millis();
    assert!(
        build_ms < 60_000,
        "an all-identical corpus must not blow up the build (took {build_ms}ms)"
    );

    // K=500: every row comes back, distance exactly 0.0, ascending id order
    // (the exact-tie rule on the exact surface).
    let hits = index.exact_search(&vectors[..d], n);
    assert_eq!(hits.len(), n, "K=500 must return all 500 rows");
    for (rank, (id, dist)) in hits.iter().enumerate() {
        assert_eq!(
            *id as usize, rank,
            "exact ties must resolve by ascending id"
        );
        assert_eq!(*dist, 0.0, "an identical query is at distance exactly 0.0");
    }

    // A DIFFERENT query: all 500 rows equidistant, still the full domain.
    let mut q2 = vec![2.5f32; d];
    q2[0] += 1.0;
    let hits2 = index.exact_search(&q2, n);
    assert_eq!(
        hits2.len(),
        n,
        "K=500 with a shifted query must still return all rows"
    );
    let d0 = hits2[0].1;
    assert!(
        (d0 - 1.0).abs() < 1e-3,
        "the shifted coordinate contributes exactly 1.0, got {d0}"
    );
    let mut ids: Vec<u32> = hits2.iter().map(|h| h.0).collect();
    assert!(
        ids.iter().enumerate().all(|(i, id)| *id == i as u32),
        "ties by ascending id"
    );
    ids.sort_unstable();
    assert_eq!(ids, (0..n as u32).collect::<Vec<u32>>());

    // The pipeline surface under an exact budget: the full domain too.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built(&index, d), n);
    let hits3 = search_exact(&index, &engine, &budget, &vectors[..d], n);
    assert_eq!(hits3.len(), n, "pipeline K=500 must return all 500 rows");
    assert!(
        hits3.iter().all(|(_, dist)| dist.abs() < 1e-3),
        "pipeline distances ~0"
    );
}
