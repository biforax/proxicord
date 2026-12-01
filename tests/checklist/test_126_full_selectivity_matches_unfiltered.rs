//! Checklist item 126 — 100% Selectivity Filter (Matches All).
//!
//! ADAPTATION: proxicord has no metadata-filter surface; its single search
//! lane IS the 100%-selectivity case (every indexed vector is reachable).
//! Pin: unfiltered top-10 search on a small corpus must match the exact-scan
//! reference set-for-set (recall@10 = 1.0) with bounded per-query latency.

use crate::common::{exact_topk, synthetic};
use proxicord::api::ProxicordEngine;
use std::time::Instant;

#[test]
fn item_126_full_selectivity_matches_unfiltered() {
    let n = 800;
    let dim = 16;
    let corpus = synthetic(n, dim, 100, 126);
    let mut e = ProxicordEngine::new(crate::common::small_config(n, dim));
    e.build(corpus.clone(), dim).expect("build");
    // n = 800 <= 1000: the exact brute-force_small lane is the engine's
    // answer to "every vector must be reachable".
    let t_all = Instant::now();
    for i in 0..25 {
        let q = &corpus[i * dim..(i + 1) * dim];
        let r = e.search(q, 10).expect("search");
        let gt = exact_topk(&corpus, dim, q, 10);
        let got: std::collections::HashSet<u32> = r.hits.iter().map(|h| h.id).collect();
        let want: std::collections::HashSet<u32> = gt.iter().map(|h| h.0).collect();
        assert_eq!(
            got, want,
            "query {i}: 100%-selectivity (unfiltered) search missed exact-scan hits"
        );
        for h in &r.hits {
            let gt_d = gt.iter().find(|g| g.0 == h.id).expect("id in GT").1;
            assert!(
                (h.distance - gt_d).abs() <= 1e-3,
                "distance drift vs exact scan: {} vs {}",
                h.distance,
                gt_d
            );
        }
    }
    // Bounded latency: the whole 25-query sweep on the exact lane stays far
    // under a second even on the unoptimized test build.
    assert!(
        t_all.elapsed().as_millis() < 5_000,
        "unfiltered search latency unbounded: {} ms for 25 queries",
        t_all.elapsed().as_millis()
    );
}
