//! Checklist item 150 — Filtered Brute-Force Fallback Trigger.
//!
//! ADAPTATION: the engine has no filter surface, but the LaneGuard
//! brute-force lane is REAL: `ExecutionEngine::execute` step 0 routes any
//! index with n <= 1000 to the exact brute-force lane (`stats.path ==
//! "bruteforce_small"`, perfect recall by construction), and larger indexes
//! take the IVF-PQ pipeline. Pin BOTH sides of the lane boundary, and pin
//! that the small lane is exact against a reference scan.

use crate::common::{exact_topk, synthetic};
use proxicord::api::ProxicordEngine;

#[test]
fn item_150_brute_force_fallback_trigger() {
    let dim = 16;

    // Side 1: n = 800 (<= 1000) — the exact lane, by name. FORCED-CPU
    // backend: the lane contract belongs to the CPU ExecutionEngine (on a
    // GPU host the auto plan dispatches queries to the GPU lane whose
    // stats.path differs).
    let n_small = 800;
    let corpus_small = synthetic(n_small, dim, 100, 1501);
    let e_small = crate::common::build_engine_cpu(n_small, dim, 1501);
    let q_small = &corpus_small[11 * dim..12 * dim];
    let r_small = e_small.search(q_small, 10).expect("search small");
    assert_eq!(
        r_small.stats.path, "bruteforce_small",
        "n <= 1000 must take the brute-force lane, got path '{}'",
        r_small.stats.path
    );
    let gt = exact_topk(&corpus_small, dim, q_small, 10);
    let got: std::collections::HashSet<u32> = r_small.hits.iter().map(|h| h.id).collect();
    let want: std::collections::HashSet<u32> = gt.iter().map(|h| h.0).collect();
    assert_eq!(
        got, want,
        "brute-force lane must be exact (recall@10 = 1.0)"
    );

    // Side 2: n = 1200 (> 1000) — the IVF-PQ pipeline lane, NOT brute force.
    let n_big = 1200;
    let corpus_big = synthetic(n_big, dim, 150, 1502);
    let mut cfg = crate::common::small_config(n_big, dim);
    cfg.index.train_sample = 512;
    let mut e_big = ProxicordEngine::new(cfg);
    e_big.build(corpus_big.clone(), dim).expect("build big");
    let q_big = &corpus_big[31 * dim..32 * dim];
    let r_big = e_big.search(q_big, 10).expect("search big");
    assert_ne!(
        r_big.stats.path, "bruteforce_small",
        "n > 1000 must NOT take the brute-force lane, got '{}'",
        r_big.stats.path
    );
    assert!(
        !r_big.stats.path.is_empty(),
        "the pipeline lane must still name its path"
    );
    crate::common::assert_hits_sorted_unique(&r_big.hits);
}
