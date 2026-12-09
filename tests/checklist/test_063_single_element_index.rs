//! Checklist item 63 — Single Element Index (N=1).
//!
//! "Insert 1 vector, query K=1 and K=10; expect 1 result returned."
//!
//! ADAPTATION to proxicord: N=1 is servable — but only with an explicit
//! `index.nlist = 1`. The SHAPE-DERIVED config PANICS instead (FINDING
//! F-CL-1, discovered by author range 1-60 and handed to this lifecycle
//! range): the build's nlist auto-scale clamps at a minimum of 2 while n=1
//! cannot support two lists, and the k-means helper's `assert!(n >= nlist)`
//! then fires (src/utils/math.rs:181). A panic is never fail-closed.
//!
//! Leg 1 (RED, kept red until the engine refuses or clamps): the shape-derived
//!   config on a clean n=1 corpus must not panic.
//! Leg 2 (green): with an explicit nlist=1 the single-element index builds
//!   and answers K=1 and K=10 with exactly 1 result (min(k, n) contract),
//!   on both the exact and the pipeline surface.

use crate::cx34::*;

#[test]
fn item_063_finding_n1_shape_derived_config_must_not_panic() {
    let d = 8usize;
    let vectors = vec![1.5f32; d];
    // The manifest F-CL-1 repro: the shape-derived config on n=1.
    let cfg = fast_cfg(1, d);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
    }));
    match result {
        Err(_) => assert!(
            false,
            "FINDING (item 63 / F-CL-1): a clean n=1 corpus PANICS with the \
             shape-derived config instead of refusing or clamping — the nlist \
             auto-scale clamps at min 2 (`sqrt(n).ceil().max(2.0)`) while n=1 \
             cannot support two lists, and kmeans fires \
             `assertion failed: n >= nlist` (src\\utils\\math.rs:181). Repro: \
             IvfIndex::build(&vec![1.5f32; 8], 8, &L2Config::from_shape(1, 8) \
             with opq disabled, RerankPrecision::F32)."
        ),
        // Closure shape A: the build refuses by name (fail-closed).
        Ok(Err(e)) => assert!(
            !e.to_string().is_empty(),
            "the refusal must carry a message"
        ),
        // Closure shape B: the build clamps nlist to 1 and serves.
        Ok(Ok(_)) => {}
    }
}

#[test]
fn item_063_n1_with_explicit_nlist1_serves_k1_and_k10() {
    let d = 8usize;
    let vectors = vec![1.5f32; d];
    let mut cfg = fast_cfg(1, d);
    cfg.index.nlist = 1; // the single list n=1 can support
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("n=1 with explicit nlist=1 must build: {e}"));
    assert_eq!(index.n, 1, "exactly one row");
    assert_eq!(nlist_built(&index, d), 1, "exactly one list");

    // K=1 and K=10 on the exact surface: exactly 1 result, the row itself.
    for k in [1usize, 10] {
        let hits = index.exact_search(&vectors, k);
        assert_eq!(hits.len(), 1, "K={k} on N=1 must return exactly 1 result");
        assert_eq!(hits[0].0, 0, "the only row is rank 1");
        assert!(
            hits[0].1.abs() < 1e-6,
            "self distance must be ~0, got {}",
            hits[0].1
        );
    }

    // The pipeline surface under an exact budget: same min(k, n) contract.
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(1, 1);
    for k in [1usize, 10] {
        let hits = search_exact(&index, &engine, &budget, &vectors, k);
        assert_eq!(
            hits.len(),
            1,
            "pipeline K={k} on N=1 must return exactly 1 result"
        );
        assert_self_rank1(&hits, 0);
    }

    // And the f64 reference agrees: the only neighbor is the row itself.
    let truth = brute_f64(&vectors, d, &vectors, 10);
    assert_eq!(
        truth,
        vec![(0u32, 0.0f32)],
        "f64 ground truth for the single row"
    );
}
