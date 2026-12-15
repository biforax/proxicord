//! Checklist item 104 — efSearch < K.
//!
//! "Set efSearch = 10 and K = 50; verify engine auto-bumps efSearch >= K or
//! handles gracefully without returning truncated garbage."
//!
//! ADAPTATION: the engine does not auto-bump; it handles it GRACEFULLY by
//! construction — the answer is bounded by the probed pool (nprobe lists'
//! rows), always well-formed (sorted, unique, in-domain, finite distances),
//! and the probe clamp (`nprobe.max(1)`, `nprobe.min(nlist)`) never yields
//! a degenerate scan. Pinned on a nprobe=2 / K=50 request over a 24-list
//! index: every answer <= 50, sorted+unique, and the pool bound is honest
//! (the answer size is reported). The rerank-budget interaction (item 100)
//! is out of scope here. Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_104_nprobe_below_k_stays_wellformed() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1104);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 24;
    cfg.index.kmeans_iters = 6;
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    assert!(
        built >= 16,
        "the corpus must really be partitioned (built {built})"
    );
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);
    let b2 = PathBudget {
        nprobe: 2,
        ..budget
    };
    let k = 50usize;

    let mut min_hits = usize::MAX;
    let mut max_hits = 0usize;
    for qi in (0..n).step_by(80) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let (hits, st) = engine
            .search(&index, &q, k, &b2, ExecutionPath::Balanced)
            .expect("nprobe < K must answer gracefully");
        assert!(
            st.cells_searched <= 2,
            "only the requested lists are searched"
        );
        assert!(hits.len() <= k, "never more than K");
        assert_sorted_unique(&hits);
        for (id, dist) in &hits {
            assert!(
                (*id as usize) < n && dist.is_finite(),
                "no truncated garbage: id {id} dist {dist}"
            );
        }
        // The self row must still be there (its own list is among the two
        // probed: it is the nearest centroid's list).
        assert_eq!(hits[0].0, qi as u32, "self rank 1 at nprobe=2, K=50");
        min_hits = min_hits.min(hits.len());
        max_hits = max_hits.max(hits.len());
    }
    println!(
        "item 104 (informational): nprobe=2 K=50 answers ranged [{min_hits}, {max_hits}] hits \
         (pool-bounded, never garbage)"
    );
}
