//! Checklist item 88 — Disconnected Graph Islands.
//!
//! "Insert two clusters separated by huge distance (1e10) with small M (M=4)
//! and verify reachability across islands."
//!
//! ADAPTATION to proxicord: in IVF there is no traversal to disconnect —
//! every vector is ASSIGNED to a list at build (spill=1: exactly one), so
//! reachability across islands is BY CONSTRUCTION: scanning all lists
//! reaches every row. The checklist's 1e10 gap is unrepresentable at f32
//! (ulp at 1e10 is 1024) — the pinned gap is 1e4 (still 8 orders above the
//! cluster noise). Pinned on n=1000 with two 500-row islands and a small
//! list count: (a) every row is in some list (offsets sum == n — the formal
//! reachability pin), (b) self-retrieval rank 1 on both islands under the
//! exact budget, (c) recall@10 == 1.0 on both sides, (d) island A's queries
//! are answered entirely from island A (the gap dwarfs intra-island
//! distances), (e) a single-probe query still lands on its own island.
//! Status: ADAPTED.

use crate::cx34::*;

/// Two islands: rows 0..500 at [0, 0.5)^16, rows 500..1000 at 1e4 + noise.
fn islands(n_half: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(2 * n_half * d);
    for i in 0..2 * n_half {
        let far = i >= n_half;
        for _ in 0..d {
            let r = lcg(&mut s);
            v.push(if far { 1e4 + r * 0.5 } else { r * 0.5 });
        }
    }
    v
}

#[test]
fn item_088_islands_are_reachable_by_construction() {
    let d = 16usize;
    let half = 500usize;
    let n = 2 * half;
    let vectors = islands(half, d, 1088);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 8; // the small-M analog: minimal partitioning
    cfg.index.kmeans_iters = 6;
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);

    // (a) Formal reachability: every row lives in exactly one list.
    let total: u32 = index.list_offsets().windows(2).map(|w| w[1] - w[0]).sum();
    assert_eq!(
        total as usize, n,
        "every row must be reachable through some list"
    );

    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (b)+(c) Self-retrieval and exact recall on BOTH islands.
    for qi in [0usize, 250, half - 1, half, half + 300, n - 1] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        assert_self_rank1(&hits, qi as u32);
        let truth = brute_f64(&vectors, d, &q, 10);
        assert_eq!(
            recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>()),
            1.0,
            "island recall@10 must be exact under the full budget (query {qi})"
        );
    }

    // (d) No cross-island contamination: an island-A query's top-10 are all
    // island-A rows (d2 within A ~0.5; across the gap ~1e8).
    let qa = vectors[10 * d..11 * d].to_vec();
    let hits = search_exact(&index, &engine, &budget, &qa, 10);
    assert!(
        hits.iter().all(|(id, _)| (*id as usize) < half),
        "island A's answer must not contain island B rows"
    );

    // (e) A minimum-beam query lands on its own island's lists. NOTE: the
    // true 1-probe setting is FINDING F-CL-4 (probe_order_into skips the
    // selection at nprobe=1 and always scans list 0) — owned red by item
    // 103; the island routing contract is pinned at nprobe=2, the minimum
    // beam that actually consults the routing metric.
    let b2 = PathBudget {
        nprobe: 2,
        ..budget
    };
    let hits2 = search_exact(&index, &engine, &b2, &qa, 5);
    assert_eq!(
        hits2[0].0, 10,
        "minimum beam: the island-A row is still rank 1"
    );
    let qb = vectors[(half + 10) * d..(half + 11) * d].to_vec();
    let hits2b = search_exact(&index, &engine, &b2, &qb, 5);
    assert_eq!(
        hits2b[0].0,
        (half + 10) as u32,
        "minimum beam from island B lands on B"
    );
}
