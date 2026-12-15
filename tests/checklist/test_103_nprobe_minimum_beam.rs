//! Checklist item 103 — efSearch = 1 (Minimum Beam).
//!
//! "Verify greedy 1-path search completes cleanly without crash."
//!
//! ADAPTATION: the efSearch analog is `PathBudget.nprobe` (lists probed).
//! The clean-completion contract holds and is pinned green: nprobe=1
//! answers well-formed (<= k, sorted, unique, in-domain, finite), the work
//! accounting shows exactly ONE list searched, nprobe=0 clamps to 1 (never
//! a zero-division), and recall degradation at the minimum beam is REPORTED.
//!
//! FINDING (F-CL-4, kept red, bounded): the 1-path beam does not FOLLOW THE
//! QUERY — `routing::probe_order_into` guards the selection with
//! `if n > 1`, so at nprobe=1 the probe set is always `dists[0]` (centroid
//! 0) regardless of which centroid is nearest. Repro (deterministic):
//! ```ignore
//! let dists = index.coarse_distances(&query);
//! // dists = [1.6e9 (centroid 0), ..., 0.34 (centroid 4), ...]
//! routing::probe_order(&dists, 1) // -> [(bits(dists[0]), 0)]  WRONG
//! routing::probe_order(&dists, 2) // -> [(bits(0.34), 4), ...] correct
//! ```
//! A 1-probe search on any corpus therefore always scans list 0: self-
//! retrieval at nprobe=1 fails for every row outside list 0, and the
//! latency/recall of the minimum beam is that of a fixed list. Discovered
//! by items 88/103 (2026-11-19). The red leg turns green the moment the
//! `n == 1` case selects the argmin like every other case.

use crate::cx34::*;
use proxicord::engines::routing::probe_order;

#[test]
fn item_103_nprobe1_completes_cleanly_and_accounts_one_cell() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 1103);
    let cfg = fast_cfg(n, d);
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);
    let b1 = PathBudget {
        nprobe: 1,
        ..budget
    };

    // Clean completion at the minimum beam (the item's primary contract).
    for qi in (0..n).step_by(40) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let (hits, st) = engine
            .search(&index, &q, 10, &b1, ExecutionPath::Balanced)
            .expect("nprobe=1 must complete cleanly");
        assert_eq!(st.cells_searched, 1, "exactly one list searched");
        assert!(
            hits.len() <= 10,
            "the 1-list pool may under-fill K (got {})",
            hits.len()
        );
        assert_sorted_unique(&hits);
        for (id, dist) in &hits {
            assert!(
                *id < n as u32 && dist.is_finite(),
                "no garbage at the minimum beam"
            );
        }
    }

    // The nprobe clamp: 0 -> 1 (never a zero-division).
    let b0 = PathBudget {
        nprobe: 0,
        ..budget
    };
    let q = vectors[..d].to_vec();
    let (hits, st) = engine
        .search(&index, &q, 5, &b0, ExecutionPath::Balanced)
        .expect("nprobe=0 clamps to 1");
    assert_eq!(
        st.cells_searched, 1,
        "the clamp must yield exactly one list"
    );
    assert!(hits.len() <= 5);

    // Recall degradation at the minimum beam: REPORTED (the beam tradeoff).
    let mut total = 0.0f64;
    let mut queries = 0usize;
    for qi in (0..n).step_by(40) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let (hits, _) = engine
            .search(&index, &q, 10, &b1, ExecutionPath::Balanced)
            .expect("report sweep");
        let truth = brute_f64(&vectors, d, &q, 10);
        total += recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        queries += 1;
    }
    println!(
        "item 103 (informational): nprobe=1 avg recall@10 = {:.3} over {queries} queries \
         (depression includes the F-CL-4 fixed-list routing)",
        total / queries as f64
    );
}

#[test]
fn item_103_finding_nprobe1_must_probe_the_nearest_list() {
    let d = 16usize;
    let n = 1200usize;
    let vectors = corpus(n, d, 2103);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 24;
    cfg.index.kmeans_iters = 6;
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);
    let b1 = PathBudget {
        nprobe: 1,
        ..budget
    };

    // The pure-function repro: the 1-probe order must be the argmin list.
    let q = vectors[500 * d..501 * d].to_vec();
    let dists = index.coarse_distances(&q);
    let nearest = dists
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
        .map(|(i, _)| i)
        .expect("dists");
    let order = probe_order(&dists, 1);
    assert_eq!(
        order,
        vec![((dists[nearest].to_bits()), nearest)],
        "FINDING (item 103 / F-CL-4): probe_order(&dists, 1) must select the ARGMIN list \
         (expected list {nearest}), but probe_order_into guards its selection with \
         `if n > 1` and returns dists[0] verbatim at nprobe=1. Repro: \
         probe_order(&index.coarse_distances(&q), 1) on any corpus — it always yields \
         list 0. The 2-probe case selects correctly; only the minimum beam is broken."
    );

    // The pipeline consequence: the scanned list must be the nearest list
    // (observed through the scanned-vector count, which equals the probed
    // list's size).
    let offs = index.list_offsets();
    let expected_size = (offs[nearest + 1] - offs[nearest]) as usize;
    let (_, st) = engine
        .search(&index, &q, 5, &b1, ExecutionPath::Balanced)
        .expect("1-probe search");
    assert_eq!(
        st.scanned_vectors,
        expected_size,
        "FINDING (item 103 / F-CL-4): a 1-probe search must scan the NEAREST list \
         (list {nearest}, {expected_size} rows) — it scans list 0 ({} rows) instead, \
         routing the minimum beam to a fixed list independent of the query",
        offs[1] - offs[0]
    );
}
