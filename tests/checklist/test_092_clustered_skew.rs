//! Checklist item 92 — Clustered Skew (99% in 1 Cluster, 1% Outliers).
//!
//! "Query inside the dense cluster and inside the sparse outlier cluster;
//! check both recalls."
//!
//! Native mapping (IVF-partitioned corpus): n=2000 with 1980 rows in one
//! dense blob and 20 outliers far away (1%). Pinned: BOTH sides answer
//! exactly under the full budget — dense-cluster recall@10 == 1.0 (vs f64
//! truth) and every outlier self-retrieves at rank 1 despite being 0.05% of
//! the corpus; the outlier cluster is not swamped by the mass. Also
//! reported: the low-probe (nprobe=1) behavior on an outlier query — the
//! documented small-probe risk for extreme skew, measured, not asserted.
//! Status: IMPLEMENTED.

use crate::cx34::*;

/// 99% of rows in a blob around 0, 1% (every 100th row) 500 units out.
fn skewed(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(n * d);
    for i in 0..n {
        let outlier = i % 100 == 99;
        for _ in 0..d {
            let r = lcg(&mut s);
            v.push(if outlier { 500.0 + r * 0.5 } else { r * 0.5 });
        }
    }
    v
}

#[test]
fn item_092_skew_both_sides_retrieve_exactly() {
    let d = 16usize;
    let n = 2000usize;
    let vectors = skewed(n, d, 1092);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 32;
    cfg.index.kmeans_iters = 6;
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // Dense side: recall@10 == 1.0 vs f64 truth on 10 sampled dense queries.
    for qi in [0usize, 200, 500, 900, 1200, 1500, 1900] {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        assert_wellformed(&hits, 10, n);
        let truth = brute_f64(&vectors, d, &q, 10);
        assert_eq!(
            recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>()),
            1.0,
            "dense-cluster recall@10 must be exact (query {qi})"
        );
        assert!(
            hits.iter().all(|(id, _)| id % 100 != 99),
            "dense answers stay local"
        );
    }

    // Sparse side: EVERY outlier self-retrieves at rank 1 (all 20).
    for qi in (99..n).step_by(100) {
        let q = vectors[qi * d..(qi + 1) * d].to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        assert_eq!(
            hits[0].0, qi as u32,
            "outlier {qi} must self-retrieve at rank 1"
        );
        assert!(hits[0].1.abs() < 1e-3, "outlier self distance ~0");
        assert!(
            hits.iter().take(3).all(|(id, _)| id % 100 == 99),
            "the outlier's nearest neighbors must be its fellow outliers"
        );
    }

    // REPORTED (not asserted): one-probe behavior on an outlier query — the
    // small-probe risk under extreme skew.
    let b1 = PathBudget {
        nprobe: 1,
        ..budget
    };
    let qo = vectors[99 * d..100 * d].to_vec();
    let (hits1, st) = engine
        .search(&index, &qo, 5, &b1, ExecutionPath::Balanced)
        .expect("one-probe outlier query");
    println!(
        "item 92 (informational): nprobe=1 outlier query -> {} hits, cells={}, self rank1={}",
        hits1.len(),
        st.cells_searched,
        hits1.first().map(|h| h.0 == 99).unwrap_or(false)
    );
}
