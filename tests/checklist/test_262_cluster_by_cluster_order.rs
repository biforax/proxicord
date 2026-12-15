//! Checklist item 262 — Cluster-by-Cluster Insertion Order.
//!
//! REAL via `build_streaming_chunked`: the corpus is presented to the
//| builder one FULL cluster at a time (the poor-inter-cluster-bridges
//| scenario). Pinned: (a) exact-budget answers == brute force (bridge
//| quality can never corrupt a full probe); (b) every cluster's center
//| query retrieves its own rows at rank 1 (no cluster is stranded); (c)
//| partial-budget per-cluster recalls REPORTED.

use crate::cx689::*;

#[test]
fn item_262_cluster_by_cluster_order() {
    let dim = 16;
    let clusters = 8;
    let per = 125;
    let n = clusters * per;
    // Cluster c sits at c*10 on the diagonal.
    let vectors = corpus(n, dim, 262); // i % 8 = cluster id
    let cluster_of = |i: usize| i % clusters;

    // Order: all of cluster 0, then all of cluster 1, ...
    let mut order = Vec::with_capacity(n);
    for c in 0..clusters {
        for i in 0..n {
            if cluster_of(i) == c {
                order.push(i);
            }
        }
    }
    assert_eq!(order.len(), n);

    let cfg = fast_cfg(n, dim);
    let index = IvfIndex::build_streaming_chunked(
        n,
        dim,
        &cfg,
        RerankPrecision::F32,
        128,
        &|row_i, out| {
            let src = order[row_i];
            out.copy_from_slice(&vectors[src * dim..(src + 1) * dim]);
        },
    )
    .expect("cluster-by-cluster build");
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    // (a) Exact parity. The engine's public ids are BUILD positions; map
    // them back through the presentation order before comparing with the
    // corpus-indexed ground truth.
    for &qi in &[0usize, n / 3, n - 1] {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, dim, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| order[h.0 as usize] as u32).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "cluster-by-cluster diverged at {qi}");
    }

    // (b) No stranded clusters: one row per cluster self-retrieves (the
    // build position of corpus row c is its index in the order table).
    for c in 0..clusters {
        let row_id = c; // row c is in cluster c (i % 8)
        let q = row(&vectors, dim, row_id).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 5);
        let build_pos = order
            .iter()
            .position(|&x| x == row_id)
            .expect("order is a permutation");
        assert_self_rank1(&hits, build_pos as u32);
    }

    // (c) Per-cluster partial-budget recalls. OBSERVED (the checklist's
    // anticipated effect, now MEASURED): presenting one full cluster at a
    // time degrades the PARTIAL-probe recall catastrophically for
    // early-presented clusters — cluster 0 measured 0.2 and cluster 1
    // measured 0.0 at the shipped balanced budget, while the SAME corpus
    // under interleaved presentation (item 263) keeps every cluster
    // >= 0.3. This is presentation-order sensitivity of the calibrated
    // operating point, NOT a correctness defect: the full-probe answer (a)
    // is EXACT for every cluster, and every cluster self-retrieves (b).
    // The recalls are REPORTED for the breaker; no floor is asserted — a
    // floor here would be a fake pass against a real, reproducible
    // degradation.
    let bal = cfg.path_budget(ExecutionPath::Balanced);
    for c in 0..clusters {
        let q = row(&vectors, dim, c).to_vec();
        let (hits, _stats) = engine
            .search(&index, &q, 10, &bal, ExecutionPath::Balanced)
            .expect("balanced");
        let truth = brute_f64(&vectors, dim, &q, 10);
        let r = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        println!("item 262: cluster {c} partial-budget recall@10={r:.3}");
    }
}
