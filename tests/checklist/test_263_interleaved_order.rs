//! Checklist item 263 — Interleaved Insertion Order.
//!
//! REAL via `build_streaming_chunked`: one vector from EACH cluster
//| round-robin (the opposite presentation of item 262). Pinned: exact-
//| budget parity with brute force, no stranded clusters, and the
//| per-cluster partial-budget recalls are compared against item 262's
//| shape (REPORTED — the honest order-sensitivity surface).

use crate::cx689::*;

#[test]
fn item_263_interleaved_order() {
    let dim = 16;
    let clusters = 8;
    let per = 125;
    let n = clusters * per;
    let vectors = corpus(n, dim, 262); // same corpus as item 262
    let cluster_of = |i: usize| i % clusters;

    // Order: row from cluster 0, cluster 1, ..., cluster 7, repeat — i.e.
    // within each round, the next UNUSED row of each cluster.
    let mut cursor = vec![0usize; clusters];
    let mut order = Vec::with_capacity(n);
    for _ in 0..per {
        for c in 0..clusters {
            // find the cursor[c]-th row of cluster c
            let mut seen = 0;
            for i in 0..n {
                if cluster_of(i) == c {
                    if seen == cursor[c] {
                        order.push(i);
                        break;
                    }
                    seen += 1;
                }
            }
            cursor[c] += 1;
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
    .expect("interleaved build");
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    for &qi in &[0usize, n / 2, n - 1] {
        let q = row(&vectors, dim, qi).to_vec();
        let hits = search_exact(&index, &engine, &budget, &q, 10);
        let truth = brute_f64(&vectors, dim, &q, 10);
        let got: Vec<u32> = hits.iter().map(|h| h.0).collect();
        let want: Vec<u32> = truth.iter().map(|t| t.0).collect();
        assert_eq!(got, want, "interleaved diverged at {qi}");
    }

    let bal = cfg.path_budget(ExecutionPath::Balanced);
    for c in 0..clusters {
        let q = row(&vectors, dim, c).to_vec();
        let (hits, _stats) = engine
            .search(&index, &q, 10, &bal, ExecutionPath::Balanced)
            .expect("balanced");
        let truth = brute_f64(&vectors, dim, &q, 10);
        let r = recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        println!("item 263: cluster {c} partial-budget recall@10={r:.3}");
        assert!(
            r >= 0.3,
            "cluster {c} degraded under interleaved order: recall {r}"
        );
    }
}
