//! Checklist item 280 — Recall Curve Monotonicity (no unexpected dips).
//!
//! REAL: across an nprobe sweep (the IVF analog of the checklist's
//| efSearch sweep) with the WHOLE corpus on the rerank axis, the recall@k
//| curve can only improve as nprobe grows (the probed candidate pool is a
//| superset at every step — mathematically monotone for IVF + F32
//| rerank). Pinned per k in {1, 10, 100}: recall non-decreasing across
//| nprobe [1, 2, 4, 8, 16...] (1e-9 slack); the count-monotonicity
//| |got_k ∩ truth_k| (superset property: got@1 ⊆ got@10 ⊆ got@100 from
//| the same pool); the full recall table is REPORTED. NOTE: the raw
//| recall@1 <= recall@10 NUMBERS are NOT asserted — recall@k normalizes
//| by k, so the normalized values are not structurally ordered; the
//| count-based superset property IS.

use crate::cx689::*;

#[test]
fn item_280_recall_monotonicity_no_dips() {
    let dim = 16;
    let n = 1000;
    let vectors = corpus(n, dim, 280);
    let cfg = fast_cfg(n, dim);
    let index = build(&vectors, dim, &cfg);
    let built = nlist_built(&index, dim);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    assert!(built >= 8, "the sweep needs a list count >= 8");

    let queries: Vec<Vec<f32>> = (0..25)
        .map(|i| row(&vectors, dim, (i * 43 + 11) % n).to_vec())
        .collect();
    let truths: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            let t = brute_f64(&vectors, dim, q, 100);
            t.into_iter().map(|(id, _)| id).collect::<Vec<u32>>()
        })
        .collect();

    let ks = [1usize, 10, 100];
    let nprobes: Vec<usize> = [1usize, 2, 4, 8]
        .into_iter()
        .chain((16..=built).step_by((built / 16).max(1)))
        .collect();

    let mut table: Vec<Vec<f64>> = Vec::new(); // [nprobe][k] -> recall
    for &np in &nprobes {
        let budget = PathBudget {
            nprobe: np.min(built),
            candidate_top: 1 << 20,
            rerank_top: n, // the WHOLE corpus on the rerank axis
            max_scored_vectors: 1 << 30,
            time_budget_us: 0,
        };
        let mut row = Vec::new();
        for (ki, &k) in ks.iter().enumerate() {
            let mut sum = 0.0f64;
            for (qi, q) in queries.iter().enumerate() {
                let (hits, _stats) = engine
                    .search(&index, q, k, &budget, ExecutionPath::Balanced)
                    .unwrap_or_else(|e| panic!("nprobe {np} k {k}: {e}"));
                let truth_k = &truths[qi][..k];
                sum += recall_at(&hits, truth_k);
            }
            row.push(sum / queries.len() as f64);
            let _ = ki;
        }
        table.push(row);
    }

    // REPORT the full table.
    for (np_i, np) in nprobes.iter().enumerate() {
        println!(
            "item 280: nprobe={np:>3} recall@1={:.4} @10={:.4} @100={:.4}",
            table[np_i][0], table[np_i][1], table[np_i][2]
        );
    }

    // (a) Per-k monotonicity in nprobe (no dips — 1e-9 slack).
    for (ki, k) in ks.iter().enumerate() {
        for (np_i, w) in table.windows(2).enumerate() {
            assert!(
                w[1][ki] >= w[0][ki] - 1e-9,
                "recall@{k} DIPPED: nprobe {} -> {} recall {:.4} -> {:.4}",
                nprobes[np_i],
                nprobes[np_i + 1],
                w[0][ki],
                w[1][ki]
            );
        }
    }

    // (b) The superset property at full probe: got@1 ⊆ got@10 ⊆ got@100
    // (same pool, same deterministic ordering).
    let budget = exact_budget(built, n);
    for (qi, q) in queries.iter().take(5).enumerate() {
        let h1 = search_exact(&index, &engine, &budget, q, 1);
        let h10 = search_exact(&index, &engine, &budget, q, 10);
        let h100 = search_exact(&index, &engine, &budget, q, 100);
        let s1: std::collections::HashSet<u32> = h1.iter().map(|h| h.0).collect();
        let s10: std::collections::HashSet<u32> = h10.iter().map(|h| h.0).collect();
        let s100: std::collections::HashSet<u32> = h100.iter().map(|h| h.0).collect();
        assert!(
            s1.is_subset(&s10) && s10.is_subset(&s100),
            "query {qi}: the answer sets must nest (@1 ⊆ @10 ⊆ @100)"
        );
        let _ = truths[qi].len();
    }
}
