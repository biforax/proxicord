//! Checklist item 106 — Monotonic Recall vs efSearch.
//!
//! "Sweep efSearch across [10, 20, 40, 80, 160, 320] and assert recall
//! increases monotonically."
//!
//! ADAPTATION to the engine's real knob: the nprobe sweep [16, 64, 128,
//! 192, 256] over a UNIFORM corpus (n=4000, 256 lists — the discriminating
/// distribution; clustered corpora saturate at nprobe=16). Recall@100 must
/// be NON-DECREASING across the sweep — probing more lists is a superset
/// operation, so any decrease is a real defect. Measured values are printed
/// for the breaker. Status: IMPLEMENTED (adapted sweep points + scale).
use crate::cx34::*;

#[test]
fn item_106_recall_monotonic_in_nprobe() {
    let d = 16usize;
    let n = 4000usize;
    let vectors = uniform(n, d, 1106, 4.0);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 256;
    cfg.index.kmeans_iters = 6;
    cfg.index.pq_iters = 6;
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    assert_eq!(built, 256, "the sweep needs the full 256-list partitioning");
    let engine = RetrievalEngine::new(cfg.pipeline.clone());

    // Ground truth top-100 for 24 spread queries (computed once).
    let mut truths = Vec::new();
    for qi in 0..24usize {
        let off = qi * 167;
        let q = vectors[off * d..(off + 1) * d].to_vec();
        let truth = brute_f64(&vectors, d, &q, 100);
        truths.push((q, truth));
    }

    let mut prev = -1.0f64;
    for nprobe in [16usize, 64, 128, 192, 256] {
        let b = PathBudget {
            nprobe,
            ..exact_budget(built, n)
        };
        let mut total = 0.0f64;
        for (q, truth) in &truths {
            let (hits, _) = engine
                .search(&index, q, 100, &b, ExecutionPath::Balanced)
                .expect("sweep query must answer");
            assert!(hits.len() <= 100 && !hits.is_empty());
            total += recall_at(&hits, &truth.iter().map(|t| t.0).collect::<Vec<_>>());
        }
        let avg = total / truths.len() as f64;
        println!("item 106: nprobe={nprobe} -> avg recall@100 = {avg:.4}");
        assert!(
            avg >= prev,
            "recall@100 must be non-decreasing in nprobe: {avg} < {prev} at nprobe={nprobe}"
        );
        prev = avg;
    }
    assert!(
        prev > 0.90,
        "the sweep must actually discriminate (final recall {prev})"
    );
}
