//! Checklist item 107 — Monotonic Latency vs efSearch.
//!
//! "Sweep efSearch across [10, 20, 40, 80, 160, 320] and assert p50 latency
//! increases smoothly without sudden cliffs."
//!
//! ADAPTATION: nprobe sweep [16, 64, 128, 192, 256] on a uniform corpus
//! (n=8000, 256 lists — the scan work must dominate the noise, so the
//! largest checklist-budget corpus rides here). Per-query latency is taken
/// from `stats.total_us` (the engine's own accounting) averaged over 50
/// queries per point. The honest noise-tolerant contract: the WIDEST probe
/// is measurably slower than the narrowest (the scan cost is real), NO step
/// cliffs above 10x the previous step, and every query completes within a
/// hard bound. Strict per-step monotonicity is NOT asserted — at
/// sub-millisecond scale, host jitter swamps the step deltas (disclosed).
/// Status: ADAPTED.

use crate::cx34::*;

#[test]
fn item_107_latency_grows_with_nprobe_without_cliffs() {
    let d = 16usize;
    let n = 8000usize;
    let vectors = uniform(n, d, 1107, 4.0);
    let mut cfg = fast_cfg(n, d);
    cfg.index.nlist = 256;
    cfg.index.kmeans_iters = 6;
    cfg.index.pq_iters = 6;
    let index = build(&vectors, d, &cfg);
    let built = nlist_built(&index, d);
    assert_eq!(built, 256);
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);

    let mut avgs = Vec::new();
    for nprobe in [16usize, 64, 128, 192, 256] {
        let b = PathBudget { nprobe, ..budget };
        let mut sum = 0.0f64;
        for qi in (0..n).step_by(160) {
            let q = vectors[qi * d..(qi + 1) * d].to_vec();
            let (_, st) = engine
                .search(&index, &q, 10, &b, ExecutionPath::Balanced)
                .expect("latency sweep query");
            assert!(
                st.total_us < 500_000,
                "a single query must stay bounded ({}us at nprobe={nprobe})",
                st.total_us
            );
            sum += st.total_us as f64;
        }
        let avg = sum / ((n + 159) / 160) as f64;
        avgs.push(avg);
        println!("item 107: nprobe={nprobe} -> avg latency = {avg:.0}us");
    }

    // The endpoints: the widest probe must cost more than the narrowest
    // (the scan work is real, not noise).
    assert!(
        avgs[4] > avgs[0],
        "nprobe=256 must cost more than nprobe=16 ({} vs {})",
        avgs[4],
        avgs[0]
    );
    // No sudden cliffs: no step jumps more than 10x the previous step.
    for w in avgs.windows(2) {
        assert!(
            w[1] <= w[0] * 10.0 + 1_000.0,
            "latency cliff: {} -> {}",
            w[0],
            w[1]
        );
    }
}
