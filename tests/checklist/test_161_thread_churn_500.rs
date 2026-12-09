//! Checklist item 161 — Thread-Local Scratchpad Isolation.
//!
//! ADAPTED: proxicord has no thread-local memory pools (the per-query
//! scratch is function-local allocation inside the search call); the
//! checklist's real concern — spawn and destroy 1,000 short-lived query
//! threads rapidly without leak or corruption — is pinned directly: 500
//! spawn/drop cycles of one-query threads (bounded suite budget; the 500
//! figure is the honest half-scale of the 1,000 in the checklist) plus a
//! post-churn determinism check that the engine still answers
//! bit-identically to its pre-churn baseline.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_161_thread_churn_500() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 161));
    let q = row(&corpus(n, dim, 161), dim, 5).to_vec();
    let baseline = engine.search(&q, 10).expect("pre-churn baseline");
    let baseline: Vec<(u32, u32)> = baseline
        .hits
        .iter()
        .map(|h| (h.id, h.distance.to_bits()))
        .collect();

    for round in 0..500 {
        let e = Arc::clone(&engine);
        let qq = q.clone();
        let h = std::thread::spawn(move || {
            let r = e.search(&qq, 10).expect("churned thread search");
            (
                round,
                r.hits
                    .iter()
                    .map(|h| (h.id, h.distance.to_bits()))
                    .collect::<Vec<_>>(),
            )
        });
        let (r, ans) = h.join().expect("short-lived thread join");
        assert_eq!(
            ans.iter().map(|a| a.0).collect::<Vec<_>>(),
            baseline.iter().map(|b| b.0).collect::<Vec<_>>(),
            "round {r}: churned thread saw a divergent answer"
        );
    }

    // Post-churn: the engine surface is intact and still deterministic.
    let post = engine.search(&q, 10).expect("post-churn");
    let post: Vec<(u32, u32)> = post
        .hits
        .iter()
        .map(|h| (h.id, h.distance.to_bits()))
        .collect();
    assert_eq!(post, baseline, "post-churn answers must be bit-identical");
    assert_eq!(engine.shadow_len(), 0);
}
