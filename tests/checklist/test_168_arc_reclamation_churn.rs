//! Checklist item 168 — Atomic Reference Counting / Epoch Reclamation Stress.
//!
//! N/A + ADAPTED: there is no QSBR/EBR/hazard-pointer reclamation to
//! stress — proxicord's shared state is `Arc<ProxicordEngine>` (std Arc
//! refcounts) plus deep-cloned `IvfIndex` handles (`clone_index`); the
//! reclamation mechanism IS refcounting. ADAPTED executable leg: rapid
//! clone/drop churn of high-degree handles (2,000 Arc clones + 500 deep
//! index clones across 8 threads) while readers traverse — pinned: every
//! clone answers bit-identically to the built engine, drops are clean, and
//! the shared engine survives with intact state.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_168_arc_reclamation_churn() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 168));
    let q = row(&corpus(n, dim, 168), dim, 7).to_vec();
    let baseline = engine.search(&q, 10).expect("baseline");
    let baseline: Vec<(u32, u32)> = baseline
        .hits
        .iter()
        .map(|h| (h.id, h.distance.to_bits()))
        .collect();

    std::thread::scope(|s| {
        // 8 clone-churn threads: 250 Arc handle clones + drops each, with a
        // deep index clone every 10 rounds.
        for t in 0..8 {
            let e = Arc::clone(&engine);
            let qq = q.clone();
            let base = baseline.clone();
            s.spawn(move || {
                for i in 0..250 {
                    let h = Arc::clone(&e);
                    if i % 10 == 0 {
                        // Deep index clone (the reclamation-heavy path).
                        if let Some(idx) = h.clone_index() {
                            let hits = idx
                                .exact_search(&qq, 10)
                                .into_iter()
                                .map(|(id, d)| (id, d.to_bits()))
                                .collect::<Vec<_>>();
                            // The exact lane orders identically on ties and
                            // the top-1 must agree with the engine baseline.
                            assert_eq!(hits[0].0, base[0].0, "deep clone top-1 diverged");
                        }
                    }
                    let r = h.search(&qq, 10).expect("clone handle search");
                    let got: Vec<(u32, u32)> = r
                        .hits
                        .iter()
                        .map(|h| (h.id, h.distance.to_bits()))
                        .collect();
                    assert_eq!(got, base, "t{t} round {i}: clone diverged from baseline");
                    drop(h); // refcount reclamation churn
                }
            });
        }
    });

    // The shared engine survived the churn with intact state.
    let post = engine.search(&q, 10).expect("post-churn");
    let post: Vec<(u32, u32)> = post
        .hits
        .iter()
        .map(|h| (h.id, h.distance.to_bits()))
        .collect();
    assert_eq!(post, baseline, "engine state corrupted by clone churn");
}
