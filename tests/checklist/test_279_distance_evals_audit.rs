//! Checklist item 279 — Distance Computations Per Query (NDC) Audit.
//!
//! N/A (no graph distance evaluations to log) + the honest IVF invariant:
//| per-query WORK (the distance-computation analogs: candidates_scored,
//| scanned_vectors, rerank_count) never spikes 100x over the median
//| across 1000 queries, and the scanned ceiling respects the corpus size.
//| Measured averages/maxes REPORTED.

use crate::cx689::*;

#[test]
fn item_279_distance_evals_audit() {
    let dim = 16;
    let n = 1200;
    let engine = engine_cpu(n, dim, 279);
    let cv = corpus(n, dim, 279);

    let mut scored = Vec::new();
    let mut scanned = Vec::new();
    let mut rerank = Vec::new();
    for i in 0..1000 {
        let q = row(&cv, dim, (i * 41 + 7) % n).to_vec();
        let r = engine.search(&q, 10).expect("audit query");
        scored.push(r.stats.candidates_scored);
        scanned.push(r.stats.scanned_vectors);
        rerank.push(r.stats.rerank_count);
    }
    let median = |mut v: Vec<usize>| {
        v.sort_unstable();
        v[v.len() / 2]
    };
    let (s_med, s_max) = (median(scored.clone()), *scored.iter().max().unwrap());
    let (sc_med, sc_max) = (median(scanned.clone()), *scanned.iter().max().unwrap());
    let (r_med, r_max) = (median(rerank.clone()), *rerank.iter().max().unwrap());
    println!(
        "item 279: scored med={s_med} max={s_max}; scanned med={sc_med} max={sc_max}; \
         rerank med={r_med} max={r_max}"
    );
    assert!(
        (s_max as f64) <= (s_med.max(1) as f64) * 100.0,
        "candidates_scored spiked 100x: med {s_med} max {s_max}"
    );
    assert!(
        (sc_max as f64) <= (sc_med.max(1) as f64) * 100.0,
        "scanned_vectors spiked 100x: med {sc_med} max {sc_max}"
    );
    assert!(
        (r_max as f64) <= (r_med.max(1) as f64) * 100.0,
        "rerank_count spiked 100x: med {r_med} max {r_max}"
    );
    assert!(sc_max <= n, "scanned {} exceeds the corpus {n}", sc_max);
}
