//! Checklist item 255 — All-Identical Dataset (20,000 Identical Vectors).
//!
//! REAL (EXTENDS stress_suite's small identical-corpus probe): 20k EXACT
//| duplicate rows within the suite budget. Pinned: (a) the build COMPLETES
//| (bounded 120 s detector on a throwaway thread — a quadratic
//| neighbor-pruning blowup or a degenerate-kmeans wedge would trip it, and
//| a panic inside cannot hang the suite); (b) after the build, k=100
//| searches return 100 sorted, unique, in-domain hits with finite
//| distances; (c) the base query's own distance is ~0; (d) a fresh
//| rebuild is deterministic (identical answers).

use crate::cx689::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[test]
fn item_255_all_identical_20k() {
    let dim = 16;
    let n = 20_000;
    let base: Vec<f32> = (0..dim).map(|j| 1.0 + j as f32 * 0.125).collect();
    let data: Vec<f32> = base.repeat(n);

    let done = Arc::new(AtomicBool::new(false));
    let done2 = done.clone();
    let data2 = data.clone();
    let built_engine = Arc::new(std::sync::Mutex::new(None::<ProxicordEngine>));
    let be2 = built_engine.clone();

    let completed = completes_within(
        move || {
            let mut e = ProxicordEngine::new(small_config(n, dim));
            e.build(data2, dim)
                .unwrap_or_else(|err| panic!("identical-corpus build refused: {err}"));
            *be2.lock().unwrap() = Some(e);
            done2.store(true, Ordering::Relaxed);
        },
        120,
    );
    assert!(
        completed,
        "FINDING CANDIDATE (item 255): the 20k all-identical build did not \
         complete within 120 s (quadratic blowup or degenerate-kmeans wedge \
         — the bounded detector fired; a panic inside would print above). \
         Repro: 20000 identical rows, small_config, engine build."
    );
    assert!(done.load(Ordering::Relaxed));

    let e = built_engine.lock().unwrap().take().expect("built engine");
    let q = base.clone();
    let r = e.search(&q, 100).expect("identical-corpus search");
    assert_eq!(r.hits.len(), 100, "k=100 must return 100 hits");
    assert_hits_sorted_unique(&r.hits);
    for h in &r.hits {
        assert!((h.id as usize) < n, "id {} out of domain", h.id);
        assert!(
            h.distance.is_finite(),
            "non-finite distance under identical data"
        );
    }
    assert!(
        r.hits[0].distance.abs() < 1e-2,
        "the base query's own distance must be ~0, got {}",
        r.hits[0].distance
    );

    // (d) Deterministic rebuild.
    let mut e2 = ProxicordEngine::new(small_config(n, dim));
    e2.build(data, dim).expect("rebuild");
    let r2 = e2.search(&q, 100).expect("rebuild search");
    assert_eq!(
        r.hits, r2.hits,
        "identical-corpus rebuild must answer identically"
    );
}
