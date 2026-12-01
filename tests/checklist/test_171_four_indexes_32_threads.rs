//! Checklist item 171 — Multiple Independent Indexes in Same Process.
//!
//! REAL: 4 separate engines (distinct corpora/seeds) built in one process,
//! queried concurrently across 32 threads. Pinned: (a) no cross-index
//! bleed — every answer equals the engine's own sequential baseline
//! (an immutable index's answers are a pure function of its corpus); (b)
//! no deadlock under 32 threads across 4 handles; (c) all 4 indexes
//! complete bounded workloads.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_171_four_indexes_32_threads() {
    let dim = 16;
    let n = 900;
    let engines: Vec<Arc<ProxicordEngine>> = (0..4)
        .map(|i| {
            let e = engine_cpu(n, dim, 1710 + i as u64);
            Arc::new(e)
        })
        .collect();

    // Per-engine sequential baselines (query sets differ per engine).
    let per_engine_queries: Vec<Vec<Vec<f32>>> = (0..4)
        .map(|i| {
            let cv = corpus(n, dim, 1710 + i as u64);
            (0..16)
                .map(|q| row(&cv, dim, (q * 41 + i * 7) % n).to_vec())
                .collect()
        })
        .collect();
    let baselines: Vec<Vec<Vec<u32>>> = (0..4)
        .map(|i| {
            per_engine_queries[i]
                .iter()
                .map(|q| {
                    engines[i]
                        .search(q, 10)
                        .expect("baseline")
                        .hits
                        .iter()
                        .map(|h| h.id)
                        .collect()
                })
                .collect()
        })
        .collect();

    let engines = Arc::new(engines);
    let per_engine_queries = Arc::new(per_engine_queries);
    let baselines = Arc::new(baselines);

    std::thread::scope(|s| {
        for t in 0..32 {
            let engines = Arc::clone(&engines);
            let queries = Arc::clone(&per_engine_queries);
            let baselines = Arc::clone(&baselines);
            s.spawn(move || {
                for r in 0..32 {
                    let i = (t + r) % 4;
                    let q = &queries[i][r % queries[i].len()];
                    let ans = engines[i]
                        .search(q, 10)
                        .unwrap_or_else(|err| panic!("t{t} engine {i}: {err}"));
                    let got: Vec<u32> = ans.hits.iter().map(|h| h.id).collect();
                    assert_eq!(
                        got,
                        baselines[i][r % queries[i].len()],
                        "t{t}: engine {i} answer diverged from its own baseline \
                         (cross-index bleed or torn state)"
                    );
                }
            });
        }
    });
}
