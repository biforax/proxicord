//! Phase 07: concurrent read-path validation on one shared engine.
//!
//! The engine's index state is behind an `RwLock`; searches take the read
//! path and own their result buffers. This test checks result isolation and
//! determinism across threads. It does not claim data-race freedom by itself.

use std::sync::Arc;
use std::thread;

use proxicord::api::ProxicordEngine;
use proxicord::engines::config::L2Config;

fn shared_engine() -> Arc<ProxicordEngine> {
    let dim = 16usize;
    let n = 512usize;
    let vectors: Vec<f32> = (0..n * dim)
        .map(|i| ((i * 43 + 17) % 251) as f32 * 0.01)
        .collect();
    let mut engine = ProxicordEngine::new(L2Config::from_shape(n, dim));
    engine.build(vectors, dim).expect("build");
    Arc::new(engine)
}

#[test]
fn concurrent_searches_are_isolated_and_deterministic() {
    let engine = shared_engine();
    let queries: Vec<Vec<f32>> = (0..8)
        .map(|q| {
            (0..16)
                .map(|d| ((q * 19 + d * 7) % 101) as f32 * 0.01)
                .collect()
        })
        .collect();

    // Baseline per query, single-threaded.
    let baseline: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("baseline")
                .hits
                .iter()
                .map(|h| h.id)
                .collect()
        })
        .collect();

    let mut handles = Vec::new();
    for t in 0..8 {
        let engine = Arc::clone(&engine);
        let queries = queries.clone();
        let baseline = baseline.clone();
        handles.push(thread::spawn(move || {
            for round in 0..50 {
                let qi = (t + round) % queries.len();
                let hits = engine.search(&queries[qi], 10).expect("concurrent search");
                let ids: Vec<u32> = hits.hits.iter().map(|h| h.id).collect();
                assert_eq!(ids, baseline[qi], "query {qi} changed under concurrency");
                assert!(hits.hits.iter().all(|h| h.id < 512));
            }
        }));
    }
    for h in handles {
        h.join().expect("worker must not panic");
    }
}

#[test]
fn independent_engines_do_not_share_state() {
    let a = shared_engine();
    let b = shared_engine();
    let q = vec![0.25f32; 16];
    let ra = a.search(&q, 5).expect("a");
    let rb = b.search(&q, 5).expect("b");
    let ia: Vec<u32> = ra.hits.iter().map(|h| h.id).collect();
    let ib: Vec<u32> = rb.hits.iter().map(|h| h.id).collect();
    assert_eq!(ia, ib, "identical builds must answer identically");
}
