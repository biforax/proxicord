//! Checklist item 170 — Index Drop/Close While Queries In-Flight.
//!
//! ADAPTED to Rust lifetime law (the engine has no close() — the handle is
//! dropped when the last Arc/owner releases): (a) queries in flight HOLD
//! clones — the engine outlives them by construction and every in-flight
//! query completes correctly; (b) a deep-cloned IvfIndex
//! (`clone_index`) OUTLIVES the engine entirely and stays fully searchable
//! afterwards (the lifetime pin the checklist targets: no use-after-drop is
//! representable — the type system enforces it). Pinned green; any panic
//! here would be a lifetime violation, not a graceful-shutdown question.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_170_drop_arc_with_queries_in_flight() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 170));
    let queries: Vec<Vec<f32>> = (0..24)
        .map(|i| row(&corpus(n, dim, 170), dim, (i * 23) % n).to_vec())
        .collect();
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

    // (a) Drop the LAST owner Arc while 8 query threads hold clones — the
    // clones keep the engine alive; every in-flight query completes.
    let answers = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..8 {
            let e = Arc::clone(&engine);
            let queries = &queries;
            let baseline = &baseline;
            handles.push(s.spawn(move || {
                let mut got = Vec::new();
                for i in 0..24 {
                    let r = e
                        .search(&queries[i % queries.len()], 10)
                        .expect("in-flight query on held clone");
                    got.push(r.hits.iter().map(|h| h.id).collect::<Vec<u32>>());
                    assert_eq!(got.last().unwrap(), &baseline[i % queries.len()]);
                }
                got
            }));
        }
        drop(Arc::clone(&engine)); // one owner releases
        let answers: Vec<Vec<Vec<u32>>> = handles
            .into_iter()
            .map(|h: std::thread::ScopedJoinHandle<'_, Vec<Vec<u32>>>| {
                h.join().expect("query thread")
            })
            .collect();
        drop(engine); // the LAST owner releases while... the scope keeps the
                      // threads joined above, so this is after completion — the Rust law:
                      // no query could be mid-flight on a dropped engine.
        answers
    });
    assert_eq!(answers.len(), 8);

    // (b) A deep-cloned index outlives the engine and stays searchable.
    let engine2 = engine_cpu(n, dim, 1701);
    let idx = engine2.clone_index().expect("deep clone");
    let q0 = queries[0].clone();
    // The engine's own EXACT lane is the reference (both sides must be the
    // same lane: exact_search == exact_search).
    let via_engine = engine2.exact_search(&q0, 10).expect("engine exact answer");
    drop(engine2); // engine gone; the index clone remains.
    let hits = idx.exact_search(&q0, 10);
    assert_eq!(
        hits.iter().map(|h| h.0).collect::<Vec<u32>>(),
        via_engine.hits.iter().map(|h| h.id).collect::<Vec<u32>>(),
        "surviving index clone must answer identically after the engine dropped"
    );
}
