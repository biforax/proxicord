//! Checklist item 175 — Async / Coroutine Runtime Blocking Check.
//!
//! N/A + ADAPTED: proxicord exposes NO async runtime — the crate's only
//! async surface is the BMP interface trait (async-trait, compile-time
//! macro; the concrete engine is fully synchronous and the tests drive it
//! with `futures::executor::block_on`, no runtime, no event-loop workers to
//! block). ADAPTED executable leg: 8 threads each drive the async BMP
//! batch funnel concurrently through block_on — no cross-thread blocking
//! artifact, no deadlock, per-item answers equal the single-query answers.
//! Executable absence pin rides along (no tokio/async-std surface in the
//! engine configuration).

use crate::cx689::*;
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_SEARCH};
use std::sync::Arc;

#[test]
fn item_175_async_surface_absent() {
    // Absence: no async-runtime surface is named anywhere in the config.
    assert_config_free_of(175, &["tokio", "async-std", "event loop"]);

    let dim = 16;
    let n = 900;
    let engine = Arc::new(engine_cpu(n, dim, 175));
    let cv = corpus(n, dim, 175);
    let queries: Vec<Vec<f32>> = (0..32)
        .map(|i| row(&cv, dim, (i * 19) % n).to_vec())
        .collect();
    let single: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("single")
                .hits
                .iter()
                .map(|h| h.id)
                .collect()
        })
        .collect();

    std::thread::scope(|s| {
        for t in 0..8 {
            let e = Arc::clone(&engine);
            let queries = &queries;
            let single = &single;
            s.spawn(move || {
                // Two 32-item batches per thread through the async funnel.
                for half in 0..2 {
                    let requests: Vec<EngineRequest> = queries
                        .iter()
                        .skip(half * 16)
                        .take(16)
                        .map(|q| {
                            let payload = q
                                .iter()
                                .map(|v| v.to_string())
                                .collect::<Vec<_>>()
                                .join(",");
                            let mut req = EngineRequest::with_payload(OP_SEARCH, payload);
                            req.params.insert("k".to_string(), "10".to_string());
                            req
                        })
                        .collect();
                    let batch = futures::executor::block_on(e.execute_batch(&requests));
                    assert_eq!(batch.len(), 16);
                    for (i, resp) in batch.iter().enumerate() {
                        assert!(resp.success, "t{t}: {:?}", resp.message);
                        let got: Vec<u32> = resp
                            .payload
                            .split(' ')
                            .filter(|s| !s.is_empty())
                            .map(|tok| {
                                tok.split_once(':')
                                    .expect("id:dist token")
                                    .0
                                    .parse::<u32>()
                                    .expect("id parse")
                            })
                            .collect();
                        assert_eq!(got, single[half * 16 + i], "t{t}: async funnel answer");
                    }
                }
            });
        }
    });
}
