//! Checklist item 169 — Batch Query Parallelism Contention.
//!
//! ADAPTED: the engine's batch surface is the BMP `execute_batch` (256
//! requests run through the synchronous core — the "internal thread-pool"
//! the checklist hunts is the async-trait funnel, which is sequential
//! dispatch by contract). 16 threads each drive a 256-request batch
//! concurrently on ONE shared FORCED-CPU engine. Pinned: (a) no deadlock or
//! oversubscription wedge — all 16 batches complete (bounded wall guard);
//! (b) every batch item's answer equals the single-query answer for the
//! same query on the same read-only engine (batch == single, under
//! contention); (c) no cross-batch answer bleed.

use crate::cx689::*;
use proxicord::engine_interface::{BmpEngine, EngineRequest, OP_SEARCH};
use std::sync::Arc;
use std::time::Instant;

#[test]
fn item_169_batch_parallelism_contention() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 169));
    let corpus_v = corpus(n, dim, 169);
    let queries: Vec<Vec<f32>> = (0..256)
        .map(|i| row(&corpus_v, dim, (i * 31) % n).to_vec())
        .collect();

    // Single-query reference for every batch item.
    let single: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("single ref")
                .hits
                .iter()
                .map(|h| h.id)
                .collect()
        })
        .collect();

    let t0 = Instant::now();
    std::thread::scope(|s| {
        for t in 0..16 {
            let e = Arc::clone(&engine);
            let queries = &queries;
            let single = &single;
            s.spawn(move || {
                let requests: Vec<EngineRequest> = queries
                    .iter()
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
                assert_eq!(batch.len(), 256, "t{t}: one response per request");
                for (i, resp) in batch.iter().enumerate() {
                    assert!(resp.success, "t{t} item {i}: {:?}", resp.message);
                    let got = parse_ids(&resp.payload);
                    assert_eq!(
                        got, single[i],
                        "t{t}: batch item {i} diverged from the single-query answer"
                    );
                }
            });
        }
    });
    let wall = t0.elapsed().as_secs_f64();
    println!("item 169: 16x256 concurrent batch items in {wall:.2}s");
    assert!(wall < 120.0, "batch contention wedged ({wall}s)");
}

/// Parse the BMP search payload ("id:dist id:dist ..." or space-separated
/// ids) into the id list.
fn parse_ids(payload: &str) -> Vec<u32> {
    payload
        .split(' ')
        .filter(|s| !s.is_empty())
        .map(|tok| {
            let tok = tok.trim();
            if let Some((id, _)) = tok.split_once(':') {
                id.parse::<u32>()
                    .unwrap_or_else(|_| panic!("unexpected payload token {tok:?} in {payload:?}"))
            } else {
                tok.parse::<u32>()
                    .unwrap_or_else(|_| panic!("unexpected payload token {tok:?}"))
            }
        })
        .collect()
}
