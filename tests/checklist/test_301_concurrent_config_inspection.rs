//! Checklist item 301 — Concurrent API Schema/Config Inspection.
//!
//! Query the engine's configuration/schema surfaces (configuration(),
//! index_info(), info(), metrics()) concurrently with an active search
//! load on a shared engine handle — no deadlock, no torn reads, and the
//! schema answers stay consistent while queries land.

use crate::common::build_engine_locked;
use proxicord::engine_interface::BmpEngine;
use std::sync::Arc;

#[test]
fn item_301_concurrent_config_inspection() {
    let dim = 16;
    let engine = Arc::new(build_engine_locked(600, dim, 301));

    // Land one query BEFORE the readers spawn so the queries_total counter
    // exists (observability counters are created on first use).
    engine.search(&vec![0.5f32; dim], 5).expect("warmup query");

    std::thread::scope(|s| {
        // 2 query threads.
        for t in 0..2 {
            let e = Arc::clone(&engine);
            s.spawn(move || {
                for i in 0..100 {
                    let q = vec![((i + t) % 17) as f32; dim];
                    let r = e.search(&q, 5).expect("concurrent search");
                    assert!(r.hits.len() <= 5, "t{t} iter {i}: fabricated hits");
                }
            });
        }
        // 4 schema/config reader threads, rotating over the surfaces.
        for t in 0..4 {
            let e = Arc::clone(&engine);
            s.spawn(move || {
                for i in 0..100 {
                    match (t + i) % 4 {
                        0 => {
                            let cfg = e.configuration();
                            assert_eq!(
                                cfg.get("nlist").map(|v: &String| v.as_str()),
                                Some("16"),
                                "t{t} iter {i}: config read torn"
                            );
                        }
                        1 => {
                            let info = e.index_info().expect("index present");
                            assert_eq!(info.n, 600, "t{t} iter {i}: info torn");
                            assert_eq!(info.dim, dim);
                        }
                        2 => {
                            let one = e.info();
                            assert!(one.contains("nlist=16"), "t{t} iter {i}: {one}");
                        }
                        _ => {
                            let snap = e.metrics();
                            assert!(
                                snap.counters.iter().any(|(n, _)| n == "queries_total"),
                                "t{t} iter {i}: metrics torn"
                            );
                        }
                    }
                }
            });
        }
    });
}
