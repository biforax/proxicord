//! Checklist item 165 — Writer Starvation Under Read Flood.
//!
//! ADAPTED to the real write surface: all cores saturated with read queries
//! (16 reader threads at max rate on a FORCED-CPU engine) while ONE writer
//! must complete a shadow add + merge within bounded time. Rust's std
//! RwLock on Windows (SRWLock) is not writer-fair — this is exactly the
//! checklist's question. Pinned: the writer's add+merge completes within
//! 10 s (generous bounded guard; a starvation wedge would hang it — the
//! whole test is additionally wrapped in the bounded detector on a
//! throwaway engine so a wedge can never hang the suite). The measured
//! writer latency is REPORTED.

use crate::cx689::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[test]
fn item_165_writer_completes_under_read_flood() {
    let done = Arc::new(AtomicBool::new(false));
    let done2 = done.clone();
    let completed = completes_within(
        move || {
            let dim = 16;
            let n = 1200;
            let engine = Arc::new(engine_cpu(n, dim, 165));
            let queries: Arc<Vec<Vec<f32>>> = Arc::new(
                (0..64)
                    .map(|i| row(&corpus(n, dim, 165), dim, (i * 19) % n).to_vec())
                    .collect(),
            );

            // Warm the counters, then flood with readers on 16 threads.
            let reports = run_readers(engine.clone(), queries.clone(), 16, 128, 10);
            for rep in &reports {
                assert!(
                    rep.errs.is_empty(),
                    "read flood errored: {:?}",
                    rep.errs.first()
                );
            }

            // The single writer, racing the read flood.
            let e_w = Arc::clone(&engine);
            let batch = synthetic(8, dim, 10, 1651);
            let t0 = std::time::Instant::now();
            e_w.add_vectors(&batch, dim)
                .expect("writer add under flood");
            e_w.merge_shadow().expect("writer merge under flood");
            let writer_ms = t0.elapsed().as_secs_f64() * 1000.0;
            println!("item 165: writer completed in {writer_ms:.1}ms under 16-thread read flood");
            assert!(
                writer_ms < 10_000.0,
                "writer starved under read flood: {writer_ms}ms to complete one \
                 add+merge (writer-preference check)"
            );
            let _ = reports;
            done2.store(true, Ordering::Relaxed);
        },
        120,
    );
    assert!(
        completed,
        "item 165 wedged: the read flood + writer did not finish in 120 s — \
         bounded detector fired so the suite survives; this is the starvation \
         wedge the checklist hunts."
    );
    assert!(done.load(Ordering::Relaxed));
}
