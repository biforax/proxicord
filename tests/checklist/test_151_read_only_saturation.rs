//! Checklist item 151 — Read-Only Saturation (1 Thread to 2x CPU Cores).
//!
//! ADAPTATION: proxicord's read side IS the real concurrency surface — the
//! index is immutable after build and `ProxicordEngine::search` shares the
//! `index_mgr` RwLock read path by design. Thread sweep [1, 2, 4, 8, 16, 32]
//! (64/128 dropped: bounded suite budget, thread counts <= 32 per the house
//! rules) over a FORCED-CPU engine (the auto plan may select the GPU/OpenCL
//! lane on this host; the concurrency contract pinned here is the CPU
//! ExecutionEngine contract). Pinned: (a) every thread count answers
//! correctly — no fabricated hits under saturation; (b) no lock-contention
//! COLLAPSE — aggregate throughput at 4+ threads exceeds the single-thread
//! baseline (weak, honest bound; the full scaling table is REPORTED, not
//! asserted, because wall-clock QPS is host-noise territory).

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_151_read_only_saturation_sweep() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 151));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..64)
            .map(|i| row(&corpus(n, dim, 151), dim, (i * 17) % n).to_vec())
            .collect(),
    );
    let k = 10;

    // Single-threaded baseline answers (the correctness reference).
    let baseline: Vec<Vec<u32>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, k)
                .expect("baseline search")
                .hits
                .iter()
                .map(|h| h.id)
                .collect()
        })
        .collect();

    let mut table = Vec::new();
    for &threads in &[1usize, 2, 4, 8, 16, 32] {
        let iters = (1024 / threads).clamp(8, 256);
        let reports = run_readers(engine.clone(), queries.clone(), threads, iters, k);
        let total: usize = reports.iter().map(|r| r.total()).sum();
        let errs: Vec<&String> = reports.iter().flat_map(|r| r.errs.iter()).collect();
        assert!(
            errs.is_empty(),
            "threads={threads}: {errs:?} — read-only saturation must not error"
        );
        assert_eq!(total, threads * iters, "threads={threads}: lost queries");

        // Correctness under saturation: every answered query carries the
        // baseline hit set for its query (the index is immutable — a read
        // that diverges from the single-threaded answer is a torn read).
        for rep in &reports {
            for (i, ans) in rep.answers.iter().enumerate() {
                let qi = i % queries.len();
                let got: Vec<u32> = ans.iter().map(|(id, _)| *id).collect();
                assert_eq!(
                    got, baseline[qi],
                    "threads={threads}: query {qi} diverged from the baseline \
                     (torn read or fabricated hits)"
                );
                assert_hits_sorted_unique(
                    &ans.iter()
                        .map(|&(id, d)| proxicord::core::types::Candidate { id, distance: d })
                        .collect::<Vec<_>>(),
                );
            }
        }

        let thr = qps_of(&reports);
        table.push((threads, thr));
    }

    // No contention collapse: 4 threads must beat 1 thread (any multicore
    // host; the read path is a shared RwLock read — the collapse signature
    // would be throughput DROPPING as readers scale).
    let q1 = table[0].1;
    let q4 = table[2].1;
    assert!(
        q4 > q1,
        "read-only scaling collapsed: qps(1)={q1:.0} qps(4)={q4:.0}"
    );
    for (t, thr) in &table {
        println!("item 151: threads={t} qps={thr:.0}");
    }
}
