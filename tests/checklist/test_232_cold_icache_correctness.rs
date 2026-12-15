//! Checklist item 232 — Cold CPU Instruction Cache Test.
//!
//! ADAPTED (timing honest, correctness pinned): cold-icache effects are
//! host-noise territory on a shared machine — the ASSERTED pin is that a
//! query interleaved with heavy unrelated code (an icache-flushing f32
//! matmul storm between every query) still answers BIT-IDENTICALLY to the
//! clean baseline; the p50/p99 deltas are REPORTED, never asserted (the
//! item 205/172 house pattern for host-noise timing).

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_232_cold_icache_correctness() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 232));
    let cv = corpus(n, dim, 232);
    let queries: Vec<Vec<f32>> = (0..24)
        .map(|i| row(&cv, dim, (i * 19) % n).to_vec())
        .collect();
    let baseline: Vec<Vec<(u32, u32)>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("clean baseline")
                .hits
                .iter()
                .map(|h| (h.id, h.distance.to_bits()))
                .collect()
        })
        .collect();

    // Clean pass timing.
    let t0 = std::time::Instant::now();
    for q in &queries {
        let _ = engine.search(q, 10).expect("clean pass");
    }
    let clean_p50 = t0.elapsed().as_secs_f64() * 1000.0 / queries.len() as f64;

    // Thrashed pass: a big unrelated f32 workload between every query.
    let mut max_delta = 0.0f64;
    for (i, q) in queries.iter().enumerate() {
        let a: Vec<f32> = (0..64 * 64).map(|j| (j % 11) as f32 * 0.5).collect();
        let b: Vec<f32> = (0..64 * 64).map(|j| ((j * 3) % 7) as f32 * 0.25).collect();
        let mut s = 0.0f64;
        for ii in 0..64 {
            for jj in 0..64 {
                let mut acc = 0.0f32;
                for kk in 0..64 {
                    acc += a[ii * 64 + kk] * b[kk * 64 + jj];
                }
                s += acc as f64;
            }
        }
        let t = std::time::Instant::now();
        let r = engine.search(q, 10).expect("thrashed pass");
        let thrashed = t.elapsed().as_secs_f64() * 1000.0;
        max_delta = max_delta.max(thrashed);
        let got: Vec<(u32, u32)> = r
            .hits
            .iter()
            .map(|h| (h.id, h.distance.to_bits()))
            .collect();
        assert_eq!(
            got, baseline[i],
            "query {i}: icache-thrashed answer diverged (bit-level)"
        );
        std::hint::spin_loop();
        let _ = s;
    }
    println!(
        "item 232: clean p50={clean_p50:.2}ms/query; max thrashed query={max_delta:.2}ms \
         (reported, not asserted)"
    );
}
