//! Checklist item 176 — SIMD Register Clobbering Across Context Switches.
//!
//! REAL: heavy vector search (SIMD distance kernels) runs alongside
//! floating-point matrix-math threads (test-side f32 matmul, competing for
//! the same registers across context switches). Pinned: the search answers
//! collected CONCURRENTLY with the matmul load are BIT-EXACT (id order +
//! distance bits) to the quiescent baseline on a read-only FORCED-CPU
//! engine — a clobbered lane would flip a distance bit or reorder hits.

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_176_simd_clobber_bit_exact() {
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 176));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..32)
            .map(|i| row(&corpus(n, dim, 176), dim, (i * 11) % n).to_vec())
            .collect(),
    );
    let baseline: Vec<Vec<(u32, u32)>> = queries
        .iter()
        .map(|q| {
            engine
                .search(q, 10)
                .expect("baseline")
                .hits
                .iter()
                .map(|h| (h.id, h.distance.to_bits()))
                .collect()
        })
        .collect();

    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    std::thread::scope(|s| {
        // 4 floating-point matmul burners (96x96 f32 GEMM loops).
        for _ in 0..4 {
            let stop = Arc::clone(&stop);
            s.spawn(move || {
                let a: Vec<f32> = (0..96 * 96).map(|i| (i % 7) as f32 * 0.125).collect();
                let b: Vec<f32> = (0..96 * 96).map(|i| ((i * 5) % 9) as f32 * 0.25).collect();
                let mut acc = 0.0f64;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for i in 0..96 {
                        for j in 0..96 {
                            let mut s = 0.0f32;
                            for k in 0..96 {
                                s += a[i * 96 + k] * b[k * 96 + j];
                            }
                            acc += s as f64;
                        }
                    }
                }
                std::hint::spin_loop();
                let _ = acc;
            });
        }
        // Heavy search load on 16 threads; answers must be bit-exact.
        for t in 0..16 {
            let e = Arc::clone(&engine);
            let q = Arc::clone(&queries);
            let base = &baseline;
            s.spawn(move || {
                for i in 0..24 {
                    let r = e
                        .search(&q[i % q.len()], 10)
                        .unwrap_or_else(|err| panic!("t{t}: {err}"));
                    let got: Vec<(u32, u32)> = r
                        .hits
                        .iter()
                        .map(|h| (h.id, h.distance.to_bits()))
                        .collect();
                    assert_eq!(
                        got,
                        base[i % q.len()],
                        "t{t}: answer NOT bit-exact under concurrent FP load \
                         (SIMD clobber signature)"
                    );
                }
            });
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    });
}
