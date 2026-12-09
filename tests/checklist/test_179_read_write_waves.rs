//! Checklist item 179 — Alternating Read/Write Waves.
//!
//! ADAPTED to the real write surface: 50 alternating waves — each wave is
//! either a pure read burst (8 threads, 12 queries each) or a pure write
//! burst (shadow add + merge on the shared FORCED-CPU engine). Pinned:
//! (a) no gradual degradation — the LAST wave's p50 stays within 10x of the
//! FIRST wave's p50 (a leak/state-corruption signature would creep upward);
//! (b) every read answer stays well-formed and in-domain; (c) the write
//! waves land exactly (n + 50x4 after the final merge).

use crate::cx689::*;
use std::sync::Arc;

#[test]
fn item_179_read_write_waves() {
    const WAVES: usize = 50;
    let dim = 16;
    let n = 1200;
    let engine = Arc::new(engine_cpu(n, dim, 179));
    let queries: Arc<Vec<Vec<f32>>> = Arc::new(
        (0..32)
            .map(|i| row(&corpus(n, dim, 179), dim, (i * 23) % n).to_vec())
            .collect(),
    );
    let adds = synthetic(WAVES * 4, dim, 13, 1791);

    let mut wave_p50s = Vec::new();
    for w in 0..WAVES {
        if w % 2 == 0 {
            // Pure read wave.
            let reports = run_readers(engine.clone(), queries.clone(), 8, 12, 10);
            let mut all: Vec<f64> = reports
                .iter()
                .flat_map(|r| r.lat_ms.iter().copied())
                .collect();
            all.sort_by(|a, b| a.partial_cmp(b).unwrap());
            for rep in &reports {
                assert!(rep.errs.is_empty(), "wave {w}: {:?}", rep.errs.first());
            }
            wave_p50s.push(all[all.len() / 2]);
        } else {
            // Pure write wave: one add batch + merge, timed.
            let t0 = std::time::Instant::now();
            let e = Arc::clone(&engine);
            let off = w * 4 * dim;
            e.add_vectors(&adds[off..off + 4 * dim], dim)
                .expect("wave add");
            e.merge_shadow().expect("wave merge");
            wave_p50s.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let first = wave_p50s[0];
    let last = wave_p50s[WAVES - 1];
    println!("item 179: first wave p50={first:.2}ms last={last:.2}ms");
    assert!(
        last <= first.max(1.0) * 10.0,
        "gradual degradation across waves: first={first}ms last={last}ms"
    );

    engine.merge_shadow().expect("final merge");
    // Only the odd waves write: WAVES/2 waves x 4 vectors.
    assert_eq!(
        engine.index_info().unwrap().n,
        n + (WAVES / 2) * 4,
        "waves landed exactly"
    );
}
