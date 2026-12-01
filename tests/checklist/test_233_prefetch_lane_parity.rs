//! Checklist item 233 — Prefetching Effectiveness Check.
//!
//! REAL (the engine's own prefetch lane): `RerankStore::dist_batch_prefetched`
//! is the software-prefetch kernel ("prefetch 8 candidates ahead hides
//! L2/DRAM latency"), `RerankStore::dist` the per-row reference. Pinned:
//! (a) bit-identical distances across the whole corpus for both — prefetch
//! is a pure latency optimization, never a value change; (b) the timing
//! delta is REPORTED (not asserted — host noise); (c) the prefetched lane
//! handles the unsorted/far-jump id pattern correctly too (random order —
//! the prefetch must not corrupt results).

use crate::cx689::*;

#[test]
fn item_233_prefetch_lane_parity() {
    let dim = 16;
    let n = 1200;
    let index = build(&corpus(n, dim, 233), dim, &fast_cfg(n, dim));
    let store = index.rerank();
    let cv = corpus(n, dim, 233);
    let q = row(&cv, dim, 33).to_vec();
    let ids: Vec<u32> = (0..n as u32).collect();

    // (a) Sequential id order (the intended access pattern).
    let mut batch = vec![0.0f32; n];
    let t0 = std::time::Instant::now();
    store.dist_batch_prefetched(&ids, &q, &mut batch);
    let t_seq = t0.elapsed();
    let t1 = std::time::Instant::now();
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(
            store.dist(id, &q).to_bits(),
            batch[i].to_bits(),
            "row {id}: prefetched kernel diverged (sequential order)"
        );
    }
    let t_scalar = t1.elapsed();
    println!(
        "item 233: sequential prefetched={t_seq:?} scalar-loop={t_scalar:?} (reported)"
    );

    // (c) Far-jump (wor-case for prefetch) id order — values unchanged.
    let mut s = 233u64 | 1;
    let mut shuffled = ids.clone();
    for i in (1..shuffled.len()).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let j = ((s >> 33) as usize) % (i + 1);
        shuffled.swap(i, j);
    }
    let mut batch2 = vec![0.0f32; n];
    store.dist_batch_prefetched(&shuffled, &q, &mut batch2);
    for (i, &id) in shuffled.iter().enumerate() {
        assert_eq!(
            store.dist(id, &q).to_bits(),
            batch2[i].to_bits(),
            "row {id}: prefetched kernel diverged (far-jump order)"
        );
    }
}
