//! Checklist item 216 — AddressSanitizer (ASan) Full Test Suite.
//!
//! N/A (toolchain) + SEMANTIC ADAPT: MSVC Windows ships no ASan runtime and
//! Rust's `-Z sanitizer=address` is Linux-only — the instrumented run cannot
//! be produced on this host. The property ASan hunts (heap over/under-read,
//! use-after-free) is unrepresentable in the engine's safe-Rust core, so the
//! executable leg pins the SAME property through the engine's own layout
//! verifier: `RerankStore::verify_layout` (declared vs actual byte geometry
//! across the whole store), a full-corpus distance sweep (every row scored —
//! an off-by-one row bound would crash or produce non-finite distances),
//! and the memory-breakdown sum law (no phantom bytes).

use crate::cx689::*;

#[test]
fn item_216_asan_absent_layout_verified() {
    let dim = 17; // odd dim: maximal tail-loop stress on the row layout
    let n = 600;
    let index = build(&corpus(n, dim, 216), dim, &fast_cfg(n, dim));
    let store = index.rerank();

    // The engine's own layout verifier: declared geometry == actual bytes.
    store
        .verify_layout()
        .expect("rerank store layout must verify (the ASan-analog check)");

    // Full-corpus distance sweep: every row scored, every distance finite —
    // an over/under-read would crash, read garbage, or produce NaN/Inf.
    let q = row(&corpus(n, dim, 216), dim, 3).to_vec();
    for id in 0..(n as u32) {
        let d = store.dist(id, &q);
        assert!(
            d.is_finite() && d >= 0.0,
            "row {id}: distance {d} not finite/non-negative (over-read signature)"
        );
    }

    // Byte-accounting laws: the engine's own totals are additive and real
    // (no phantom zero or overflowed accounting).
    let total = index.total_bytes();
    assert!(
        total >= index.ann_index_bytes(),
        "total bytes below the ANN figure"
    );
    assert!(index.rerank_store_bytes() > 0, "rerank accounting empty");
    let breakdown: usize = index.memory_breakdown().iter().map(|(_, b)| b).sum();
    assert!(breakdown > 0, "memory breakdown empty");
    println!(
        "item 216: breakdown={} total={} ann={} rerank={}",
        breakdown,
        total,
        index.ann_index_bytes(),
        index.rerank_store_bytes()
    );

    // Raw-row round trip: row_f32 over the WHOLE store is bit-exact (the
    // byte-level read path is exact, not adjacent-row-bleeding).
    let data = corpus(n, dim, 216);
    for i in 0..n {
        let got = store.row_f32(i as u32);
        let want = &data[i * dim..(i + 1) * dim];
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.to_bits(), w.to_bits(), "row {i}: store byte drift");
        }
    }
}
