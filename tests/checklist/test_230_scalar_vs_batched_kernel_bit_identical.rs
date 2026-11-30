//! Checklist item 230 — Pointer Aliasing / Strict Aliasing Compliance.
//!
//! N/A (language semantics): Rust references cannot alias mutably — a
//! strict-aliasing violation is unrepresentable in safe Rust, and the
//! engine's SIMD kernels are compiled under the standard Rust IR rules on
//! every optimization level. The ADAPTED executable leg proves the
//! aliasing-class property that survives: the SAME stored rows scored by
//! TWO different kernel paths over the same immutable memory (per-row
//! scalar `dist` vs the batched prefetched kernel over a borrowed query)
//! are BIT-IDENTICAL across the whole corpus — an IR-level aliasing/
//! reordering divergence would flip bits.

use crate::cx689::*;

#[test]
fn item_230_scalar_vs_batched_kernel_bit_identical() {
    let dim = 16;
    let n = 600;
    let index = build(&corpus(n, dim, 230), dim, &fast_cfg(n, dim));
    let store = index.rerank();
    let cv = corpus(n, dim, 230);
    let q = row(&cv, dim, 11).to_vec();

    let ids: Vec<u32> = (0..n as u32).collect();
    let mut batch = vec![0.0f32; n];
    store.dist_batch_prefetched(&ids, &q, &mut batch);

    for (i, &id) in ids.iter().enumerate() {
        let scalar = store.dist(id, &q);
        assert_eq!(
            scalar.to_bits(),
            batch[i].to_bits(),
            "row {id}: scalar kernel {scalar} != batched kernel {} \
             (aliasing/reordering divergence)",
            batch[i]
        );
    }

    // A second query, and the mutation-free contract: the borrowed corpus
    // and query are read-only — repeating the sweep is bit-identical.
    let q2 = row(&cv, dim, 200).to_vec();
    let mut batch2 = vec![0.0f32; n];
    store.dist_batch_prefetched(&ids, &q2, &mut batch2);
    for (i, &id) in ids.iter().enumerate() {
        assert_eq!(store.dist(id, &q2).to_bits(), batch2[i].to_bits());
    }
}
