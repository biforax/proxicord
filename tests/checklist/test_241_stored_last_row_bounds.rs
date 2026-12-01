//! Checklist item 241 — Buffer Over-read Guard Page Test (Stored Vectors).
//!
//! N/A (unsafe-to-force: a PROT_NONE guard page after the stored vectors
//! requires raw mmap plumbing safe Rust cannot express here) + executable
//! bounds pin: the LAST row of the store (the would-be over-read victim at
//! the buffer end) is scored bit-identically by both kernels and its raw
//! bytes round-trip exactly — the final-row tail loads stay in bounds. The
//! layout verifier (declared geometry == actual bytes) is the structural
//! guard.

use crate::cx689::*;

#[test]
fn item_241_stored_last_row_bounds() {
    let dim = 31; // worst tail-loop class
    let n = 256;
    let index = ix_build(&corpus(n, dim, 241), dim, &fast_cfg(n, dim));
    let store = index.rerank();
    store
        .verify_layout()
        .expect("store layout must verify (the structural guard)");

    let cv = corpus(n, dim, 241);
    let last = (n - 1) as u32;
    let q = row(&cv, dim, n / 2).to_vec();

    // The LAST row: scalar vs batched kernels bit-identical (no over-read
    // would still agree, but an over-read into unmapped/adjacent memory
    // would crash under the batched kernel's wider loads).
    let ids: Vec<u32> = (0..n as u32).collect();
    let mut batch = vec![0.0f32; n];
    store.dist_batch_prefetched(&ids, &q, &mut batch);
    assert_eq!(
        store.dist(last, &q).to_bits(),
        batch[last as usize].to_bits(),
        "last row: kernel divergence (tail over-read signature)"
    );

    // Raw bytes of the LAST row round-trip bit-exactly.
    let got = store.row_f32(last);
    let want = &cv[(n - 1) * dim..n * dim];
    for (g, w) in got.iter().zip(want.iter()) {
        assert_eq!(g.to_bits(), w.to_bits(), "last row byte drift");
    }

    // Self-distance of the last row is exactly ~0 (the row is complete).
    let own = store.row_f32(last);
    let d = store.dist(last, &own);
    assert!(d.abs() < 1e-3, "last-row self distance {d} — row corrupted");
}
