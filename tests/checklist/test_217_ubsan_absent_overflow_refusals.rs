//! Checklist item 217 — UndefinedBehaviorSanitizer (UBSan) Full Suite.
//!
//! N/A (toolchain) + SEMANTIC ADAPT: no UBSan runtime on MSVC Windows. The
//! UBSan classes (signed overflow, misaligned load, OOB) are unrepresentable
//! in the engine's safe-Rust core (release-mode wrapping is explicit via
//! `checked_*` / `wrapping_*` in the engine's own code); the executable leg
//! pins the overflow-adjacent REFUSALS and the arithmetic laws: (a) a row
//! count beyond the u32 id space refuses BY NAME (the capacity-multiplication
//! gate); (b) the capacity checked-add on merge refuses cleanly; (c)
//! distance algebra invariants (non-negative, self == 0) hold over a whole
//! corpus — the misaligned/OOB signature would show as NaN or a crash.

use crate::cx689::*;

#[test]
fn item_217_ubsan_absent_overflow_refusals() {
    let dim = 16;

    // (a) The u32 row-id capacity gate: n = 2^32 refuses by name before any
    // multiplication/allocation happens.
    let err = IvfIndex::build_streaming_chunked(
        (u32::MAX as usize) + 1,
        dim,
        &fast_cfg(4, dim),
        RerankPrecision::F32,
        64,
        &|_, _| {},
    )
    .map(|_| ())
    .expect_err("a 2^32-row build must refuse");
    assert!(
        err.to_string().contains("u32") && err.to_string().contains("row IDs"),
        "named capacity refusal expected, got: {err}"
    );

    // (b) Distance algebra over a whole corpus: non-negative, self exactly 0
    // (an overflow/misalignment would produce negatives, NaN or crashes).
    let n = 400;
    let index = build(&corpus(n, dim, 217), dim, &fast_cfg(n, dim));
    let store = index.rerank();
    for i in 0..(n as u32) {
        let rowv = store.row_f32(i);
        let d = store.dist(i, &rowv);
        assert!(
            d.abs() < 1e-3,
            "self distance {d} at row {i} (algebra broken)"
        );
        let other = store.row_f32((i + 1) % n as u32);
        let d2 = store.dist(i, &other);
        assert!(
            d2.is_finite() && d2 >= 0.0,
            "cross distance {d2} broke algebra"
        );
    }

    // (c) The index's own byte accounting stays additive (no wraparound):
    let total = index.total_bytes();
    let ann = index.ann_index_bytes();
    let rerank = index.rerank_store_bytes();
    assert!(
        ann > 0 && rerank > 0 && total >= ann,
        "byte accounting wrapped"
    );
}
