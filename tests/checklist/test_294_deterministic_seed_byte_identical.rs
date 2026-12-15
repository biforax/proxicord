//! Checklist item 294 — Deterministic Random Seed Verification.
//!
//! Two indexes built with the exact same random_seed and input order:
//! byte-identical artifacts (the build_ms-zeroed determinism law), identical
//! in-memory geometry, and identical search answers.

use crate::common::{small_config, synthetic};

#[test]
fn item_294_deterministic_seed_byte_identical() {
    let dim = 16;
    let n = 800;
    let corpus = synthetic(n, dim, 100, 294);
    let cfg = small_config(n, dim);

    let a = crate::common::ix_build_locked(&corpus, dim, &cfg);
    let b = crate::common::ix_build_locked(&corpus, dim, &cfg);

    // Identical footprint + byte-identical artifact.
    assert_eq!(a.n, b.n);
    assert_eq!(a.nlist, b.nlist);
    assert_eq!(a.ann_index_bytes(), b.ann_index_bytes());
    let bytes_a = a.to_bytes();
    let bytes_b = b.to_bytes();
    assert_eq!(
        bytes_a, bytes_b,
        "same seed + same order must be byte-identical"
    );

    // Identical search answers (self-queries: every corpus row finds itself).
    for i in [0usize, 100, 555, 799] {
        let q = &corpus[i * dim..(i + 1) * dim];
        assert_eq!(
            a.exact_search(q, 10),
            b.exact_search(q, 10),
            "row {i}: same-seed builds diverged"
        );
    }
}
