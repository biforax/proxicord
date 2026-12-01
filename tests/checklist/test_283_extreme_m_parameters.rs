//! Checklist item 283 — Extreme M Parameter (M = 1 and M = 1024).
//!
//! ADAPTATION: the knobs are `index.nlist` (partition count) and
//! `quant.subdim` (PQ grid width — the m = dim/subdim pairing is the PQ
//! "M"). Pins: the degenerate nlist=1 chain (a single giant list), the
//! dense nlist=1024 graph (auto-capped to n/4 by the small-corpus scaler),
//! and BOTH subdim extremes (subdim=dim -> m=1; subdim=1 -> m=dim, inside
//! the 64-plane kernel cap). Every extreme must BUILD and ANSWER.

use crate::common::{small_config, synthetic};

#[test]
fn item_283_extreme_m_parameters() {
    let dim = 16;
    let data = synthetic(2000, dim, 200, 283);

    // nlist = 1: the minimal-partition chain — one giant list.
    let mut cfg = small_config(2000, dim);
    cfg.index.nlist = 1;
    let idx = crate::common::ix_build_locked(&data, dim, &cfg);
    let q = &data[5 * dim..6 * dim];
    let hits = idx.exact_search(q, 5);
    assert_eq!(hits.len(), 5, "nlist=1 index must answer");

    // nlist = 1024 on a 2000-row corpus: the auto-scaler caps it to n/4
    // (500) — extreme M must be HANDLED, not crash.
    let mut cfg = small_config(2000, dim);
    cfg.index.nlist = 1024;
    cfg.index.train_sample = 1024;
    let idx = crate::common::ix_build_locked(&data, dim, &cfg);
    let hits = idx.exact_search(q, 5);
    assert_eq!(hits.len(), 5, "dense-partition index must answer");

    // subdim = dim (m = 1): one subquantizer spanning the whole vector.
    let mut cfg = small_config(2000, dim);
    cfg.quant.subdim = dim;
    let idx = crate::common::ix_build_locked(&data, dim, &cfg);
    let hits = idx.exact_search(q, 5);
    assert_eq!(hits.len(), 5, "m=1 index must answer");

    // subdim = 1 (m = dim = 16 <= MAX_M 64): every dimension its own
    // subquantizer — the widest legal grid.
    let mut cfg = small_config(2000, dim);
    cfg.quant.subdim = 1;
    let idx = crate::common::ix_build_locked(&data, dim, &cfg);
    let hits = idx.exact_search(q, 5);
    assert_eq!(hits.len(), 5, "m=dim index must answer");

    // And the m=dim grid would exceed the 64-plane kernel cap on a wide dim:
    // dim=128, subdim=1 -> m=128 > MAX_M — refused (by the from_bits assert,
    // so this is a documented panic-boundary, checked only in the
    // from_bytes gate; build-time subdim=1 on dim=128 is covered by the
    // geometry tests in tests/geometry.rs).
    assert!(
        proxicord::engines::quantization::MAX_M == 64,
        "the kernel cap assumed by this pin changed"
    );
}
