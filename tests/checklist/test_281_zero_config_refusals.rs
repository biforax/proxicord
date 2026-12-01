//! Checklist item 281 — Zero M / Zero efConstruction Config.
//!
//! ADAPTATION: the knobs are `index.nlist` (M-analog = list count) and the
//! training iteration/sample budgets. Pins:
//! - dim = 0 and subdim = 0 -> CLEAN named config refusals (green);
//! - train_sample = 0 -> EXPECTED clean refusal — currently PANICS instead
//!   (the kmeans++ init samples an empty training set). This leg is the
//!   honest FINDING: kept red until the engine refuses by name.
//!
//! FINDING (red by design): `IvfIndex::build(&data, dim, cfg with
//! index.train_sample = 0, F32)` panics — debug builds hit
//! `debug_assert!(n >= nlist)` inside `crate::utils::math::kmeans`
//! (src/utils/math.rs), release builds hit `rng.gen_range(0..0)`. Exact
//! repro in the second #[test] below.

use crate::common::{small_config, synthetic};
use proxicord::engines::config::RerankPrecision;
use proxicord::engines::index::{IndexError, IvfIndex};

#[test]
fn item_281_zero_config_clean_refusals() {
    let dim = 16;
    let data = synthetic(400, dim, 50, 281);

    // dim = 0: the documented clean refusal.
    let err = IvfIndex::build(&data, 0, &small_config(400, 16), RerankPrecision::F32)
        .map(|_| ())
        .expect_err("dim=0 must refuse");
    assert!(
        matches!(&err, IndexError::InvalidConfig(m) if m.contains("dim must be positive")),
        "named dim refusal expected, got: {err}"
    );

    // subdim = 0: the divisibility gate refuses by name.
    let mut cfg = small_config(400, dim);
    cfg.quant.subdim = 0;
    let err = IvfIndex::build(&data, dim, &cfg, RerankPrecision::F32)
        .map(|_| ())
        .expect_err("subdim=0 must refuse");
    assert!(
        matches!(&err, IndexError::InvalidConfig(m) if m.contains("subdim")),
        "named subdim refusal expected, got: {err}"
    );

    // pq_iters = 0 / kmeans_iters = 0: zero work, not zero validation — the
    // build completes and the index still answers queries (degenerate
    // codebooks are a quality question, not a validation question).
    let mut cfg = small_config(400, dim);
    cfg.index.kmeans_iters = 0;
    cfg.index.pq_iters = 0;
    let idx = crate::common::ix_build_locked(&data, dim, &cfg);
    let q = &data[0..dim];
    let hits = idx.exact_search(q, 5);
    assert!(!hits.is_empty(), "zero-iteration index must still answer");
}

#[test]
fn item_281_finding_train_sample_zero_must_refuse_cleanly() {
    let dim = 16;
    let data = synthetic(400, dim, 50, 281);
    let mut cfg = small_config(400, dim);
    cfg.index.train_sample = 0;

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        IvfIndex::build(&data, dim, &cfg, RerankPrecision::F32)
    }));

    match result {
        Err(_) => assert!(
            false,
            "FINDING (item 281): train_sample=0 PANICS instead of a clean config \
             refusal — kmeans++ samples an empty training set (debug: \
             debug_assert!(n >= nlist) in utils::math::kmeans; release: \
             gen_range(0..0)). Repro: IvfIndex::build(&data, 16, cfg with \
             index.train_sample = 0, RerankPrecision::F32) on 400 rows."
        ),
        Ok(Err(e)) => {
            // The refusal landed — the finding is closed.
            assert!(!e.to_string().is_empty());
        }
        Ok(Ok(_)) => {
            // A zero-sample build that succeeds is also acceptable closure
            // (degenerate but non-crashing) — the finding is closed.
        }
    }
}
