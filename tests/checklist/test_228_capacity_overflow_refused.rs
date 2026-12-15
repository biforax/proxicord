//! Checklist item 228 — Integer Overflow on N * D * sizeof(float).
//!
//! REAL (the honest gates): the checklist's capacity = 10,000,000,000
//! rows x D = 1536. The engine's pre-build gates refuse it cleanly BEFORE
//! any size arithmetic materializes: (a) the row-id capacity gate (10e9 >
//| u32::MAX) — the streaming builder refuses by name; (b) the planning
//! memory preflight refuses the raw N*D*4 = 61 TB corpus BY NAME against
//! the REAL available-RAM probe (`stage05_planning::memory_preflight`);
//! (c) the auto-scaler computes the plan as pure math (no allocation, no
//! overflow — f64 arithmetic) and labels it not-fitting-RAM.

// Uses src/pipeline/benchmark/ (stage05_planning), which the export builds
// (--no-default-features) compile out: under that configuration this module
// compiles empty (nothing silently breaks).
#![cfg(feature = "benchmark-pipeline")]

use crate::cx689::*;
use proxicord::engines::benchmark::auto_scale_params;
use proxicord::pipeline::benchmark::stage05_planning::memory_preflight;
use proxicord::utils::simd::available_ram_mb;

#[test]
fn item_228_capacity_overflow_refused() {
    let n = 10_000_000_000usize;
    let d = 1536usize;

    // (a) The u32 row-id gate (10e9 > u32::MAX): named refusal, zero
    // allocation.
    let err = IvfIndex::build_streaming_chunked(
        n,
        d,
        &fast_cfg(4, 16),
        RerankPrecision::F32,
        64,
        &|_, _| {},
    )
    .map(|_| ())
    .expect_err("a 10-billion-row build must refuse");
    assert!(
        err.to_string().contains("u32") && err.to_string().contains("row IDs"),
        "named row-capacity refusal expected, got: {err}"
    );

    // (b) The raw-size preflight: N * D * 4 = 61,440,000 MB (61 TB) refused
    // by name against the real RAM probe.
    let available = available_ram_mb();
    assert!(available > 0.0, "RAM probe must work");
    let raw_mb = (n as f64) * (d as f64) * 4.0 / 1e6;
    let err = memory_preflight(raw_mb, n as f64, available)
        .expect_err("a 61 TB corpus must be refused by the preflight");
    assert!(
        err.contains("preflight") && err.contains("exceeds available RAM"),
        "named preflight refusal expected, got: {err}"
    );

    // (c) The auto-scaler is pure math at this scale: no overflow, honest
    // raw size, not-fitting-RAM label.
    let auto = auto_scale_params(n, d, available);
    assert!(auto.raw_f32_mb.is_finite() && auto.raw_f32_mb > 60_000_000.0);
    assert!(
        !auto.fits_ram,
        "the plan must be labeled as not fitting RAM"
    );
}
