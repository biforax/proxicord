//! Checklist item 306 — Huge Dimension Index Creation (D = 1,000,000).
//!
//! ADAPTATION (bounded): no 1M-dim fixture is built. The engine's real
//! preflight surfaces are pinned:
//! 1. the planning memory preflight (`stage05_planning::memory_preflight`)
//!    refuses a corpus whose raw bytes cannot fit — the honest pre-build
//!    refusal, by name;
//! 2. the geometry law: `Subdim::for_dim` resolves a 1M-dim grid WITHOUT
//!    panic and keeps m inside the 64-plane kernel cap (no stack/memory
//!    blowup at resolution time);
//! 3. `auto_scale_params(1M, 1M)` computes the (refused) plan as pure math.

// Uses src/pipeline/benchmark/ (stage05_planning), which the export builds
// (--no-default-features) compile out: under that configuration this module
// compiles empty (nothing silently breaks).
#![cfg(feature = "benchmark-pipeline")]

use proxicord::engines::benchmark::auto_scale_params;
use proxicord::geometry::Subdim;
use proxicord::pipeline::benchmark::stage05_planning::memory_preflight;
use proxicord::utils::simd::available_ram_mb;

#[test]
fn item_306_huge_dim_preflight() {
    let d = 1_000_000usize;

    // 1. The preflight: 1M rows x 1M dims x 4B = 4 TB raw — refused by name
    // against the REAL available-RAM probe.
    let available = available_ram_mb();
    assert!(
        available > 0.0,
        "RAM probe must work on a supported platform"
    );
    let raw_mb = (1_000_000.0f64) * (d as f64) * 4.0 / 1e6; // 4,000,000 MB
    let err = memory_preflight(raw_mb, 1_000_000.0, available)
        .expect_err("a 4 TB corpus must be refused by the preflight");
    assert!(
        err.contains("preflight") && err.contains("exceeds available RAM"),
        "named preflight refusal expected, got: {err}"
    );

    // 2. The geometry law: resolution is total (no panic) and stays inside
    // the kernel cap: m <= 64, subdim * m == dim exactly.
    let (subdim, m) = Subdim::for_dim(d, (d / 8).max(1));
    assert!(
        m >= 1 && m <= proxicord::engines::quantization::MAX_M,
        "m {m} out of kernel range"
    );
    assert_eq!(
        m * subdim.value(),
        d,
        "the grid must tile the dimension exactly"
    );

    // 3. The auto-scaler is pure math at this scale (no allocation).
    let auto = auto_scale_params(1_000_000, d, available);
    assert!(
        !auto.raw_f32_mb.is_finite() || auto.raw_f32_mb > 1_000_000.0,
        "the scaler must report the honest ~4 TB raw size"
    );
    assert!(
        !auto.fits_ram,
        "the plan must be labeled as not fitting RAM"
    );
}
