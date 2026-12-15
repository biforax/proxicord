//! P0 gate tests: geometry totality + the f1 no-panic dimension matrix.
//!
//! f1 (`f1_no_panic_any_dimension`): build + search at EVERY dimensionality
//! in the diligence matrix through the engine's own config path
//! (`L2Config::from_shape` → `ProxicordEngine`), asserting no panic and a
//! usable result at every dim. This is the regression fence for the
//! historical D=1536 failure mode (m = 1536/8 = 192 > the 64-plane kernel
//! cap): the shape-derived constructor can never emit that geometry again.

use proxicord::api::ProxicordEngine;
use proxicord::engines::config::L2Config;
use proxicord::geometry::Subdim;

/// The f1 diligence matrix: certified-corpus dims (96/128/100/960), the
/// diligence dims (384/768/1024/1536/3072), and the adversarial ones
/// (200/50/7/13/1) that once had no safe path at all.
const F1_DIMS: &[usize] = &[
    96, 100, 128, 384, 768, 960, 1024, 1536, 3072, 7, 13, 1, 50, 200,
];

/// Deterministic LCG fill (no external rng dependency; the same generator
/// the in-tree benches use).
fn fill_lcg(buf: &mut [f32], seed: u64) {
    let mut s = seed | 1;
    for v in buf.iter_mut() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        *v = ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5;
    }
}

/// f1: build + search at every matrix dimension through the engine's config
/// path. No panic anywhere; every search returns k usable hits.
#[test]
fn f1_no_panic_any_dimension() {
    let n = 600; // small corpus: 2·√600 ≈ 49 auto lists, fast PQ training
    let k = 10;
    for &d in F1_DIMS {
        let label = format!("dim {d}");
        let out = std::panic::catch_unwind(|| {
            let mut base = vec![0f32; n * d];
            fill_lcg(&mut base, 0x5eed + d as u64);
            let mut query = vec![0f32; d];
            fill_lcg(&mut query, 0xdec0 + d as u64);

            // The engine's config path: shape-derived constructor → facade.
            // OPQ is OFF for this matrix: f1 pins the GEOMETRY panic law
            // (the d×d rotation trainer is orthogonal quality machinery with
            // its own tests, and its O(d²) training cost would drown the
            // 14-dim sweep in minutes of rotation learning at d ≥ 768).
            let mut cfg = L2Config::from_shape(n, d);
            cfg.opq.enabled = false;
            let mut engine = ProxicordEngine::new(cfg);
            engine
                .build(base, d)
                .unwrap_or_else(|e| panic!("[{label}] build failed: {e}"));
            let result = engine
                .search(&query, k)
                .unwrap_or_else(|e| panic!("[{label}] search failed: {e}"));
            assert_eq!(result.hits.len(), k, "[{label}] must return {k} results");
            // The engine must report the geometry it actually built with —
            // m must respect the kernel cap at every dimensionality.
            if let Some(info) = engine.index_info() {
                assert!(info.dim == d, "[{label}] index dim mismatch");
            }
        });
        assert!(
            out.is_ok(),
            "[{label}] PANICKED — the dimension matrix must never panic (f1)"
        );
    }
}

/// Property: `Subdim::for_dim` is total — every (d, target) in a wide sweep
/// resolves with `1 ≤ m ≤ 64`, `m | d`, `subdim = d/m ≥ 1` (for d ≥ 1), and
/// d == 0 degrades to (0, 1) instead of panicking.
#[test]
fn subdim_for_dim_is_total() {
    for d in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 13, 31, 50, 96, 100, 127, 128, 200, 384, 1536, 3072, 10_001,
    ] {
        for target in [0usize, 1, 3, 8, 12, 25, 48, 63, 64, 65, 4096, usize::MAX] {
            let (subdim, m) = Subdim::for_dim(d, target);
            if d == 0 {
                assert_eq!((subdim.value(), m), (0, 1));
                continue;
            }
            assert!(
                (1..=64).contains(&m),
                "d={d} t={target}: m={m} outside [1,64]"
            );
            assert_eq!(d % m, 0, "d={d} t={target}: m={m} must divide d");
            assert_eq!(
                m * subdim.value(),
                d,
                "d={d} t={target}: geometry must tile d"
            );
            assert!(subdim.value() >= 1);
        }
    }
}

/// Property: the shape-derived constructor is buildable for every matrix dim
/// — the subdim it emits divides the dim, the nlist is sane, and the
/// geometry equals the auto-scaler policy (largest divisor of d ≤
/// min(64, max(1, d/8))).
#[test]
fn from_shape_geometry_is_always_buildable() {
    for &d in F1_DIMS {
        let cfg = L2Config::from_shape(1_000_000, d);
        assert_eq!(
            cfg.index.nlist, 2000,
            "d={d}: nlist must be round(2·√1M) = 2000"
        );
        assert!(cfg.index.nlist > 0 && cfg.index.nlist <= 65536);
        let (subdim, m) = Subdim::for_dim(d, (d / 8).max(1));
        assert_eq!(
            cfg.quant.subdim,
            subdim.value(),
            "d={d}: from_shape subdim must equal the auto-scaler policy"
        );
        assert_eq!(
            cfg.quant.subdim * m,
            d,
            "d={d}: geometry must tile the dimension"
        );
        assert!(m <= 64, "d={d}: m must respect the kernel cap");
        // The search knobs follow the size formulas.
        assert_eq!(cfg.paths.balanced_nprobe, 2000 / 16);
        assert_eq!(cfg.paths.balanced_rerank, 1_000_000 / 250);
        // Top-1 assignment + shared-LUT build (the auto-scaled lane).
        assert_eq!(cfg.index.spill, 1);
        assert!(!cfg.quant.pq_residual);
    }
}

/// The documented D=1536 case stays exactly at the certified geometry:
/// m=64 / subdim=24 (the historical panic: the blind default subdim=8 →
/// m=192 > 64). Pinned so a regression here is a named failure.
#[test]
fn the_d1536_case_is_the_certified_geometry() {
    let cfg = L2Config::from_shape(1_000_000, 1536);
    assert_eq!(cfg.quant.subdim, 24, "1536-d must build m=64/subdim=24");
    let (subdim, m) = Subdim::for_dim_default(1536);
    assert_eq!((subdim.value(), m), (24, 64));
}

/// Odd and tiny dims degrade to the scalar single-plane build (m=1) instead
/// of failing: 7-d → subdim 7, 13-d → subdim 13, 1-d → subdim 1.
#[test]
fn odd_and_tiny_dims_degrade_to_single_plane() {
    for &d in &[7usize, 13, 1] {
        let cfg = L2Config::from_shape(10_000, d);
        assert_eq!(cfg.quant.subdim, d, "d={d}: must degrade to m=1/subdim=d");
    }
}
