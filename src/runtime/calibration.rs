//! Hardware calibration (Proxicord Universal Compute Runtime, Phase 19 / Phase
//! 24).
//!
//! A `CalibrationProfile` records cheap microbenchmarks of the building
//! blocks the planner's cost model needs — dot-product throughput (routing),
//! exact-L2 throughput (rerank), and a shared-LUT gather scan (the PQ hot
//! path) — plus the hardware fingerprint they were measured under. Inputs and
//! the measurement procedure are fully deterministic; the wall-clock values
//! themselves inherit machine state, which is exactly why the profile is only
//! reused when the hardware fingerprint matches. The profile is *loaded* at
//! runtime init (read-only, never blocks API use) and only *recomputed* on
//! explicit request:
//!
//!   `proxicord hardware calibrate`   (CLI)
//!   `L2_CALIBRATE=1`               (env: auto-recalibrate when stale)
//!
//! A profile is valid only when its fingerprint matches the current machine
//! AND the crate version matches (kernel changes invalidate old timings). All
//! measurements use the shipped AVX2/FMA kernels via `utils::math`, so they
//! reflect the real hot path, not a synthetic proxy.

use crate::runtime::hardware::HardwareCapabilities;
use rand::Rng;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Format version; bump when the measured fields change meaning.
pub const CALIBRATION_FORMAT: u32 = 1;

/// Default calibration cache path (override with `L2_CAL_PATH`).
pub fn default_cal_path() -> PathBuf {
    std::env::var("L2_CAL_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("artifacts/proxicord_hw_profile.json"))
}

/// Real GPU microbenchmarks (REAL kernel executions on the actual device —
/// never a model). Filled when a verified OpenCL accelerator exists at
/// calibration time; the device identity is part of the hardware fingerprint,
/// so a profile can never be reused on a different GPU.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuCalib {
    /// Backend kind that owns these timings ("opencl" in this build).
    pub kind: String,
    pub device_name: String,
    /// `opencl|vendor|name|type|units|clock|unified` (see GpuDevice::device_id).
    pub device_id: String,
    /// us for the PQ-scan kernel over 1000 vectors (16 subquantizers).
    pub scan_us_per_kvec: f64,
    /// us to copy 1 MB host<->device (write + read).
    pub transfer_us_per_mb: f64,
    /// us fixed launch + fixed overhead per query.
    pub launch_us: f64,
}

impl GpuCalib {
    /// Estimated per-query GPU cost in us: fixed overhead + transfer of the
    /// LUT + codes + ids + results + kernel scan time.
    pub fn estimate_us(&self, vecs: f64, code_bytes: f64, lut_bytes: f64, out_bytes: f64) -> f64 {
        let scan = self.scan_us_per_kvec * vecs / 1000.0;
        let transfer =
            self.transfer_us_per_mb * (code_bytes + lut_bytes + out_bytes) / (1024.0 * 1024.0);
        self.launch_us + scan + transfer
    }
}

/// One calibration record: timings + the fingerprint they belong to.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationProfile {
    pub format: u32,
    pub proxicord_version: String,
    pub fingerprint: String,
    pub simd: String,
    pub cores: usize,
    /// Unix seconds at creation (informational; validity is fingerprint-based).
    pub created_unix: u64,
    /// us for one 1000-dim dot product (AVX2/FMA when detected).
    pub dot_us_per_kdim: f64,
    /// us for one 1000-dim exact squared-L2 (AVX2/FMA when detected).
    pub l2_us_per_kdim: f64,
    /// us to build one shared PQ LUT (256 codewords x 16 subquantizers at
    /// dim 128 / subdim 8).
    pub lut_build_us: f64,
    /// us per vector for the shared-LUT gather scan (16 sub-LUT gathers).
    pub scan_gather_us_per_vec: f64,
    /// Real accelerator timings (None on machines without a verified GPU).
    #[serde(default)]
    pub gpu: Option<GpuCalib>,
}

impl CalibrationProfile {
    /// True when this profile is usable for `caps` (same fingerprint + crate
    /// version + format).
    pub fn matches(&self, caps: &HardwareCapabilities) -> bool {
        self.format == CALIBRATION_FORMAT
            && self.fingerprint == caps.fingerprint
            && self.proxicord_version == caps.proxicord_version
    }

    /// Estimated CPU per-query cost in us at the given operating point
    /// (nlist, nprobe, rerank, n) using the measured building blocks. Used by
    /// the planner for the note and (with GPU entries) for cross-backend
    /// comparison. `None` when the profile is missing.
    pub fn estimate_cpu_us(
        &self,
        nlist: usize,
        nprobe: usize,
        rerank: usize,
        n: usize,
        dim: usize,
    ) -> f64 {
        let dim_k = dim.max(1) as f64 / 1000.0;
        let routing = self.dot_us_per_kdim * dim_k * nlist as f64;
        let vecs = nprobe as f64 * (n.max(1) as f64 / nlist.max(1) as f64);
        let scan = self.scan_gather_us_per_vec * vecs;
        let rerank_us = self.l2_us_per_kdim * dim_k * rerank as f64;
        routing + scan + rerank_us
    }

    /// Estimated GPU per-query cost in us at the given operating point when
    /// `gpu` calibration exists (None otherwise). The estimate covers the
    /// real GPU pipeline: fixed launch + LUT/codes/ids/results transfer +
    /// kernel scan (exact rerank stays on CPU and is already counted by
    /// `estimate_cpu_us`'s rerank term, so the caller adds the two).
    pub fn estimate_gpu_us(
        &self,
        nlist: usize,
        nprobe: usize,
        _rerank: usize,
        n: usize,
    ) -> Option<f64> {
        let gpu = self.gpu.as_ref()?;
        let vecs = nprobe as f64 * (n.max(1) as f64 / nlist.max(1) as f64);
        // Per query: codes = vecs * 16 bytes (PQ8, dim 128), LUT = 16*256*4,
        // ids + dists out = vecs * 8 bytes.
        let code_bytes = vecs * 16.0;
        let lut_bytes = 16.0 * 256.0 * 4.0;
        let out_bytes = vecs * 8.0;
        Some(gpu.estimate_us(vecs, code_bytes, lut_bytes, out_bytes))
    }
}

// ---------------------------------------------------------------------------
// Load / save
// ---------------------------------------------------------------------------

/// Load a cached profile when it exists AND is valid for `caps`.
pub fn load_profile(path: &Path, caps: &HardwareCapabilities) -> Option<CalibrationProfile> {
    let text = std::fs::read_to_string(path).ok()?;
    let profile: CalibrationProfile = serde_json::from_str(&text).ok()?;
    if profile.matches(caps) {
        Some(profile)
    } else {
        None
    }
}

/// Persist a profile (creates parent directories). Best-effort: a failed
/// save never blocks API use.
pub fn save_profile(path: &Path, profile: &CalibrationProfile) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(profile).map_err(|e| e.to_string())?;
    crate::engines::storage::write_atomic(path, json.as_bytes())
        .map_err(|e| format!("calibration save failed: {e}"))
}

// ---------------------------------------------------------------------------
// Lightweight measurement
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random f32 buffer (seeded; used for every bench so a
/// profile is reproducible on identical hardware).
fn bench_buffer(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.gen::<f32>()).collect()
}

fn bench_us<F: FnMut()>(mut f: F, iters: usize) -> f64 {
    // Warmup then measure; report the average.
    f();
    let t0 = Instant::now();
    for _ in 0..iters {
        f();
    }
    t0.elapsed().as_secs_f64() * 1e6 / iters as f64
}

/// Measure the real microbenchmarks. Deterministic inputs, fixed iteration
/// counts; total wall time ~30-60 ms on a modern CPU.
pub fn run_lightweight(caps: &HardwareCapabilities) -> CalibrationProfile {
    const DIM: usize = 128;
    let a = bench_buffer(DIM, 0xC0_DE_00_01);
    let b = bench_buffer(DIM, 0xC0_DE_00_02);
    let subdim = 8usize;
    let m = DIM / subdim; // 16 subquantizers
    let k = 256usize;
    // Codebook: m blocks x k codewords x subdim floats (matches the PQ8
    // shared-LUT layout the scan kernel gathers from).
    let codebook = bench_buffer(m * k * subdim, 0xC0_DE_00_03);
    let q = bench_buffer(DIM, 0xC0_DE_00_04);
    let lut = vec![0.0f32; m * k];
    let codes: Vec<u8> = (0..100_000).map(|i| (i % 256) as u8).collect();

    // 1. Dot throughput (routing proxy).
    let dot_us = bench_us(
        || {
            std::hint::black_box(crate::utils::math::dot(&a, &b));
        },
        20_000,
    );
    // 2. Exact squared-L2 throughput (rerank proxy).
    let l2_us = bench_us(
        || {
            std::hint::black_box(crate::utils::math::l2_sqr(&a, &b));
        },
        20_000,
    );
    // 3. LUT build: for each block, dot the query block against every
    //    codeword (this is the per-query ADC LUT construction).
    let lut_build_us = bench_us(
        || {
            let mut out = lut.clone();
            for j in 0..m {
                let qb = &q[j * subdim..(j + 1) * subdim];
                for c in 0..k {
                    let cb = &codebook[(j * k + c) * subdim..(j * k + c + 1) * subdim];
                    out[j * k + c] = crate::utils::math::dot(qb, cb);
                }
            }
            std::hint::black_box(&out);
        },
        300,
    );
    // 4. Shared-LUT gather scan: per vector, sum one gather per subquantizer
    //    (the exact access pattern of the production scan kernel).
    let scan_us = bench_us(
        || {
            let mut acc = 0.0f32;
            for &code in &codes {
                let c = code as usize;
                for j in 0..m {
                    acc += lut[j * k + c];
                }
            }
            std::hint::black_box(acc);
        },
        3,
    );
    let scan_per_vec = scan_us / codes.len() as f64;

    CalibrationProfile {
        format: CALIBRATION_FORMAT,
        proxicord_version: caps.proxicord_version.clone(),
        fingerprint: caps.fingerprint.clone(),
        simd: caps.simd.as_str().to_string(),
        cores: caps.cpu.logical_cores,
        created_unix: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        dot_us_per_kdim: dot_us * 1000.0 / DIM as f64,
        l2_us_per_kdim: l2_us * 1000.0 / DIM as f64,
        lut_build_us,
        scan_gather_us_per_vec: scan_per_vec,
        gpu: run_gpu_lightweight(caps),
    }
}

/// Measure REAL accelerator kernel timings on the best OpenCL device (when
/// one with verified kernels exists). Every number is a real kernel
/// execution on the actual device — this is the calibration data the planner
/// uses to decide CPU vs GPU. `None` on machines without an accelerator.
pub fn run_gpu_lightweight(caps: &HardwareCapabilities) -> Option<GpuCalib> {
    let backend = crate::runtime::gpu::opencl_backend::OpenClBackend::try_new().ok()?;
    let device_id = backend.device.id_string();
    let device_name = backend.device.name.clone();
    let mut ctx = backend.into_context()?;
    let launch_us = ctx.measure_launch_us(30).ok()?;
    let transfer_us_per_mb = ctx.measure_transfer_us_per_mb(1 << 20, 10).ok()?;
    let scan_us_per_kvec = ctx.measure_scan_us_per_kvec(100_000, 16, 5).ok()?;
    let _ = caps;
    Some(GpuCalib {
        kind: "opencl".to_string(),
        device_name,
        device_id,
        scan_us_per_kvec,
        transfer_us_per_mb,
        launch_us,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::hardware::HardwareDiscovery;

    #[test]
    fn lightweight_profile_is_sane() {
        let caps = HardwareDiscovery::detect();
        let p = run_lightweight(&caps);
        // All measurements must be strictly positive and finite.
        assert!(p.dot_us_per_kdim.is_finite() && p.dot_us_per_kdim > 0.0);
        assert!(p.l2_us_per_kdim.is_finite() && p.l2_us_per_kdim > 0.0);
        assert!(p.lut_build_us.is_finite() && p.lut_build_us > 0.0);
        assert!(p.scan_gather_us_per_vec.is_finite() && p.scan_gather_us_per_vec > 0.0);
        // Cross-kernel ratios are NOT asserted: wall-clock microbenchmarks
        // inherit host contention, so under parallel test load either kernel
        // can measure faster than the other (dot and L2 are both single-pass
        // AVX2 kernels of near-equal cost). What must hold is the fingerprint
        // binding — the profile is only reused on matching hardware.
        assert!(p.matches(&caps));
        // The profile serializes and round-trips (f64 within 1 ULP of the
        // JSON shortest-repr path — compare with a tiny relative epsilon).
        let json = serde_json::to_string(&p).unwrap();
        let back: CalibrationProfile = serde_json::from_str(&json).unwrap();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(1.0);
        assert!(close(back.dot_us_per_kdim, p.dot_us_per_kdim));
        assert_eq!(back.fingerprint, p.fingerprint);
    }

    #[test]
    fn profile_roundtrip_and_invalidation() {
        let caps = HardwareDiscovery::detect();
        let p = run_lightweight(&caps);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cal.json");
        save_profile(&path, &p).unwrap();
        let loaded = load_profile(&path, &caps).unwrap();
        assert_eq!(loaded.fingerprint, p.fingerprint);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(1.0);
        assert!(close(loaded.dot_us_per_kdim, p.dot_us_per_kdim));
        // A fingerprint mismatch (different machine/caps) invalidates.
        let mut other = caps.clone();
        other.fingerprint = "0000000000000000".to_string();
        assert!(load_profile(&path, &other).is_none());
    }

    #[test]
    fn estimate_is_finite_and_monotonic() {
        let caps = HardwareDiscovery::detect();
        let p = run_lightweight(&caps);
        let a = p.estimate_cpu_us(2048, 64, 512, 1_000_000, 128);
        let b = p.estimate_cpu_us(2048, 144, 1200, 1_000_000, 128);
        assert!(a.is_finite() && a > 0.0);
        assert!(b > a, "more work must estimate higher");
        // The GPU estimate, when present, is finite and positive.
        if let Some(g) = p.estimate_gpu_us(2048, 144, 1200, 1_000_000) {
            assert!(g.is_finite() && g > 0.0);
        }
    }
}
