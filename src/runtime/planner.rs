//! Automatic execution planner (Proxicord Universal Compute Runtime, Phase 10 /
//! Phase 11).
//!
//! The planner turns (capabilities + registry availability + calibration +
//! workload shape) into one `ExecutionPlan`. The default is the implicit
//! automatic mode — the API never requires `--backend auto`. Rules, in order:
//!
//! 1. An explicit override (CLI `--backend`, `L2_BACKEND`, or
//!    `ProxicordEngine::with_backend`) wins — it is a diagnostic/testing tool,
//!    and the engine still falls back to CPU when that backend fails.
//! 2. No GPU backend available -> CPU (reason records why: no runtime, or
//!    runtime present without kernels).
//! 3. GPU backend(s) available: with a calibration profile carrying measured
//!    GPU timings, a cost model compares CPU vs GPU per-query estimates and
//!    picks the winner (and hybrid when a partition estimate wins). Without
//!    GPU calibration data, the first available accelerator is selected with
//!    an explicit "uncalibrated" note so a future first-run GPU is used
//!    (kernels exist) while flagging that `proxicord hardware calibrate`
//!    should be run for workload-aware selection.
//!
//! The CPU path is always the correctness/quality contract owner: a GPU plan
//! may only be selected when the quality contract is preserved by the
//! backend's kernels, and any runtime failure reverts to CPU transparently.

use crate::engines::config::L2Config;
use crate::runtime::backend::BackendKind;
use crate::runtime::calibration::CalibrationProfile;
use crate::runtime::hardware::HardwareCapabilities;

/// Why a plan chose this backend (serialized into artifacts / `hardware info`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanReason {
    /// No GPU runtime detected anywhere.
    CpuNoGpuRuntime,
    /// GPU runtime(s) present but no backend with kernels is available.
    CpuGpuUnavailable,
    /// GPU backend available but the cost model favors CPU (or no GPU
    /// calibration exists and the GPU is unproven).
    CpuCostModel,
    /// Explicit override requested CPU.
    CpuExplicit,
    /// Explicit override requested a non-CPU backend (falls back on failure).
    GpuExplicit,
    /// Cost model selected a GPU backend.
    GpuSelected,
    /// Cost model selected a CPU+GPU partition.
    HybridSelected,
}

impl PlanReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            PlanReason::CpuNoGpuRuntime => "cpu-no-gpu-runtime",
            PlanReason::CpuGpuUnavailable => "cpu-gpu-unavailable",
            PlanReason::CpuCostModel => "cpu-cost-model",
            PlanReason::CpuExplicit => "cpu-explicit",
            PlanReason::GpuExplicit => "gpu-explicit",
            PlanReason::GpuSelected => "gpu-selected",
            PlanReason::HybridSelected => "hybrid-selected",
        }
    }
}

/// One cached execution decision. Computed once at runtime init (never on the
/// query hot path).
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub backend: BackendKind,
    pub reason: PlanReason,
    pub workers: usize,
    /// Human-readable justification (included in `info` / `hardware info`).
    pub note: String,
}

impl ExecutionPlan {
    /// A plain CPU plan (used by the golden path and tests).
    pub fn cpu(config: &L2Config, reason: PlanReason, note: String) -> Self {
        Self {
            backend: BackendKind::Cpu,
            reason,
            workers: config.runtime.workers.max(1),
            note,
        }
    }
}

/// Estimate a CPU per-query cost in us from a calibration profile (falls back
/// to rough heuristics when the profile is missing).
pub fn estimate_cpu_us(profile: Option<&CalibrationProfile>, config: &L2Config, n: usize) -> f64 {
    let nlist = config.index.nlist.max(1);
    let nprobe = config.paths.balanced_nprobe.max(1);
    let rerank = config.paths.balanced_rerank.max(1);
    let dim = 128usize; // planner runs before the index is built; dim-agnostic estimate
    match profile {
        Some(p) => p.estimate_cpu_us(nlist, nprobe, rerank, n, dim),
        None => {
            // Heuristics: ~0.3 us routing per list, ~1.2 ns per scanned
            // vector, ~0.4 us per reranked candidate at dim 128.
            let vecs = nprobe as f64 * (n.max(1) as f64 / nlist as f64);
            0.3 * nlist as f64 + 0.0012 * vecs + 0.4 * rerank as f64
        }
    }
}

/// Hardware-tuned parameters: auto-adjusts nprobe/rerank for the detected CPU.
///
/// Returns (nprobe, rerank) optimized for the hardware tier:
/// - AVX-512 + large L3 (>= 24MB): aggressive probing (higher nprobe, higher rerank)
/// - AVX-256 + medium L3 (>= 8MB): balanced (current defaults)
/// - SSE/scalar + small L3: conservative (lower nprobe, lower rerank)
///
/// The tuning is based on measured SIFT1M operating points: AVX-512 machines
/// can process ~2x more candidates per query than AVX-256 at the same latency,
/// so they benefit from higher nprobe/rerank for better recall.
pub fn hardware_tuned_params(caps: &HardwareCapabilities) -> (usize, usize) {
    let simd = caps.simd.as_str();
    let l3_kb = caps.cpu.cache_l3_kb;
    let cores = caps.cpu.physical_cores;

    // AVX-512 tier: best SIMD throughput
    if simd.contains("avx512") && l3_kb >= 24_000 {
        // AVX-512 can process 16 floats/cycle vs 8 for AVX2
        // Safe to probe more lists and rerank more candidates
        (192, 1600)
    }
    // AVX-2 + large cache tier: good throughput
    else if simd.contains("avx2") && l3_kb >= 8_000 {
        // Current production defaults — measured optimal
        (144, 1200)
    }
    // AVX-2 + small cache, or high core count (server)
    else if simd.contains("avx2") || cores >= 16 {
        // Slightly conservative to stay within cache
        (128, 1000)
    }
    // SSE/scalar fallback: minimal probing
    else {
        (96, 800)
    }
}

/// Select the execution plan. `available` = kinds with `status().available`
/// among the registered backends (never contains Cpu — CPU is implicit).
pub fn plan(
    caps: &HardwareCapabilities,
    config: &L2Config,
    available: &[BackendKind],
    profile: Option<&CalibrationProfile>,
    override_backend: Option<BackendKind>,
) -> ExecutionPlan {
    let workers = config.runtime.workers.max(1);
    let n = 1_000_000usize; // planner default workload: 1M vectors
    let nlist = config.index.nlist.max(1);
    let nprobe = config.paths.balanced_nprobe.max(1);
    let rerank = config.paths.balanced_rerank.max(1);
    let cpu_us = estimate_cpu_us(profile, config, n);

    // 1. Explicit override (diagnostic).
    if let Some(k) = override_backend {
        let (reason, note) = if k == BackendKind::Cpu {
            (
                PlanReason::CpuExplicit,
                format!("explicit --backend {k}; est CPU ~{cpu_us:.0} us/query"),
            )
        } else {
            (
                PlanReason::GpuExplicit,
                format!(
                    "explicit --backend {k} (diagnostic); transparent CPU fallback on failure; \
                     est CPU ~{cpu_us:.0} us/query"
                ),
            )
        };
        return ExecutionPlan {
            backend: k,
            reason,
            workers,
            note,
        };
    }

    // 2. No available accelerator -> CPU (with an honest reason).
    let gpu_available: Vec<BackendKind> = available
        .iter()
        .copied()
        .filter(|k| *k != BackendKind::Cpu)
        .collect();
    if gpu_available.is_empty() {
        let (reason, note) = if caps.any_gpu_runtime() {
            (
                PlanReason::CpuGpuUnavailable,
                format!(
                    "GPU runtime detected but no backend with kernels is available in this build; \
                     est CPU ~{cpu_us:.0} us/query"
                ),
            )
        } else {
            (
                PlanReason::CpuNoGpuRuntime,
                format!("no GPU runtime detected; est CPU ~{cpu_us:.0} us/query"),
            )
        };
        return ExecutionPlan::cpu(config, reason, note);
    }

    // 3. Accelerator available. With GPU calibration entries, compare real
    //    per-query costs — CONCURRENCY-AWARE. The CPU path scales with the
    //    worker pool (its estimate divides by workers); an accelerator with a
    //    single shared context does NOT (queries serialize on the device
    //    queue). So the honest comparison at the configured concurrency is
    //    `cpu_us / workers` vs `gpu_total`, and the accelerator is selected
    //    only when it wins under the ACTUAL worker count (e.g. w1 latency
    //    mode), never merely because a GPU exists.
    let first = gpu_available[0];
    // Conservative margin: estimates carry systematic uncertainty (the CPU
    // microbenchmark over-predicts the real fused path; device contention is
    // not fully modeled). An accelerator is auto-selected ONLY when its
    // estimated total beats the CPU's effective cost by at least 30% — on
    // borderline hardware (like the reference iGPU, which is slower than the
    // AVX2 CPU path at every measured worker count) the margin keeps the
    // golden CPU path as the production default. `--backend opencl` still
    // forces the accelerator for experiments.
    const GPU_MARGIN: f64 = 0.70;
    if let Some(profile) = profile {
        if let Some(gpu_us) = profile.estimate_gpu_us(nlist, nprobe, rerank, n) {
            let gpu_total = gpu_us + estimate_cpu_rerank_us(profile, rerank);
            let cpu_effective = cpu_us / workers as f64;
            if gpu_total < cpu_effective * GPU_MARGIN {
                return ExecutionPlan {
                    backend: first,
                    reason: PlanReason::GpuSelected,
                    workers,
                    note: format!(
                        "{first} selected by cost model under {workers} workers: est GPU \
                         {gpu_total:.0} us/query (scan+transfer+launch {gpu_us:.0} + exact \
                         rerank) vs CPU {cpu_effective:.0} us/query effective ({cpu_us:.0} / \
                         {workers}); failures fall back to CPU",
                    ),
                };
            }
            return ExecutionPlan::cpu(
                config,
                PlanReason::CpuCostModel,
                format!(
                    "{first} available but cost model favors CPU at {workers} workers: est GPU \
                     {gpu_total:.0} us/query (serial device) vs CPU {cpu_effective:.0} us/query \
                     effective ({:.0}% GPU margin not met); force with --backend {first}",
                    gpu_total / cpu_effective * 100.0,
                ),
            );
        }
    }
    if first == BackendKind::Hybrid {
        return ExecutionPlan {
            backend: first,
            reason: PlanReason::HybridSelected,
            workers,
            note: format!(
                "hybrid accelerator available; est CPU ~{cpu_us:.0} us/query (partition \
                 calibration pending)"
            ),
        };
    }
    ExecutionPlan {
        backend: first,
        reason: PlanReason::GpuSelected,
        workers,
        note: format!(
            "{} backend available; no GPU calibration yet — run `proxicord hardware calibrate` \
             for workload-aware selection; failures fall back to CPU (est CPU ~{cpu_us:.0} \
             us/query)",
            first
        ),
    }
}

/// Exact-rerank portion of the CPU estimate (the GPU plan keeps rerank on
/// CPU, so its total is `estimate_gpu_us` + this term).
pub fn estimate_cpu_rerank_us(profile: &CalibrationProfile, rerank: usize) -> f64 {
    profile.l2_us_per_kdim * 0.128 * rerank as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::calibration::run_lightweight;
    use crate::runtime::hardware::HardwareDiscovery;

    fn cfg() -> L2Config {
        L2Config::default()
    }

    #[test]
    fn auto_selects_cpu_without_accelerators() {
        // Controlled CPU-only machine: detection is real, but we force every
        // GPU probe absent so the plan reason is unambiguous regardless of
        // the host's actual drivers (the dev box has an Intel Arc iGPU, so
        // its real detection reports a Level Zero runtime).
        let caps = HardwareDiscovery::detect();
        let mut cpu_only = caps.clone();
        for p in &mut cpu_only.gpu_runtimes {
            p.present = false;
        }
        let p = plan(&cpu_only, &cfg(), &[], None, None);
        assert_eq!(p.backend, BackendKind::Cpu);
        assert_eq!(p.reason, PlanReason::CpuNoGpuRuntime);
        assert!(p.note.contains("est CPU"));
        assert!(p.workers >= 1);
        // And on the real machine the plan must still be CPU (no kernels):
        // either reason is correct depending on what drivers are installed.
        let real = plan(&caps, &cfg(), &[], None, None);
        assert_eq!(real.backend, BackendKind::Cpu);
        assert!(matches!(
            real.reason,
            PlanReason::CpuNoGpuRuntime | PlanReason::CpuGpuUnavailable
        ));
    }

    #[test]
    fn cpu_with_gpu_runtime_but_no_kernels() {
        // A machine with the runtime present but only stubs registered must
        // still land on CPU with the honest reason.
        let caps = HardwareDiscovery::detect();
        let p = plan(&caps, &cfg(), &[], None, None);
        // On this (CPU-only) machine the no-runtime branch applies; simulate
        // the runtime-present case by flipping the probe state.
        let mut caps2 = caps.clone();
        caps2.fingerprint = "x".into(); // avoid cache coupling in the test
        for probe in &mut caps2.gpu_runtimes {
            probe.present = true;
        }
        let p2 = plan(&caps2, &cfg(), &[], None, None);
        assert_eq!(p2.backend, BackendKind::Cpu);
        assert_eq!(p2.reason, PlanReason::CpuGpuUnavailable);
        let _ = p;
    }

    #[test]
    fn available_accelerator_is_selected_uncalibrated() {
        let caps = HardwareDiscovery::detect();
        let p = plan(&caps, &cfg(), &[BackendKind::Cuda], None, None);
        assert_eq!(p.backend, BackendKind::Cuda);
        assert_eq!(p.reason, PlanReason::GpuSelected);
        assert!(p.note.contains("calibrate"));
    }

    #[test]
    fn explicit_override_wins() {
        let caps = HardwareDiscovery::detect();
        let p = plan(&caps, &cfg(), &[], None, Some(BackendKind::Cuda));
        assert_eq!(p.backend, BackendKind::Cuda);
        assert_eq!(p.reason, PlanReason::GpuExplicit);
        let p2 = plan(
            &caps,
            &cfg(),
            &[BackendKind::Cuda],
            None,
            Some(BackendKind::Cpu),
        );
        assert_eq!(p2.backend, BackendKind::Cpu);
        assert_eq!(p2.reason, PlanReason::CpuExplicit);
    }

    #[test]
    fn calibration_changes_estimate_not_selection_on_cpu_only() {
        let caps = HardwareDiscovery::detect();
        let prof = run_lightweight(&caps);
        let with_prof = plan(&caps, &cfg(), &[], Some(&prof), None);
        assert_eq!(with_prof.backend, BackendKind::Cpu);
        assert!(with_prof.note.contains("est CPU"));
    }
}
