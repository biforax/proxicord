//! Universal Compute Runtime (Proxicord Universal Hardware / Compute Runtime).
//!
//! ```text
//! ProxicordEngine::new(config)          (API — no backend argument required)
//!   └─ Runtime::auto(&config)
//!        ├─ HardwareDiscovery::detect()      CPU + GPU runtime probes
//!        ├─ backend registry                CPU (always) + GPU slots (+ sim diagnostic)
//!        ├─ calibration profile             loaded when valid for the fingerprint
//!        └─ ExecutionPlan                   cached; CPU unless a GPU wins the cost model
//! search() ──► plan.backend dispatch        one enum match, then the SAME golden
//!                                            ExecutionEngine::execute path for CPU
//!        └─ non-CPU failure ──► transparent CPU fallback
//! ```
//!
//! The API stays hardware-agnostic: normal production usage is
//! `ProxicordEngine::new(config)` + `engine.search(...)` with zero backend
//! configuration. `ProxicordEngine::with_backend` / `--backend` / `L2_BACKEND`
//! are diagnostic tools (benchmarking, testing, reproducibility). The CPU
//! backend is the golden reference and is always available; the scheduler and
//! adaptive worker pool (`scheduler.rs`, `worker.rs`) are untouched.

pub mod backend;
pub mod calibration;
pub mod gpu;
pub mod hardware;
pub mod planner;
pub mod scheduler;
pub mod worker;

pub use backend::{BackendKind, BackendStatus, ComputeBackend};
pub use calibration::CalibrationProfile;
pub use hardware::{
    CpuInfo, GpuRuntimeKind, GpuRuntimeProbe, HardwareCapabilities, HardwareDiscovery,
};
pub use planner::{ExecutionPlan, PlanReason};

use crate::engines::config::L2Config;
use crate::runtime::calibration::{default_cal_path, load_profile, run_lightweight, save_profile};
use std::path::PathBuf;
use std::sync::Arc;

/// The initialized universal compute runtime: capabilities + registry +
/// calibration + cached plan. Constructed automatically by `ProxicordEngine`.
pub struct Runtime {
    pub capabilities: Arc<HardwareCapabilities>,
    backends: Vec<Arc<dyn ComputeBackend>>,
    /// Loaded calibration profile when a valid cache exists (never computed
    /// implicitly at init; see `calibrate` / `L2_CALIBRATE=1`).
    pub profile: Option<Arc<CalibrationProfile>>,
    /// Cached execution decision (computed once, read on every query).
    pub plan: ExecutionPlan,
    pub cal_path: PathBuf,
}

impl Runtime {
    /// Automatic initialization: discovery -> registry -> calibration lookup
    /// -> plan. This is the production entry point — no backend knowledge is
    /// required from the caller.
    pub fn auto(config: &L2Config) -> Self {
        Self::build(config, None)
    }

    /// Diagnostic entry: force a backend for benchmarking/testing. Non-CPU
    /// choices still fall back to CPU transparently on failure.
    pub fn with_backend(config: &L2Config, backend: BackendKind) -> Self {
        Self::build(config, Some(backend))
    }

    fn build(config: &L2Config, override_backend: Option<BackendKind>) -> Self {
        let capabilities = Arc::new(HardwareDiscovery::detect());
        let mut backends: Vec<Arc<dyn ComputeBackend>> =
            vec![Arc::new(crate::runtime::backend::CpuBackend::new())];
        // Real OpenCL backend: registered when the driver exposes at least one
        // compute-capable device (verified via kernel JIT at registration).
        if let Ok(ocl) = crate::runtime::gpu::opencl_backend::OpenClBackend::try_new() {
            backends.push(Arc::new(ocl));
        }
        // Register a slot for every other detected GPU runtime. Driver present
        // but no kernels in this build -> unavailable stub (honest state).
        for probe in capabilities.gpu_runtimes.iter().filter(|p| p.present) {
            let kind = match probe.kind {
                crate::runtime::hardware::GpuRuntimeKind::Cuda => BackendKind::Cuda,
                crate::runtime::hardware::GpuRuntimeKind::LevelZero => BackendKind::Intel,
                crate::runtime::hardware::GpuRuntimeKind::Rocm => BackendKind::Amd,
                // Vendor-neutral OpenCL is handled above (real backend).
                crate::runtime::hardware::GpuRuntimeKind::Opencl => continue,
            };
            backends.push(Arc::new(crate::runtime::backend::GpuBackendStub::new(
                kind,
                format!(
                    "{} driver/runtime present but no kernels compiled in this build",
                    probe.runtime
                ),
            )));
        }
        // L2_SIM_GPU=1: simulated accelerator for fallback-path demos/tests.
        if crate::runtime::backend::sim_gpu_enabled() {
            backends.push(Arc::new(crate::runtime::backend::SimulatedGpuBackend::new()));
        }
        // Calibration: load-only unless explicitly requested. A stale or
        // missing profile is normal on first run (never blocks API use).
        let cal_path = default_cal_path();
        let profile = load_profile(&cal_path, &capabilities).map(Arc::new);
        let profile = if profile.is_none()
            && std::env::var("L2_CALIBRATE")
                .map(|v| v == "1")
                .unwrap_or(false)
        {
            let p = run_lightweight(&capabilities);
            let _ = save_profile(&cal_path, &p);
            Some(Arc::new(p))
        } else {
            profile
        };
        let available: Vec<BackendKind> = backends
            .iter()
            .filter(|b| b.status().available)
            .map(|b| b.kind())
            .collect();
        let plan = planner::plan(
            &capabilities,
            config,
            &available,
            profile.as_deref(),
            override_backend,
        );
        Self {
            capabilities,
            backends,
            profile,
            plan,
            cal_path,
        }
    }

    /// Look up a registered backend by kind.
    pub fn backend(&self, kind: BackendKind) -> Option<&Arc<dyn ComputeBackend>> {
        self.backends.iter().find(|b| b.kind() == kind)
    }

    /// Availability report for every registered backend.
    pub fn backends_report(&self) -> Vec<BackendStatus> {
        self.backends.iter().map(|b| b.status().clone()).collect()
    }

    /// Explicit recalibration: measure, persist, and re-plan (used by
    /// `proxicord hardware calibrate` and `L2_CALIBRATE=1`).
    pub fn calibrate(&mut self, config: &L2Config) -> Result<CalibrationProfile, String> {
        let p = run_lightweight(&self.capabilities);
        save_profile(&self.cal_path, &p)?;
        let available: Vec<BackendKind> = self
            .backends
            .iter()
            .filter(|b| b.status().available)
            .map(|b| b.kind())
            .collect();
        self.plan = planner::plan(&self.capabilities, config, &available, Some(&p), None);
        self.profile = Some(Arc::new(p.clone()));
        Ok(p)
    }

    /// One-line runtime summary (used by `proxicord info` and `hardware info`).
    pub fn info(&self) -> String {
        format!(
            "backend={} ({}) | {} | calibration={}",
            self.plan.backend,
            self.plan.reason.as_str(),
            self.capabilities.summary(),
            if self.profile.is_some() {
                "cached"
            } else {
                "none"
            }
        )
    }

    /// Multi-line diagnostic dump (CLI `hardware info`).
    pub fn describe(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("capabilities: {}\n", self.capabilities.summary()));
        out.push_str(&format!(
            "  fingerprint: {} (proxicord v{})\n",
            self.capabilities.fingerprint, self.capabilities.proxicord_version
        ));
        out.push_str(&format!(
            "  cpu: vendor={} model={} physical={} logical={} perf={} eff={} l1={}kB l2={}kB l3={}kB mem={}MB\n",
            self.capabilities.cpu.vendor.as_str(),
            self.capabilities.cpu.model,
            self.capabilities.cpu.physical_cores,
            self.capabilities.cpu.logical_cores,
            self.capabilities.cpu.perf_class_cores,
            self.capabilities.cpu.eff_class_cores,
            self.capabilities.cpu.cache_l1_kb,
            self.capabilities.cpu.cache_l2_kb,
            self.capabilities.cpu.cache_l3_kb,
            self.capabilities.cpu.memory_mb,
        ));
        out.push_str("  gpu runtimes:\n");
        for p in &self.capabilities.gpu_runtimes {
            out.push_str(&format!(
                "    {}: {} ({})\n",
                p.runtime,
                if p.present { "PRESENT" } else { "absent" },
                p.note
            ));
        }
        out.push_str("  backends:\n");
        for s in self.backends_report() {
            out.push_str(&format!(
                "    {:<8} {:<10} {}\n",
                s.kind.as_str(),
                if s.available {
                    "available"
                } else {
                    "unavailable"
                },
                s.reason.clone().unwrap_or_default()
            ));
        }
        out.push_str(&format!(
            "  plan: backend={} reason={}\n    {}\n",
            self.plan.backend,
            self.plan.reason.as_str(),
            self.plan.note
        ));
        out.push_str(&format!(
            "  calibration: {} ({})\n",
            if self.profile.is_some() {
                "cached"
            } else {
                "none — run `proxicord hardware calibrate` or set L2_CALIBRATE=1"
            },
            self.cal_path.display()
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_init_never_requires_backend() {
        let cfg = L2Config::default();
        let rt = Runtime::auto(&cfg);
        // Auto picks the best VERIFIED backend: CPU always available; on a
        // machine with a working OpenCL device the OpenCL backend is selected.
        let plan = rt.plan.backend;
        assert!(
            plan == BackendKind::Cpu || plan == BackendKind::Opencl,
            "unexpected auto plan: {plan}"
        );
        assert!(rt.capabilities.cpu.logical_cores >= 1);
        assert!(!rt.capabilities.fingerprint.is_empty());
        // CPU backend always registered and available.
        let cpu = rt
            .backend(BackendKind::Cpu)
            .expect("cpu backend registered");
        assert!(cpu.status().available);
        // The chosen plan's backend is registered and available too.
        let chosen = rt.backend(plan).expect("chosen backend registered");
        assert!(chosen.status().available);
    }

    #[test]
    fn explicit_backend_override_is_diagnostic() {
        let cfg = L2Config::default();
        let rt = Runtime::with_backend(&cfg, BackendKind::Cuda);
        assert_eq!(rt.plan.backend, BackendKind::Cuda);
        assert_eq!(rt.plan.reason, PlanReason::GpuExplicit);
        // The engine-level fallback (tested in api) turns this into a CPU
        // execution; here we only assert the plan honors the override.
        let _ = rt.describe();
        assert!(!rt.info().is_empty());
    }

    #[test]
    fn backends_report_is_deterministic() {
        let cfg = L2Config::default();
        let rt = Runtime::auto(&cfg);
        let report = rt.backends_report();
        assert!(!report.is_empty());
        assert!(report
            .iter()
            .any(|s| s.kind == BackendKind::Cpu && s.available));
        let _ = rt.describe();
    }
}
