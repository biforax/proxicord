//! Compute backends (Proxicord Universal Compute Runtime, Phase 5 / Phase 6 /
//! Phase 7-9 / Phase 18).
//!
//! One canonical backend abstraction sits between the algorithm layer (IVF,
//! PQ, OPQ, predictive control, rerank — all in `engines/`) and physical
//! hardware. The **CPU backend is the golden reference**: it executes the
//! exact same `ExecutionEngine` path the engine always used, so the universal
//! layer adds zero hot-path overhead (dispatch is one enum match on a cached
//! plan, never dynamic dispatch inside a kernel loop).
//!
//! GPU backends are registered per detected runtime. On a machine with no
//! driver/runtime the stub reports `available: false` with an honest reason
//! and the planner selects CPU. The `SimulatedGpuBackend` (registered only
//! when `L2_SIM_GPU=1`) reports available but fails every query, which
//! exercises the engine's transparent CPU fallback on any machine — a
//! deliberate diagnostic, never part of the normal auto plan.
//!
//! Extending with real kernels (CUDA / Level Zero / ROCm) is a per-backend
//! implementation of `ComputeBackend::execute_query` (and, later, the
//! primitive-level hooks `pq_scan` / `rerank_exact` for hybrid execution);
//! the runtime, planner, calibration, and fallback machinery already handle
//! it — see Proxicord universal runtime.

use crate::core::types::SearchResult;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Execution backend selected by the runtime planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendKind {
    Cpu,
    Cuda,
    Intel,
    Amd,
    /// Real OpenCL acceleration (vendor-neutral; the actual kernels shipped
    /// in this build — see `runtime::gpu::opencl`).
    Opencl,
    Hybrid,
}

impl BackendKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendKind::Cpu => "cpu",
            BackendKind::Cuda => "cuda",
            BackendKind::Intel => "intel",
            BackendKind::Amd => "amd",
            BackendKind::Opencl => "opencl",
            BackendKind::Hybrid => "hybrid",
        }
    }

    /// Parse a CLI/env backend name. `"auto"` is *not* a backend — the
    /// runtime's automatic mode is implicit (callers that treat `auto` as a
    /// required argument are the anti-pattern this layer removes), so `auto`
    /// and unknown names parse as an error and callers fall back to the
    /// runtime default.
    pub fn parse(s: &str) -> Option<BackendKind> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Some(BackendKind::Cpu),
            "cuda" | "nvidia" => Some(BackendKind::Cuda),
            "intel" | "level_zero" | "l0" => Some(BackendKind::Intel),
            "amd" | "rocm" | "hip" => Some(BackendKind::Amd),
            "opencl" | "ocl" => Some(BackendKind::Opencl),
            "hybrid" | "gpu" => Some(BackendKind::Hybrid),
            _ => None,
        }
    }
}

impl std::str::FromStr for BackendKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        BackendKind::parse(s).ok_or_else(|| format!("unknown backend '{s}'"))
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Availability + reason for one registered backend (diagnostics/reporting).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStatus {
    pub kind: BackendKind,
    pub available: bool,
    pub reason: Option<String>,
}

/// Backend execution failures. The engine maps any of these to the automatic
/// CPU fallback (transparent to the API caller).
#[derive(Debug, Clone)]
pub enum BackendError {
    /// Backend not usable on this machine (no driver/runtime/kernels).
    Unavailable(String),
    /// Kernel execution failed (device error, OOM, lost device).
    Kernel(String),
    /// Host<->device transfer failed.
    Transfer(String),
    /// Device-level failure (device disappeared, driver reset).
    Device(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BackendError::Unavailable(s) => write!(f, "backend unavailable: {s}"),
            BackendError::Kernel(s) => write!(f, "backend kernel failed: {s}"),
            BackendError::Transfer(s) => write!(f, "backend transfer failed: {s}"),
            BackendError::Device(s) => write!(f, "backend device failed: {s}"),
        }
    }
}

impl std::error::Error for BackendError {}

/// Everything a real accelerator backend needs to run one end-to-end query
/// itself (index, query, budgets). The engine builds this on the golden CPU
/// path and hands it to `ComputeBackend::accelerated_search`.
pub struct GpuSearchContext<'a> {
    pub index: &'a crate::engines::index::IvfIndex,
    pub query: &'a [f32],
    pub k: usize,
    pub query_id: u64,
    pub config: &'a crate::engines::config::L2Config,
    pub path_override: Option<crate::core::types::ExecutionPath>,
}

/// Everything a real accelerator backend needs to run a BATCH of end-to-end
/// queries itself. The batch path uploads the index codes/ids once per batch
/// and scans all queries in one kernel launch (the regime where GPUs win);
/// results come back in the same order as `queries`.
pub struct GpuBatchContext<'a> {
    pub index: &'a crate::engines::index::IvfIndex,
    pub queries: &'a [&'a [f32]],
    pub k: usize,
    pub base_query_id: u64,
    pub config: &'a crate::engines::config::L2Config,
    pub path_override: Option<crate::core::types::ExecutionPath>,
}

/// The canonical compute-backend contract.
///
/// The backend owns *where and how* work executes; the algorithm layer owns
/// *what* work needs to happen. Two entry points:
///
/// - `execute_query(cpu_work)` — the closure-based hook used by the fallback
///   machinery and diagnostics; the CPU backend runs the closure, GPU
///   backends that cannot split work through a closure delegate to it.
/// - `accelerated_search(ctx)` — the real-acceleration hook. A backend that
///   can execute the query on its own kernels returns `Ok(Some(result))`;
///   returning `Ok(None)` means "this configuration is not accelerated here —
///   run the golden CPU path" (the engine then does exactly that,
///   transparently).
pub trait ComputeBackend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn status(&self) -> &BackendStatus;

    /// Execute one end-to-end query. The default implementation delegates to
    /// the golden CPU path; backends override with their kernels.
    fn execute_query(
        &self,
        cpu_work: &dyn Fn() -> Result<SearchResult, String>,
    ) -> Result<SearchResult, String> {
        let _ = cpu_work;
        Err(BackendError::Unavailable(format!(
            "{} backend has no kernels compiled in this build",
            self.kind()
        ))
        .to_string())
    }

    /// Run one end-to-end query on this backend's kernels when it can.
    /// Default: not accelerated (`Ok(None)` -> golden CPU path).
    fn accelerated_search(&self, _ctx: &GpuSearchContext) -> Result<Option<SearchResult>, String> {
        Ok(None)
    }

    /// Run a BATCH of end-to-end queries on this backend's kernels when it
    /// can. Default: not accelerated (`Ok(None)` -> per-query CPU fallback).
    fn search_batch(&self, _ctx: &GpuBatchContext) -> Result<Option<Vec<SearchResult>>, String> {
        Ok(None)
    }
}

// ---------------------------------------------------------------------------
// CPU backend — the golden reference
// ---------------------------------------------------------------------------

/// The CPU backend executes the engine's existing fused path unchanged.
/// Always available; selecting it adds one enum match per query.
pub struct CpuBackend {
    status: BackendStatus,
}

impl CpuBackend {
    pub fn new() -> Self {
        Self {
            status: BackendStatus {
                kind: BackendKind::Cpu,
                available: true,
                reason: Some(
                    "golden reference: AVX2/FMA/scalar kernels, adaptive worker pool".into(),
                ),
            },
        }
    }
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeBackend for CpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn status(&self) -> &BackendStatus {
        &self.status
    }

    fn execute_query(
        &self,
        cpu_work: &dyn Fn() -> Result<SearchResult, String>,
    ) -> Result<SearchResult, String> {
        cpu_work()
    }
}

// ---------------------------------------------------------------------------
// GPU backend stub — registered when a runtime library is present but no
// kernels are compiled (the honest state on a driver-only machine)
// ---------------------------------------------------------------------------

/// Placeholder backend for a GPU runtime whose driver is present but whose
/// kernels are not part of this build. Never selected by the planner
/// (available = false); it exists so `hardware backends` and the fallback
/// machinery see the real state instead of a hole.
pub struct GpuBackendStub {
    kind: BackendKind,
    status: BackendStatus,
}

impl GpuBackendStub {
    pub fn new(kind: BackendKind, reason: String) -> Self {
        Self {
            kind,
            status: BackendStatus {
                kind,
                available: false,
                reason: Some(reason),
            },
        }
    }
}

impl ComputeBackend for GpuBackendStub {
    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn status(&self) -> &BackendStatus {
        &self.status
    }
}

// ---------------------------------------------------------------------------
// Simulated GPU backend — fallback-path diagnostic (L2_SIM_GPU=1)
// ---------------------------------------------------------------------------

/// A deliberately-failing "GPU" registered only when `L2_SIM_GPU=1` (or
/// constructed directly in tests). It reports available so the planner picks
/// it, then every query fails with a kernel error — proving the engine's
/// transparent CPU fallback end-to-end on any machine, GPU or not. It is
/// never part of the default auto plan.
pub struct SimulatedGpuBackend {
    status: BackendStatus,
}

impl SimulatedGpuBackend {
    pub fn new() -> Self {
        Self {
            status: BackendStatus {
                kind: BackendKind::Cuda,
                available: true,
                reason: Some(
                    "SIMULATED diagnostic backend (L2_SIM_GPU=1): always fails so the CPU \
                     fallback path is exercised"
                        .into(),
                ),
            },
        }
    }
}

impl Default for SimulatedGpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ComputeBackend for SimulatedGpuBackend {
    fn kind(&self) -> BackendKind {
        self.status.kind
    }

    fn status(&self) -> &BackendStatus {
        &self.status
    }

    fn execute_query(
        &self,
        _cpu_work: &dyn Fn() -> Result<SearchResult, String>,
    ) -> Result<SearchResult, String> {
        self.sim_fail()
    }

    fn accelerated_search(&self, _ctx: &GpuSearchContext) -> Result<Option<SearchResult>, String> {
        self.sim_fail().map(Some)
    }
}

impl SimulatedGpuBackend {
    fn sim_fail(&self) -> Result<SearchResult, String> {
        Err(BackendError::Kernel(
            "simulated backend has no kernels (diagnostic failure — the runtime will \
             transparently fall back to CPU)"
                .into(),
        )
        .to_string())
    }
}

/// True when the simulated-GPU fallback demo is enabled (`L2_SIM_GPU=1`).
pub fn sim_gpu_enabled() -> bool {
    std::env::var("L2_SIM_GPU")
        .map(|v| v == "1")
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_result() -> Result<SearchResult, String> {
        Ok(SearchResult {
            query_id: 1,
            hits: vec![],
            stats: Default::default(),
        })
    }

    #[test]
    fn cpu_backend_runs_cpu_work() {
        let b = CpuBackend::new();
        assert!(b.status().available);
        assert_eq!(b.kind(), BackendKind::Cpu);
        let r = b.execute_query(&ok_result).unwrap();
        assert_eq!(r.query_id, 1);
    }

    #[test]
    fn gpu_stub_is_unavailable_with_reason() {
        let b = GpuBackendStub::new(
            BackendKind::Cuda,
            "CUDA runtime present but no kernels compiled".into(),
        );
        assert!(!b.status().available);
        assert!(b.status().reason.is_some());
        let err = b.execute_query(&ok_result).unwrap_err();
        assert!(err.contains("unavailable"), "err: {err}");
    }

    #[test]
    fn simulated_backend_fails_for_fallback() {
        let b = SimulatedGpuBackend::new();
        assert!(b.status().available);
        let err = b.execute_query(&ok_result).unwrap_err();
        assert!(err.contains("kernel failed"), "err: {err}");
    }
    #[test]
    fn backend_names_parse() {
        assert_eq!(BackendKind::parse("cpu"), Some(BackendKind::Cpu));
        assert_eq!(BackendKind::parse("CUDA"), Some(BackendKind::Cuda));
        assert_eq!(BackendKind::parse("level_zero"), Some(BackendKind::Intel));
        assert_eq!(BackendKind::parse("rocm"), Some(BackendKind::Amd));
        assert_eq!(BackendKind::parse("opencl"), Some(BackendKind::Opencl));
        assert_eq!(BackendKind::parse("ocl"), Some(BackendKind::Opencl));
        assert_eq!(BackendKind::parse("hybrid"), Some(BackendKind::Hybrid));
        assert_eq!(BackendKind::parse("auto"), None);
        assert_eq!(BackendKind::parse("bogus"), None);
        // FromStr agrees; unknown/auto is an error (callers fall back to the
        // implicit runtime default).
        assert_eq!("cuda".parse::<BackendKind>().unwrap(), BackendKind::Cuda);
        assert_eq!(
            "opencl".parse::<BackendKind>().unwrap(),
            BackendKind::Opencl
        );
        assert!("bogus".parse::<BackendKind>().is_err());
    }
}
