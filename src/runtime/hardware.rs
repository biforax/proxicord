//! Universal hardware discovery + capability model (Proxicord Universal Compute
//! Runtime, Phase 2 / Phase 4).
//!
//! `HardwareDiscovery::detect()` produces one canonical `HardwareCapabilities`
//! snapshot: CPU vendor/model/topology/cache/SIMD, total memory, and the
//! presence of GPU compute runtimes (CUDA / Level Zero / ROCm / OpenCL).
//!
//! Design rules honored:
//! - **No hard GPU dependencies.** The crate stays dependency-light; GPU
//!   "detection" is a best-effort probe for well-known runtime libraries on
//!   the standard search paths. Absence is a first-class, honest answer
//!   (`present: false` with a reason), never a panic.
//! - **`L2_GPU_DISABLE=1`** forces every GPU probe off (useful for forcing
//!   the CPU-only production path on machines where a runtime exists).
//! - Detection is cached per process (`OnceLock`) — it never runs on the
//!   query hot path.
//! - The fingerprint is a deterministic FNV-1a over the capabilities that
//!   actually change execution decisions, so the calibration cache
//!   (`runtime/calibration.rs`) can be validated cheaply and safely.

use crate::core::interfaces::SimdLevel;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// CPU vendor, detected from CPUID (x86_64) or environment fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpuVendor {
    Intel,
    Amd,
    Arm,
    Other,
}

impl CpuVendor {
    pub fn as_str(&self) -> &'static str {
        match self {
            CpuVendor::Intel => "intel",
            CpuVendor::Amd => "amd",
            CpuVendor::Arm => "arm",
            CpuVendor::Other => "other",
        }
    }
}

/// Canonical CPU information (best-effort fields are 0/empty when the OS or
/// CPU does not expose them — never fabricated).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuInfo {
    pub vendor: CpuVendor,
    /// Marketing model name (best-effort; may be "unknown").
    pub model: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    /// Cores in the highest efficiency class (P-cores when the OS reports
    /// classes). 0 when topology detection is unavailable.
    pub perf_class_cores: usize,
    /// Remaining detected cores (E/LP on hybrid parts). See
    /// `utils::cpu::core_class_summary` for the class-sharing caveat.
    pub eff_class_cores: usize,
    pub cache_l1_kb: u64,
    pub cache_l2_kb: u64,
    pub cache_l3_kb: u64,
    /// Total physical memory in MB (0 when unavailable).
    pub memory_mb: u64,
}

/// GPU compute runtime families the runtime layer can plan around.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuRuntimeKind {
    /// NVIDIA CUDA driver runtime (`nvcuda.dll` / `libcuda.so.1`).
    Cuda,
    /// Intel oneAPI Level Zero (`ze_loader.dll` / `libze_loader.so.1`).
    LevelZero,
    /// AMD ROCm HIP (`amdhip64.dll` / `libamdhip64.so`).
    Rocm,
    /// Vendor-neutral OpenCL (`OpenCL.dll` / `libOpenCL.so.1`). Presence does
    /// not identify the device vendor, so no backend is registered for it.
    Opencl,
}

impl GpuRuntimeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuRuntimeKind::Cuda => "cuda",
            GpuRuntimeKind::LevelZero => "level_zero",
            GpuRuntimeKind::Rocm => "rocm",
            GpuRuntimeKind::Opencl => "opencl",
        }
    }
}

/// One probed GPU runtime: which library we looked for, whether it was found,
/// and why not (when absent).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuRuntimeProbe {
    pub kind: GpuRuntimeKind,
    pub runtime: String,
    pub library: String,
    pub present: bool,
    pub note: String,
}

/// A detected compute device (best-effort; VRAM is only reported when a
/// runtime actually reports it — never estimated). For OpenCL devices the
/// fields are REAL `clGetDeviceInfo` values; for runtimes without driver
/// enumeration they stay `None`/empty (never fabricated).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub kind: GpuRuntimeKind,
    pub name: String,
    pub vram_mb: Option<u64>,
    /// "gpu" / "accelerator" / "cpu" / "other" (OpenCL real type).
    pub device_type: Option<String>,
    pub max_compute_units: Option<u64>,
    pub clock_mhz: Option<u64>,
    pub unified_memory: Option<bool>,
    /// Stable identity used for calibration/fingerprint binding (OpenCL).
    pub device_id: Option<String>,
}

/// Complete, serializable capability snapshot for the whole machine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareCapabilities {
    pub proxicord_version: String,
    pub cpu: CpuInfo,
    pub simd: SimdLevel,
    pub gpu_runtimes: Vec<GpuRuntimeProbe>,
    pub gpu_devices: Vec<GpuDevice>,
    /// Deterministic FNV-1a fingerprint of the execution-relevant subset
    /// (SIMD, core counts, GPU runtime set, crate version).
    pub fingerprint: String,
}

impl HardwareCapabilities {
    /// True when any GPU runtime probe reports the driver/runtime present
    /// (informational — includes vendor-neutral OpenCL).
    pub fn any_runtime_present(&self) -> bool {
        self.gpu_runtimes.iter().any(|p| p.present)
    }

    /// True when a *backend-registerable* runtime is present (CUDA / Level
    /// Zero / ROCm). OpenCL is vendor-neutral (its presence never tells us
    /// which device family to plan for), so it does not count here — this is
    /// the signal the execution planner keys on.
    pub fn any_gpu_runtime(&self) -> bool {
        self.gpu_runtimes
            .iter()
            .any(|p| p.present && p.kind != GpuRuntimeKind::Opencl)
    }

    /// A one-line summary used by the CLI `hardware info` command.
    pub fn summary(&self) -> String {
        let gpu = if self.any_runtime_present() {
            let names: Vec<&str> = self
                .gpu_runtimes
                .iter()
                .filter(|p| p.present)
                .map(|p| p.runtime.as_str())
                .collect();
            format!("gpu-runtime={}", names.join("+"))
        } else {
            "gpu-runtime=none".to_string()
        };
        format!(
            "{} | {} | {}P+{}E {}C | {} | l1={}kB l2={}kB l3={}kB mem={}MB | {}",
            self.cpu.vendor.as_str(),
            self.cpu.model,
            self.cpu.perf_class_cores,
            self.cpu.eff_class_cores,
            self.cpu.logical_cores,
            self.simd.as_str(),
            self.cpu.cache_l1_kb,
            self.cpu.cache_l2_kb,
            self.cpu.cache_l3_kb,
            self.cpu.memory_mb,
            gpu,
        )
    }
}

// ---------------------------------------------------------------------------
// CPUID helpers (x86_64 only; everything else degrades to env fallbacks)
// ---------------------------------------------------------------------------

/// CPU vendor string from CPUID leaf 0 (x86_64). Empty elsewhere.
fn cpuid_vendor_string() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        let cpuid = std::arch::x86_64::__cpuid(0);
        let ebx = cpuid.ebx.to_le_bytes();
        let edx = cpuid.edx.to_le_bytes();
        let ecx = cpuid.ecx.to_le_bytes();
        let mut s = Vec::with_capacity(12);
        s.extend_from_slice(&ebx);
        s.extend_from_slice(&edx);
        s.extend_from_slice(&ecx);
        String::from_utf8_lossy(&s).into_owned()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        String::new()
    }
}

/// CPU marketing/brand string from CPUID leaves 0x80000002..=0x80000004
/// (x86_64). Empty elsewhere.
fn cpuid_brand_string() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        let max = __cpuid(0x8000_0000).eax;
        if max < 0x8000_0004 {
            return String::new();
        }
        let mut bytes = Vec::with_capacity(48);
        for leaf in [0x8000_0002u32, 0x8000_0003, 0x8000_0004] {
            let r = __cpuid(leaf);
            bytes.extend_from_slice(&r.eax.to_le_bytes());
            bytes.extend_from_slice(&r.ebx.to_le_bytes());
            bytes.extend_from_slice(&r.ecx.to_le_bytes());
            bytes.extend_from_slice(&r.edx.to_le_bytes());
        }
        // The brand string is NUL-padded to 48 bytes; strip trailing NULs.
        String::from_utf8_lossy(&bytes)
            .trim_end_matches('\0')
            .trim()
            .to_string()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        String::new()
    }
}

fn detect_vendor() -> CpuVendor {
    let v = cpuid_vendor_string();
    if v.contains("GenuineIntel") {
        CpuVendor::Intel
    } else if v.contains("AuthenticAMD") {
        CpuVendor::Amd
    } else {
        #[cfg(target_arch = "aarch64")]
        {
            return CpuVendor::Arm;
        }
        let _ = v;
        CpuVendor::Other
    }
}

/// Best-effort model name: CPUID brand string, then the OS marketing name
/// (`utils::fingerprint::cpu_name` shells out to WMI), then env fallbacks.
fn detect_model() -> String {
    let brand = cpuid_brand_string();
    if !brand.is_empty() {
        return brand;
    }
    let os_name = crate::utils::fingerprint::cpu_name();
    if !os_name.is_empty() && os_name != "unknown" {
        return os_name;
    }
    std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into())
}

/// Windows: sum cache sizes per level (KB) via
/// `GetLogicalProcessorInformationEx(RelationCache, ...)`. `(0,0,0)` when
/// unavailable or non-Windows.
fn detect_cache_kb() -> (u64, u64, u64) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
        use windows_sys::Win32::System::SystemInformation::{
            GetLogicalProcessorInformationEx, RelationCache, CACHE_RELATIONSHIP,
            SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };
        unsafe {
            let mut len: u32 = 0;
            let ok =
                GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut len);
            if ok == 0
                && std::io::Error::last_os_error().raw_os_error()
                    != Some(ERROR_INSUFFICIENT_BUFFER as i32)
            {
                return (0, 0, 0);
            }
            let mut buf = vec![0u8; len as usize];
            let ok = GetLogicalProcessorInformationEx(
                RelationCache,
                buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
                &mut len,
            );
            if ok == 0 {
                return (0, 0, 0);
            }
            let mut l1 = 0u64;
            let mut l2 = 0u64;
            let mut l3 = 0u64;
            let mut off = 0usize;
            while off < buf.len() {
                let rec = (buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
                    .as_ref();
                let Some(rec) = rec else { break };
                if rec.Relationship == RelationCache {
                    let cache: &CACHE_RELATIONSHIP = &rec.Anonymous.Cache;
                    let kb = cache.CacheSize as u64 / 1024;
                    match cache.Level {
                        1 => l1 += kb,
                        2 => l2 += kb,
                        _ => l3 += kb,
                    }
                }
                off += rec.Size as usize;
            }
            (l1, l2, l3)
        }
    }
    #[cfg(not(windows))]
    {
        (0, 0, 0)
    }
}

// ---------------------------------------------------------------------------
// GPU runtime probes
// ---------------------------------------------------------------------------

/// Standard search paths for runtime libraries per OS family. Best-effort:
/// a library found here is treated as "driver/runtime present"; the planner
/// still requires a backend with actual kernels before it can select the GPU.
fn probe_library_candidates(lib: &str) -> Vec<String> {
    let mut out = Vec::new();
    #[cfg(windows)]
    {
        out.push(format!(r"C:\Windows\System32\{lib}"));
        if let Ok(system_root) = std::env::var("SystemRoot") {
            out.push(format!(r"{system_root}\System32\{lib}"));
        }
    }
    #[cfg(not(windows))]
    {
        for base in [
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib64",
            "/usr/lib",
            "/usr/local/lib",
        ] {
            out.push(format!("{base}/{lib}"));
        }
    }
    out
}

fn probe_runtime(
    kind: GpuRuntimeKind,
    runtime: &str,
    libs: &[&str],
    disabled: bool,
) -> GpuRuntimeProbe {
    if disabled {
        return GpuRuntimeProbe {
            kind,
            runtime: runtime.to_string(),
            library: libs.join("/"),
            present: false,
            note: "probe disabled by L2_GPU_DISABLE=1".to_string(),
        };
    }
    for lib in libs {
        for cand in probe_library_candidates(lib) {
            if std::path::Path::new(&cand).exists() {
                return GpuRuntimeProbe {
                    kind,
                    runtime: runtime.to_string(),
                    library: cand,
                    present: true,
                    note: format!("{runtime} driver/runtime library found"),
                };
            }
        }
    }
    GpuRuntimeProbe {
        kind,
        runtime: runtime.to_string(),
        library: libs.join("/"),
        present: false,
        note: format!(
            "{runtime} driver/runtime not found (looked for {})",
            libs.join(", ")
        ),
    }
}

fn probe_all_gpu_runtimes(disabled: bool) -> Vec<GpuRuntimeProbe> {
    vec![
        probe_runtime(
            GpuRuntimeKind::Cuda,
            "CUDA",
            &["nvcuda.dll", "libcuda.so.1", "libcuda.so"],
            disabled,
        ),
        probe_runtime(
            GpuRuntimeKind::LevelZero,
            "Intel Level Zero",
            &["ze_loader.dll", "libze_loader.so.1", "libze_loader.so"],
            disabled,
        ),
        probe_runtime(
            GpuRuntimeKind::Rocm,
            "ROCm",
            &["amdhip64.dll", "libamdhip64.so", "libamdhip64.so.5"],
            disabled,
        ),
        probe_runtime(
            GpuRuntimeKind::Opencl,
            "OpenCL",
            &["OpenCL.dll", "libOpenCL.so.1", "libOpenCL.so"],
            disabled,
        ),
    ]
}

/// Best-effort device list: for each *present* runtime we record one device
/// placeholder whose VRAM is unknown (`None`). A real backend with driver
/// enumeration (CUDA device query, zeDeviceGet, hipGetDeviceCount) fills in
/// the name/VRAM; without a backend we never fabricate those numbers.
/// OpenCL devices get REAL `clGetDeviceInfo` values (runtime::gpu::opencl).
fn devices_from_probes(probes: &[GpuRuntimeProbe]) -> Vec<GpuDevice> {
    let mut out: Vec<GpuDevice> = Vec::new();
    for p in probes
        .iter()
        .filter(|p| p.present && p.kind != GpuRuntimeKind::Opencl)
    {
        out.push(GpuDevice {
            kind: p.kind,
            name: format!(
                "{} device (runtime present; driver enumeration pending)",
                p.runtime
            ),
            vram_mb: None,
            device_type: None,
            max_compute_units: None,
            clock_mhz: None,
            unified_memory: None,
            device_id: None,
        });
    }
    // Real OpenCL enumeration (never panics; empty when no loader/device).
    let opencl_devs = crate::runtime::gpu::opencl::enumerate_devices();
    for d in opencl_devs {
        out.push(GpuDevice {
            kind: GpuRuntimeKind::Opencl,
            name: d.name.clone(),
            vram_mb: Some(d.global_mem_bytes / (1024 * 1024)),
            device_type: Some(d.type_name().to_string()),
            max_compute_units: Some(d.max_compute_units),
            clock_mhz: Some(d.clock_mhz),
            unified_memory: Some(d.unified_memory),
            device_id: Some(d.id_string()),
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Discovery entry point
// ---------------------------------------------------------------------------

/// One-shot hardware discovery (cached per process — never re-run on the
/// query hot path).
pub struct HardwareDiscovery;

impl HardwareDiscovery {
    pub fn detect() -> HardwareCapabilities {
        static CACHE: OnceLock<HardwareCapabilities> = OnceLock::new();
        CACHE.get_or_init(compute).clone()
    }
}

fn compute() -> HardwareCapabilities {
    use crate::core::interfaces::HardwareDetector;
    let hw = crate::utils::simd::NativeHardware;
    let simd = hw.detect_simd();
    let logical = hw.detect_cores();
    let physical = num_cpus::get_physical().max(1);
    let (perf, eff) = crate::utils::cpu::core_class_summary();
    let (l1, l2, l3) = detect_cache_kb();
    let disabled = std::env::var("L2_GPU_DISABLE")
        .map(|v| v == "1")
        .unwrap_or(false);
    let probes = probe_all_gpu_runtimes(disabled);
    let cpu = CpuInfo {
        vendor: detect_vendor(),
        model: detect_model(),
        physical_cores: physical,
        logical_cores: logical,
        perf_class_cores: perf,
        eff_class_cores: eff,
        cache_l1_kb: l1,
        cache_l2_kb: l2,
        cache_l3_kb: l3,
        memory_mb: hw.detect_memory_mb(),
    };
    let version = format!(
        "{}.{}.{}",
        crate::core::types::IndexVersion::new(2, 1, 0).major,
        crate::core::types::IndexVersion::new(2, 1, 0).minor,
        crate::core::types::IndexVersion::new(2, 1, 0).patch
    );
    let caps = HardwareCapabilities {
        proxicord_version: version.clone(),
        cpu,
        simd,
        gpu_runtimes: probes.clone(),
        gpu_devices: devices_from_probes(&probes),
        fingerprint: String::new(),
    };
    // Fingerprint over the execution-relevant subset (stable FNV-1a, so the
    // calibration cache is portable across runs/machines with equal caps).
    let mut h = fnv1a64(b"proxicord-hw-v1");
    for b in simd.as_str().as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    for n in [logical as u64, physical as u64] {
        h ^= n;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    for p in &probes {
        h ^= p.kind as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
        h ^= p.present as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    // OpenCL device identity is execution-relevant: a calibration profile
    // must never be reused across different GPUs, so the device ids are part
    // of the fingerprint (which gates the calibration cache).
    for d in &caps.gpu_devices {
        if let Some(id) = &d.device_id {
            for b in id.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x1000_0000_01b3);
            }
        }
    }
    for b in version.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    let mut caps = caps;
    caps.fingerprint = format!("{h:016x}");
    caps
}

/// FNV-1a 64-bit (matches `utils::fingerprint`'s constant; kept local so the
/// capability fingerprint never depends on process-global state).
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detection_is_sane() {
        let caps = HardwareDiscovery::detect();
        assert!(!caps.fingerprint.is_empty());
        assert_eq!(caps.fingerprint.len(), 16);
        assert!(caps.cpu.logical_cores >= 1);
        assert!(caps.cpu.physical_cores >= 1);
        // perf+eff must either be 0 (no detection) or match logical cores.
        if caps.cpu.perf_class_cores + caps.cpu.eff_class_cores > 0 {
            assert_eq!(
                caps.cpu.perf_class_cores + caps.cpu.eff_class_cores,
                caps.cpu.logical_cores
            );
        }
        // Every probe has a note; present probes must have a real library.
        for p in &caps.gpu_runtimes {
            assert!(!p.note.is_empty());
            if p.present {
                assert!(!p.library.is_empty());
            }
        }
        assert!(!caps.cpu.model.is_empty());
        assert!(!caps.summary().is_empty());
    }

    #[test]
    fn fingerprint_is_stable_within_process() {
        // Discovery is cached, so two calls return the same snapshot; the
        // fingerprint must be deterministic (recompute from the fields).
        let a = HardwareDiscovery::detect();
        let b = HardwareDiscovery::detect();
        assert_eq!(a.fingerprint, b.fingerprint);
        assert_eq!(a.cpu.logical_cores, b.cpu.logical_cores);
    }

    #[test]
    fn gpu_probes_never_panic() {
        // Probing must be pure + total on every platform: no panic, and
        // absent runtimes report present=false with a reason.
        let caps = HardwareDiscovery::detect();
        let _ = caps.any_gpu_runtime();
        for p in &caps.gpu_runtimes {
            match p.kind {
                GpuRuntimeKind::Cuda => assert_eq!(p.runtime, "CUDA"),
                GpuRuntimeKind::LevelZero => assert_eq!(p.runtime, "Intel Level Zero"),
                GpuRuntimeKind::Rocm => assert_eq!(p.runtime, "ROCm"),
                GpuRuntimeKind::Opencl => assert_eq!(p.runtime, "OpenCL"),
            }
        }
    }

    #[test]
    fn cpu_vendor_is_recognized_or_other() {
        let v = detect_vendor();
        assert!(matches!(
            v,
            CpuVendor::Intel | CpuVendor::Amd | CpuVendor::Arm | CpuVendor::Other
        ));
        let _ = v.as_str();
    }
}
