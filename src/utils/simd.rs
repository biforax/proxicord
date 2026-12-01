//! SIMD detection and dispatch (blueprint §28).
//!
//! Proxicord is CPU-agnostic (blueprint tenet §2.2 "Hardware Agnosticism"): all
//! kernels have scalar fallbacks, and SIMD paths are selected at runtime via
//! the Acceleration Engine's hardware detection. The Acceleration Engine is
//! the single authority for ISA detection, kernel selection, and execution
//! strategy — Proxicord delegates to it rather than maintaining a parallel
//! detection system.
//!
//! The build never hard-requires a specific target CPU; for host-tuned
//! benchmark builds pass `RUSTFLAGS="-C target-cpu=native"`.

use crate::core::interfaces::{HardwareDetector, SimdLevel};

pub struct NativeHardware;

impl HardwareDetector for NativeHardware {
    fn detect_simd(&self) -> SimdLevel {
        // Delegate to the Acceleration Engine's ISA detection.
        // The Acceleration Engine resolves the best SIMD level at startup
        // via its KernelDispatcher; the hot path pays zero dispatch overhead.
        let isa = crate::vendor_acceleration_engine::native::Isacaps::global();
        #[cfg(target_arch = "x86_64")]
        {
            if isa.avx512f {
                return SimdLevel::Avx512;
            }
            if isa.has_avx2_fma() {
                return SimdLevel::Avx2;
            }
            if isa.sse4_2 {
                return SimdLevel::Sse42;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            // NEON is always available on AArch64; the Acceleration Engine
            // does not track ARM-specific features in Isacaps (x86-only fields).
            if std::arch::is_aarch64_feature_detected!("neon") {
                return SimdLevel::Neon;
            }
        }
        SimdLevel::Scalar
    }

    fn detect_cores(&self) -> usize {
        num_cpus::get().max(1)
    }

    fn detect_memory_mb(&self) -> u64 {
        // Total physical memory in MB (best-effort; 0 when unknown).
        #[cfg(target_os = "windows")]
        {
            use windows_sys::Win32::System::SystemInformation::{
                GlobalMemoryStatusEx, MEMORYSTATUSEX,
            };
            unsafe {
                let mut status: MEMORYSTATUSEX = std::mem::zeroed();
                status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
                if GlobalMemoryStatusEx(&mut status) != 0 {
                    return status.ullTotalPhys / (1024 * 1024);
                }
            }
            0
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
                for line in content.lines() {
                    if let Some(rest) = line.strip_prefix("MemTotal:") {
                        if let Some(kb) = rest
                            .trim()
                            .trim_end_matches("kB")
                            .trim()
                            .parse::<u64>()
                            .ok()
                        {
                            return kb / 1024;
                        }
                    }
                }
            }
            0
        }
        #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
        0
    }
}

/// Process CPU time in milliseconds (user + kernel), best-effort.
///
/// Wall clock per query moves with how many threads happen to be busy, so a
/// throughput target read off wall clock conflates kernel speed with
/// scheduling. CPU time does not: the cores a QPS target needs is
/// `qps x cpu_per_query`, which is checkable against the machine without a
/// concurrency sweep.
pub fn process_cpu_ms() -> f64 {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        // SAFETY: plain-old-data out-params, a valid pseudo-handle, and an
        // explicit zero return check.
        unsafe {
            let mut creation: FILETIME = std::mem::zeroed();
            let mut exit: FILETIME = std::mem::zeroed();
            let mut kernel: FILETIME = std::mem::zeroed();
            let mut user: FILETIME = std::mem::zeroed();
            if GetProcessTimes(
                GetCurrentProcess(),
                &mut creation,
                &mut exit,
                &mut kernel,
                &mut user,
            ) != 0
            {
                let to_u64 = |t: &FILETIME| {
                    ((t.dwHighDateTime as u64) << 32) | t.dwLowDateTime as u64
                };
                // FILETIME counts 100 ns ticks.
                return (to_u64(&kernel) + to_u64(&user)) as f64 / 10_000.0;
            }
        }
        0.0
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/self/stat") {
            // utime/stime are fields 14/15, i.e. 11 and 12 after the
            // parenthesised command name.
            if let Some((_, rest)) = content.rsplit_once(')') {
                let f: Vec<&str> = rest.split_whitespace().collect();
                if let (Some(ut), Some(st)) = (f.get(11), f.get(12)) {
                    let ticks = ut.parse::<f64>().unwrap_or(0.0)
                        + st.parse::<f64>().unwrap_or(0.0);
                    // USER_HZ is 100 on mainstream Linux.
                    return ticks * 10.0;
                }
            }
        }
        0.0
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    0.0
}

/// Resident set size in MB (best-effort).
pub fn resident_memory_mb() -> f64 {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        unsafe {
            let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            let proc_handle = GetCurrentProcess();
            if GetProcessMemoryInfo(
                proc_handle,
                &mut counters,
                std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ) != 0
            {
                return counters.WorkingSetSize as f64 / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/self/status") {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .trim()
                        .trim_end_matches("kB")
                        .trim()
                        .parse::<u64>()
                        .ok()
                    {
                        return kb as f64 / 1024.0;
                    }
                }
            }
        }
        0.0
    }
    #[cfg(target_os = "macos")]
    {
        unsafe {
            let mut ru: libc::rusage = std::mem::zeroed();
            if libc::getrusage(libc::RUSAGE_SELF, &mut ru) == 0 && ru.ru_maxrss > 0 {
                // On macOS/Darwin, ru_maxrss is reported in bytes.
                return ru.ru_maxrss as f64 / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(not(any(
        target_os = "windows",
        target_os = "linux",
        target_os = "android",
        target_os = "macos"
    )))]
    0.0
}

/// Peak resident set size in MB since process start (best-effort).
///
/// [`resident_memory_mb`] is instantaneous, which is not enough to check a
/// resident-set budget: the allocations a benchmark cares about (pages faulted
/// into a file-backed exact store) can be evicted before the reading is taken,
/// so a steady-state sample understates the high-water mark.
pub fn peak_resident_memory_mb() -> f64 {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: the counters struct is plain-old-data and zeroed; the call
        // fills it and the size argument matches its layout.
        unsafe {
            let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            if GetProcessMemoryInfo(
                GetCurrentProcess(),
                &mut counters,
                std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ) != 0
            {
                return counters.PeakWorkingSetSize as f64 / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/self/status") {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest
                        .trim()
                        .trim_end_matches("kB")
                        .trim()
                        .parse::<u64>()
                        .ok()
                    {
                        return kb as f64 / 1024.0;
                    }
                }
            }
        }
        0.0
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    0.0
}

/// Committed (pagefile-backed) memory in MB — the portion of the address
/// space that has real storage reserved. On Windows this is
/// `PROCESS_MEMORY_COUNTERS.PagefileUsage`, which excludes file-backed mmap
/// pages even after they are touched; used to show that a streaming build
/// keeps committed allocations bounded well below the source dataset size.
/// Other platforms have no portable committed counter and fall back to the
/// resident set (VmRSS), which is a different quantity — committed figures
/// are therefore Windows-authoritative.
pub fn committed_memory_mb() -> f64 {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        unsafe {
            let mut counters: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            let proc_handle = GetCurrentProcess();
            if GetProcessMemoryInfo(
                proc_handle,
                &mut counters,
                std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
            ) != 0
            {
                return counters.PagefileUsage as f64 / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(not(target_os = "windows"))]
    {
        resident_memory_mb()
    }
}

/// Currently available SYSTEM memory in MB (best-effort) — the figure the
/// auto-scaler's resident-RAM check runs against (`auto_scale_params`).
///
/// Windows: `GlobalMemoryStatusEx.ullAvailPhys` (physically available, not
/// total — the check answers "can this machine hold the index right now").
/// Linux: `_SC_AVPHYS_PAGES * _SC_PAGESIZE` (the same quantity). A 0.0 return
/// means "probe unavailable", which callers must treat as "unknown" (skip the
/// check) rather than "no memory".
pub fn available_ram_mb() -> f64 {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::SystemInformation::{
            GlobalMemoryStatusEx, MEMORYSTATUSEX,
        };
        // SAFETY: the struct is plain-old-data, zeroed with dwLength set to its
        // own size as the API requires; the call only writes it.
        unsafe {
            let mut status: MEMORYSTATUSEX = std::mem::zeroed();
            status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
            if GlobalMemoryStatusEx(&mut status) != 0 {
                return status.ullAvailPhys as f64 / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        unsafe {
            let pages = libc::sysconf(libc::_SC_AVPHYS_PAGES);
            let page_size = libc::sysconf(libc::_SC_PAGESIZE);
            if pages > 0 && page_size > 0 {
                return (pages as f64 * page_size as f64) / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "android")))]
    0.0
}

/// Trim the process working set so RSS reflects the live footprint rather than
/// recently-freed build-time buffers (used after dropping the raw dataset).
/// No-op on platforms without a supported API.
pub fn trim_working_set() {
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessWorkingSetSize};
        // -1/-1 (usize::MAX) asks the OS to trim pages no longer in use.
        unsafe {
            let _ = SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = ();
    }
}

/// Popcount of a 64-bit word (software fallback; `u64::count_ones` compiles to
/// the hardware popcnt instruction on x86-64 with the right target features).
#[inline]
pub fn popcount64(x: u64) -> u32 {
    x.count_ones()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_level_is_sane() {
        let h = NativeHardware;
        let level = h.detect_simd();
        let s = level.as_str();
        assert!(!s.is_empty());
        assert!(h.detect_cores() >= 1);
    }

    #[test]
    fn popcount_works() {
        assert_eq!(popcount64(0), 0);
        assert_eq!(popcount64(0xFF), 8);
        assert_eq!(popcount64(u64::MAX), 64);
    }

    // The probe's supported set is Windows/Linux (the test's own name says
    // so) — macOS has no GlobalMemoryStatusEx/sysinfo arm to pin here.
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    #[test]
    fn available_ram_probe_is_sane_on_supported_platforms() {
        // Windows/Linux return the physically available bytes; 0 means the
        // probe failed and callers must treat it as "unknown", never "empty".
        let mb = available_ram_mb();
        assert!(
            mb > 0.0,
            "available_ram_mb probe returned 0 on a supported platform"
        );
    }
}
