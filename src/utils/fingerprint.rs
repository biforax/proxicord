//! Machine / toolchain fingerprinting for reproducible benchmark artifacts
//! (Proxicord X M1.1 / M1.4).
//!
//! Every benchmark artifact embeds enough state to answer "was this run quiet
//! or contended, on which CPU, with which binary/source"? The forensic session
//! measured a same-binary environment factor of 1.93x (June binary run today
//! vs June artifact) and a 7x same-day spread, so a claimed optimization delta
//! is only interpretable against the recorded machine state.

use std::collections::BTreeMap;
use std::sync::OnceLock;

/// FNV-1a 64-bit hash (fast, dependency-free, stable across runs).
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

fn hex16(v: u64) -> String {
    format!("{v:016x}")
}

/// `rustc --version` (best-effort; "unknown" when the toolchain is absent).
/// Cached per process — the toolchain cannot change mid-run.
pub fn rustc_version() -> String {
    static CACHE: OnceLock<String> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            std::process::Command::new("rustc")
                .arg("--version")
                .output()
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
                .unwrap_or_else(|_| "unknown".into())
        })
        .clone()
}

/// CPU marketing name (Windows: WMI `Win32_Processor.Name`; other platforms:
/// `/proc/cpuinfo`). Best-effort — the report is still complete without it.
/// Cached per process (the CPU does not change mid-run).
pub fn cpu_name() -> String {
    static CACHE: OnceLock<String> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            #[cfg(target_os = "windows")]
            {
                if let Ok(out) = std::process::Command::new("powershell")
                    .args([
                        "-NoProfile",
                        "-Command",
                        "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
                    ])
                    .output()
                {
                    if out.status.success() {
                        let name = String::from_utf8_lossy(&out.stdout).trim().to_string();
                        if !name.is_empty() {
                            return name;
                        }
                    }
                }
                std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into())
            }
            #[cfg(not(target_os = "windows"))]
            {
                if let Ok(s) = std::fs::read_to_string("/proc/cpuinfo") {
                    if let Some(line) = s.lines().find(|l| l.starts_with("model name")) {
                        if let Some(v) = line.split(':').nth(1) {
                            return v.trim().to_string();
                        }
                    }
                }
                "unknown".to_string()
            }
        })
        .clone()
}

/// Current CPU clock (MHz) and system load (%), queried once per process
/// (cached). `(0, 0)` when unavailable (non-Windows or WMI failure) — the
/// caller records the values as-is and never substitutes an estimate.
pub fn machine_load_clock() -> (u64, u32) {
    #[cfg(target_os = "windows")]
    {
        static CACHE: OnceLock<(u64, u32)> = OnceLock::new();
        *CACHE.get_or_init(|| {
            let out = std::process::Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    "$c=Get-CimInstance Win32_Processor | Select-Object -First 1; \
                     Write-Output (\"{0}|{1}\" -f $c.CurrentClockSpeed, $c.LoadPercentage)",
                ])
                .output();
            if let Ok(o) = out {
                if o.status.success() {
                    let s = String::from_utf8_lossy(&o.stdout);
                    if let Some((m, l)) = s.trim().split_once('|') {
                        if let (Ok(mhz), Ok(load)) =
                            (m.trim().parse::<u64>(), l.trim().parse::<u32>())
                        {
                            return (mhz, load);
                        }
                    }
                }
            }
            (0, 0)
        })
    }
    #[cfg(not(target_os = "windows"))]
    {
        (0, 0)
    }
}

/// FNV-1a over every `.rs` file under `src/` and `examples/` plus
/// `Cargo.toml`/`Cargo.lock` (content-hashed, sorted by path, so any source
/// change flips the fingerprint deterministically).
/// Recursively collect `.rs` file contents under `dir` (path-keyed).
fn visit_dir(dir: &std::path::Path, files: &mut BTreeMap<String, Vec<u8>>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            visit_dir(&path, files);
        } else if path.extension().is_some_and(|e| e == "rs") {
            if let Ok(bytes) = std::fs::read(&path) {
                files.insert(path.to_string_lossy().replace('\\', "/"), bytes);
            }
        }
    }
}

pub fn source_fingerprint() -> String {
    let mut files: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    visit_dir(std::path::Path::new("src"), &mut files);
    visit_dir(std::path::Path::new("examples"), &mut files);
    for name in ["Cargo.toml", "Cargo.lock"] {
        if let Ok(bytes) = std::fs::read(name) {
            files.insert(name.to_string(), bytes);
        }
    }
    let mut h = fnv1a64(b"proxicord-source-v1");
    for (path, content) in &files {
        h ^= fnv1a64(path.as_bytes());
        h ^= fnv1a64(content);
    }
    hex16(h)
}

/// FNV-1a over the currently executing binary's bytes. Flipped by any rebuild
/// with a different profile/rustc/target-cpu — the strongest single
/// "which binary am I" signal in the artifact.
pub fn binary_fingerprint() -> String {
    match std::env::current_exe() {
        Ok(path) => match std::fs::read(&path) {
            Ok(bytes) => hex16(fnv1a64(&bytes)),
            Err(_) => "unreadable".into(),
        },
        Err(_) => "unknown".into(),
    }
}

/// Full machine/toolchain block embedded in every benchmark artifact:
/// CPU name + topology, SIMD capability, current clock/load, toolchain,
/// and source/binary fingerprints.
pub fn machine_state_json() -> serde_json::Value {
    use crate::core::interfaces::HardwareDetector;
    let hw = crate::utils::simd::NativeHardware;
    let simd = hw.detect_simd();
    let (clock_mhz, load_pct) = machine_load_clock();
    // Hardware-adaptive identity (kernel-opt campaign, P3): topology + a
    // relative core-speed context, so two machines' reports compare silicon
    // rather than luck. `core_map` comes from the efficiency-class ordering
    // (P -> E -> LP with the LP tier excluded from the usable set); the chain
    // rate is the fastest core's dependent-load steps per 3 ms sample (max of
    // 3 samples). Measured first tonight: that rate is NOT a clock — the
    // probe checks the elapsed budget every step, so it partly measures the
    // timer throughput. It is exactly the right signal for TIER SEPARATION
    // (its original job, whose 50%-drop thresholds are calibrated on this
    // very shape — do not "fix" the per-step elapsed call), and only a
    // relative signal for absolute speed, so it is emitted RAW with that
    // disclosure instead of a fake MHz number.
    let (perf_cores, eff_cores) = crate::utils::cpu::core_class_summary();
    let worker_cores = crate::utils::cpu::worker_cores();
    let worker_mask = crate::utils::cpu::worker_affinity_mask();
    let chain = crate::utils::cpu::core_speed_report();
    let fastest_chain = chain.iter().map(|(_, s)| *s).max().unwrap_or(0);
    // The runtime AVX probes are x86-only macros (`is_x86_feature_detected!`
    // does not exist on aarch64): on an x86 target they report the real
    // hardware (unchanged behavior); elsewhere the fields are false — the
    // engine's actual SIMD level is `simd_level` (NEON/SVE there).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let (avx2, avx512f) = (
        cfg!(target_feature = "avx2") || is_x86_feature_detected!("avx2"),
        is_x86_feature_detected!("avx512f"),
    );
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let (avx2, avx512f) = (false, false);
    serde_json::json!({
        "cpu_name": cpu_name(),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "logical_cpus": num_cpus::get(),
        "available_parallelism": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "simd_level": simd.as_str(),
        "avx2": avx2,
        "avx512f": avx512f,
        "clock_mhz": clock_mhz,
        "load_pct": load_pct,
        "rustc": rustc_version(),
        "source_fingerprint": source_fingerprint(),
        "binary_fingerprint": binary_fingerprint(),
        "total_memory_mb": hw.detect_memory_mb(),
        "core_map": {
            "perf_cores": perf_cores,
            "eff_cores": eff_cores,
            "usable_worker_cores": worker_cores.len(),
            "worker_cores": worker_cores,
            "worker_affinity_mask": format!("0x{worker_mask:016x}"),
        },
        "chain_steps_fastest_core": fastest_chain,
        "chain_rate_method": "L1 dependent-load chain, fastest core, max of 3x3ms samples; RELATIVE speed signal only (tier separation + cross-machine ordering) - the probe pays a timer read per step, so this is NOT a clock and is deliberately not converted to MHz",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fingerprints_are_stable_and_present() {
        // Deterministic within a process: hashing the same bytes twice yields
        // the same hex; the values must be non-empty.
        assert_eq!(fnv1a64(b"abc"), fnv1a64(b"abc"));
        assert_ne!(fnv1a64(b"abc"), fnv1a64(b"abd"));
        assert_eq!(hex16(0x1234), "0000000000001234");
        let src = source_fingerprint();
        assert!(
            src.len() == 16,
            "source fingerprint must be 16 hex chars: {src}"
        );
        let bin = binary_fingerprint();
        assert!(
            bin.len() == 16 || bin == "unknown",
            "binary fingerprint: {bin}"
        );
        let m = machine_state_json();
        assert!(m["logical_cpus"].as_u64().unwrap_or(0) >= 1);
        assert!(!m["simd_level"].as_str().unwrap_or("").is_empty());
    }
}
