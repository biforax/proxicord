//! Lightweight process monitor: peak/final RSS and peak CPU utilization,
//! sampled on a background thread while the heavy pipeline stages run.
//!
//! Statics keep the plumbing out of the pipeline context — `start()` before
//! the measured work, `report()` when it ends (stops the sampler and returns
//! the readings). Sampling every 200 ms: RSS via the same
//! `resident_memory_mb` the search pass uses; CPU% as the process's
//! kernel+user time delta over wall time across the logical core count
//! (0-100+; thread pools can briefly exceed 100 on some schedulers — that
//! reading is kept as measured, never clamped).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::OnceLock;

struct MonitorState {
    stop: AtomicBool,
    joined: OnceLock<()>,
    peak_rss_kb: AtomicU64,
    last_rss_kb: AtomicU64,
    /// CPU% x100 (two fixed-point decimals) sampled each tick; the max wins.
    peak_cpu_x100: AtomicU64,
    cores: u64,
}

static STATE: OnceLock<MonitorState> = OnceLock::new();

fn process_cpu_times_us() -> Option<(u64, u64, u64)> {
    // (kernel_us, user_us, wall_us)
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        unsafe {
            let handle = GetCurrentProcess();
            let mut creation = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let mut exit = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let mut kernel = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            let mut user = FILETIME {
                dwLowDateTime: 0,
                dwHighDateTime: 0,
            };
            if GetProcessTimes(handle, &mut creation, &mut exit, &mut kernel, &mut user) == 0 {
                return None;
            }
            let ft_us = |f: &FILETIME| -> u64 {
                (((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64) / 10
            };
            let wall = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64;
            Some((ft_us(&kernel), ft_us(&user), wall))
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        // Non-Windows hosts: read /proc/self/stat (utime+stime, clock ticks).
        let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
        let after_paren = stat.rsplit(')').next()?.trim();
        let fields: Vec<&str> = after_paren.split_whitespace().collect();
        // fields[11] = utime, fields[12] = stime (0-based after the comm paren).
        let ticks: u64 =
            fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?;
        let tick_us = ticks * (1_000_000 / 100);
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64;
        Some((0, tick_us, wall))
    }
}

fn logical_cores() -> u64 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u64)
        .unwrap_or(1)
}

/// Start sampling (idempotent per process: a second start is a no-op).
pub fn start() {
    let state = STATE.get_or_init(|| MonitorState {
        stop: AtomicBool::new(false),
        joined: OnceLock::new(),
        peak_rss_kb: AtomicU64::new(0),
        last_rss_kb: AtomicU64::new(0),
        peak_cpu_x100: AtomicU64::new(0),
        cores: logical_cores(),
    });
    if state.joined.get().is_some() {
        return;
    }
    let _ = state.joined.set(());
    std::thread::Builder::new()
        .name("proxicord-monitor".into())
        .spawn(move || {
            let mut prev_cpu: Option<(u64, u64, u64)> = process_cpu_times_us();
            let mut prev_wall = std::time::Instant::now();
            loop {
                if STATE.get().map(|s| s.stop.load(Ordering::Relaxed)) == Some(true) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
                // RSS sample.
                let rss_kb = (crate::utils::simd::resident_memory_mb() * 1024.0) as u64;
                let s = STATE.get().unwrap();
                s.last_rss_kb.store(rss_kb, Ordering::Relaxed);
                s.peak_rss_kb.fetch_max(rss_kb, Ordering::Relaxed);
                // CPU% sample: process-time delta over the elapsed wall time,
                // across the logical core count.
                if let Some(cur) = process_cpu_times_us() {
                    if let Some(prev) = prev_cpu {
                        let wall_us = prev_wall.elapsed().as_micros() as u64;
                        if wall_us > 0 {
                            let busy_us = (cur.0 + cur.1).saturating_sub(prev.0 + prev.1);
                            let pct_x100 =
                                (busy_us * 100 * 100).saturating_div(wall_us * s.cores.max(1));
                            s.peak_cpu_x100.fetch_max(pct_x100, Ordering::Relaxed);
                        }
                    }
                    prev_cpu = Some(cur);
                }
                prev_wall = std::time::Instant::now();
            }
        })
        .ok();
}

/// Stop the sampler and report: (peak_rss_mb, final_rss_mb, peak_cpu_pct).
/// A monitor that never started reports the live RSS with a 0 CPU peak.
pub fn report() -> (f64, f64, f64) {
    let Some(s) = STATE.get() else {
        let live = crate::utils::simd::resident_memory_mb();
        return (live, live, 0.0);
    };
    s.stop.store(true, Ordering::Relaxed);
    // One final sample so a fast run still carries a reading.
    let rss_kb = (crate::utils::simd::resident_memory_mb() * 1024.0) as u64;
    s.last_rss_kb.store(rss_kb, Ordering::Relaxed);
    s.peak_rss_kb.fetch_max(rss_kb, Ordering::Relaxed);
    let peak_rss = s.peak_rss_kb.load(Ordering::Relaxed) as f64 / 1024.0;
    let final_rss = s.last_rss_kb.load(Ordering::Relaxed) as f64 / 1024.0;
    let cpu = s.peak_cpu_x100.load(Ordering::Relaxed) as f64 / 100.0;
    (peak_rss, final_rss, cpu)
}

#[cfg(test)]
mod tests {
    #[test]
    fn start_report_roundtrip() {
        super::start();
        let v = vec![0u8; 1 << 20]; // some work
        std::hint::black_box(&v);
        let (peak, final_rss, cpu) = super::report();
        assert!(peak > 0.0, "peak RSS must be sampled");
        assert!(final_rss > 0.0);
        assert!(cpu >= 0.0, "cpu percent is non-negative");
    }
}
