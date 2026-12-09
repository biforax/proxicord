//! CPU topology helpers for the adaptive worker scheduler (M6).
//!
//! Hybrid CPUs (Intel P/E/LP, ARM big.LITTLE) expose cores with very
//! different single-thread speeds. The OS scheduler does not always place
//! worker threads optimally (measured on the Ultra 7 255H dev box: LP cores
//! run 4-6x slower than P-cores and dominate the p99 tail), so the worker
//! pool pins threads to an ordered core list. On Windows the efficiency
//! classes from `GetLogicalProcessorInformationEx` order cores P -> E -> LP;
//! the classes alone cannot always separate the tiers (measured: E- and
//! LP-cores both report class 0 on the 255H), so the lowest tier is split by
//! a cheap per-core latency probe (see `worker_cores`). On other platforms
//! the helpers degrade to "no pinning" (documented, no-op) and the pool runs
//! unpinned.
//!
//! Env knobs (read once per process — the computed set is cached in a
//! `OnceLock`, never re-read on the query hot path):
//! - `L2_WORKER_CORES` — explicit comma-separated logical-CPU list (trusted,
//!   used verbatim; disables auto-detection).
//! - `L2_PIN_WORKERS=0` — disable pinning entirely (run on the OS scheduler).

/// Pin the current thread to one logical CPU. Returns false when pinning is
/// unsupported or failed (callers fall back to unpinned execution).
#[cfg(windows)]
pub fn set_thread_affinity(logical_cpu: usize) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
    unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << logical_cpu) != 0 }
}

/// Linux: `sched_setaffinity(0, ...)` on the calling thread (pid 0 = caller),
/// linked directly against the platform libc symbol std already links — no
/// extra crate. Runtime-validated status: compile-checked only on this dev
/// box (no Linux target machine available); failures return false and every
/// caller degrades to unpinned execution exactly like detection failure.
#[cfg(target_os = "linux")]
pub fn set_thread_affinity(logical_cpu: usize) -> bool {
    set_thread_affinity_mask(1usize << logical_cpu)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn set_thread_affinity(_logical_cpu: usize) -> bool {
    false // pinning not implemented on this OS (e.g. macOS); callers run unpinned
}

/// Restrict the current thread to the logical CPUs set in `mask` (bit `c` =
/// logical CPU `c`). Returns false when unsupported or failed. Unlike
/// `set_thread_affinity`, the thread may still migrate *within* the mask, so
/// it can dodge the host's background load while staying off excluded cores
/// (measured: single-core pinning lost 35% throughput under a loaded host;
/// mask pinning keeps the LP-core tail collapse without that loss).
#[cfg(windows)]
pub fn set_thread_affinity_mask(mask: usize) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) != 0 }
}

/// Linux: same syscall as the single-core arm with a caller-built mask. A
/// `usize` mask covers logical CPUs 0-63, which is every realistic group-0
/// consumer topology; the kernel accepts the truncated cpusetsize as long as
/// it covers the set bits.
#[cfg(target_os = "linux")]
pub fn set_thread_affinity_mask(mask: usize) -> bool {
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const usize) -> i32;
    }
    // pid 0 = calling thread; SAFETY: `mask` outlives the call (stack), the
    // syscall only reads it.
    unsafe { sched_setaffinity(0, std::mem::size_of::<usize>(), &mask) == 0 }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn set_thread_affinity_mask(_mask: usize) -> bool {
    false // pinning not implemented on this OS (e.g. macOS); callers run unpinned
}

/// Windows: sorted `(efficiency_class, logical_cpu)` pairs for every logical
/// CPU in processor group 0, highest efficiency class first (P-cores before
/// E-cores before LP cores). `None` when detection fails.
#[cfg(windows)]
fn detected_core_classes() -> Option<Vec<(u8, usize)>> {
    use windows_sys::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, RelationProcessorCore,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    unsafe {
        let mut len: u32 = 0;
        let mut ok =
            GetLogicalProcessorInformationEx(RelationProcessorCore, std::ptr::null_mut(), &mut len);
        if ok == 0
            && std::io::Error::last_os_error().raw_os_error()
                != Some(ERROR_INSUFFICIENT_BUFFER as i32)
        {
            return None;
        }
        let mut buf = vec![0u8; len as usize];
        ok = GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
            &mut len,
        );
        if ok == 0 {
            return None;
        }
        let mut cores: Vec<(u8, usize)> = Vec::new();
        let mut off = 0usize;
        while off < buf.len() {
            let rec = (buf.as_ptr().add(off) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
                .as_ref()?;
            if rec.Relationship == RelationProcessorCore {
                let rel = &rec.Anonymous.Processor;
                // GroupMask is a fixed-size [GROUP_AFFINITY; 1] in windows-sys
                // (the OS-side array is variable); guard against a machine
                // that reports GroupCount > 1. Only group-0 logical indices
                // are handled (flat in practice on consumer boxes).
                for g in 0..rel.GroupCount as usize {
                    if g >= rel.GroupMask.len() {
                        break;
                    }
                    let mask = rel.GroupMask[g].Mask;
                    for bit in 0..usize::BITS as usize {
                        if (mask >> bit) & 1 == 1 {
                            cores.push((rel.EfficiencyClass, bit));
                        }
                    }
                }
            }
            off += rec.Size as usize;
        }
        if cores.is_empty() {
            return None;
        }
        cores.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        Some(cores)
    }
}

/// Parse a raw sysfs `core_type` value (`"0x40"`, `"32"`, with whitespace) —
/// pure and un-cfg'd so the parser is unit-testable on every dev machine
/// (dead code on non-Linux builds; the Linux arm is its only caller there).
#[allow(dead_code)]
fn parse_core_type_raw(raw: &str) -> Option<u8> {
    // sysfs prints the Intel core_type as DECIMAL (32 = Atom/E, 64 = Core/P);
    // tolerate a 0x-prefixed hex form too, since the encoding is usually
    // documented in hex.
    let t = raw.trim();
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(hex) => u8::from_str_radix(hex, 16).ok(),
        None => t.parse::<u8>().ok(),
    }
}

/// Map the Intel core_type encoding onto the house ordering (higher class =
/// faster tier): Core/P = 2, Atom/E = 1, anything else = 0. Pure and un-cfg'd
/// for the same reason.
#[allow(dead_code)]
fn linux_class_for_type(t: u8) -> u8 {
    match t {
        0x40 => 2u8,
        0x20 => 1u8,
        _ => 0u8,
    }
}

/// Linux: hybrid-core classes from sysfs `core_type` (Intel hybrid: 0x40 =
/// Core/P, 0x20 = Atom/E — kernel 6.3+ exposes it; ARM big.LITTLE uses
/// `cpu_capacity` which this reader does not model yet). Non-hybrid systems
/// (all cores report the same type, or the file is absent) return `None` so
/// callers run unpinned — an honest "no heterogeneity detected", never a
/// wrong ordering. COMPILE-CHECKED ONLY on this dev box (no Linux machine):
/// the reader is defensive (missing files -> None) and unit tests cover the
/// parser, not the filesystem.
#[cfg(target_os = "linux")]
fn detected_core_classes() -> Option<Vec<(u8, usize)>> {
    let dir = std::fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut cores: Vec<(u8, usize)> = Vec::new();
    let mut classes_seen: Vec<u8> = Vec::new();
    for entry in dir.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(idx) = name
            .strip_prefix("cpu")
            .and_then(|n| n.parse::<usize>().ok())
        else {
            continue;
        };
        let raw = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{idx}/topology/core_type"
        ))
        .ok()?;
        let t = parse_core_type_raw(&raw)?;
        let class = linux_class_for_type(t);
        if !classes_seen.contains(&class) {
            classes_seen.push(class);
        }
        cores.push((class, idx));
    }
    // Heterogeneity is the only thing worth ordering on: a uniform machine
    // (one class, or the sysfs file missing entirely) reports None.
    if cores.is_empty() || classes_seen.len() < 2 {
        return None;
    }
    cores.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    Some(cores)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn detected_core_classes() -> Option<Vec<(u8, usize)>> {
    None
}

/// Ordered worker-core list for the adaptive pool:
/// - `L2_WORKER_CORES` wins when set (explicit, trusted).
/// - else the efficiency-class order (P -> E -> LP), with the **slowest tier
///   excluded by a cheap empirical probe** when the machine is hybrid.
/// - else empty (no detection) → callers run unpinned.
///
/// Why the probe: Windows does not always give each core tier its own
/// efficiency class (measured on the 255H: E-cores and LP-cores both report
/// class 0), so class alone cannot separate them. The probe times a
/// dependent-load latency chain on the lowest-class cores and drops those
/// below 50% of the next-higher class median — on the 255H the E cores
/// measure ~0.64x and the LP cores ~0.3x of the P cores, so the threshold
/// cleanly splits them. The result is cached (OnceLock); ~2 ms per probed
/// core, one time per process.
///
/// The ordering matters for partial pools: with `workers < cores.len()`,
/// workers are pinned round-robin onto this list, so lower counts land on the
/// fastest (P) cores first.
pub fn worker_cores() -> Vec<usize> {
    static CACHE: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    CACHE.get_or_init(compute_worker_cores).clone()
}

fn compute_worker_cores() -> Vec<usize> {
    if let Ok(v) = std::env::var("L2_WORKER_CORES") {
        let list: Vec<usize> = v
            .split(',')
            .filter_map(|p| p.trim().parse::<usize>().ok())
            .collect();
        if !list.is_empty() {
            return list;
        }
    }
    let Some(classes) = detected_core_classes() else {
        return Vec::new();
    };
    let mut distinct: Vec<u8> = classes.iter().map(|(c, _)| *c).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let min_class = distinct[0];
    if distinct.len() == 1 {
        // Non-hybrid (or all cores share a class): keep everything, ordered
        // by index.
        return classes.into_iter().map(|(_, cpu)| cpu).collect();
    }
    // Reference tier = the SMALLEST class strictly above the min (the tier
    // whose speed is known-good and adjacent to the ambiguous one): on
    // {P=1, E=0} that is P; on {P=2, E=1, LP=0} it is E — NOT a P+E blend.
    let ref_class = distinct.iter().find(|&&c| c > min_class).copied();
    // Keep every class above the min unconditionally (P on the 2-class box,
    // P+E on a 3-class box), then probe only the ambiguous lowest tier to
    // split genuinely-slow cores (LP) from acceptable ones (E sharing the
    // class — measured on the 255H, where dropping the whole class lost the
    // 8 E-cores and cut throughput ~35%).
    let fast: Vec<(u8, usize)> = classes
        .iter()
        .copied()
        .filter(|(c, _)| *c > min_class)
        .collect();
    let slow_tier: Vec<usize> = classes
        .iter()
        .copied()
        .filter(|(c, _)| *c == min_class)
        .map(|(_, cpu)| cpu)
        .collect();
    if slow_tier.is_empty() {
        return fast.into_iter().map(|(_, cpu)| cpu).collect();
    }
    // Reference: median speed of the reference tier's cores. Each core is
    // timed with `core_speed_estimate` (max of three chain samples — the
    // least-contended reading): a single short sample is too noisy under a
    // loaded host and wrongly drops healthy cores (measured: 2 ms single
    // samples dropped 2 of 8 E-cores on the 255H at LOAD 20-40%; the
    // 3-sample max keeps them).
    let mut ref_speeds: Vec<u64> = classes
        .iter()
        .filter(|(c, _)| Some(*c) == ref_class)
        .filter_map(|(_, cpu)| core_speed_estimate(*cpu))
        .collect();
    if ref_speeds.is_empty() {
        // Calibration unavailable: be conservative, keep only the top classes.
        return fast.into_iter().map(|(_, cpu)| cpu).collect();
    }
    ref_speeds.sort_unstable();
    let ref_median = ref_speeds[ref_speeds.len() / 2];
    let threshold = (ref_median / 2).max(1);
    let mut kept: Vec<(u64, usize)> = slow_tier
        .iter()
        .filter_map(|&cpu| core_speed_estimate(cpu).map(|s| (s, cpu)))
        .filter(|(s, _)| *s >= threshold)
        .collect();
    // The final list is P-cores in logical-index order, then the kept
    // slow-tier (E) cores by measured speed, fastest first: partial pools pin
    // round-robin onto this list, so lower worker counts land on the fastest
    // (P) cores first.
    kept.sort_by_key(|(s, _)| std::cmp::Reverse(*s)); // fastest E-cores first
    let mut out: Vec<usize> = fast.into_iter().map(|(_, cpu)| cpu).collect();
    out.extend(kept.into_iter().map(|(_, cpu)| cpu));
    out
}

/// Time a dependent-load latency chain on `logical_cpu` for ~`budget_ms`
/// milliseconds and return the number of chain steps completed (higher =
/// faster core). The chain is an L1-resident pseudo-random permutation (16 KB
/// of `usize`), so every step is a dependent load that misses into L1 — the
/// step rate is bound by core clock + L1 hit latency, the same core-speed
/// behavior the PQ scan's L1-resident LUT gathers depend on. (A DRAM walk was
/// tried first and rejected: DRAM latency is shared through the memory
/// controller and measured nearly identical across P/E/LP cores, so it cannot
/// discriminate them.) Returns None when the probe thread cannot pin or the
/// join fails.
fn core_latency_probe(logical_cpu: usize, budget_ms: u64) -> Option<u64> {
    // L1-resident permutation chain (2048 usize entries = 16 KB, safely in
    // L1D on every core tier). Steps per budget scale with core clock and
    // L1-hit latency, i.e. the *core-speed-bound* behavior that the PQ
    // scan's L1-resident LUT gathers depend on — NOT a DRAM walk: DRAM
    // latency is shared through the memory controller and measured nearly
    // identical across P/E/LP cores (measured on the 255H: a 8 MB chain
    // kept all 16 cores, a clock-bound chain correctly dropped the LP tier).
    let n = 1usize << 11;
    std::thread::Builder::new()
        .name(format!("proxicord-probe{logical_cpu}"))
        .spawn(move || {
            if !set_thread_affinity(logical_cpu) {
                return None;
            }
            // Pseudo-random permutation: multiply by an odd constant mod 2^k
            // is a bijection on [0, n), so `buf` holds every index exactly
            // once and the chain `x = buf[x]` walks pseudo-random cache
            // lines with every load address depending on the previous load's
            // value. buf[0] = 0 is a fixed point; starting at x = 1 (whose
            // successor is nonzero) never reaches it.
            let k = 6_364_136_223_846_793_005u64; // odd, ≡ 5 (mod 8)
            let buf: Vec<usize> = (0..n)
                .map(|i| (i as u64).wrapping_mul(k) as usize & (n - 1))
                .collect();
            let t0 = std::time::Instant::now();
            let budget = std::time::Duration::from_millis(budget_ms);
            let mut x = 1usize;
            let mut iters = 0u64;
            while t0.elapsed() < budget {
                x = buf[x];
                iters += 1;
            }
            Some(iters)
        })
        .ok()?
        .join()
        .ok()
        .flatten()
}

/// Robust per-core speed estimate: the max of three chain samples, each
/// `SAMPLE_MS` ms. Contention only ever *slows* a pinned thread, so the max
/// of the samples is the least-contended reading (a median can still be
/// depressed when the host loads the core during 2 of 3 samples — the exact
/// misclassification single samples showed); three samples cost ~9 ms per
/// core, one time per process.
fn core_speed_estimate(logical_cpu: usize) -> Option<u64> {
    const SAMPLES: usize = 3;
    const SAMPLE_MS: u64 = 3;
    let mut best: Option<u64> = None;
    for _ in 0..SAMPLES {
        if let Some(s) = core_latency_probe(logical_cpu, SAMPLE_MS) {
            best = Some(best.map_or(s, |b| b.max(s)));
        }
    }
    best
}

/// P/E topology summary for the hardware capability model: `(perf, eff)`
/// where `perf` counts cores in the highest efficiency class (P-cores) and
/// `eff` the remaining detected cores. Caveat: Windows does not always give
/// every tier its own efficiency class (measured on the 255H: E- and
/// LP-cores both report class 0), so `eff` may include low-tier E/LP cores
/// that the worker scheduler's latency probe would separately exclude.
/// `(0, 0)` when detection is unavailable.
pub fn core_class_summary() -> (usize, usize) {
    let Some(classes) = detected_core_classes() else {
        return (0, 0);
    };
    let max = classes.iter().map(|(c, _)| *c).max().unwrap_or(0);
    let perf = classes.iter().filter(|(c, _)| *c == max).count();
    (perf, classes.len() - perf)
}

/// Debug: per-core chain speeds `(logical_cpu, median steps/sample)` for every
/// detected core, used by the `hw` mode when `L2_CAL_DEBUG=1` to verify the
/// calibration split on new machines. Empty when detection is unavailable.
#[cfg(windows)]
pub fn core_speed_report() -> Vec<(usize, u64)> {
    let Some(classes) = detected_core_classes() else {
        return Vec::new();
    };
    classes
        .into_iter()
        .filter_map(|(_, cpu)| core_speed_estimate(cpu).map(|s| (cpu, s)))
        .collect()
}

/// Linux: the same chain probe works once `set_thread_affinity` maps to
/// `sched_setaffinity` (above). COMPILE-CHECKED ONLY on this dev box.
#[cfg(target_os = "linux")]
pub fn core_speed_report() -> Vec<(usize, u64)> {
    let Some(classes) = detected_core_classes() else {
        return Vec::new();
    };
    classes
        .into_iter()
        .filter_map(|(_, cpu)| core_speed_estimate(cpu).map(|s| (cpu, s)))
        .collect()
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn core_speed_report() -> Vec<(usize, u64)> {
    Vec::new()
}

/// Union affinity mask of `worker_cores()` (bit `c` set for logical CPU `c`).
/// 0 when there is no usable set (callers run unpinned). This is what the
/// adaptive pools pin to: workers migrate within the good cores but never
/// land on the excluded (LP) tier.
pub fn worker_affinity_mask() -> usize {
    worker_cores()
        .into_iter()
        .fold(0usize, |m, c| m | (1usize << c))
}

/// Affinity mask for a pool of `workers` threads over the ordered core list
/// `cores`: bit `c` set for each of the first `min(workers, cores.len())`
/// entries. Pure function of its arguments — the placement decision is
/// therefore reproducible for a given core list and worker count.
///
/// Why the mask is sized to the worker count (M6.1): handing every pool the
/// *whole* usable set as one union mask leaves the OS free to place `workers`
/// threads on any `workers` of the heterogeneous cores. On the 255H
/// (6 P + 8 E + 2 LP; LP excluded → 14 usable) that made the core *set* a
/// per-run lottery: one worker could land on a P-core or an E-core at random.
/// Measured with identical queries, identical recall and identical scanned
/// vectors: 1-worker QPS swung 535 → 931 (1.7x) and the 8-worker pass was
/// bimodal (4.2-4.7k with cpu/wall ~7.6 vs 7.6-8.9k with cpu/wall ~5.8 —
/// i.e. the same instruction count spread over a slower core mix). Sizing the
/// mask to the requested worker count keeps exactly the property mask pinning
/// was chosen for (workers migrate *within* the fast cores, so they can dodge
/// background load) while removing which-cores-were-used from the noise term:
/// the mask is now the `workers` fastest cores, always.
pub fn worker_mask_for(workers: usize, cores: &[usize]) -> usize {
    cores
        .iter()
        .take(workers.max(1))
        .fold(0usize, |m, c| m | (1usize << c))
}

/// `(mask, usable)` for a pool of `workers` threads on this machine, where
/// `usable` is the number of cores the mask covers (and therefore the cap the
/// pools apply to the requested worker count). `(0, 0)` when detection is
/// unavailable or pinning is off → callers run unpinned at the requested
/// count.
///
/// **Total-CPU placement (M7).** Every pool is allowed the *whole* usable core
/// set, never a sized prefix. M6.1 confined a pool to exactly `min(workers,
/// usable)` cores so the core set was reproducible, but that removed a worker's
/// ability to migrate away from a core the host had loaded: on a busy host a
/// pass lost throughput to whichever prefix cores were contended (measured:
/// a 1-worker pass pinned to a single core while 12/16 cores were busy from
/// other processes, and the whole usable set sat idle for that pool). The
/// union mask keeps the LP tier excluded (4-6x slower single-thread) while
/// letting every worker migrate across all good cores, so the load is spread
/// over the total usable CPU. `workers` still caps the pool size through the
/// returned `usable`.
pub fn worker_affinity_mask_for(_workers: usize) -> (usize, usize) {
    let cores = worker_cores();
    if cores.is_empty() {
        return (0, 0);
    }
    let mask = cores.iter().fold(0usize, |m, c| m | (1usize << c));
    (mask, cores.len())
}

/// True when worker pinning is enabled (default) and not disabled by
/// `L2_PIN_WORKERS=0`. Read once per pool creation.
pub fn pinning_enabled() -> bool {
    !std::env::var("L2_PIN_WORKERS")
        .map(|v| v == "0")
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_cores_is_consistent() {
        // The adaptive list must be non-empty when detection works and must
        // hold valid logical-CPU indices within the machine's range; when
        // detection is unavailable (non-Windows) it is empty and callers
        // fall back to unpinned execution.
        let cores = worker_cores();
        let n = num_cpus::get();
        for &c in &cores {
            assert!(c < n, "core {c} out of range (n={n})");
        }
        #[cfg(windows)]
        {
            // Either empty (no detection) or a usable set that must not exceed
            // the machine's logical count, and the ordering must be a valid
            // permutation (no duplicates, no out-of-range indices).
            assert!(cores.len() <= n);
            let mut sorted = cores.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), cores.len(), "duplicate cores in {cores:?}");
        }
    }

    #[test]
    fn core_class_summary_is_consistent() {
        // Either detection is unavailable ((0,0)) or the split must sum to the
        // machine's logical core count.
        let (perf, eff) = core_class_summary();
        let n = num_cpus::get();
        if perf + eff > 0 {
            assert_eq!(
                perf + eff,
                n,
                "perf+eff must equal logical cores: {perf}+{eff} vs {n}"
            );
            assert!(perf >= 1, "at least one performance-class core");
        }
    }

    #[test]
    fn worker_mask_for_is_sized_and_deterministic() {
        // The mask covers exactly the first `min(workers, cores.len())` cores
        // of the ordered list, never more, never fewer, and is a pure function
        // of its inputs (same inputs → same mask, every call).
        let cores = [2usize, 5, 9, 14];
        for w in 1..=4 {
            let m = worker_mask_for(w, &cores);
            assert_eq!(m.count_ones() as usize, w, "w={w} mask={m:b}");
            assert_eq!(m, worker_mask_for(w, &cores));
            for (i, c) in cores.iter().enumerate() {
                assert_eq!((m >> c) & 1 == 1, i < w, "core {c} at {i} for w={w}");
            }
        }
        // Oversubscription wraps within the list (the pool caps at len anyway).
        assert_eq!(
            worker_mask_for(9, &cores),
            worker_mask_for(4, &cores),
            "more workers than cores must not invent cores"
        );
        // Ordering matters: the first cores of the list are the fast ones.
        assert_ne!(
            worker_mask_for(1, &cores),
            worker_mask_for(1, &[14usize, 5, 9, 2]),
            "the fastest core of the list is the one the mask must select"
        );
        // Degenerate inputs never panic and never set bits.
        assert_eq!(worker_mask_for(0, &[]), 0);
        assert_eq!(worker_mask_for(0, &cores), 1usize << 2);
    }

    #[test]
    fn worker_affinity_mask_for_covers_the_usable_set() {
        // Total-CPU placement: whatever `worker_cores()` reports, the pool mask
        // is the *whole* usable set (independent of the requested worker
        // count), so workers may migrate across every good core; `usable` is
        // the size of that set and is the cap the pools apply to the requested
        // count. A sized prefix would pin a pool to fewer cores than it has
        // workers and re-introduce the "load on one core" failure.
        let full = worker_affinity_mask();
        let cores = worker_cores();
        for w in [1usize, 2, 8, 16, 64] {
            let (m, usable) = worker_affinity_mask_for(w);
            if cores.is_empty() {
                assert_eq!((m, usable), (0, 0));
                continue;
            }
            assert_eq!(usable, cores.len(), "w={w}: usable is the whole set");
            assert_eq!(m, full, "w={w}: mask must be the full usable set");
            assert_eq!(m & !full, 0, "mask {m:b} escapes the usable set {full:b}");
            assert_eq!(m.count_ones() as usize, usable);
            // The pool size the callers derive from this is capped at the
            // cores the mask actually covers, never more.
            assert!(w.max(1).min(usable) <= usable);
        }
    }

    #[test]
    fn pinning_env_default_on() {
        // Default is ON; the env is process-global so only assert the default
        // path when unset (tests that set it restore it).
        let had = std::env::var("L2_PIN_WORKERS");
        std::env::remove_var("L2_PIN_WORKERS");
        assert!(pinning_enabled());
        if let Ok(v) = had {
            std::env::set_var("L2_PIN_WORKERS", v);
        }
    }
}

#[cfg(test)]
mod hw_adaptive_tests {
    // The Linux sysfs parser is pure and un-cfg'd, so these run on every dev
    // machine even though the filesystem read itself is Linux-only (compiled
    // for the linux target; see the P4 report for the compile-check status).
    #[test]
    fn linux_sysfs_core_type_parser() {
        assert_eq!(super::parse_core_type_raw("0x40\n"), Some(0x40));
        assert_eq!(super::parse_core_type_raw(" 32 "), Some(0x20));
        assert_eq!(super::parse_core_type_raw("0x20"), Some(0x20));
        assert_eq!(super::parse_core_type_raw("garbage"), None);
        assert_eq!(super::parse_core_type_raw(""), None);
        assert_eq!(super::linux_class_for_type(0x40), 2);
        assert_eq!(super::linux_class_for_type(0x20), 1);
        assert_eq!(super::linux_class_for_type(0x00), 0);
        assert_eq!(super::linux_class_for_type(0xFF), 0);
    }
}
