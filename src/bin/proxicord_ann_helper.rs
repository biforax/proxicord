//! Proxicord help binary for the ANN-Benchmarks adapter.
//!
//! The public Python bindings can open and query an existing index, but they
//! do not expose index construction. This helper is a thin CLI over the real
//! Rust index build and search path, so an external benchmark harness can:
//!
//!   * `build` an index from a framework-provided fvecs file (no prebuilt
//!     dataset-specific index), and
//!   * `serve` that index over stdin/stdout with one query per line, applying
//!     per-query `nprobe`/`rerank` budgets from the framework.
//!
//! It does not implement any retrieval logic of its own: all work runs through
//! `IvfIndex::build`, `StorageEngine`, and `ExecutionEngine`.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use proxicord::core::types::{ExecutionPath, Query};
use proxicord::engines::benchmark::{load_fvecs, load_ivecs};
use proxicord::engines::config::{L2Config, RerankPrecision, StorageConfig};
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;
use proxicord::engines::storage::StorageEngine;

fn usage() -> ! {
    eprintln!(
        "usage:\n  proxicord_ann_helper build --fvecs <in.fvecs> --out <index> \
         [--nlist N] [--subdim N] [--spill N]\n  proxicord_ann_helper serve --index <index>\n  \
         proxicord_ann_helper bench --index <index> --queries <q.fvecs> \
         [--max-queries N] [--nprobe N] [--rerank N] [--k N]\n  \
         proxicord_ann_helper sustain --index <index> --queries <q.fvecs> \
         --gt <gt.ivecs> --duration-sec N --out <result.json> \
         [--workers N] [--nprobe N] [--rerank N] [--k N]"
    );
    std::process::exit(2);
}

fn flag_value(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn parse_usize(args: &[String], name: &str, default: usize) -> usize {
    flag_value(args, name)
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let fvecs_path = flag_value(args, "--fvecs").ok_or("missing --fvecs")?;
    let out_path = flag_value(args, "--out").ok_or("missing --out")?;
    let f = load_fvecs(std::path::Path::new(&fvecs_path), None)
        .map_err(|e| format!("load fvecs: {e}"))?;
    if f.n == 0 || f.dim == 0 {
        return Err("empty training corpus".into());
    }
    let mut cfg = L2Config::from_shape(f.n, f.dim);
    if let Some(nlist) = flag_value(args, "--nlist").and_then(|v| v.parse::<usize>().ok()) {
        cfg.index.nlist = nlist.max(1);
    }
    if let Some(subdim) = flag_value(args, "--subdim").and_then(|v| v.parse::<usize>().ok()) {
        if subdim > 0 {
            cfg.quant.subdim = subdim;
        }
    }
    cfg.index.spill = parse_usize(args, "--spill", 1).clamp(1, 2);
    let index =
        proxicord::engines::index::IvfIndex::build(&f.data, f.dim, &cfg, RerankPrecision::Auto)
            .map_err(|e| format!("index build: {e}"))?;
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create out dir: {e}"))?;
        }
    }
    let storage = StorageEngine::new(StorageConfig::default());
    storage
        .save_index(&index, &out_path)
        .map_err(|e| format!("save index: {e}"))?;
    // Machine-readable build facts for the harness record.
    let meta = serde_json::json!({
        "n": index.n,
        "dim": index.dim,
        "nlist": index.nlist,
        "subdim": cfg.quant.subdim,
        "spill": cfg.index.spill,
        "artifact_bytes": std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0),
    });
    println!("{meta}");
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    let index_path = flag_value(args, "--index").ok_or("missing --index")?;
    let storage = StorageEngine::new(StorageConfig::default());
    let index = storage
        .load_index(&index_path)
        .map_err(|e| format!("load index: {e}"))?;

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut cur_nprobe: Option<usize> = None;
    let mut cur_rerank: Option<usize> = None;
    let mut routing: Option<RoutingEngine> = None;
    let mut execution: Option<ExecutionEngine> = None;
    let mut qid: u64 = 0;

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("stdin: {e}"))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "QUIT" {
            break;
        }
        let mut parts = line.split_whitespace();
        let k: usize = parts
            .next()
            .ok_or("missing k")?
            .parse()
            .map_err(|_| "bad k".to_string())?;
        let nprobe: usize = parts
            .next()
            .ok_or("missing nprobe")?
            .parse()
            .map_err(|_| "bad nprobe".to_string())?;
        let rerank: usize = parts
            .next()
            .ok_or("missing rerank")?
            .parse()
            .map_err(|_| "bad rerank".to_string())?;
        let vec: Vec<f32> = parts
            .map(|t| t.parse::<f32>())
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "bad vector component".to_string())?;
        if vec.len() != index.dim {
            writeln!(
                stdout,
                "ERR query dim {} != index dim {}",
                vec.len(),
                index.dim
            )
            .map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;
            continue;
        }
        if cur_nprobe != Some(nprobe) || cur_rerank != Some(rerank) {
            let mut cfg = L2Config::from_shape(index.n, index.dim);
            cfg.paths.balanced_nprobe = nprobe.max(1);
            cfg.paths.balanced_rerank = rerank.max(1);
            routing = Some(RoutingEngine::new(cfg.routing.clone()));
            execution = Some(ExecutionEngine::new(
                RetrievalEngine::new(cfg.pipeline.clone()),
                cfg,
            ));
            cur_nprobe = Some(nprobe);
            cur_rerank = Some(rerank);
        }
        let routing = routing.as_ref().unwrap();
        let execution = execution.as_ref().unwrap();
        let q = Query {
            id: qid,
            vector: vec,
            k,
            path_override: Some(ExecutionPath::Balanced),
        };
        qid += 1;
        match execution.execute(&index, routing, &q, Some(ExecutionPath::Balanced)) {
            Ok(res) => {
                let ids: Vec<String> = res.hits.iter().take(k).map(|c| c.id.to_string()).collect();
                writeln!(stdout, "{}", ids.join(" ")).map_err(|e| e.to_string())?;
            }
            Err(e) => {
                writeln!(stdout, "ERR {e}").map_err(|e| e.to_string())?;
            }
        }
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Single-threaded, real per-query timing for the competitor harness.
/// Reads the staging query fvecs, runs every query through the real
/// `ExecutionEngine` with the requested balanced budgets, and prints one JSON
/// object with the returned ids and measured per-query latencies (µs).
fn cmd_bench(args: &[String]) -> Result<(), String> {
    let index_path = flag_value(args, "--index").ok_or("missing --index")?;
    let queries_path = flag_value(args, "--queries").ok_or("missing --queries")?;
    let max_queries = flag_value(args, "--max-queries").and_then(|v| v.parse::<usize>().ok());
    let k = parse_usize(args, "--k", 100);
    let nprobe = parse_usize(args, "--nprobe", 96);
    let rerank = parse_usize(args, "--rerank", 2000);
    let storage = StorageEngine::new(StorageConfig::default());
    let index = storage
        .load_index(&index_path)
        .map_err(|e| format!("load index: {e}"))?;
    let queries = load_fvecs(std::path::Path::new(&queries_path), max_queries)
        .map_err(|e| format!("load queries: {e}"))?;
    if queries.dim != index.dim {
        return Err(format!(
            "query dim {} != index dim {}",
            queries.dim, index.dim
        ));
    }
    let mut cfg = L2Config::from_shape(index.n, index.dim);
    cfg.paths.balanced_nprobe = nprobe.max(1);
    cfg.paths.balanced_rerank = rerank.max(1);
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg);
    let _ = index.prewarm_f16();
    // Warmup: first min(32, n) queries untimed.
    for i in 0..queries.n.min(32) {
        let q = Query {
            id: i as u64,
            vector: queries.row(i).to_vec(),
            k,
            path_override: Some(ExecutionPath::Balanced),
        };
        let _ = execution.execute(&index, &routing, &q, Some(ExecutionPath::Balanced));
    }
    let mut latencies_us: Vec<u64> = Vec::with_capacity(queries.n);
    let mut ids: Vec<Vec<u32>> = Vec::with_capacity(queries.n);
    let mut errors: Vec<String> = Vec::new();
    let start = std::time::Instant::now();
    for i in 0..queries.n {
        let q = Query {
            id: i as u64,
            vector: queries.row(i).to_vec(),
            k,
            path_override: Some(ExecutionPath::Balanced),
        };
        let t = std::time::Instant::now();
        match execution.execute(&index, &routing, &q, Some(ExecutionPath::Balanced)) {
            Ok(res) => {
                latencies_us.push(t.elapsed().as_micros() as u64);
                ids.push(res.hits.iter().take(k).map(|c| c.id).collect());
            }
            Err(e) => {
                latencies_us.push(t.elapsed().as_micros() as u64);
                ids.push(Vec::new());
                errors.push(format!("q{i}: {e}"));
            }
        }
    }
    let wall_sec = start.elapsed().as_secs_f64();
    let out = serde_json::json!({
        "engine": "proxicord",
        "n_queries": queries.n,
        "k": k,
        "nprobe": nprobe,
        "rerank": rerank,
        "wall_sec": wall_sec,
        "qps": queries.n as f64 / wall_sec.max(1e-9),
        "rss_mib": proxicord::utils::simd::resident_memory_mb(),
        "latencies_us": latencies_us,
        "ids": ids,
        "errors": errors,
    });
    println!("{out}");
    Ok(())
}

/// Process CPU time in microseconds (kernel, user, wall), for sustained CPU%.
#[cfg(target_os = "windows")]
fn process_cpu_times_us() -> Option<(u64, u64, u64)> {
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
fn process_cpu_times_us() -> Option<(u64, u64, u64)> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    let after_paren = stat.rsplit(')').next()?.trim();
    let fields: Vec<&str> = after_paren.split_whitespace().collect();
    let ticks: u64 = fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?;
    let tick_us = ticks * (1_000_000 / 100);
    let wall = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64;
    Some((0, tick_us, wall))
}

/// Sustained mixed workload: `workers` threads execute real queries over the
/// staged workload in a loop for the requested wall duration. Records
/// completed queries, throughput timeline, p50/p95/p99, recall@10, RSS,
/// errors and average process CPU%. This is a sustained-load diagnostic,
/// not the pipeline's burst board.
fn cmd_sustain(args: &[String]) -> Result<(), String> {
    let index_path = flag_value(args, "--index").ok_or("missing --index")?;
    let queries_path = flag_value(args, "--queries").ok_or("missing --queries")?;
    let gt_path = flag_value(args, "--gt").ok_or("missing --gt")?;
    let out_path = flag_value(args, "--out").ok_or("missing --out")?;
    let duration_sec = parse_usize(args, "--duration-sec", 600);
    let k = parse_usize(args, "--k", 100);
    let nprobe = parse_usize(args, "--nprobe", 96);
    let rerank = parse_usize(args, "--rerank", 2000);
    let workers = parse_usize(args, "--workers", 14).max(1);
    let storage = StorageEngine::new(StorageConfig::default());
    let index = storage
        .load_index(&index_path)
        .map_err(|e| format!("load index: {e}"))?;
    let queries = load_fvecs(std::path::Path::new(&queries_path), None)
        .map_err(|e| format!("load queries: {e}"))?;
    let gt = load_ivecs(std::path::Path::new(&gt_path), Some(queries.n))
        .map_err(|e| format!("load gt: {e}"))?;
    if queries.dim != index.dim {
        return Err(format!(
            "query dim {} != index dim {}",
            queries.dim, index.dim
        ));
    }
    if gt.n < queries.n {
        return Err(format!("gt has {} rows for {} queries", gt.n, queries.n));
    }
    let mut cfg = L2Config::from_shape(index.n, index.dim);
    cfg.paths.balanced_nprobe = nprobe.max(1);
    cfg.paths.balanced_rerank = rerank.max(1);
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg);
    let _ = index.prewarm_f16();

    let completed = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let n_queries = queries.n;
    let recall_k = 10usize.min(gt.dim).min(k);
    let cpu_before = process_cpu_times_us();
    let wall_start = std::time::Instant::now();
    let timeline = Arc::new(std::sync::Mutex::new(Vec::<serde_json::Value>::new()));
    let peak_rss = Arc::new(std::sync::Mutex::new(0.0f64));
    let deadline = wall_start + std::time::Duration::from_secs(duration_sec as u64);

    // Monitor: timeline sample every 10 s, peak RSS tracking.
    let mon_done = Arc::new(AtomicBool::new(false));
    let mon_done_bg = mon_done.clone();
    let mon_completed = completed.clone();
    let mon_timeline = timeline.clone();
    let mon_peak = peak_rss.clone();
    let mon_handle = std::thread::spawn(move || {
        let t0 = std::time::Instant::now();
        while !mon_done_bg.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(500));
            let rss = proxicord::utils::simd::resident_memory_mb();
            {
                let mut p = mon_peak.lock().unwrap();
                if rss > *p {
                    *p = rss;
                }
            }
            if t0.elapsed().as_secs() % 10 == 0 {
                let el = t0.elapsed().as_secs_f64();
                let c = mon_completed.load(Ordering::Relaxed);
                let mut tl = mon_timeline.lock().unwrap();
                let duplicate = tl
                    .last()
                    .and_then(|v| v.get("elapsed_sec").and_then(|x| x.as_f64()))
                    .map(|last| (el - last).abs() < 0.5)
                    .unwrap_or(false);
                if !duplicate {
                    tl.push(serde_json::json!({
                        "elapsed_sec": el,
                        "completed": c,
                        "qps_so_far": c as f64 / el.max(1e-9),
                        "rss_mib": rss,
                    }));
                }
            }
        }
    });

    let result = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let completed = completed.clone();
            let stop = stop.clone();
            let execution = &execution;
            let routing = &routing;
            let index = &index;
            let queries = &queries;
            let gt = &gt;
            handles.push(scope.spawn(move || {
                let mut lats: Vec<u64> = Vec::new();
                let mut errors: Vec<String> = Vec::new();
                let mut recall_sum = 0.0f64;
                let mut seq: u64 = 0;
                let mut local_done: u64 = 0;
                loop {
                    if stop.load(Ordering::Relaxed) || std::time::Instant::now() >= deadline {
                        break;
                    }
                    let i = (seq % n_queries as u64) as usize;
                    seq += 1;
                    let q = Query {
                        id: seq,
                        vector: queries.row(i).to_vec(),
                        k,
                        path_override: Some(ExecutionPath::Balanced),
                    };
                    let t = std::time::Instant::now();
                    match execution.execute(index, routing, &q, Some(ExecutionPath::Balanced)) {
                        Ok(res) => {
                            lats.push(t.elapsed().as_micros() as u64);
                            let mut got = std::collections::HashSet::with_capacity(recall_k);
                            for c in res.hits.iter().take(recall_k) {
                                got.insert(c.id);
                            }
                            let g_off = i * gt.dim;
                            let mut hit = 0usize;
                            for j in 0..recall_k {
                                let gid = gt.data[g_off + j];
                                if gid >= 0 && got.contains(&(gid as u32)) {
                                    hit += 1;
                                }
                            }
                            recall_sum += hit as f64 / recall_k.max(1) as f64;
                        }
                        Err(e) => {
                            lats.push(t.elapsed().as_micros() as u64);
                            if errors.len() < 20 {
                                errors.push(format!("q{i}: {e}"));
                            }
                        }
                    }
                    local_done += 1;
                    if local_done.is_multiple_of(64) {
                        completed.fetch_add(64, Ordering::Relaxed);
                        local_done = 0;
                    }
                }
                if local_done > 0 {
                    completed.fetch_add(local_done, Ordering::Relaxed);
                }
                (lats, errors, recall_sum, seq)
            }));
        }
        let mut all_lats: Vec<u64> = Vec::new();
        let mut all_errors: Vec<String> = Vec::new();
        let mut recall_sum = 0.0f64;
        let mut total_samples: u64 = 0;
        for h in handles {
            let (lats, errs, rsum, seq) = h
                .join()
                .unwrap_or_else(|_| (Vec::new(), vec!["worker panicked".into()], 0.0, 0));
            total_samples += seq;
            recall_sum += rsum;
            all_lats.extend(lats);
            all_errors.extend(errs);
        }
        (all_lats, all_errors, recall_sum, total_samples)
    });
    stop.store(true, Ordering::Relaxed);
    mon_done.store(true, Ordering::Relaxed);
    let _ = mon_handle.join();
    let elapsed = wall_start.elapsed().as_secs_f64();
    let (all_lats, all_errors, recall_sum, total_samples) = result;
    let cpu_after = process_cpu_times_us();
    let cpu_pct = match (cpu_before, cpu_after) {
        (Some((k0, u0, w0)), Some((k1, u1, w1))) => {
            let busy = (k1 + u1).saturating_sub(k0 + u0);
            let wall = (w1.saturating_sub(w0)).max(1);
            let cores = std::thread::available_parallelism()
                .map(|n| n.get() as u64)
                .unwrap_or(1);
            busy as f64 / (wall as f64 * cores as f64) * 100.0
        }
        _ => 0.0,
    };
    let mut sorted = all_lats.clone();
    sorted.sort_unstable();
    let pct = |p: f64| -> u64 {
        if sorted.is_empty() {
            return 0;
        }
        let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    };
    let out = serde_json::json!({
        "kind": "sustained_workload",
        "index": index_path,
        "queries_file": queries_path,
        "gt_file": gt_path,
        "workers": workers,
        "nprobe": nprobe,
        "rerank": rerank,
        "k": k,
        "duration_target_sec": duration_sec,
        "elapsed_sec": elapsed,
        "completed_queries": total_samples,
        "errors_count": all_errors.len(),
        "errors_sample": all_errors,
        "qps": total_samples as f64 / elapsed.max(1e-9),
        "p50_us": pct(0.50),
        "p95_us": pct(0.95),
        "p99_us": pct(0.99),
        "max_us": sorted.last().copied().unwrap_or(0),
        "recall@10_mean": if total_samples > 0 { recall_sum / total_samples as f64 } else { 0.0 },
        "rss_peak_mib": *peak_rss.lock().unwrap(),
        "rss_final_mib": proxicord::utils::simd::resident_memory_mb(),
        "cpu_utilization_pct_avg": cpu_pct,
        "timeline": *timeline.lock().unwrap(),
        "temperature_frequency": "not available without external OS sensor tooling",
    });
    if let Some(parent) = std::path::Path::new(&out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create out dir: {e}"))?;
        }
    }
    std::fs::write(
        &out_path,
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "sustained: elapsed={:.1}s queries={} qps={:.1} p50={}us p99={}us recall@10={:.4} rss_peak={:.2}MiB errors={}",
        elapsed, total_samples, total_samples as f64 / elapsed.max(1e-9),
        out["p50_us"], out["p99_us"], out["recall@10_mean"], out["rss_peak_mib"], all_errors.len()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else { usage() };
    let rest = &args[1..];
    let result = match cmd.as_str() {
        "build" => cmd_build(rest),
        "serve" => cmd_serve(rest),
        "bench" => cmd_bench(rest),
        "sustain" => cmd_sustain(rest),
        _ => usage(),
    };
    if let Err(e) = result {
        eprintln!("proxicord-ann-helper: {e}");
        std::process::exit(1);
    }
}
