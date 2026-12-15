//! The user-facing benchmark boards: every completed benchmark run writes its
//! consolidated board to `results/<dataset>/benchmark_result.{md,json,csv}`
//! inside the current repository/working directory (or `L2_BENCH_RESULTS_DIR`),
//! latest run per dataset (each run overwrites the previous board).
//! The timestamped audit dir (`results/<dataset>/audit_dir/<ts>/`) stays
//! under the same dataset folder as the detailed layer.
//!
//! NO GATES: the boards are pure measurements — no passed/failed verdicts,
//! no targets, no certified reference columns. What was measured is what is
//! printed, per the owner's metric list (indexing & graph construction,
//! search & retrieval latency, system & memory consumption).

use crate::pipeline::benchmark::RunSummary;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

/// Resolve the results root: `L2_BENCH_RESULTS_DIR` if set, otherwise
/// `./results` in the current working directory (never hardcoded to USERPROFILE).
pub fn user_results_root() -> Result<PathBuf, String> {
    let root = match std::env::var("L2_BENCH_RESULTS_DIR") {
        Ok(v) if !v.trim().is_empty() => PathBuf::from(v.trim()),
        _ => std::env::current_dir()
            .map(|d| d.join("results"))
            .unwrap_or_else(|_| PathBuf::from("results")),
    };
    std::fs::create_dir_all(&root).map_err(|e| format!("create {}: {e}", root.display()))?;
    Ok(root)
}

/// Create the results folder (idempotent).
pub fn ensure_home() -> Result<PathBuf, String> {
    user_results_root()
}

/// Format a filesystem path as a blue, underlined, clickable OSC-8 hyperlink
/// when stdout is an interactive terminal; plain path otherwise.
pub fn format_clickable_path(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|d| d.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let display = abs.display().to_string();
    if !std::io::stdout().is_terminal() {
        return display;
    }
    let normalized = display.replace('\\', "/");
    let uri = if normalized.starts_with('/') {
        format!("file://{normalized}")
    } else {
        format!("file:///{normalized}")
    };
    format!("\x1b]8;;{uri}\x1b\\\x1b[34;4m{display}\x1b[0m\x1b]8;;\x1b\\")
}

/// The board's dataset key: registered names as-is; a `--path` dataset (a
/// folder path) collapses to its final component so every board lives in one
/// predictable place.
pub fn dataset_key(dataset: &str) -> String {
    if dataset.contains('/') || dataset.contains('\\') {
        std::path::Path::new(dataset)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "dataset".to_string())
    } else {
        dataset.to_string()
    }
}

/// The board timestamp: YYYYMMDD-HHMMSS (the templates' shape), UTC.
fn board_timestamp() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hh, mm, ss) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}")
}

fn f(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.*}", decimals, x),
        _ => "n/a".to_string(),
    }
}

fn g(v: serde_json::Value, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}

fn gi(v: serde_json::Value, key: &str) -> Option<u64> {
    v.get(key).and_then(|x| x.as_u64())
}

/// Write the three profile boards for a completed run. Returns the board dir.
pub fn write_boards(summary: &RunSummary) -> Result<PathBuf, String> {
    let dir = user_results_root()?.join(dataset_key(&summary.dataset));
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let ts = board_timestamp();

    let search = summary
        .search
        .as_ref()
        .ok_or("no search results to board")?;
    let recall = summary.recall.as_ref();
    let measured = recall.map(|r| r.measured).unwrap_or(false);
    let r1 = recall.filter(|_| measured).map(|r| r.recall1);
    let r10 = recall.filter(|_| measured).map(|r| r.recall10);
    let r100 = recall.filter(|_| measured).map(|r| r.recall100);

    let workers = search
        .get("workers_meta")
        .and_then(|w| w.get("workers_actual"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let protocol = search
        .get("protocol")
        .and_then(|v| v.as_str())
        .unwrap_or("burst")
        .to_string();
    let burst_passes = gi(search.clone(), "burst_passes").unwrap_or(1);
    let settle_ms = gi(search.clone(), "settle_ms").unwrap_or(0);
    let query_cap = gi(search.clone(), "query_cap").unwrap_or(0);
    let protocol_line = if protocol == "burst" {
        format!(
            "burst ({} queries x {} passes, {} ms settle gaps)",
            query_cap, burst_passes, settle_ms
        )
    } else {
        "sustained (the FULL query workload, one stream)".to_string()
    };
    let build_profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };

    let build = search.get("build_metrics").cloned().unwrap_or_default();
    let system = search.get("system_metrics").cloned().unwrap_or_default();

    // ---- Environment ----------------------------------------------------
    let env_md = format!(
        "# PROXICORD BENCHMARK PROFILE\nDataset: {}\nTimestamp: {}\n\n\
         ## Environment and Architecture\n\
         * Build Profile: {}\n\
         * Execution Pool: {} worker threads\n\
         * Measurement Protocol: {}\n\n",
        dataset_key(&summary.dataset),
        ts,
        build_profile,
        workers,
        protocol_line,
    );

    // ---- Indexing and Graph Construction Metrics ------------------------
    let idx_md = format!(
        "## Indexing and Graph Construction Metrics\n\
         * index_build_time_sec: {}\n\
         * vectors_processed_per_sec: {}\n\
         * kmeans_training_iterations: {}\n\
         * opq_rotation_time_sec: {}\n\
         * quantization_error_mse: {}\n\
         * total_centroids_created: {}\n\n",
        f(g(build.clone(), "index_build_time_sec"), 2),
        f(g(build.clone(), "vectors_processed_per_sec"), 2),
        f(g(build.clone(), "kmeans_training_iterations"), 0),
        f(g(build.clone(), "opq_rotation_time_sec"), 2),
        f(g(build.clone(), "quantization_error_mse"), 4),
        f(g(build.clone(), "total_centroids_created"), 0),
    );

    // ---- System and Memory Resource Consumption --------------------------
    // Memory labels: legacy `*_mb` keys hold MiB values (documented as MiB);
    // canonical `*_mib` and `*_bytes` keys are printed alongside them.
    let sys_md = format!(
        "## System and Memory Resource Consumption\n\
         * rss_peak_mb (legacy, value in MiB): {}\n\
         * rss_peak_mib: {}\n\
         * rss_peak_bytes: {}\n\
         * rss_final_mb (legacy, value in MiB): {}\n\
         * rss_final_mib: {}\n\
         * rss_final_bytes: {}\n\
         * raw_dataset_bytes: {}\n\
         * resident_index_bytes: {}\n\
         * effective_compression_ratio: {}\n\
         * cpu_utilization_pct_peak: {}\n\n",
        f(g(system.clone(), "rss_peak_mb"), 2),
        f(g(system.clone(), "rss_peak_mib"), 2),
        f(g(system.clone(), "rss_peak_bytes"), 0),
        f(g(system.clone(), "rss_final_mb"), 2),
        f(g(system.clone(), "rss_final_mib"), 2),
        f(g(system.clone(), "rss_final_bytes"), 0),
        f(g(system.clone(), "raw_dataset_bytes"), 0),
        f(g(system.clone(), "resident_index_bytes"), 0),
        f(g(system.clone(), "effective_compression_ratio"), 2),
        f(g(system.clone(), "cpu_utilization_pct_peak"), 2),
    );

    // ---- Query Performance Telemetry (per-pass table + median row) -------
    let passes = search
        .get("passes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let mut table = String::from(
        "## Query Performance Telemetry\n\n\
         | Pass | QPS | p50 (us) | p95 (us) | p99 (us) | min (us) | max (us) \
         | Recall@1 | Recall@10 | Recall@100 |\n\
         | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n",
    );
    for p in &passes {
        table.push_str(&format!(
            "| Pass {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            p.get("pass").and_then(|v| v.as_u64()).unwrap_or(0),
            f(g(p.clone(), "qps"), 0),
            f(g(p.clone(), "p50_us"), 0),
            f(g(p.clone(), "p95_us"), 0),
            f(g(p.clone(), "p99_us"), 0),
            f(g(p.clone(), "min_us"), 0),
            f(g(p.clone(), "max_us"), 0),
            f(r1, 4),
            f(r10, 4),
            f(r100, 4),
        ));
    }
    table.push_str(&format!(
        "| **MEDIAN** | **{}** | **{}** | **{}** | **{}** | **{}** | **{}** \
         | **{}** | **{}** | **{}** |\n\n",
        f(g(search.clone(), "qps"), 0),
        f(g(search.clone(), "p50_us"), 0),
        f(g(search.clone(), "p95_us"), 0),
        f(g(search.clone(), "p99_us"), 0),
        f(g(search.clone(), "min_us"), 0),
        f(g(search.clone(), "max_us"), 0),
        f(r1, 4),
        f(r10, 4),
        f(r100, 4),
    ));

    // ---- Search and Retrieval Latency Profiles (Median) -------------------
    let lat_md = format!(
        "## Search and Retrieval Latency Profiles (Median)\n\
         * throughput_qps: {}\n\
         * p50_latency_us: {}\n\
         * p95_latency_us: {}\n\
         * p99_latency_us: {}\n\
         * min_latency_us: {}\n\
         * max_latency_us: {}\n\
         * average_distance_kernel_time_us: {}\n\
         * average_routing_time_us: {}\n\
         * average_reranking_time_us: {}\n\
         * mean_visited_elements_per_query: {}\n",
        f(g(search.clone(), "qps"), 0),
        f(g(search.clone(), "p50_us"), 0),
        f(g(search.clone(), "p95_us"), 0),
        f(g(search.clone(), "p99_us"), 0),
        f(g(search.clone(), "min_us"), 0),
        f(g(search.clone(), "max_us"), 0),
        f(g(search.clone(), "distance_kernel_us"), 0),
        f(g(search.clone(), "routing_us"), 0),
        f(g(search.clone(), "rerank_us"), 0),
        f(g(search.clone(), "visited_mean"), 0),
    );

    let md = format!("{env_md}{idx_md}{sys_md}{table}{lat_md}");
    let md_path = dir.join("benchmark_result.md");
    std::fs::write(&md_path, &md).map_err(|e| format!("write {}: {e}", md_path.display()))?;

    // ---- JSON storage schema (the templates' exact nesting) ---------------
    let passes_json: Vec<serde_json::Value> = passes
        .iter()
        .map(|p| {
            serde_json::json!({
                "pass_id": p.get("pass").and_then(|v| v.as_u64()).unwrap_or(0),
                "throughput_qps": g(p.clone(), "qps"),
                "p50_latency_us": g(p.clone(), "p50_us"),
                "p95_latency_us": g(p.clone(), "p95_us"),
                "p99_latency_us": g(p.clone(), "p99_us"),
                "min_latency_us": g(p.clone(), "min_us"),
                "max_latency_us": g(p.clone(), "max_us"),
                "recall_1": r1,
                "recall_10": r10,
                "recall_100": r100,
            })
        })
        .collect();
    let json = serde_json::json!({
        "engine": "proxicord",
        "schema_version": crate::pipeline::benchmark::stage10_results::ARTIFACT_SCHEMA_VERSION,
        "run_id": summary.run_dir.file_name().map(|n| n.to_string_lossy().into_owned()),
        "dataset": dataset_key(&summary.dataset),
        "timestamp": ts,
        "environment": {
            "workers": workers,
            "build_profile": build_profile,
            "protocol": protocol,
            "query_cap": query_cap,
            "passes": burst_passes,
            "settle_ms": settle_ms,
        },
        "indexing_and_graph_construction": build,
        "system_and_memory_resource_consumption": system,
        "search_and_retrieval_latency_profiles": {
            "passes": passes_json,
            "aggregated_median": {
                "throughput_qps": g(search.clone(), "qps"),
                "p50_latency_us": g(search.clone(), "p50_us"),
                "p95_latency_us": g(search.clone(), "p95_us"),
                "p99_latency_us": g(search.clone(), "p99_us"),
                "min_latency_us": g(search.clone(), "min_us"),
                "max_latency_us": g(search.clone(), "max_us"),
                "average_distance_kernel_time_us": g(search.clone(), "distance_kernel_us"),
                "average_routing_time_us": g(search.clone(), "routing_us"),
                "average_reranking_time_us": g(search.clone(), "rerank_us"),
                "mean_visited_elements_per_query": g(search.clone(), "visited_mean"),
            },
        },
    });
    let json_path = dir.join("benchmark_result.json");
    std::fs::write(
        &json_path,
        serde_json::to_string_pretty(&json).map_err(|e| format!("serialize: {e}"))?,
    )
    .map_err(|e| format!("write {}: {e}", json_path.display()))?;

    // ---- Flat log table (one row per pass; build/system cells repeat) -----
    let csv_header = "pass_id,index_build_time_sec,vectors_processed_per_sec,\
kmeans_training_iterations,opq_rotation_time_sec,quantization_error_mse,\
total_centroids_created,rss_peak_mb,rss_final_mb,raw_dataset_bytes,\
resident_index_bytes,effective_compression_ratio,cpu_utilization_pct_peak,\
throughput_qps,p50_latency_us,p95_latency_us,p99_latency_us,min_latency_us,\
max_latency_us,average_distance_kernel_time_us,average_routing_time_us,\
average_reranking_time_us,mean_visited_elements_per_query,recall_1,recall_10,recall_100";
    let mut csv = String::from(csv_header);
    csv.push('\n');
    for p in &passes {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            p.get("pass").and_then(|v| v.as_u64()).unwrap_or(0),
            f(g(build.clone(), "index_build_time_sec"), 2),
            f(g(build.clone(), "vectors_processed_per_sec"), 2),
            f(g(build.clone(), "kmeans_training_iterations"), 0),
            f(g(build.clone(), "opq_rotation_time_sec"), 2),
            f(g(build.clone(), "quantization_error_mse"), 4),
            f(g(build.clone(), "total_centroids_created"), 0),
            f(g(system.clone(), "rss_peak_mb"), 2),
            f(g(system.clone(), "rss_final_mb"), 2),
            f(g(system.clone(), "raw_dataset_bytes"), 0),
            f(g(system.clone(), "resident_index_bytes"), 0),
            f(g(system.clone(), "effective_compression_ratio"), 2),
            f(g(system.clone(), "cpu_utilization_pct_peak"), 2),
            f(g(p.clone(), "qps"), 0),
            f(g(p.clone(), "p50_us"), 0),
            f(g(p.clone(), "p95_us"), 0),
            f(g(p.clone(), "p99_us"), 0),
            f(g(p.clone(), "min_us"), 0),
            f(g(p.clone(), "max_us"), 0),
            f(g(search.clone(), "distance_kernel_us"), 0),
            f(g(search.clone(), "routing_us"), 0),
            f(g(search.clone(), "rerank_us"), 0),
            f(g(search.clone(), "visited_mean"), 0),
            f(r1, 4),
            f(r10, 4),
            f(r100, 4),
        ));
    }
    let csv_path = dir.join("benchmark_result.csv");
    std::fs::write(&csv_path, &csv).map_err(|e| format!("write {}: {e}", csv_path.display()))?;

    Ok(dir)
}

/// The end-of-run CLI console profile (the owner's template): the same
/// measurements the boards carry, printed to the terminal, with the artifact
/// paths RESOLVED (the real user profile shown, never a literal %USERPROFILE%).
pub fn print_console_profile(summary: &RunSummary) {
    let Some(search) = summary.search.as_ref() else {
        return;
    };
    let recall = summary.recall.as_ref();
    let measured = recall.map(|r| r.measured).unwrap_or(false);
    let r1 = recall.filter(|_| measured).map(|r| r.recall1);
    let r10 = recall.filter(|_| measured).map(|r| r.recall10);
    let r100 = recall.filter(|_| measured).map(|r| r.recall100);

    let workers = search
        .get("workers_meta")
        .and_then(|w| w.get("workers_actual"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let protocol = search
        .get("protocol")
        .and_then(|v| v.as_str())
        .unwrap_or("burst")
        .to_string();
    let burst_passes = gi(search.clone(), "burst_passes").unwrap_or(1);
    let settle_ms = gi(search.clone(), "settle_ms").unwrap_or(0);
    let query_cap = gi(search.clone(), "query_cap").unwrap_or(0);
    let protocol_line = if protocol == "burst" {
        format!(
            "burst ({} queries x {} passes, {} ms settle gaps)",
            query_cap, burst_passes, settle_ms
        )
    } else {
        "sustained (the FULL query workload, one stream)".to_string()
    };
    let build_profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    let build = search.get("build_metrics").cloned().unwrap_or_default();
    let system = search.get("system_metrics").cloned().unwrap_or_default();
    let passes = search
        .get("passes")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    // The artifact paths, RESOLVED as clickable terminal links when TTY.
    let (dir_link, md_link, json_link, csv_link) = match user_results_root() {
        Ok(root) => {
            let dir = root.join(dataset_key(&summary.dataset));
            (
                format_clickable_path(&dir),
                format_clickable_path(&dir.join("benchmark_result.md")),
                format_clickable_path(&dir.join("benchmark_result.json")),
                format_clickable_path(&dir.join("benchmark_result.csv")),
            )
        }
        Err(e) => (
            format!("<unavailable: {e}>"),
            "<unavailable>".into(),
            "<unavailable>".into(),
            "<unavailable>".into(),
        ),
    };

    println!("PROXICORD ENGINE BENCHMARK PROFILE");
    println!("Dataset               {}", dataset_key(&summary.dataset));
    println!("Timestamp             {}", board_timestamp());
    println!("Build Profile         {}", build_profile);
    println!("Worker Threads        {}", workers);
    println!("Measurement Protocol  {}", protocol_line);
    println!();
    println!("INDEXING & GRAPH CONSTRUCTION METRICS");
    println!(
        "index_build_time_sec          {}",
        f(g(build.clone(), "index_build_time_sec"), 2)
    );
    println!(
        "vectors_processed_per_sec     {}",
        f(g(build.clone(), "vectors_processed_per_sec"), 2)
    );
    println!(
        "kmeans_training_iterations    {}",
        f(g(build.clone(), "kmeans_training_iterations"), 0)
    );
    println!(
        "opq_rotation_time_sec         {}",
        f(g(build.clone(), "opq_rotation_time_sec"), 2)
    );
    println!(
        "quantization_error_mse        {}",
        f(g(build.clone(), "quantization_error_mse"), 4)
    );
    println!(
        "total_centroids_created       {}",
        f(g(build.clone(), "total_centroids_created"), 0)
    );
    println!();
    println!("SYSTEM & MEMORY RESOURCE CONSUMPTION");
    println!(
        "rss_peak_mb (legacy, MiB)     {}",
        f(g(system.clone(), "rss_peak_mb"), 2)
    );
    println!(
        "rss_peak_mib                  {}",
        f(g(system.clone(), "rss_peak_mib"), 2)
    );
    println!(
        "rss_peak_bytes                {}",
        f(g(system.clone(), "rss_peak_bytes"), 0)
    );
    println!(
        "rss_final_mb (legacy, MiB)    {}",
        f(g(system.clone(), "rss_final_mb"), 2)
    );
    println!(
        "rss_final_mib                 {}",
        f(g(system.clone(), "rss_final_mib"), 2)
    );
    println!(
        "rss_final_bytes               {}",
        f(g(system.clone(), "rss_final_bytes"), 0)
    );
    println!(
        "raw_dataset_bytes             {}",
        f(g(system.clone(), "raw_dataset_bytes"), 0)
    );
    println!(
        "resident_index_bytes          {}",
        f(g(system.clone(), "resident_index_bytes"), 0)
    );
    println!(
        "effective_compression_ratio   {}",
        f(g(system.clone(), "effective_compression_ratio"), 2)
    );
    println!(
        "cpu_utilization_pct_peak      {}",
        f(g(system.clone(), "cpu_utilization_pct_peak"), 2)
    );
    println!();
    println!("QUERY TELEMETRY ITERATIONS");
    for p in &passes {
        println!(
            "Pass {}  {} qps  p50 {} us  p99 {} us  recall@1 {}",
            p.get("pass").and_then(|v| v.as_u64()).unwrap_or(0),
            f(g(p.clone(), "qps"), 0),
            f(g(p.clone(), "p50_us"), 0),
            f(g(p.clone(), "p99_us"), 0),
            f(r1, 4),
        );
    }
    println!();
    println!("SEARCH & RETRIEVAL LATENCY PROFILES (MEDIAN)");
    println!(
        "throughput_qps                {}",
        f(g(search.clone(), "qps"), 0)
    );
    println!(
        "p50_latency_us                {}",
        f(g(search.clone(), "p50_us"), 0)
    );
    println!(
        "p95_latency_us                {}",
        f(g(search.clone(), "p95_us"), 0)
    );
    println!(
        "p99_latency_us                {}",
        f(g(search.clone(), "p99_us"), 0)
    );
    println!(
        "min_latency_us                {}",
        f(g(search.clone(), "min_us"), 0)
    );
    println!(
        "max_latency_us                {}",
        f(g(search.clone(), "max_us"), 0)
    );
    // The unit rides the value so an unmeasured split reads "n/a", never
    // "n/a us".
    let us = |v: Option<f64>| match v {
        Some(x) if x.is_finite() => format!("{} us", x as u64),
        _ => "n/a".to_string(),
    };
    println!(
        "average_distance_kernel_time  {}",
        us(g(search.clone(), "distance_kernel_us"))
    );
    println!(
        "average_routing_time_us       {}",
        us(g(search.clone(), "routing_us"))
    );
    println!(
        "average_reranking_time_us     {}",
        us(g(search.clone(), "rerank_us"))
    );
    println!(
        "mean_visited_elements_query   {}",
        f(g(search.clone(), "visited_mean"), 0)
    );
    println!("recall@1                      {}", f(r1, 4));
    println!("recall@10                     {}", f(r10, 4));
    println!("recall@100                    {}", f(r100, 4));
    println!();
    println!("OUTPUT ARTIFACTS");
    println!("Results Directory             {}", dir_link);
    println!("Markdown Summary              {}", md_link);
    println!("JSON Payload                  {}", json_link);
    println!("CSV Table Log                 {}", csv_link);
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn board_summary(dataset: &str) -> RunSummary {
        let _ = dataset;
        RunSummary {
            run_dir: PathBuf::from("C:/audit/proxicord-results/20261129-000000"),
            dataset: "dbpedia-openai".into(),
            status: crate::pipeline::benchmark::event::RunStatus::Succeeded,
            stages: vec![],
            inspection: None,
            plan: None,
            build_ms: Some(781_200.0),
            search: Some(json!({
                "protocol": "burst",
                "burst_passes": 3,
                "settle_ms": 2000,
                "query_cap": 1000,
                "passes": [
                    {"pass": 1, "queries": 1000, "qps": 3534.0, "p50_us": 3712u64, "p95_us": 5295u64, "p99_us": 6257u64, "min_us": 710u64, "max_us": 10265u64, "rss_mb": 486.9},
                    {"pass": 2, "queries": 1000, "qps": 3683.0, "p50_us": 3614u64, "p95_us": 5094u64, "p99_us": 5902u64, "min_us": 685u64, "max_us": 9841u64, "rss_mb": 487.1},
                    {"pass": 3, "queries": 1000, "qps": 3580.0, "p50_us": 3586u64, "p95_us": 5155u64, "p99_us": 6327u64, "min_us": 730u64, "max_us": 11402u64, "rss_mb": 487.0},
                ],
                "qps": 3580.0,
                "p50_us": 3614u64,
                "p95_us": 5155u64,
                "p99_us": 6257u64,
                "min_us": 710u64,
                "max_us": 10265u64,
                "distance_kernel_us": 2180.0,
                "routing_us": 412.0,
                "rerank_us": 1022.0,
                "visited_mean": 1143.0,
                "rss_mb": 487.0,
                "ann_mb": 40.4,
                "rerank_store_mb": 122.1,
                "queries_processed": 1000u64,
                "workers_meta": {"workers_actual": 14u64},
                "build_metrics": {
                    "index_build_time_sec": 781.2,
                    "vectors_processed_per_sec": 146.42,
                    "kmeans_training_iterations": 12u64,
                    "opq_rotation_time_sec": 42.31,
                    "quantization_error_mse": 0.0412,
                    "total_centroids_created": 1024u64,
                },
                "system_metrics": {
                    "rss_peak_mb": 486.9,
                    "rss_final_mb": 455.5,
                    "rss_peak_mib": 486.9,
                    "rss_peak_bytes": 510_546_739u64,
                    "rss_final_mib": 455.5,
                    "rss_final_bytes": 477_626_368u64,
                    "raw_dataset_bytes": 351400000u64,
                    "resident_index_bytes": 375500000u64,
                    "effective_compression_ratio": 0.93,
                    "cpu_utilization_pct_peak": 98.4,
                },
            })),
            recall: Some(crate::pipeline::benchmark::RecallEval {
                measured: true,
                recall1: 0.995,
                recall10: 0.9957,
                recall20: 0.995,
                recall50: 0.994,
                recall100: 0.992,
                methodology: "exact GT top-k".into(),
                gt_path: None,
            }),
            verification: None,
            warnings: vec![],
            elapsed_secs: 900.0,
        }
    }

    fn temp_env_lock() -> std::sync::MutexGuard<'static, ()> {
        // The SHARED process-env lock (download/registry tests also mutate
        // USERPROFILE) — one lock serializes every env-sensitive test.
        crate::pipeline::benchmark::test_support::env_lock()
    }

    #[test]
    fn boards_render_the_owner_template_with_no_gates() {
        let _env = temp_env_lock();
        let home = crate::pipeline::benchmark::test_support::TempDir::new("px_results_home");
        let saved = std::env::var("L2_BENCH_RESULTS_DIR").ok();
        let target_results = home.dir.join("results");
        std::env::set_var("L2_BENCH_RESULTS_DIR", &target_results);
        let out = write_boards(&board_summary("dbpedia-openai"));
        match saved {
            Some(v) => std::env::set_var("L2_BENCH_RESULTS_DIR", v),
            None => std::env::remove_var("L2_BENCH_RESULTS_DIR"),
        }
        let dir = out.unwrap();
        // Relative/local location: <results_root>/<dataset>/
        assert!(
            dir.to_string_lossy().contains("results")
                && dir.to_string_lossy().contains("dbpedia-openai"),
            "{dir:?}"
        );
        let md = std::fs::read_to_string(dir.join("benchmark_result.md")).unwrap();
        // The template's sections, in order.
        assert!(md.starts_with("# PROXICORD BENCHMARK PROFILE"), "{md}");
        for section in [
            "## Environment and Architecture",
            "## Indexing and Graph Construction Metrics",
            "## System and Memory Resource Consumption",
            "## Query Performance Telemetry",
            "## Search and Retrieval Latency Profiles (Median)",
        ] {
            assert!(md.contains(section), "missing `{section}` in:\n{md}");
        }
        // Every metric of the owner's list is present.
        for metric in [
            "index_build_time_sec",
            "vectors_processed_per_sec",
            "kmeans_training_iterations",
            "opq_rotation_time_sec",
            "quantization_error_mse",
            "total_centroids_created",
            "rss_peak_mb",
            "rss_final_mb",
            "raw_dataset_bytes",
            "resident_index_bytes",
            "effective_compression_ratio",
            "cpu_utilization_pct_peak",
            "throughput_qps",
            "average_distance_kernel_time_us",
            "average_routing_time_us",
            "average_reranking_time_us",
            "mean_visited_elements_per_query",
        ] {
            assert!(md.contains(metric), "missing `{metric}`");
        }
        // NO GATES: no verdict columns, no certified/target language.
        assert!(!md.contains("Gate"), "{md}");
        assert!(!md.contains("PASS"), "{md}");
        assert!(!md.contains("FAIL"), "{md}");
        assert!(!md.contains("certified"), "{md}");
        assert!(!md.contains("target"), "{md}");
        // The median row is the true across-pass median (RA-001 cells).
        assert!(
            md.contains("| **MEDIAN** | **3580** | **3614** | **5155** | **6257**"),
            "{md}"
        );

        let json: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("benchmark_result.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(json["engine"], "proxicord");
        assert_eq!(
            json["schema_version"],
            crate::pipeline::benchmark::stage10_results::ARTIFACT_SCHEMA_VERSION
        );
        assert_eq!(
            json["system_and_memory_resource_consumption"]["rss_final_bytes"],
            477_626_368u64
        );
        assert_eq!(
            json["system_and_memory_resource_consumption"]["rss_peak_mib"],
            486.9
        );
        assert_eq!(json["dataset"], "dbpedia-openai");
        assert!(json["timestamp"].as_str().unwrap().len() == 15); // YYYYMMDD-HHMMSS
        assert_eq!(json["environment"]["workers"], 14);
        assert_eq!(json["environment"]["protocol"], "burst");
        assert_eq!(json["environment"]["passes"], 3);
        assert!(json["indexing_and_graph_construction"]["index_build_time_sec"].is_number());
        assert!(json["system_and_memory_resource_consumption"]["rss_peak_mb"].is_number());
        assert_eq!(
            json["search_and_retrieval_latency_profiles"]["passes"]
                .as_array()
                .unwrap()
                .len(),
            3
        );
        assert_eq!(
            json["search_and_retrieval_latency_profiles"]["aggregated_median"]["throughput_qps"],
            3580.0
        );
        // No gate fields anywhere in the JSON.
        assert!(json.get("gates").is_none());
        assert!(json.get("gates_all_pass").is_none());

        let csv = std::fs::read_to_string(dir.join("benchmark_result.csv")).unwrap();
        // One row per pass, the flat template header, no median/cv rows.
        let header = csv.lines().next().unwrap();
        assert!(
            header.starts_with("pass_id,index_build_time_sec"),
            "{header}"
        );
        assert!(header.contains("recall_100"));
        assert_eq!(
            csv.lines().count() - 1,
            3,
            "one row per pass, nothing else:\n{csv}"
        );
        assert!(!csv.contains("median"));
        assert!(!csv.contains("cv_pct"));
    }

    #[test]
    fn a_path_dataset_collapses_to_its_final_component() {
        assert_eq!(dataset_key("deep1m"), "deep1m");
        assert_eq!(dataset_key("C:/proxicord/probe/tinyds"), "tinyds");
        assert_eq!(dataset_key("/home/user/datasets/myset"), "myset");
    }
}
