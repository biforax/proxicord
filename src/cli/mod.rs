//! Proxicord command-line interface — THE FROZEN PUBLIC SURFACE.
//!
//! ```text
//! proxicord                    help
//! proxicord -h/--help          help
//! proxicord -v/--version       version + build identity
//! proxicord --benchmark        launch the benchmark pipeline (10 stages)
//! proxicord --benchmark --sift|--deep
//!                              named dataset shortcuts (calibrated behavior)
//! proxicord --benchmark --path "C:/route/to/dataset folder"
//!                              benchmark ANY folder the user points at
//! proxicord --stats [--json]   actual vector/index statistics
//! proxicord --search "query" [--top-k N]
//!                              semantic vector search (text -> embedding ->
//!                              dense search through RC)
//! proxicord --search-vector "0.1,0.2,..." [--top-k N]
//!                              search with a pre-computed embedding
//! ```
//!
//! NOTHING else is public. The former `verify`/`inspect`/`datasets`/`build`/
//! `calibrate`/`load`/`bench` commands are now INTERNAL pipeline operations:
//! the benchmark pipeline (src/pipeline/benchmark/) performs them through RC
//! inside its 10 stages, the terminal subscriber exposes progress/results,
//! and the certification harness (scripts/pitch_deep1m.py) stays the cert tool.
//!
//! Dataset selection for --benchmark, most explicit first: a shortcut flag
//! (--sift/--deep -> the calibrated name), then
//! --path (an arbitrary folder; roles from record content, auto-scaled point,
//! fresh build), then env (L2_BENCH_DATASET, default `dbpedia-openai` — the
//! flagship hybrid bed). The public surface is frozen: no --dataset flag, no
//! build/export/convert/runtime/doctor.

pub mod embed;
// The user-facing boards consume the benchmark pipeline's RunSummary —
// compiled only in default builds, exactly like the dispatch that feeds them.
#[cfg(feature = "benchmark-pipeline")]
pub mod results;

use crate::engines::config::L2Config;
use std::path::PathBuf;

/// The registered benchmark datasets — the engine's calibrated-defaults rows
/// (the single source of truth, never duplicated here).
const REGISTERED_DATASETS: [&str; 7] = [
    "deep1m",
    "sift1m",
    "dbpedia-openai",
    "gist1m",
    "glove-norm",
    "deep1b",
    "glove-1m",
];

/// The benchmark dataset shortcuts: `--benchmark --<flag>` runs the named
/// calibrated dataset with the full certified behavior the pipeline already
/// has for it (certified operating point auto-applied; F11 certified-artifact
/// resolution — e.g. sift1m resolves to `sift1m_spill2.index`). The dataset
/// names are the engine's registered rows. OWNER DECISION (2026-11-20): the
/// named surface is exactly sift + deep — every OTHER dataset (gist, dbpedia,
/// glove, anything on disk) comes through `--path <folder>`, which discovers
/// vecs files by content and auto-scales the operating point.
const BENCH_SHORTCUTS: [(&str, &str); 2] = [("--sift", "sift1m"), ("--dbpedia", "dbpedia-openai")];

/// The removed-shortcut pointers (the named surface shrank to --sift +
/// --dbpedia — the owner's decision: deep1m's certified staging is not
/// identifiable on live mirrors, so its named-tail board could not pass the
/// 0.99 gates; every other dataset still comes through --path).
const REMOVED_SHORTCUTS: [(&str, &str); 1] = [(
    "--deep",
    "deep1m's certified staging is not identifiable on live mirrors — run it via      --path C:/proxicord/datasets/deep1m; the certified table returns automatically      if the original staging resurfaces",
)];

pub fn run(args: Vec<String>) {
    // Self-diagnosis (the owner's live-run finding): a dev-profile binary
    // (cargo run without --release) benchmarks ~3x slower than the certified
    // release boards — recall is unaffected (profile-independent), but every
    // speed cell is. Say so loudly the moment the CLI starts.
    if cfg!(debug_assertions) {
        eprintln!(
            "[proxicord] WARNING: DEV-profile build — speed cells will be ~3x below the \
             certified boards (recall is unaffected). For certified numbers: \
             cargo install --path . --locked, or cargo run --release."
        );
    }
    let code = run_captured(args);
    if code != 0 {
        std::process::exit(code);
    }
}

/// The library-callable core of [`run`]: identical observable behavior, but
/// instead of terminating the process it RETURNS the exit code (0 success,
/// 1 named usage/command error, 130 cancelled). The binary keeps its exact
/// contract (`run` exits with the returned code); the C ABI
/// (`proxicord_cli_run`, src/ffi.rs) hands the code to the embedder instead.
pub fn run_captured(args: Vec<String>) -> i32 {
    // Ctrl+C routes into the engine's cooperative cancellation token.
    crate::events::install_ctrlc_handler();

    if args.is_empty() {
        print_help();
        return 0;
    }
    let Some(p) = ProductFlags::parse(&args) else {
        print_help();
        return 1;
    };
    run_product(p)
}

// ---------------------------------------------------------------------------
// Help (the frozen surface — this text IS the contract)
// ---------------------------------------------------------------------------

fn print_help() {
    println!(
        r#"   PROXICORD
   CPU-first vector search — IVF-PQ8 + OPQ + F16, certified kernels

USAGE
   proxicord [OPTIONS]

COMMANDS

   --benchmark                  Launch the benchmark pipeline (10 stages:
                                discovery -> inspection -> validation ->
                                preparation -> planning -> construction ->
                                search evaluation -> recall evaluation ->
                                verification -> results). Results land in
                                results/<dataset>/ (audit logs in audit_dir/)
   --sift | --dbpedia           Dataset shortcuts for --benchmark: run the
                                named calibrated dataset (sift1m,
                                dbpedia-openai) with its certified operating
                                point and certified artifact resolution. On
                                a fresh machine the dataset is DOWNLOADED
                                first (a fixed mirror ladder, byte counts +
                                checksums disclosed). One dataset per run:
                                two shortcuts, or a shortcut with --path,
                                is a named parse error
   --path <FOLDER>              Benchmark ANY folder the user points at:
                                stage 02 assigns base/query/GT roles from
                                record CONTENT (misleading file names cannot
                                fool it), stage 05 auto-scales the operating
                                point from the discovered shape, stage 06
                                builds FRESH (no certified artifact can exist
                                for an arbitrary folder). The folder must
                                exist, be a directory and be non-empty —
                                named errors before any stage runs
   --stats                      Vector / index statistics for the registered
                                benchmark datasets
   --search <QUERY>             Semantic search: embed the text, search the
                                dense index through the engine
   --search-vector <V1,V2,...>  Search with a pre-computed embedding
                                (no embedding provider, no network)

OPTIONS

   -h, --help        Show help
   -v, --version     Show version + build identity
   --top-k <N>       Number of search results (default 10)
   --json            Machine-readable output
   --no-download     Refuse instead of auto-downloading a missing benchmark
                     dataset (--sift/--deep only; --path never downloads)
   --protocol <MODE> burst (default for --sift/--deep: 1,000 queries x 3
                     passes + settle — the certified measurement shape) or
                     sustained (the FULL query set, one stream — the harder
                     sustained-throughput metric under clock clamp; the
                     historical behavior). L2_BENCH_PROTOCOL also sets it

BENCHMARK ENVIRONMENT (dataset selection fallback + caps; the public CLI is frozen)

   L2_BENCH_DATASET=<name|path> The fallback dataset when no shortcut / --path
                              is given: a name, or a direct folder / .fvecs
                              path (default: dbpedia-openai; registered:
                              deep1m sift1m gist1m glove-norm deep1b glove-1m)
                              A missing sift1m / deep1m NAME auto-downloads;
                              PROXICORD_NO_DOWNLOAD=1 disables that
   L2_BENCH_QUERIES=<n>       Query cap (subset runs are disclosed as such)
   L2_BENCH_WORKERS=<n>       Worker count override
   L2_BENCH_RESULTS_DIR=<p>   Results root (default ./results)
   L2_BENCH_REUSE_INDEX=1     Load the canonical certified artifact instead
                              of building fresh (disclosed in the manifest)
   L2_BENCH_DERIVE=0          Disable auto-derivation of missing query / GT
   L2_BENCH_DERIVE_QUERIES=<n> Derived query count (default 100)
   L2_BENCH_DERIVE_TOPK=<n>   Derived exact-GT depth (default 100)
   L2_BALANCED_NPROBE / L2_BALANCED_RERANK / L2_SUBDIM / L2_SPILL /
   L2_RESIDUAL                Operating-point overrides (named in the run's
                              manifest; the calibrated point is the base)

SEARCH ENVIRONMENT

   OPENAI_API_KEY             Required for --search text queries: the
                              dbpedia-openai corpus is OpenAI text-embedding
                              1536-d and the query must share that space
                              (text-embedding-3-small by default)
   L2_EMBED_MODEL=<model>     Embedding model override
   L2_SEARCH_INDEX=<path>     Index artifact override (default: the flagship's
                              calibrated artifact)

EXAMPLES

   proxicord
   proxicord --benchmark
   proxicord --benchmark --sift
   proxicord --benchmark --path "C:/route/to/dataset folder"
   proxicord --stats --json
   proxicord --search "What is vector search?" --top-k 10
   proxicord --search-vector "0.1,-2,3.5" --top-k 5"#
    );
}

// ---------------------------------------------------------------------------
// Product flags (the frozen parse)
// ---------------------------------------------------------------------------

/// Record a dataset shortcut, refusing a second one (two shortcuts together,
/// or a shortcut next to --path, is a NAMED parse error — one dataset per
/// benchmark run).
fn set_dataset_shortcut(
    p: &mut ProductFlags,
    flag: &'static str,
    name: &'static str,
) -> Option<()> {
    if let Some((prev_flag, prev_name)) = p.dataset {
        eprintln!(
            "error: {flag} conflicts with {prev_flag} ('{name}' vs '{prev_name}') — \
             one dataset per benchmark run; drop one of the two flags"
        );
        return None;
    }
    if p.path.is_some() {
        eprintln!(
            "error: {flag} cannot be combined with --path — a shortcut selects a \
             registered dataset, --path points at an arbitrary folder"
        );
        return None;
    }
    p.dataset = Some((flag, name));
    Some(())
}

#[derive(Debug, Default)]
struct ProductFlags {
    help: bool,
    version: bool,
    benchmark: bool,
    stats: bool,
    search: Option<String>,
    search_vector: Option<String>,
    /// A dataset shortcut tail: (the flag as typed, the calibrated dataset it
    /// maps to). Both are kept so a conflict error can NAME both flags.
    dataset: Option<(&'static str, &'static str)>,
    /// The raw --path value; validated at dispatch (before any stage runs).
    path: Option<String>,
    /// Opt out of the dataset auto-download (the --sift/--deep tails install
    /// their corpus when datasets/<name>/ is missing; this refuses instead).
    no_download: bool,
    /// The measurement protocol override: `--protocol sustained` runs the
    /// full-set stream even for the named shortcuts; `burst` is the certified
    /// shape. None = the dispatch default (burst for shortcuts, sustained
    /// otherwise).
    protocol: Option<&'static str>,
    top_k: usize,
    json: bool,
}

impl ProductFlags {
    fn parse(args: &[String]) -> Option<ProductFlags> {
        // The frozen surface: EVERY token must be a known flag or a flag's
        // value. ONE exception, deliberate (the owner's live workflow):
        // `cargo run proxicord --benchmark --deep` passes the binary's own
        // name through as the first token — cargo consumes `--`-less tokens
        // it does not recognize as its own flags. A leading token that is
        // EXACTLY the binary name (proxicord / proxicord.exe) is that echo,
        // and is tolerated; any other positional is a NAMED refusal.
        let args = match args.first() {
            Some(first) if first == "proxicord" || first == "proxicord.exe" => &args[1..],
            _ => args,
        };
        let mut p = ProductFlags {
            top_k: 10,
            ..Default::default()
        };
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "-h" | "--help" => p.help = true,
                "-v" | "--version" => p.version = true,
                "--benchmark" => p.benchmark = true,
                "--sift" | "--dbpedia" => {
                    let (flag, name) = *BENCH_SHORTCUTS
                        .iter()
                        .find(|(f, _)| *f == args[i].as_str())
                        .unwrap();
                    set_dataset_shortcut(&mut p, flag, name)?;
                }
                "--deep" => {
                    let (_, why) = REMOVED_SHORTCUTS[0];
                    eprintln!("error: --deep was removed from the named bench surface — {why}");
                    return None;
                }
                "--path" => match args.get(i + 1) {
                    Some(v) if !v.starts_with('-') => {
                        if p.dataset.is_some() {
                            eprintln!(
                                "error: --path cannot be combined with {} — a shortcut selects \
                                 a registered dataset, --path points at an arbitrary folder",
                                p.dataset.unwrap().0
                            );
                            return None;
                        }
                        if p.path.is_some() {
                            eprintln!(
                                "error: --path given twice ('{}' vs '{}') — one dataset \
                                 per benchmark run; drop one of the two flags",
                                p.path.as_deref().unwrap_or(""),
                                v
                            );
                            return None;
                        }
                        p.path = Some(strip_surrounding_quotes(v).to_string());
                        i += 1;
                    }
                    _ => {
                        eprintln!("--path needs a dataset folder path");
                        return None;
                    }
                },
                "--stats" => p.stats = true,
                "--no-download" => p.no_download = true,
                "--protocol" => match args.get(i + 1).map(|v| v.as_str()) {
                    Some("burst") | Some("sustained") => {
                        p.protocol = Some(if args[i + 1] == "burst" {
                            "burst"
                        } else {
                            "sustained"
                        });
                        i += 1;
                    }
                    Some(other) => {
                        eprintln!("error: --protocol {other} — the protocol is burst or sustained");
                        return None;
                    }
                    None => {
                        eprintln!("--protocol needs a mode (burst|sustained)");
                        return None;
                    }
                },
                "--search" => match args.get(i + 1) {
                    Some(v) if !v.starts_with('-') => {
                        p.search = Some(v.clone());
                        i += 1;
                    }
                    _ => {
                        eprintln!("--search needs a query string");
                        return None;
                    }
                },
                "--search-vector" => match args.get(i + 1) {
                    Some(v) if !v.starts_with('-') => {
                        p.search_vector = Some(v.clone());
                        i += 1;
                    }
                    _ => {
                        eprintln!("--search-vector needs comma-separated numbers");
                        return None;
                    }
                },
                "--top-k" => {
                    let v = args
                        .get(i + 1)
                        .and_then(|v| v.parse::<usize>().ok())
                        .filter(|&n| n >= 1);
                    match v {
                        Some(n) => {
                            p.top_k = n;
                            i += 1;
                        }
                        None => {
                            eprintln!("--top-k needs a positive integer");
                            return None;
                        }
                    }
                }
                "--json" => p.json = true,
                // The named bench surface is exactly --sift and --deep (owner
                // decision, 2026-11-20); every OTHER dataset comes through
                // --path. The removed shortcuts get a pointer, not a shrug.
                "--gist" | "--glove" => {
                    eprintln!(
                        "error: {} was removed from the named bench surface — only --sift \
                         and --deep are named. Bring any dataset (gist1m, dbpedia-openai, \
                         glove-norm, or your own) with --path <dataset folder>; the engine \
                         discovers the vecs files by content and auto-scales the point.",
                        args[i].as_str()
                    );
                    return None;
                }
                // The frozen surface: everything else is unknown. The former
                // lifecycle/verification subcommands are internal pipeline
                // operations now — they are NOT aliases here.
                other => {
                    eprintln!("unknown argument: {other}");
                    return None;
                }
            }
            i += 1;
        }
        Some(p)
    }
}

/// Print a named command error exactly as the process-exiting `exit_with`
/// always did (json error object or stderr line) and RETURN the exit code
/// (130 cancelled / 1 error) instead of exiting: the binary path exits with
/// it (`run`), the library path returns it (`proxicord_cli_run`).
fn exit_code(e: String) -> i32 {
    if crate::render::is_json() {
        let _ = crate::render::json_out(&serde_json::json!({ "error": e }));
    } else {
        eprintln!("error: {e}");
    }
    let cancelled = e.to_lowercase().contains("cancel");
    if cancelled {
        130
    } else {
        1
    }
}

fn run_product(p: ProductFlags) -> i32 {
    crate::render::set_cli_mode(if p.json {
        crate::render::ResolvedMode::Json
    } else {
        crate::render::ResolvedMode::Plain
    });
    // Bare flag combos that imply nothing actionable show help.
    if p.help
        || (!p.benchmark
            && !p.stats
            && p.search.is_none()
            && p.search_vector.is_none()
            && !p.version
            && p.dataset.is_none()
            && p.path.is_none())
    {
        print_help();
        return 0;
    }
    if p.version {
        if let Err(e) = cmd_version() {
            return exit_code(e);
        }
        return 0;
    }
    if p.stats {
        if let Err(e) = cmd_stats(p.json) {
            return exit_code(e);
        }
        return 0;
    }
    if let Some(query) = p.search {
        if let Err(e) = cmd_search(&query, p.top_k, p.json) {
            return exit_code(e);
        }
        return 0;
    }
    if let Some(vec) = p.search_vector {
        if let Err(e) = cmd_search_vector(&vec, p.top_k, p.json) {
            return exit_code(e);
        }
        return 0;
    }
    // --benchmark, or either benchmark tail alone (the tails ARE benchmark
    // invocations: `proxicord --sift` == `proxicord --benchmark --sift`).
    if p.benchmark || p.dataset.is_some() || p.path.is_some() {
        if let Err(e) = cmd_benchmark(&p) {
            return exit_code(e);
        }
    }
    0
}

// ---------------------------------------------------------------------------
// -v / --version
// ---------------------------------------------------------------------------

fn cmd_version() -> Result<(), String> {
    let revision = option_env!("PROXICORD_BUILD_REV").unwrap_or("unknown");
    let target = format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH);
    let profile = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    };
    if crate::render::is_json() {
        crate::render::json_out(&serde_json::json!({
            "name": "proxicord",
            "version": env!("CARGO_PKG_VERSION"),
            "revision": revision,
            "target": target,
            "profile": profile,
        }))?;
    } else {
        println!("proxicord {}", env!("CARGO_PKG_VERSION"));
        println!("revision   {revision}");
        println!("target     {target}");
        println!("profile    {profile}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// --stats (registered datasets' actual vector/index statistics)
// ---------------------------------------------------------------------------

fn cmd_stats(json: bool) -> Result<(), String> {
    let cfg = L2Config::default();
    let mut datasets = Vec::new();

    for name in REGISTERED_DATASETS {
        datasets.push(dataset_stats(name));
    }

    // The live store (an initialized vector store, if any) — the same real
    // statistics the store report has always carried.
    let index_path = std::path::PathBuf::from(&cfg.storage.index_path);
    let store = if index_path.is_file() {
        use std::io::Read;
        let mut header = [0u8; 12];
        let (magic_ok, format_version) =
            match std::fs::File::open(&index_path).and_then(|mut f| f.read_exact(&mut header)) {
                Ok(()) => (
                    &header[0..8] == b"L2SPX001",
                    u32::from_le_bytes([header[8], header[9], header[10], header[11]]),
                ),
                Err(_) => (false, 0),
            };
        let mut engine = crate::api::ProxicordEngine::new(cfg.clone());
        match engine.load_index(Some(index_path.to_string_lossy().as_ref())) {
            Ok(()) => {
                let info = engine.index_info();
                serde_json::json!({
                    "status": "ok",
                    "index_path": index_path.display().to_string(),
                    "format_magic_valid": magic_ok,
                    "format_version": format_version,
                    "total_indexed": info.as_ref().map(|i| i.n),
                    "dimensions": info.as_ref().map(|i| i.dim),
                    "ann_bytes": info.as_ref().map(|i| i.ann_bytes),
                    "rerank_bytes": info.as_ref().map(|i| i.rerank_bytes),
                    "process_rss_mb": crate::utils::simd::resident_memory_mb(),
                })
            }
            Err(e) => serde_json::json!({
                "status": "corrupt_store",
                "index_path": index_path.display().to_string(),
                "error": e,
            }),
        }
    } else {
        serde_json::json!({
            "status": "no_initialized_store",
            "index_path": index_path.display().to_string(),
            "note": "no vector store has been created yet; --benchmark builds dataset indexes into the run dir",
        })
    };

    let available_ram_mb = crate::utils::simd::available_ram_mb();
    if json {
        crate::render::json_out(&serde_json::json!({
            "datasets": datasets,
            "store": store,
            "available_ram_mb": available_ram_mb,
        }))?;
    } else {
        println!("PROXICORD / VECTOR + INDEX STATISTICS");
        println!();
        println!("REGISTERED BENCHMARK DATASETS (the engine's calibrated table)");
        println!(
            "  {:<16} {:>10} {:>6}  {:<22} {:<42} {}",
            "dataset", "base", "dim", "calibrated point", "artifact", "artifact MB"
        );
        for d in &datasets {
            let (base_s, dim_s) = match (d.get("base"), d.get("dim")) {
                (Some(serde_json::Value::Number(n)), Some(serde_json::Value::Number(dim))) => {
                    (n.to_string(), dim.to_string())
                }
                _ => ("-".to_string(), "-".to_string()),
            };
            println!(
                "  {:<16} {:>10} {:>6}  {:<22} {:<42} {}",
                d.get("name").and_then(|v| v.as_str()).unwrap_or("?"),
                base_s,
                dim_s,
                d.get("calibrated_point")
                    .and_then(|v| v.as_str())
                    .unwrap_or("auto-scaled (not certified)"),
                d.get("artifact").and_then(|v| v.as_str()).unwrap_or("none"),
                d.get("artifact_mb")
                    .and_then(|v| v.as_f64())
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "-".into()),
            );
        }
        println!();
        println!("STORE");
        match store.get("status").and_then(|v| v.as_str()) {
            Some("ok") => {
                println!(
                    "  {:<24} {}",
                    "Index",
                    store
                        .get("index_path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("?")
                );
                println!(
                    "  {:<24} {} vectors x {} dims",
                    "Loaded",
                    store
                        .get("total_indexed")
                        .and_then(|v| v.as_u64())
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "?".into()),
                    store
                        .get("dimensions")
                        .and_then(|v| v.as_u64())
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "?".into()),
                );
                println!("  {:<24} verified on load (checksum)", "Integrity");
            }
            Some("corrupt_store") => {
                println!(
                    "  Integrity check FAILED: {}",
                    store.get("error").and_then(|v| v.as_str()).unwrap_or("?")
                );
            }
            _ => {
                println!(
                    "  No initialized vector store at {}.",
                    store
                        .get("index_path")
                        .and_then(|v| v.as_str())
                        .unwrap_or("?")
                );
            }
        }
        println!();
        println!("  {:<24} {available_ram_mb:.0} MB", "Available RAM");
    }
    Ok(())
}

/// One registered dataset's stats: shape (cheap header probe — no corpus
/// load), its calibrated point (the engine's own table), and the index
/// artifact on disk (the F11 identity candidates), all real or explicitly
/// absent.
fn dataset_stats(name: &str) -> serde_json::Value {
    let dir = crate::engines::benchmark::resolve_dataset_dir("datasets", name);
    let (base_f, _, _) = crate::engines::benchmark::dataset_files(name);
    let base_path = dir.join(&base_f);
    let shape = crate::engines::benchmark::fvecs_shape(&base_path);
    let cal = crate::engines::benchmark::calibrated_defaults(name);
    let point = cal.map(|c| {
        format!(
            "np{}/rr{}{}",
            c.balanced_nprobe,
            c.balanced_rerank,
            if c.spill >= 2 {
                format!(", spill{}", c.spill)
            } else if c.residual {
                ", residual".into()
            } else {
                String::new()
            }
        )
    });
    // Artifact: the calibrated identity candidates (or the generic pair for
    // uncalibrated names).
    let cands = match &cal {
        Some(c) => {
            crate::engines::benchmark::calibrated_index_candidates(name, c.spill, c.residual)
        }
        None => crate::engines::benchmark::calibrated_index_candidates(name, 1, false),
    };
    let mut artifact = None;
    let mut artifact_mb = None;
    for c in &cands {
        if let Ok(meta) = std::fs::metadata(c) {
            artifact = Some(c.clone());
            artifact_mb = Some(meta.len() as f64 / (1024.0 * 1024.0));
            break;
        }
    }
    let dir_mb = dir_size_mb(&dir);
    serde_json::json!({
        "name": name,
        "dir": dir.display().to_string(),
        "base_file": base_f,
        "base": shape.map(|(n, _)| n),
        "dim": shape.map(|(_, d)| d),
        "dir_mb": dir_mb,
        "calibrated_point": point,
        "artifact": artifact,
        "artifact_mb": artifact_mb,
        "certified": cal.is_some(),
    })
}

/// Bounded one-level directory size (no recursion).
fn dir_size_mb(dir: &std::path::Path) -> Option<f64> {
    let total: u64 = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum();
    Some(total as f64 / (1024.0 * 1024.0))
}

// ---------------------------------------------------------------------------
// --search / --search-vector (semantic search through RC)
// ---------------------------------------------------------------------------

fn cmd_search(query: &str, top_k: usize, json: bool) -> Result<(), String> {
    // The embedding dependency is disclosed, not hidden: text queries need
    // the corpus's own embedding family, or the search is meaningless.
    let vector = embed::embed_query(query)?;
    search_executed(vector, query, top_k, json, false)
}

fn cmd_search_vector(vec_spec: &str, top_k: usize, json: bool) -> Result<(), String> {
    let vector = embed::parse_search_vector(vec_spec)?;
    search_executed(vector, "", top_k, json, true)
}

fn search_executed(
    vector: Vec<f32>,
    query_text: &str,
    top_k: usize,
    json: bool,
    precomputed: bool,
) -> Result<(), String> {
    let (engine, dim) = embed::load_search_engine()?;
    if vector.len() != dim {
        return Err(format!(
            "query vector dim {} != index dim {} — the query must be embedded in the \
             index's own space ({})",
            vector.len(),
            dim,
            embed::dataset_model()
        ));
    }
    let result = engine.search(&vector, top_k)?;
    let docs = doc_lookup_table();

    if json {
        let hits: Vec<serde_json::Value> = result
            .hits
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": c.id,
                    "distance": c.distance,
                    "title": docs.as_ref().and_then(|d| d.get(c.id as usize)).map(|j| j["title"].clone()),
                    "text": docs.as_ref().and_then(|d| d.get(c.id as usize)).map(|j| j["text"].clone()),
                })
            })
            .collect();
        crate::render::json_out(&serde_json::json!({
                "query": if precomputed { serde_json::Value::Null } else { serde_json::json!(query_text) },
            "embedding": if precomputed { "pre-computed (--search-vector)".to_string() } else { "provider (OPENAI_API_KEY)".to_string() },
            "top_k": top_k,
            "hits": hits,
        }))?;
        return Ok(());
    }

    println!("PROXICORD / SEARCH");
    if !precomputed {
        println!("  query: {query_text}");
    }
    println!(
        "  embedding: {}",
        if precomputed {
            "pre-computed (--search-vector)".into()
        } else {
            format!(
                "{} via OPENAI_API_KEY",
                std::env::var("L2_EMBED_MODEL").unwrap_or_else(|_| embed::DEFAULT_MODEL.into())
            )
        }
    );
    println!("  top_k: {top_k}");
    println!();
    for (rank, c) in result.hits.iter().enumerate() {
        let (title, snippet) = docs
            .as_ref()
            .and_then(|d| d.get(c.id as usize))
            .map(|j| {
                (
                    j.get("title")
                        .and_then(|t| t.as_str())
                        .unwrap_or("")
                        .to_string(),
                    j.get("text")
                        .and_then(|t| t.as_str())
                        .unwrap_or("")
                        .chars()
                        .take(160)
                        .collect::<String>(),
                )
            })
            .unwrap_or_else(|| (String::new(), String::new()));
        println!(
            "  #{:<3} id={:<7} dist={:.4}  {}",
            rank + 1,
            c.id,
            c.distance,
            title
        );
        if !snippet.is_empty() {
            println!("        {snippet}...");
        }
    }
    Ok(())
}

/// doc_id -> {title, text} for result display (dbpedia docs jsonl; line N ==
/// doc N). Loaded lazily; a missing table degrades to bare ids (search still
/// returns its real hits).
fn doc_lookup_table() -> Option<Vec<serde_json::Value>> {
    let dir = crate::engines::benchmark::resolve_dataset_dir("datasets", "dbpedia-openai");
    let path = dir.join("dbpedia_docs.jsonl");
    let text = std::fs::read_to_string(path).ok()?;
    Some(
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).unwrap_or(serde_json::json!({})))
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// --benchmark (10-stage headless pipeline) + its dataset tails
// ---------------------------------------------------------------------------

/// What the benchmark tails resolved to, decided BEFORE any stage runs.
/// Part of the frozen dispatch surface: with the default features the
/// benchmark dispatch consumes it; in the export builds
/// (--no-default-features) only the parse-level tests below still pin it,
/// so the dead-code lint is quieted exactly there (not deleted — the
/// surface must stay identical in both builds).
#[cfg_attr(not(feature = "benchmark-pipeline"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq, Eq)]
enum BenchSelection {
    /// A registered (calibrated) dataset name — a shortcut tail.
    Registered(String),
    /// An arbitrary folder the user pointed at — validated at dispatch.
    Folder(PathBuf),
}

/// Resolve the benchmark dataset: the most explicit tail wins.
///
/// - shortcut flag -> its calibrated name (certified behavior carried in full);
/// - `--path <folder>` -> the folder, VALIDATED here (exists, is a directory,
///   non-empty — named errors before any stage runs);
/// - neither -> `None`: `PipelineConfig::from_env` falls back to
///   L2_BENCH_DATASET, then the default `dbpedia-openai` (the pre-existing
///   behavior, unchanged).
#[cfg_attr(not(feature = "benchmark-pipeline"), allow(dead_code))]
fn resolve_bench_selection(p: &ProductFlags) -> Result<Option<BenchSelection>, String> {
    if let Some((_, name)) = p.dataset {
        return Ok(Some(BenchSelection::Registered(name.to_string())));
    }
    if let Some(raw) = &p.path {
        return Ok(Some(BenchSelection::Folder(validate_bench_folder(raw)?)));
    }
    Ok(None)
}

fn strip_surrounding_quotes(raw: &str) -> &str {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

/// The `--path` dispatch-level contract: the folder must exist, be a
/// directory, and be non-empty. Each refusal NAMES the flag and the offending
/// value so the user sees what was rejected before a single stage ran.
#[cfg_attr(not(feature = "benchmark-pipeline"), allow(dead_code))]
fn validate_bench_folder(raw: &str) -> Result<PathBuf, String> {
    let clean = strip_surrounding_quotes(raw);
    fn named(raw: &str, why: impl std::fmt::Display) -> String {
        format!("--path '{raw}': {why}")
    }
    if clean.is_empty() {
        return Err(named(clean, "empty folder path"));
    }
    let path = PathBuf::from(clean);
    if !path.exists() {
        return Err(named(raw, "no such directory"));
    }
    if !path.is_dir() {
        return Err(named(
            raw,
            "not a directory (a folder is required; a single .fvecs file path belongs \
             in L2_BENCH_DATASET)",
        ));
    }
    let empty = std::fs::read_dir(&path)
        .map_err(|e| named(raw, format!("unreadable: {e}")))?
        .next()
        .is_none();
    if empty {
        return Err(named(raw, "the folder is empty — nothing to benchmark"));
    }
    Ok(path)
}

#[cfg(feature = "benchmark-pipeline")]
#[derive(Clone, Copy)]
enum MenuKey {
    Up,
    Down,
    Enter,
    Cancel,
    Other,
}

#[cfg(all(feature = "benchmark-pipeline", windows))]
fn read_menu_key() -> MenuKey {
    use windows_sys::Win32::System::Console::{
        GetStdHandle, ReadConsoleInputW, INPUT_RECORD, KEY_EVENT, STD_INPUT_HANDLE,
    };
    unsafe {
        let handle = GetStdHandle(STD_INPUT_HANDLE);
        let mut rec: INPUT_RECORD = std::mem::zeroed();
        let mut read: u32 = 0;
        loop {
            if ReadConsoleInputW(handle, &mut rec, 1, &mut read) == 0 || read == 0 {
                return MenuKey::Cancel;
            }
            if rec.EventType as u32 == KEY_EVENT && rec.Event.KeyEvent.bKeyDown != 0 {
                let vk = rec.Event.KeyEvent.wVirtualKeyCode;
                let ch = rec.Event.KeyEvent.uChar.UnicodeChar;
                match vk {
                    0x26 => return MenuKey::Up,     // VK_UP
                    0x28 => return MenuKey::Down,   // VK_DOWN
                    0x0D => return MenuKey::Enter,  // VK_RETURN
                    0x1B => return MenuKey::Cancel, // VK_ESCAPE
                    _ => match ch {
                        0x6B | 0x4B | 0x77 | 0x57 => return MenuKey::Up, // k / w
                        0x6A | 0x4A | 0x73 | 0x53 => return MenuKey::Down, // j / s
                        0x71 | 0x51 | 0x03 => return MenuKey::Cancel,    // q / Ctrl+C
                        _ => return MenuKey::Other,
                    },
                }
            }
        }
    }
}

#[cfg(all(feature = "benchmark-pipeline", unix))]
fn read_menu_key() -> MenuKey {
    use std::io::Read;
    let mut term: libc::termios = unsafe { std::mem::zeroed() };
    if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut term) } != 0 {
        return MenuKey::Cancel;
    }
    let orig = term;
    term.c_lflag &= !(libc::ICANON | libc::ECHO);
    term.c_cc[libc::VMIN] = 1;
    term.c_cc[libc::VTIME] = 0;
    unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &term) };
    let mut buf = [0u8; 3];
    let n = std::io::stdin().read(&mut buf).unwrap_or(0);
    unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &orig) };
    match &buf[..n] {
        [0x1b, b'[', b'A'] => MenuKey::Up,
        [0x1b, b'[', b'B'] => MenuKey::Down,
        [b'\r'] | [b'\n'] => MenuKey::Enter,
        [0x1b] | [b'q'] | [b'Q'] | [0x03] => MenuKey::Cancel,
        [b'k'] | [b'K'] | [b'w'] | [b'W'] => MenuKey::Up,
        [b'j'] | [b'J'] | [b's'] | [b'S'] => MenuKey::Down,
        _ => MenuKey::Other,
    }
}

#[cfg(feature = "benchmark-pipeline")]
fn prompt_benchmark_selection() -> Result<BenchSelection, String> {
    use std::io::Write;
    const OPTIONS: [(&str, &str); 3] = [
        ("sift", "SIFT-1M (1M x 128-d, calibrated)"),
        ("dbpedia", "DBpedia-OpenAI (1536-d, calibrated)"),
        ("custom", "Custom dataset folder path"),
    ];
    let mut idx: usize = 0;
    let mut stdout = std::io::stdout();

    let render = |out: &mut std::io::Stdout, sel: usize, first: bool| {
        if !first {
            // Move cursor up 4 lines (header + 3 options)
            let _ = write!(out, "\x1b[4A");
        }
        let _ = writeln!(
            out,
            "\x1b[2KSelect benchmark dataset (Up/Down arrows, Enter to start, Esc to cancel):"
        );
        for (i, (name, desc)) in OPTIONS.iter().enumerate() {
            if i == sel {
                let _ = writeln!(out, "\x1b[2K  \x1b[36;1m> {name:<8}\x1b[0m {desc}");
            } else {
                let _ = writeln!(out, "\x1b[2K    {name:<8} \x1b[90m{desc}\x1b[0m");
            }
        }
        let _ = out.flush();
    };

    render(&mut stdout, idx, true);
    loop {
        match read_menu_key() {
            MenuKey::Up => {
                idx = if idx == 0 { OPTIONS.len() - 1 } else { idx - 1 };
                render(&mut stdout, idx, false);
            }
            MenuKey::Down => {
                idx = (idx + 1) % OPTIONS.len();
                render(&mut stdout, idx, false);
            }
            MenuKey::Enter => break,
            MenuKey::Cancel => return Err("benchmark selection cancelled".to_string()),
            MenuKey::Other => {}
        }
    }

    match idx {
        0 => Ok(BenchSelection::Registered("sift1m".to_string())),
        1 => Ok(BenchSelection::Registered("dbpedia-openai".to_string())),
        _ => {
            print!("Enter dataset folder path: ");
            let _ = stdout.flush();
            let mut line = String::new();
            std::io::stdin()
                .read_line(&mut line)
                .map_err(|e| format!("failed to read path: {e}"))?;
            let path = validate_bench_folder(&line)?;
            Ok(BenchSelection::Folder(path))
        }
    }
}

/// The --benchmark dispatch. With the default features this runs the locked
/// 10-stage pipeline (src/pipeline/benchmark/). The EXPORT builds compile
/// with `--no-default-features`: the dispatch still COMPILES (the frozen
/// surface is unchanged) and refuses at runtime with this named error —
/// the engine FFI surface is untouched by the gate.
#[cfg(feature = "benchmark-pipeline")]
fn cmd_benchmark(p: &ProductFlags) -> Result<(), String> {
    use crate::pipeline::benchmark as bp;
    use std::io::IsTerminal;
    let mut cfg = bp::PipelineConfig::from_env();
    let mut selection = resolve_bench_selection(p)?;
    if selection.is_none()
        && !p.json
        && std::env::var("L2_BENCH_DATASET")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .is_none()
        && std::io::stdin().is_terminal()
        && std::io::stdout().is_terminal()
    {
        selection = Some(prompt_benchmark_selection()?);
    }
    // The protocol override (L2_BENCH_PROTOCOL / --protocol): sustained is
    // the harder full-set stream; the named shortcuts default to burst.
    let env_protocol = std::env::var("L2_BENCH_PROTOCOL").ok();
    let sustained = p.protocol == Some("sustained") || env_protocol.as_deref() == Some("sustained");
    match &selection {
        Some(BenchSelection::Registered(name)) => {
            cfg.dataset = name.clone();
            // The certified measurement shape for the named shortcuts (the
            // owner's burst protocol): the query set capped to 1,000 (the
            // certified tables' shape) unless the env asked for a different
            // cap, and N passes with settle gaps — unless explicitly
            // overridden to sustained.
            if !sustained {
                cfg.protocol = crate::pipeline::benchmark::Protocol::Burst;
                if cfg.query_cap.is_none() {
                    cfg.query_cap = Some(1000);
                }
            }
        }
        Some(BenchSelection::Folder(dir)) => {
            cfg.dataset = dir.display().to_string();
            // No certified artifact can exist for an arbitrary folder: reuse
            // is meaningless here, so a fresh build is forced — with a
            // disclosure when the env had asked for reuse. --path NEVER
            // downloads (the user brought their own folder).
            if cfg.reuse_index {
                cfg.reuse_index = false;
                println!(
                    "[proxicord] --path: no certified artifact exists for an arbitrary \
                     folder — L2_BENCH_REUSE_INDEX ignored, building fresh"
                );
            }
        }
        None => {} // env fallback / default, exactly the pre-tails behavior
    }

    // The professional terminal: the TUI renderer on a real terminal (plain
    // mode), pre-attached BEFORE the download so the download bars ride the
    // same surface as the pipeline's. Piped runs get the plain line echo;
    // --json gets no terminal surface at all.
    let hub = std::sync::Arc::new(bp::event::EventHub::new());
    // PROXICORD_TUI=1 forces the professional renderer even when piped (the
    // capture path; bars render as plain redraw lines, documented degrade).
    let forced_tui = !p.json
        && std::env::var("PROXICORD_TUI")
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
    let interactive = forced_tui || (!p.json && std::io::stderr().is_terminal());
    if interactive {
        hub.add(bp::renderer::TuiSubscriber::new_arc_forced(forced_tui));
        cfg.terminal_pre_attached = true;
        cfg.terminal_renderer = bp::TerminalRenderer::Tui;
    }

    // Explicit burst override for ANY dataset (the shortcut default is burst
    // already; --path / env datasets can opt into the certified shape too).
    let env_protocol = std::env::var("L2_BENCH_PROTOCOL").ok();
    if !sustained && (p.protocol == Some("burst") || env_protocol.as_deref() == Some("burst")) {
        cfg.protocol = crate::pipeline::benchmark::Protocol::Burst;
    }
    if let Some(v) = std::env::var("L2_BENCH_BURST_PASSES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
    {
        cfg.burst_passes = v;
    }
    // Dataset auto-download: the named tails (and an env-selected registered
    // NAME) install their corpus when datasets/<name>/ is missing — before
    // any stage runs, with byte counts and checksums disclosed. --path and
    // env-provided folder/file paths never download.
    if let Some(name) = downloadable_dataset(&selection, &cfg) {
        if let Some((provenance, dir)) = maybe_install_dataset(&name, &cfg, &hub, p.no_download)? {
            // RA-002: the run's manifest + event log carry the provenance.
            cfg.download_provenance = Some(provenance);
            // The pipeline discovers the dataset at the RESOLVED ABSOLUTE dir
            // (the registry/installed binary may hold it anywhere — a bare
            // name resolves CWD-relative and fails away from the repo).
            cfg.dataset = dir.display().to_string();
        }
    }

    // Plain non-TTY mode attaches the plain terminal inside run() (the
    // pre-attach flag is only set for the TUI). --json: default_subscribers
    // off means NO subscribers attach at all — stdout stays machine-clean,
    // and the run dir carries summary.json/manifest.json only (no
    // execution.log / events.jsonl).
    if p.json {
        cfg.default_subscribers = false;
    }
    let summary = bp::run(cfg, hub).map_err(|e| e.to_string())?;

    if p.json {
        crate::render::json_out(&serde_json::to_value(&summary).map_err(|e| e.to_string())?)?;
        // The user-facing boards still land on disk in --json mode (automation
        // gets the files too) — but stdout stays machine-clean.
        let _ = results::write_boards(&summary);
    } else {
        // The owner's console profile template (2026-11-29): the measurements
        // only — no gates, no verdicts — with the artifact paths RESOLVED.
        print_benchmark_summary(&summary);
        results::print_console_profile(&summary);
        // The timestamped audit dir (the detailed layer: execution.log,
        // events.jsonl, manifest.json) stays disclosed under the boards.
        if let Err(e) = results::write_boards(&summary) {
            println!("boards                       not written ({e})");
        }
        println!(
            "Audit Directory               {}",
            results::format_clickable_path(&summary.run_dir)
        );
    }
    Ok(())
}

/// Which dataset (if any) the auto-download ladder may install. ONLY a
/// registered dataset NAME (the --sift/--deep shortcuts, or the env fallback
/// naming a ladder dataset) downloads; a `--path` folder and any env-provided
/// folder/.fvecs path NEVER download (the user brought their own data).
#[cfg(feature = "benchmark-pipeline")]
fn downloadable_dataset(
    selection: &Option<BenchSelection>,
    cfg: &crate::pipeline::benchmark::PipelineConfig,
) -> Option<String> {
    match selection {
        Some(BenchSelection::Registered(name)) => Some(name.clone()),
        Some(BenchSelection::Folder(_)) => None,
        None => {
            let d = &cfg.dataset;
            let raw = std::path::Path::new(d);
            if raw.is_dir() || raw.is_file() || d.contains('/') || d.contains('\\') {
                return None; // a path, not a registered name
            }
            crate::pipeline::benchmark::download::ladder_for(d).map(|_| d.clone())
        }
    }
}

/// Install a missing benchmark dataset via the ladder (disclosed). A present
/// dataset is untouched (zero network, zero writes). A declined or failed
/// download is a NAMED refusal: the ladder steps + manual instructions.
#[cfg(feature = "benchmark-pipeline")]
fn maybe_install_dataset(
    name: &str,
    cfg: &crate::pipeline::benchmark::PipelineConfig,
    hub: &std::sync::Arc<crate::pipeline::benchmark::event::EventHub>,
    no_download_flag: bool,
) -> Result<Option<(serde_json::Value, std::path::PathBuf)>, String> {
    use crate::pipeline::benchmark::download;
    if download::dataset_present(&cfg.dataset_root, name) {
        // Present at the config root: zero effect, no provenance, no
        // chatter — but hand the RESOLVED ABSOLUTE dir (the installed
        // binary's config root may differ from the repo's).
        return Ok(Some((
            serde_json::Value::Null,
            download::dataset_dir(&cfg.dataset_root, name),
        )));
    }
    let disabled = no_download_flag
        || std::env::var("PROXICORD_NO_DOWNLOAD")
            .map(|v| v.trim() == "1")
            .unwrap_or(false);
    if disabled {
        let ladder =
            download::ladder_for(name).ok_or_else(|| format!("no download ladder for '{name}'"))?;
        let steps: String = ladder
            .rungs
            .iter()
            .enumerate()
            .map(|(i, r)| format!("  {}. {}: {}", i + 1, r.name, r.desc))
            .collect::<Vec<_>>()
            .join("\n");
        return Err(format!(
            "dataset '{name}' is not installed at {} and download is disabled \
             (--no-download / PROXICORD_NO_DOWNLOAD=1).\nThe download ladder would try:\n{steps}\n{}",
            download::dataset_dir(&cfg.dataset_root, name).display(),
            download::manual_instructions(name),
        ));
    }
    let opts = download::DownloadOptions {
        dataset_root: cfg.dataset_root.clone(),
        work_root: None,
        quiet: false,
        hub: Some(hub.clone()),
    };
    let out = download::ensure_installed(name, &opts, None).map_err(|e| e.message)?;
    // Provenance verdicts on the main surface (byte-identical to the
    // certified staging — or the named disclosure when not).
    for v in &out.sha_verdicts {
        if v.matches_certified {
            println!(
                "[proxicord] {} sha256: byte-identical to the certified staging",
                v.file
            );
        } else if let Some(note) = v.expected_mismatch_note {
            println!(
                "[proxicord] {} sha256: NOT byte-identical to the certified staging — {note}",
                v.file
            );
        } else {
            println!(
                "[proxicord] {} sha256: differs from the certified staging (see _download_receipt.json)",
                v.file
            );
        }
    }
    // RA-002: read the receipt back from disk (it serializes the whole
    // attempt history) and hand the run the provenance record — the manifest
    // embeds it (manifest.dataset.download) and run() re-emits the verdicts
    // as warnings so execution.log + events.jsonl carry them.
    let receipt_path = out.dir.join("_download_receipt.json");
    let receipt = std::fs::read_to_string(&receipt_path)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .unwrap_or(serde_json::Value::Null);
    let provenance = serde_json::json!({
        "receipt_path": receipt_path.display().to_string(),
        "rung_used": out.rung_used,
        "bytes_downloaded": out.bytes_downloaded,
        "seconds": out.seconds,
        "sha_verdicts": out.sha_verdicts,
        "receipt": receipt,
    });
    Ok(Some((provenance, out.dir)))
}

/// The plain-mode final summary block (the TUI prints the same numbers via
/// the event stream; this is the printed payload of the run).
#[cfg(feature = "benchmark-pipeline")]
fn print_benchmark_summary(summary: &crate::pipeline::benchmark::RunSummary) {
    use crate::pipeline::benchmark as bp;
    let line = "─".repeat(72);
    println!();
    println!("{line}");
    println!(" PROXICORD BENCHMARK — {}", summary.dataset);
    let run_status = match summary.status {
        bp::event::RunStatus::Succeeded => "succeeded",
        bp::event::RunStatus::Partial => "partial",
        bp::event::RunStatus::Failed => "FAILED",
        bp::event::RunStatus::Cancelled => "cancelled",
    };
    let verdict = summary
        .verification
        .as_ref()
        .map(|v| format!("{:?}", v.status))
        .unwrap_or_else(|| "not reached".to_string());
    println!(" status      {run_status} · verification {verdict}");
    if let Some(r) = &summary.recall {
        if r.measured {
            println!(" recall@1    {:.4}", r.recall1);
            println!(" recall@10   {:.4}", r.recall10);
            println!(" recall@100  {:.4}", r.recall100);
        } else {
            println!(" recall      not measured ({})", r.methodology);
        }
    }
    if let Some(s) = &summary.search {
        println!(
            " throughput  {:.0} qps · p50 {} us · p99 {} us · {} queries",
            s.get("qps").and_then(|v| v.as_f64()).unwrap_or(0.0),
            s.get("p50_us").and_then(|v| v.as_u64()).unwrap_or(0),
            s.get("p99_us").and_then(|v| v.as_u64()).unwrap_or(0),
            s.get("queries_processed")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
        );
    }
    if let Some(b) = summary.build_ms {
        println!(" build       {:.1} s", b / 1000.0);
    }
    println!(" results     {}", summary.run_dir.display());
    println!(" elapsed     {:.1} s", summary.elapsed_secs);
    println!("{line}");
}

/// The no-default-features stub: same signature, same dispatch path, a named
/// runtime refusal. `exit_code` maps it to exit code 1 (the message contains
/// no "cancel").
#[cfg(not(feature = "benchmark-pipeline"))]
fn cmd_benchmark(_p: &ProductFlags) -> Result<(), String> {
    Err(
        "the benchmark pipeline is not included in this library build — \
         rebuild with default features (cargo build --release) or use the \
         full `proxicord` binary; the engine FFI surface is unaffected"
            .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    // The benchmark-pipeline's test support (temp dirs + env lock) ships only
    // in default builds; the four tests that need it are gated to match.
    #[cfg(feature = "benchmark-pipeline")]
    use crate::pipeline::benchmark::test_support::{temp_env_lock, TempDir};

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_the_frozen_surface() {
        let p = ProductFlags::parse(&args(&[
            "--search",
            "hello world",
            "--top-k",
            "5",
            "--json",
        ]))
        .unwrap();
        assert_eq!(p.search.as_deref(), Some("hello world"));
        assert_eq!(p.top_k, 5);
        assert!(p.json);

        let p = ProductFlags::parse(&args(&["--benchmark"])).unwrap();
        assert!(p.benchmark);

        // A shortcut tail IS a benchmark invocation.
        let p = ProductFlags::parse(&args(&["--benchmark", "--sift"])).unwrap();
        assert!(p.benchmark);
        assert_eq!(p.dataset, Some(("--sift", "sift1m")));

        let p = ProductFlags::parse(&args(&["--search-vector", "0.1,0.2,0.3", "--top-k", "3"]))
            .unwrap();
        assert_eq!(p.search_vector.as_deref(), Some("0.1,0.2,0.3"));
        assert_eq!(p.top_k, 3);

        let p = ProductFlags::parse(&args(&["-v"])).unwrap();
        assert!(p.version);

        // --stats with --json.
        let p = ProductFlags::parse(&args(&["--stats", "--json"])).unwrap();
        assert!(p.stats && p.json);
    }

    #[test]
    fn former_public_commands_are_now_unknown() {
        for cmd in [
            "verify",
            "inspect",
            "build",
            "calibrate",
            "load",
            "bench",
            "datasets",
            "doctor",
            "--dataset",
            "--bogus",
        ] {
            let a: Vec<String> = [cmd].iter().map(|s| s.to_string()).collect();
            assert!(
                ProductFlags::parse(&a).is_none(),
                "'{cmd}' must not be public"
            );
        }
    }

    #[test]
    fn missing_argument_is_a_named_error() {
        assert!(ProductFlags::parse(&args(&["--search"])).is_none());
        assert!(ProductFlags::parse(&args(&["--top-k", "0"])).is_none());
    }

    #[test]
    fn protocol_flag_parses_burst_sustained_and_refuses_garbage() {
        let p = ProductFlags::parse(&args(&["--benchmark", "--sift", "--protocol", "sustained"]))
            .unwrap();
        assert_eq!(p.protocol, Some("sustained"));
        let p = ProductFlags::parse(&args(&["--benchmark", "--dbpedia", "--protocol", "burst"]))
            .unwrap();
        assert_eq!(p.protocol, Some("burst"));
        assert!(ProductFlags::parse(&args(&["--protocol", "turbo"])).is_none());
        assert!(ProductFlags::parse(&args(&["--protocol"])).is_none());
    }

    #[test]
    fn no_download_flag_parses_alongside_the_tails() {
        let p = ProductFlags::parse(&args(&["--benchmark", "--sift", "--no-download"])).unwrap();
        assert!(p.no_download);
        assert_eq!(p.dataset, Some(("--sift", "sift1m")));
        // The flag is accepted standalone too (the dispatch decides what it
        // applies to); it is not a benchmark invocation by itself.
        let p = ProductFlags::parse(&args(&["--no-download"])).unwrap();
        assert!(p.no_download);
        assert!(!p.benchmark);
    }

    #[test]
    fn a_stray_positional_is_a_named_refusal() {
        // FIX 4 (revised after the owner's live workflow): a leading token
        // that is EXACTLY the binary name is the cargo-run echo and is
        // TOLERATED (the owner's `cargo run proxicord --benchmark --deep`
        // habit); every OTHER stray positional is an unknown argument.
        assert!(
            ProductFlags::parse(&args(&["proxicord", "--benchmark"]))
                .unwrap()
                .benchmark
        );
        assert!(
            ProductFlags::parse(&args(&["proxicord.exe", "--stats", "--json"]))
                .unwrap()
                .stats
        );
        // A genuine stray (not the binary name) still refuses.
        assert!(ProductFlags::parse(&args(&["foo", "--benchmark"])).is_none());
        assert!(ProductFlags::parse(&args(&["--benchmark", "foo"])).is_none());
        // A doubled echo's second token is a genuine stray: refuse.
        assert!(ProductFlags::parse(&args(&["proxicord", "proxicord", "--benchmark"])).is_none());
        // Real invocation shape (argv[0] never reaches the parse) still works.
        let p = ProductFlags::parse(&args(&["--benchmark", "--dbpedia"])).unwrap();
        assert!(p.benchmark && p.dataset == Some(("--dbpedia", "dbpedia-openai")));
    }

    // -----------------------------------------------------------------------
    // The benchmark tails (the grown frozen surface, pinned deliberately)
    // -----------------------------------------------------------------------

    #[test]
    fn each_shortcut_maps_to_its_calibrated_dataset() {
        for (flag, name) in BENCH_SHORTCUTS {
            let p = ProductFlags::parse(&args(&["--benchmark", flag])).unwrap();
            assert_eq!(p.dataset, Some((flag, name)), "flag {flag}");
            // The dispatch-level resolution carries the calibrated name the
            // pipeline's certified ladder keys on.
            assert_eq!(
                resolve_bench_selection(&p).unwrap(),
                Some(BenchSelection::Registered(name.to_string()))
            );
        }
    }

    #[test]
    fn a_shortcut_alone_is_a_benchmark_invocation() {
        // The tail swap: --dbpedia registers; --deep refuses with the pointer.
        let p = ProductFlags::parse(&args(&["--dbpedia"])).unwrap();
        assert_eq!(p.dataset, Some(("--dbpedia", "dbpedia-openai")));
        assert_eq!(
            resolve_bench_selection(&p).unwrap(),
            Some(BenchSelection::Registered("dbpedia-openai".into()))
        );
        assert!(ProductFlags::parse(&args(&["--deep"])).is_none());
    }

    #[test]
    fn removed_shortcuts_point_at_path() {
        // Owner decisions: 2026-11-20 (gist/glove removed — every other
        // dataset comes through --path) and the tail swap (2026-11-28:
        // --deep removed with the honest pointer; --dbpedia JOINED the named
        // surface).
        for flag in ["--gist", "--glove", "--deep"] {
            assert!(
                ProductFlags::parse(&args(&[flag])).is_none(),
                "{flag} must refuse"
            );
            if flag != "--deep" {
                assert!(
                    ProductFlags::parse(&args(&["--benchmark", flag])).is_none(),
                    "--benchmark {flag} must refuse"
                );
            }
        }
        // --dbpedia registers now.
        let p = ProductFlags::parse(&args(&["--benchmark", "--dbpedia"])).unwrap();
        assert_eq!(p.dataset, Some(("--dbpedia", "dbpedia-openai")));
    }

    #[test]
    fn two_shortcuts_together_are_a_named_parse_error() {
        assert!(ProductFlags::parse(&args(&["--sift", "--deep"])).is_none());
        assert!(ProductFlags::parse(&args(&["--deep", "--sift"])).is_none());
    }

    #[test]
    fn shortcut_with_path_is_a_named_parse_error() {
        // --path before the shortcut ...
        assert!(ProductFlags::parse(&args(&["--path", "C:/tmp/ds", "--sift"])).is_none());
        // ... and after it.
        assert!(ProductFlags::parse(&args(&["--deep", "--path", "C:/tmp/ds"])).is_none());
    }

    #[test]
    fn path_needs_a_folder_value() {
        assert!(ProductFlags::parse(&args(&["--path"])).is_none());
        // A flag-shaped next token is not a value.
        assert!(ProductFlags::parse(&args(&["--path", "--json"])).is_none());
    }

    #[test]
    fn path_twice_is_a_named_parse_error() {
        // One dataset per run — --path A --path B must refuse, not last-win.
        assert!(ProductFlags::parse(&args(&["--path", "C:/a", "--path", "C:/b"])).is_none());
        assert!(
            ProductFlags::parse(&args(&["--benchmark", "--path", "C:/a", "--path", "C:/b"]))
                .is_none()
        );
    }

    #[test]
    #[cfg(feature = "benchmark-pipeline")] // TempDir comes from the pipeline's test support
    fn path_parses_into_a_folder_selection() {
        let g = TempDir::new("px_cli_path_ok");
        std::fs::write(g.dir.join("base.fvecs"), vec![0u8; 32]).unwrap();
        let p = ProductFlags::parse(&args(&[
            "--benchmark",
            "--path",
            &g.dir.display().to_string(),
        ]))
        .unwrap();
        assert_eq!(
            resolve_bench_selection(&p).unwrap(),
            Some(BenchSelection::Folder(g.dir.clone()))
        );
    }

    /// The dispatch-level --path refusals: named, before any stage runs.
    #[test]
    #[cfg(feature = "benchmark-pipeline")] // TempDir comes from the pipeline's test support
    fn path_must_exist_be_a_dir_and_be_nonempty() {
        let g = TempDir::new("px_cli_path_bad");

        // Nonexistent path.
        let missing = g.dir.join("does-not-exist");
        let p = ProductFlags {
            path: Some(missing.display().to_string()),
            ..Default::default()
        };
        let err = resolve_bench_selection(&p).unwrap_err();
        assert!(err.contains("--path"), "error must name the flag: {err}");
        assert!(err.contains("no such directory"), "{err}");

        // Path is a file.
        let file = g.dir.join("a-file.fvecs");
        std::fs::write(&file, vec![0u8; 16]).unwrap();
        let p = ProductFlags {
            path: Some(file.display().to_string()),
            ..Default::default()
        };
        let err = resolve_bench_selection(&p).unwrap_err();
        assert!(err.contains("--path"), "error must name the flag: {err}");
        assert!(err.contains("not a directory"), "{err}");

        // Empty folder.
        let empty = g.dir.join("empty-folder");
        std::fs::create_dir_all(&empty).unwrap();
        let p = ProductFlags {
            path: Some(empty.display().to_string()),
            ..Default::default()
        };
        let err = resolve_bench_selection(&p).unwrap_err();
        assert!(err.contains("--path"), "error must name the flag: {err}");
        assert!(err.contains("empty"), "{err}");
    }

    #[test]
    #[cfg(feature = "benchmark-pipeline")] // temp_env_lock + PipelineConfig live in the pipeline
    fn no_tails_falls_back_to_env_then_default() {
        let _env = temp_env_lock();

        // No tails at all: the selection defers to the env/default ladder.
        let p = ProductFlags::parse(&args(&["--benchmark"])).unwrap();
        assert_eq!(resolve_bench_selection(&p).unwrap(), None);
        std::env::remove_var("L2_BENCH_DATASET");
        assert_eq!(
            crate::pipeline::benchmark::PipelineConfig::from_env().dataset,
            "dbpedia-openai",
            "the default dataset is unchanged"
        );

        // The env stays the documented fallback.
        std::env::set_var("L2_BENCH_DATASET", "glove-norm");
        assert_eq!(
            crate::pipeline::benchmark::PipelineConfig::from_env().dataset,
            "glove-norm"
        );
        std::env::remove_var("L2_BENCH_DATASET");

        // A shortcut overrides the env (the flag is the explicit intent).
        std::env::set_var("L2_BENCH_DATASET", "glove-norm");
        let p = ProductFlags::parse(&args(&["--benchmark", "--sift"])).unwrap();
        assert_eq!(
            resolve_bench_selection(&p).unwrap(),
            Some(BenchSelection::Registered("sift1m".into()))
        );
        std::env::remove_var("L2_BENCH_DATASET");
    }

    #[test]
    #[cfg(feature = "benchmark-pipeline")] // TempDir comes from the pipeline's test support
    fn path_valued_dataset_forces_a_fresh_build_selection() {
        // The reuse-override contract lives in cmd_benchmark (process-global
        // run); here the selection layer is pinned: a Folder selection is what
        // the fresh-build forcing keys on, and it carries the validated dir.
        let g = TempDir::new("px_cli_path_fresh");
        std::fs::write(g.dir.join("base.fvecs"), vec![0u8; 32]).unwrap();
        let p = ProductFlags {
            path: Some(g.dir.display().to_string()),
            ..Default::default()
        };
        match resolve_bench_selection(&p).unwrap() {
            Some(BenchSelection::Folder(dir)) => assert_eq!(dir, g.dir),
            other => panic!("expected a Folder selection, got {other:?}"),
        }
    }

    #[test]
    fn strip_surrounding_quotes_handles_quoted_and_unquoted_paths() {
        assert_eq!(
            strip_surrounding_quotes(r#""C:\data\sift1m""#),
            r"C:\data\sift1m"
        );
        assert_eq!(
            strip_surrounding_quotes("'C:/data/sift1m'"),
            "C:/data/sift1m"
        );
        assert_eq!(
            strip_surrounding_quotes("  C:/data/sift1m  "),
            "C:/data/sift1m"
        );
        let p_q = ProductFlags::parse(&[
            "--benchmark".into(),
            "--path".into(),
            r#""C:/data/my folder""#.into(),
        ])
        .unwrap();
        assert_eq!(p_q.path.as_deref(), Some("C:/data/my folder"));
        let p_u = ProductFlags::parse(&[
            "--benchmark".into(),
            "--path".into(),
            "C:/data/plain".into(),
        ])
        .unwrap();
        assert_eq!(p_u.path.as_deref(), Some("C:/data/plain"));
    }
}
