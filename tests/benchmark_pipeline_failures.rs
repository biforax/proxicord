//! Production failure-scenario tests for the benchmark pipeline.
//!
//! Each scenario drives the REAL 10-stage pipeline (through RC) on fixture
//! datasets in temp dirs and asserts the failure is NAMED, SAFE, and leaves
//! the original data intact:
//!
//! 1. malformed files            6. unavailable backend (missing artifact)
//! 2. truncated records          7. insufficient memory (pure preflight rule)
//! 3. huge dimensions            8. disk-full / unwritable results root
//! 4. empty datasets             9. interrupted runs (pre-set cancellation)
//! 5. incompatible dims         10. corrupted ground truth

// The whole suite drives src/pipeline/benchmark/, which the export builds
// (--no-default-features) compile out: under that configuration this file
// compiles to an empty test crate (nothing silently breaks).
#![cfg(feature = "benchmark-pipeline")]

use proxicord::pipeline::benchmark as bp;
use proxicord::pipeline::benchmark::event::{EventHub, RunStatus};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Fixture helpers
// ---------------------------------------------------------------------------

struct TempRoot(pub std::path::PathBuf);

impl TempRoot {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "{}_{}_{}",
            tag,
            std::process::id(),
            bp::compact_timestamp()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempRoot {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Write a fvecs file (n rows, dim dims, deterministic pseudo-random floats).
fn write_fvecs(path: &Path, n: usize, dim: usize) -> u64 {
    let mut f = std::fs::File::create(path).unwrap();
    let mut bytes = 0u64;
    for i in 0..n {
        f.write_all(&(dim as i32).to_le_bytes()).unwrap();
        bytes += 4;
        for j in 0..dim {
            let v = ((i * 31 + j * 7) % 211) as f32 * 0.01 - 1.0;
            f.write_all(&v.to_le_bytes()).unwrap();
            bytes += 4;
        }
    }
    f.flush().unwrap();
    bytes
}

/// Write an ivecs GT file: n rows x topk ids — the TRUE top-k of query row i
/// over the fixture's base corpus. The GT-validity spot check re-derives the
/// exact top-k over the actual base and refuses a fabricated GT, so the
/// fixtures ship real neighbors: the base/query bytes come from
/// write_fvecs's deterministic pattern, recomputed here per row.
fn true_fixture_row(r: usize, dim: usize) -> Vec<f32> {
    (0..dim)
        .map(|c| ((r * 31 + c * 7) % 211) as f32 * 0.01 - 1.0)
        .collect()
}

fn write_ivecs(path: &Path, n: usize, topk: usize, base_n: usize, dim: usize) {
    let row_vec = |r: usize| true_fixture_row(r, dim);
    let mut f = std::fs::File::create(path).unwrap();
    for i in 0..n {
        let q = row_vec(i);
        let mut dists: Vec<(f64, i32)> = (0..base_n)
            .map(|id| {
                let b = row_vec(id);
                let d: f64 = q
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| ((x - y) * (x - y)) as f64)
                    .sum();
                (d, id as i32)
            })
            .collect();
        dists.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        f.write_all(&(topk as i32).to_le_bytes()).unwrap();
        for (_, id) in dists.into_iter().take(topk) {
            f.write_all(&id.to_le_bytes()).unwrap();
        }
    }
    f.flush().unwrap();
}

/// A healthy small dataset: base 400x24, query 12x24, GT 12x20.
fn healthy_dataset(root: &Path, name: &str) -> std::path::PathBuf {
    let ds = root.join(name);
    std::fs::create_dir_all(&ds).unwrap();
    write_fvecs(&ds.join("base.fvecs"), 400, 24);
    write_fvecs(&ds.join("query.fvecs"), 12, 24);
    write_ivecs(&ds.join("gt.ivecs"), 12, 20, 400, 24);
    ds
}

fn config(root: &Path, dataset: &str, results_root: &Path) -> bp::PipelineConfig {
    bp::PipelineConfig {
        dataset: dataset.into(),
        dataset_root: root.to_path_buf(),
        results_root: results_root.to_path_buf(),
        query_cap: None,
        workers: Some(2),
        reuse_index: false,
        default_subscribers: false, // quiet in tests
        ..Default::default()
    }
}

/// The process-global cancellation state serializes pipeline-driving tests
/// (the token is global; parallel tests would see each other's cancels).
fn cancel_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Run the pipeline and return the summary (errors live in the summary).
fn run_pipeline(cfg: bp::PipelineConfig) -> bp::RunSummary {
    let _env = cancel_lock();
    let hub = Arc::new(EventHub::new());
    bp::run(cfg, hub).expect("run() itself must not error (errors are in the summary)")
}

// ---------------------------------------------------------------------------
// 1. Malformed files: a base whose header is garbage is refused by name.
// ---------------------------------------------------------------------------

#[test]
fn malformed_base_header_is_refused() {
    let root = TempRoot::new("px_fail_malformed");
    let ds = root.0.join("set");
    std::fs::create_dir_all(&ds).unwrap();
    // "not a fvecs" text: header i32 = 0x6F6E ("on" in LE) → dim 28527 >
    // plausible? 28527 < 100_000, so it probes as a record file with an
    // absurd dim whose size does not divide — and the payload is text bytes
    // (int-evidence). Either way: no base role or a truncated claim.
    std::fs::write(
        ds.join("base.fvecs"),
        b"this is definitely not a vector file\n",
    )
    .unwrap();
    write_fvecs(&ds.join("query.fvecs"), 4, 8);
    let summary = run_pipeline(config(&root.0, "set", &root.0.join("res")));
    assert_eq!(summary.status, RunStatus::Failed);
    let inspection_failed = summary
        .stages
        .iter()
        .any(|r| r.stage == "02-inspection" && r.status == proxicord::events::StageStatus::Failed);
    assert!(
        inspection_failed,
        "inspection must refuse: {:?}",
        summary.stages
    );
}

// ---------------------------------------------------------------------------
// 2. Truncated records: the base claims the role, validation refuses BY NAME.
// ---------------------------------------------------------------------------

#[test]
fn truncated_base_is_refused_with_the_named_check() {
    let root = TempRoot::new("px_fail_truncated");
    let ds = root.0.join("set");
    std::fs::create_dir_all(&ds).unwrap();
    // 2.5 records of 8-dim (36 B each).
    let mut f = std::fs::File::create(ds.join("base.fvecs")).unwrap();
    for _ in 0..2 {
        f.write_all(&8i32.to_le_bytes()).unwrap();
        for j in 0..8i32 {
            f.write_all(&(j as f32).to_le_bytes()).unwrap();
        }
    }
    f.write_all(&8i32.to_le_bytes()).unwrap();
    f.write_all(&[0u8; 10]).unwrap();
    drop(f);
    write_fvecs(&ds.join("query.fvecs"), 4, 8);
    write_ivecs(&ds.join("gt.ivecs"), 4, 10, 100, 8);

    let summary = run_pipeline(config(&root.0, "set", &root.0.join("res")));
    assert_eq!(summary.status, RunStatus::Failed);
    let validation = summary
        .stages
        .iter()
        .find(|r| r.stage == "03-validation")
        .unwrap();
    assert_eq!(validation.status, proxicord::events::StageStatus::Failed);
    // The original truncated file is untouched (preparation never modifies
    // sources — here it never even ran).
    let meta = std::fs::metadata(ds.join("base.fvecs")).unwrap();
    assert_eq!(meta.len(), 2 * 36 + 4 + 10);
}

// ---------------------------------------------------------------------------
// 3. Huge dimensions: a dim header beyond the engine's plausibility bound is
//    not a vector record; a real huge-dim corpus is refused by the planner's
//    MAX_M geometry guard (via an override), never a kernel panic.
// ---------------------------------------------------------------------------

#[test]
fn huge_dim_header_is_not_a_record_and_bad_geometry_is_named() {
    let root = TempRoot::new("px_fail_hugedim");
    let ds = root.0.join("set");
    std::fs::create_dir_all(&ds).unwrap();
    let mut f = std::fs::File::create(ds.join("junk.fvecs")).unwrap();
    f.write_all(&2_000_000i32.to_le_bytes()).unwrap();
    f.write_all(&[0u8; 64]).unwrap();
    drop(f);
    write_fvecs(&ds.join("base.fvecs"), 100, 16);
    write_fvecs(&ds.join("query.fvecs"), 10, 16);
    // The junk file is aux (not a role candidate); the pipeline RUNS.
    let summary = run_pipeline(config(&root.0, "set", &root.0.join("res")));
    assert_ne!(summary.status, RunStatus::Failed, "{:?}", summary.stages);
    assert_eq!(summary.status, RunStatus::Succeeded, "{:?}", summary.stages);

    // The geometry guard: dim 96 with an impossible subdim override (7 does
    // not divide 96; m would be 13.7) is a named planner refusal.
    let err = bp::stage05_planning::geometry_check(96, 7);
    assert!(err.is_some());
    assert!(err.unwrap().contains("PQ geometry invalid"));
}

// ---------------------------------------------------------------------------
// 4. Empty datasets.
// ---------------------------------------------------------------------------

#[test]
fn empty_directory_and_empty_files_are_named_refusals() {
    let root = TempRoot::new("px_fail_empty");
    std::fs::create_dir_all(root.0.join("void")).unwrap();
    let summary = run_pipeline(config(&root.0, "void", &root.0.join("res")));
    assert_eq!(summary.status, RunStatus::Failed);
    assert!(summary
        .stages
        .iter()
        .any(|r| r.stage == "01-discovery" && r.status == proxicord::events::StageStatus::Failed));

    // Empty FILES: discovery finds entries, inspection finds no base.
    let ds = root.0.join("hollow");
    std::fs::create_dir_all(&ds).unwrap();
    std::fs::write(ds.join("base.fvecs"), b"").unwrap();
    std::fs::write(ds.join("query.fvecs"), b"").unwrap();
    let summary = run_pipeline(config(&root.0, "hollow", &root.0.join("res")));
    assert_eq!(summary.status, RunStatus::Failed);
    assert!(summary
        .stages
        .iter()
        .any(|r| r.stage == "02-inspection" && r.status == proxicord::events::StageStatus::Failed));
}

// ---------------------------------------------------------------------------
// 5. Incompatible dims: query dim != base dim fails validation by name.
// ---------------------------------------------------------------------------

#[test]
fn incompatible_query_dim_fails_validation() {
    let root = TempRoot::new("px_fail_dims");
    let ds = root.0.join("set");
    std::fs::create_dir_all(&ds).unwrap();
    write_fvecs(&ds.join("base.fvecs"), 200, 16);
    write_fvecs(&ds.join("query.fvecs"), 6, 32);
    write_ivecs(&ds.join("gt.ivecs"), 6, 10, 200, 16);
    let summary = run_pipeline(config(&root.0, "set", &root.0.join("res")));
    assert_eq!(summary.status, RunStatus::Failed);
    let v = summary
        .stages
        .iter()
        .find(|r| r.stage == "03-validation")
        .unwrap();
    assert_eq!(v.status, proxicord::events::StageStatus::Failed);
}

// ---------------------------------------------------------------------------
// 6. Unavailable backend: reuse requested but no canonical artifact falls
//    back to a fresh build WITH a loud warning (never a silent swap).
// ---------------------------------------------------------------------------

#[test]
fn missing_reuse_artifact_warns_and_builds_fresh() {
    let root = TempRoot::new("px_fail_reuse");
    healthy_dataset(&root.0, "set");
    let mut cfg = config(&root.0, "set", &root.0.join("res"));
    cfg.reuse_index = true;
    let summary = run_pipeline(cfg);
    assert_eq!(summary.status, RunStatus::Succeeded);
    assert!(summary
        .warnings
        .iter()
        .any(|w| w.contains("no canonical artifact found") && w.contains("building fresh")));
    // The manifest/summary plan records a FRESH build (provenance via search
    // summary is in the run dir; the run-level check is the warning above).
}

// ---------------------------------------------------------------------------
// 6b. Reuse HIT: the loaded artifact's bytes/hash must be recorded in the
//     same "method:hash:016x" form stage 09 recomputes. Regression: the reuse
//     path bound dataset_fingerprint's (hash, size, method) tuple as
//     (size, hash), so artifact_bytes carried the u64 hash, artifact_hash
//     carried the bare method string, and index_artifact_integrity FAILED on
//     every L2_BENCH_REUSE_INDEX=1 run.
// ---------------------------------------------------------------------------

#[test]
fn reuse_hit_passes_index_artifact_integrity() {
    // The reuse candidate path is CWD-relative (cargo test runs at the crate
    // root): artifacts/pitch/<dataset>.index. The guard deletes it again —
    // the file never outlives the test.
    const CANDIDATE: &str = "artifacts/pitch/px_reuse_pin.index";
    struct CapFile;
    impl Drop for CapFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(CANDIDATE);
        }
    }
    let _cap = CapFile;

    let root = TempRoot::new("px_fail_reuse_hit");
    healthy_dataset(&root.0, "px_reuse_pin");

    // Run 1 (fresh): produces a compatible artifact in the run dir.
    let first = run_pipeline(config(&root.0, "px_reuse_pin", &root.0.join("res1")));
    assert_eq!(first.status, RunStatus::Succeeded, "{:?}", first.warnings);

    // Publish it where the reuse path looks for this dataset's candidates.
    std::fs::create_dir_all("artifacts/pitch").unwrap();
    std::fs::copy(
        first.run_dir.join("artifacts").join("px_reuse_pin.index"),
        CANDIDATE,
    )
    .unwrap();

    // Run 2 (reuse): stage 06 must record bytes/hash in stage 09's format.
    let mut cfg = config(&root.0, "px_reuse_pin", &root.0.join("res2"));
    cfg.reuse_index = true;
    let summary = run_pipeline(cfg);
    assert_eq!(
        summary.status,
        RunStatus::Succeeded,
        "{:?}",
        summary.warnings
    );
    let verif = summary.verification.as_ref().unwrap();
    let integrity = verif
        .checks
        .iter()
        .find(|c| c.name == "index_artifact_integrity")
        .expect("index_artifact_integrity check must exist");
    assert_eq!(
        integrity.status,
        proxicord::events::CheckStatus::Pass,
        "{}",
        integrity.detail
    );
    // The recorded hash is the "method:hash" form (comparable with stage 09's
    // recomputation), not the bare method string.
    assert!(
        integrity.detail.contains("fnv1a64(size+head1MB+tail1MB):")
            || integrity.detail.contains("fnv1a64(size+head):"),
        "hash must carry the method prefix: {}",
        integrity.detail
    );
    // The recorded byte count is the real artifact size, not a hash value.
    let meta = std::fs::metadata(CANDIDATE).unwrap();
    assert!(
        integrity.detail.contains(&format!("({} B,", meta.len())),
        "byte count must be the file size: {}",
        integrity.detail
    );
}

// ---------------------------------------------------------------------------
// 7. Insufficient memory: the pure preflight rule refuses impossible runs.
// ---------------------------------------------------------------------------

#[test]
fn memory_preflight_refuses_impossible_runs() {
    // 8 GB corpus + 4 GB resident on a 10 GB machine: refuse.
    let err = bp::stage05_planning::memory_preflight(8192.0, 4096.0, 10_000.0).unwrap_err();
    assert!(
        err.contains("refusing rather than failing mid-build"),
        "{err}"
    );
    // A comfortable fit passes.
    bp::stage05_planning::memory_preflight(700.0, 400.0, 16_000.0).unwrap();
    // Exactly at the line passes (<=).
    bp::stage05_planning::memory_preflight(600.0, 400.0, 1000.0).unwrap();
    // 1 MB over the line refuses.
    assert!(bp::stage05_planning::memory_preflight(600.0, 400.0, 999.0).is_err());
}

// ---------------------------------------------------------------------------
// 8. Disk-full simulation: an unwritable results root fails with a named Io
//    error BEFORE any stage runs (no partial junk, no crash).
// ---------------------------------------------------------------------------

#[test]
fn unwritable_results_root_is_a_named_io_error() {
    let root = TempRoot::new("px_fail_diskfull");
    healthy_dataset(&root.0, "set");
    // results_root under a FILE: create_dir_all must fail.
    let blocker = root.0.join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    let cfg = config(&root.0, "set", &blocker.join("results"));
    let hub = Arc::new(EventHub::new());
    let err = bp::run(cfg, hub).unwrap_err();
    assert_eq!(err.stage, "00-setup");
    assert!(matches!(err.kind, bp::ErrorKind::Io), "{err:?}");
}

// ---------------------------------------------------------------------------
// 9. Interrupted runs: a pre-set cancellation token stops the pipeline at the
//    first safe point — stages report Cancelled/Skipped, status Cancelled,
//    no panic, the run dir describes what happened.
// ---------------------------------------------------------------------------

#[test]
fn cancellation_stops_the_pipeline_safely() {
    let root = TempRoot::new("px_fail_cancel");
    healthy_dataset(&root.0, "set");
    // Install + request cancellation BEFORE the run (the global token is
    // serialized against the other pipeline tests via cancel_lock; run_pipeline
    // takes it too, so take it FIRST here and hold it across both steps).
    let _env = cancel_lock();
    let token = proxicord::events::CancellationToken::new();
    let _guard = proxicord::events::set_cancellation_token(token.clone());
    token.request();

    // Quiet run (no subscribers) — the pipeline must terminate quickly.
    let hub = Arc::new(EventHub::new());
    let summary =
        bp::run(config(&root.0, "set", &root.0.join("res")), hub).expect("run() must not error");
    assert_eq!(summary.status, RunStatus::Cancelled);
    // The discovery stage was cancelled before start; later stages skipped.
    assert!(summary.stages.iter().any(
        |r| r.stage == "01-discovery" && r.status == proxicord::events::StageStatus::Cancelled
    ));
    assert!(summary
        .stages
        .iter()
        .any(|r| r.stage == "10-results" && r.status == proxicord::events::StageStatus::Skipped));
    // No run dir was left behind claiming success.
    assert!(!root.0.join("res").join("summary.json").exists());
}

// ---------------------------------------------------------------------------
// 10. Corrupted ground truth: out-of-domain ids are refused (never silently
//     scored, never fabricated).
// ---------------------------------------------------------------------------

#[test]
fn corrupted_gt_ids_are_refused() {
    let root = TempRoot::new("px_fail_gt");
    let ds = root.0.join("set");
    std::fs::create_dir_all(&ds).unwrap();
    write_fvecs(&ds.join("base.fvecs"), 100, 16);
    write_fvecs(&ds.join("query.fvecs"), 6, 16);
    // GT with an id far outside [0, 100).
    let mut f = std::fs::File::create(ds.join("gt.ivecs")).unwrap();
    for i in 0..6 {
        f.write_all(&10i32.to_le_bytes()).unwrap();
        for j in 0..10i32 {
            let id = if i == 3 && j == 5 {
                99_999
            } else {
                (i * 10 + j) % 100
            };
            f.write_all(&id.to_le_bytes()).unwrap();
        }
    }
    drop(f);
    let summary = run_pipeline(config(&root.0, "set", &root.0.join("res")));
    assert_eq!(summary.status, RunStatus::Failed);
    let v = summary
        .stages
        .iter()
        .find(|r| r.stage == "03-validation")
        .unwrap();
    assert_eq!(v.status, proxicord::events::StageStatus::Failed);
}

// ---------------------------------------------------------------------------
// RA-002 closure: run-dir allocation is EXCLUSIVE under concurrency. The
// allocator creates the directory itself (create_dir, AlreadyExists advances
// the suffix) — two processes starting in the same second can no longer both
// see a free name and share one run dir.
// ---------------------------------------------------------------------------

#[test]
fn concurrent_run_dir_allocation_yields_distinct_dirs() {
    let root = TempRoot::new("px_fail_toctou");
    let root_path = root.0.join("res");
    // 8 threads x 4 allocations racing on the SAME root in the SAME second:
    // every caller must win its own exclusive create_dir.
    let mut handles = Vec::new();
    for _ in 0..8 {
        let rp = root_path.clone();
        handles.push(std::thread::spawn(move || {
            (0..4)
                .map(|_| bp::unique_run_dir(&rp).expect("allocation must succeed"))
                .collect::<Vec<_>>()
        }));
    }
    let mut all: Vec<std::path::PathBuf> = handles
        .into_iter()
        .flat_map(|h| h.join().expect("worker must not panic"))
        .collect();
    let total = all.len();
    all.sort();
    all.dedup();
    assert_eq!(
        all.len(),
        total,
        "all {total} allocated run dirs must be distinct"
    );
    // Exclusive creation means every allocated dir EXISTS on disk.
    for d in &all {
        assert!(d.is_dir(), "allocated dir must exist: {}", d.display());
    }
    // Same-second collisions are handled by -N suffixes, not shared dirs.
    let stems: std::collections::BTreeSet<String> = all
        .iter()
        .map(|d| d.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(
        stems.iter().any(|n| n.contains('-')),
        "suffixes must be used when the base second-stamp is taken"
    );
}

// ---------------------------------------------------------------------------
// The CLI --path promise, pinned at the pipeline level: an ARBITRARY folder
// (dataset = the folder path itself, the exact flow `--benchmark --path` and
// an L2_BENCH_DATASET folder path drive) must resolve roles from record
// CONTENT — misleading file names cannot fool it — and auto-scale the
// operating point from the discovered shape.
// ---------------------------------------------------------------------------

/// A folder with deliberately misleading names: the BASE corpus lives in
/// "queries.fvecs", the real queries in "corpus_dump.fvecs", the ground truth
/// in "neighbors.ivecs" (no 'gt' hint). Stage 02 decides by record content
/// (f32-vs-i32 semantics, record counts); names corroborate only.
#[test]
fn misleading_file_names_resolve_roles_by_content() {
    let root = TempRoot::new("px_fail_misleading");
    let ds = root.0.join("dataset folder"); // a space: any-folder reality
    std::fs::create_dir_all(&ds).unwrap();
    write_fvecs(&ds.join("queries.fvecs"), 400, 24); // BASE content, query-y name
    write_fvecs(&ds.join("corpus_dump.fvecs"), 12, 24); // QUERY content, dump name
    write_ivecs(&ds.join("neighbors.ivecs"), 12, 20, 400, 24); // GT content, no gt name

    let mut cfg = config(&root.0, "", &root.0.join("res"));
    cfg.dataset = ds.display().to_string(); // the --path flow: the folder IS the dataset
    let summary = run_pipeline(cfg);
    assert_eq!(
        summary.status,
        RunStatus::Succeeded,
        "{:?}",
        summary.warnings
    );

    let insp = summary.inspection.as_ref().expect("inspection recorded");
    assert_eq!(
        insp.base.file, "queries.fvecs",
        "largest float corpus wins the base role"
    );
    assert_eq!(insp.base.role, "base");
    assert!(insp.base.ambiguous, "the name mismatch must be disclosed");
    assert_eq!(insp.base_n, Some(400));
    assert_eq!(insp.query.as_ref().unwrap().file, "corpus_dump.fvecs");
    assert_eq!(insp.query.as_ref().unwrap().role, "query");
    assert_eq!(insp.query_n, Some(12));
    assert_eq!(insp.gt.as_ref().unwrap().file, "neighbors.ivecs");
    assert_eq!(insp.gt.as_ref().unwrap().role, "gt");
    assert_eq!(insp.gt_topk, Some(20));

    // The run measured recall against that content-derived GT.
    let recall = summary.recall.as_ref().unwrap();
    assert!(recall.measured, "{}", recall.methodology);
}

/// An unknown-shape folder: the certified>auto ladder resolves the
/// AUTO-SCALED point from the discovered shape (2000x64 -> nlist
/// round(2*sqrt(2000))=89, nprobe 89/16=5, rerank floor 200, subdim 8), and
/// the artifact lands in the run dir under a safe (non-rooted) file name.
#[test]
fn arbitrary_folder_auto_scales_the_operating_point() {
    let root = TempRoot::new("px_fail_autoscale");
    let ds = root.0.join("unknown-shape");
    std::fs::create_dir_all(&ds).unwrap();
    write_fvecs(&ds.join("base.fvecs"), 2000, 64);
    write_fvecs(&ds.join("query.fvecs"), 8, 64);
    write_ivecs(&ds.join("gt.ivecs"), 8, 100, 2000, 64);

    let mut cfg = config(&root.0, "", &root.0.join("res"));
    cfg.dataset = ds.display().to_string();
    let summary = run_pipeline(cfg);
    assert_eq!(
        summary.status,
        RunStatus::Succeeded,
        "{:?}",
        summary.warnings
    );

    let plan = summary.plan.as_ref().expect("the executed point recorded");
    assert_eq!(plan["source"], "auto_scaled", "{plan}");
    assert_eq!(plan["nlist"].as_u64(), Some(89), "{plan}");
    assert_eq!(plan["balanced_nprobe"].as_u64(), Some(5), "{plan}");
    assert_eq!(plan["balanced_rerank"].as_u64(), Some(200), "{plan}");
    assert_eq!(plan["subdim"].as_u64(), Some(8), "{plan}");

    // No certified artifact exists for an arbitrary folder: provenance is
    // fresh, and the artifact file name is the folder's final component (a
    // raw rooted path would have escaped the run dir on join).
    let artifact = summary
        .run_dir
        .join("artifacts")
        .join("unknown-shape.index");
    assert!(artifact.is_file(), "{}", artifact.display());
}

// ---------------------------------------------------------------------------
// The healthy control: the same harness with a good dataset SUCCEEDS and
// writes the full artifact set (proves the failure tests fail for the RIGHT
// reason).
// ---------------------------------------------------------------------------

#[test]
fn healthy_control_run_succeeds_with_full_artifacts() {
    let root = TempRoot::new("px_fail_control");
    healthy_dataset(&root.0, "set");
    // The control run uses the DEFAULT presentation (terminal + execution.log
    // + events.jsonl) to verify the artifact contract end to end.
    let mut cfg = config(&root.0, "set", &root.0.join("res"));
    cfg.default_subscribers = true;
    let summary = run_pipeline(cfg);
    assert_eq!(
        summary.status,
        RunStatus::Succeeded,
        "{:?}",
        summary.warnings
    );
    let run_dir = &summary.run_dir;
    for f in [
        "summary.json",
        "manifest.json",
        "metrics.csv",
        "events.jsonl",
        "execution.log",
    ] {
        assert!(run_dir.join(f).is_file(), "missing {f}");
    }
    // The events file is valid JSON Lines with the stable event tags.
    let events = std::fs::read_to_string(run_dir.join("events.jsonl")).unwrap();
    assert!(
        events.contains(r#""t":"stage_started""#),
        "events.jsonl must carry stage_started tags"
    );
    assert!(
        events.contains(r#""t":"completed""#),
        "events.jsonl must carry the completed tag"
    );
    // The execution log records the run (non-empty).
    let log = std::fs::read_to_string(run_dir.join("execution.log")).unwrap();
    assert!(
        log.contains("stage 01-discovery"),
        "execution.log must record stage lines"
    );
    assert!(run_dir.join("dataset").join("fingerprint.json").is_file());
    assert!(run_dir.join("dataset").join("inspection.json").is_file());
    assert!(run_dir.join("dataset").join("validation.json").is_file());
    assert!(run_dir.join("artifacts").join("set.index").is_file());
    assert!(run_dir.join("artifacts").join("artifact.json").is_file());
    // Verification: GT is present and healthy → Partial is allowed only for
    // recall-free runs; here everything verifies... except that a synthetic
    // run has no machine-profile artifact — status must be Succeeded with a
    // FullyVerified or Partial verification, never Failed.
    let verif = summary.verification.as_ref().unwrap();
    assert_ne!(
        proxicord::pipeline::benchmark::VerificationStatus::Failed,
        verif.status
    );
    // Recall was measured against the real GT.
    let recall = summary.recall.as_ref().unwrap();
    assert!(recall.measured);
    assert!(recall.methodology.contains("top-20"));
}
