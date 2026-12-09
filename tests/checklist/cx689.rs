//! Shared fixtures for checklist author-range items 151-185 (Concurrency,
//! Thread Safety & Lock Contention), 216-245 (Memory Safety, Sanitizer &
//! Resource Stress) and 246-280 (Adversarial Data, Distribution Shift &
//! Scale Stress).
//!
//! Re-exports the two house fixture sets so every item file needs a single
//! import (`use crate::cx689::*;`):
//! - `px_common.rs` (items 1-60 range): seeded LCG corpora, exact budgets,
//!   f64 references, brute-force parity helpers;
//! - `common.rs` (items 126-150/186-215/281-310 range): engine builds, the
//!   bounded deadlock detector, the poison-safe global/build locks, the
//!   counters reader and the absence-pin helpers.
//!
//! Engine reality honored here: proxicord is a build-once IVF-PQ8+OPQ+F16
//! engine with a READ-AFTER-BUILD concurrency model — the mutable surface on
//! a shared engine is the shadow write path (`add_vectors` / `merge_shadow` /
//! `remove_vectors`) plus serialize (`save_index`); the index itself is
//! immutable once built. Concurrency rows ride exactly that surface. Every
//! concurrency/memory test uses the FORCED-CPU backend (`build_engine_cpu`)
//! where lane contracts matter: the auto plan may select the GPU/OpenCL lane
//! on this host and those lane contracts are a CPU `ExecutionEngine` contract.
//! Deterministic; no engine source is touched.

#![allow(dead_code)]

// House retrieval-level fixtures (corpora, budgets, references).
pub use crate::px_common::{
    assert_self_rank1, assert_wellformed, brute_f64, build, corpus, exact_budget, fast_cfg,
    l2sq_f32_seq, l2sq_f64, lcg, nlist_built, normalized, recall_at, row, search_exact, uniform,
    ExecutionPath, IvfIndex, L2Config, PathBudget, Query, RerankPrecision, RetrievalEngine,
};

// The cat5/7/10 range fixtures (engine builds, detectors, locks, absence pins).
pub use crate::common::{
    assert_config_free_of, assert_hits_sorted_unique, build_engine, build_engine_cpu, build_lock,
    completes_within, corpus_lcg, exact_topk, f16_config, global_lock, read_counter, small_config,
    subdim_for, synthetic,
};

// The engine facade + core types.
pub use proxicord::api::ProxicordEngine;
pub use proxicord::core::types::SearchStats;

// ---------------------------------------------------------------------------
// Build helpers with cancel-window retry
// ---------------------------------------------------------------------------
// The cooperative cancellation token is a PROCESS-GLOBAL surface (held under
// `build_lock` during items 177/245's cancel windows). Builds in OTHER tests
// of the same binary that race such a window are legitimately refused with
// the named "cancelled at a safe point" error — the engine is correct; the
// harness just shares one token. These wrappers retry briefly on exactly
// that error (builds are deterministic, so a retry is the same build); any
// other refusal surfaces immediately.

const CANCEL_ERR: &str = "cancel";

fn retry_sleep(attempt: u32) {
    std::thread::sleep(std::time::Duration::from_millis(250 * (attempt as u64 + 1)));
}

/// Retrying replacement for `common::build_engine_cpu` (FORCED-CPU engine).
pub fn engine_cpu(n: usize, dim: usize, seed: u64) -> ProxicordEngine {
    let data = synthetic(n, dim, (n / 8).max(2), seed);
    let cfg = small_config(n, dim);
    for attempt in 0..10u32 {
        let mut e =
            ProxicordEngine::with_backend(cfg.clone(), proxicord::runtime::BackendKind::Cpu);
        match e.build(data.clone(), dim) {
            Ok(_) => return e,
            Err(err) if err.contains(CANCEL_ERR) => retry_sleep(attempt),
            Err(err) => panic!("checklist CPU engine build must succeed: {err}"),
        }
    }
    panic!("engine_cpu: build kept hitting the cancel window (token stuck?)");
}

/// Retrying replacement for `px_common::build` (IvfIndex over F32 rerank).
pub fn ix_build(vectors: &[f32], dim: usize, cfg: &L2Config) -> IvfIndex {
    for attempt in 0..10u32 {
        match IvfIndex::build(vectors, dim, cfg, RerankPrecision::F32) {
            Ok(ix) => return ix,
            Err(e) if e.to_string().contains(CANCEL_ERR) => retry_sleep(attempt),
            Err(e) => panic!("build must succeed for a finite corpus: {e}"),
        }
    }
    panic!("ix_build: build kept hitting the cancel window (token stuck?)");
}

/// Retrying `IvfIndex::build_streaming_chunked`.
pub fn ix_build_streaming<F>(
    n: usize,
    dim: usize,
    cfg: &L2Config,
    chunk_rows: usize,
    fetch_row: &F,
) -> IvfIndex
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    for attempt in 0..10u32 {
        match IvfIndex::build_streaming_chunked(
            n,
            dim,
            cfg,
            RerankPrecision::F32,
            chunk_rows,
            fetch_row,
        ) {
            Ok(ix) => return ix,
            Err(e) if e.to_string().contains(CANCEL_ERR) => retry_sleep(attempt),
            Err(e) => panic!("streaming build must succeed for a finite corpus: {e}"),
        }
    }
    panic!("ix_build_streaming: build kept hitting the cancel window (token stuck?)");
}

/// Retrying `ProxicordEngine::build` on an already-constructed engine.
pub fn engine_build(e: &mut ProxicordEngine, data: Vec<f32>, dim: usize) {
    for attempt in 0..10u32 {
        match e.build(data.clone(), dim) {
            Ok(_) => return,
            Err(err) if err.contains(CANCEL_ERR) => retry_sleep(attempt),
            Err(err) => panic!("checklist engine build must succeed: {err}"),
        }
    }
    panic!("engine_build: build kept hitting the cancel window (token stuck?)");
}

// ---------------------------------------------------------------------------
// Concurrency helpers
// ---------------------------------------------------------------------------

/// One reader worker's report: successful searches, named errors, and
/// per-query wall latencies in milliseconds.
pub struct ReaderReport {
    pub ok: usize,
    pub errs: Vec<String>,
    /// Wall latency of every successful search, milliseconds.
    pub lat_ms: Vec<f64>,
    /// The hit lists (parallel to `lat_ms`) — determinism pins compare these
    /// against the single-threaded baseline.
    pub answers: Vec<Vec<(u32, f32)>>,
}

impl ReaderReport {
    pub fn total(&self) -> usize {
        self.ok + self.errs.len()
    }
    pub fn p99_ms(&self) -> f64 {
        let mut v = self.lat_ms.clone();
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[((v.len() as f64 * 0.99) as usize).min(v.len() - 1)]
    }
}

/// Reader worker body: run `iters` searches (cycling `queries`), each timed.
pub fn reader_body(
    e: &ProxicordEngine,
    queries: &[Vec<f32>],
    iters: usize,
    k: usize,
) -> ReaderReport {
    let mut rep = ReaderReport {
        ok: 0,
        errs: Vec::new(),
        lat_ms: Vec::new(),
        answers: Vec::new(),
    };
    for i in 0..iters {
        let q = &queries[i % queries.len()];
        let t0 = std::time::Instant::now();
        match e.search(q, k) {
            Ok(r) => {
                rep.lat_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                rep.answers
                    .push(r.hits.iter().map(|h| (h.id, h.distance)).collect());
                rep.ok += 1;
            }
            Err(err) => rep.errs.push(err),
        }
    }
    rep
}

/// Spawn `threads` reader workers on one shared engine handle and join them.
pub fn run_readers(
    e: std::sync::Arc<ProxicordEngine>,
    queries: std::sync::Arc<Vec<Vec<f32>>>,
    threads: usize,
    iters_per_thread: usize,
    k: usize,
) -> Vec<ReaderReport> {
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let e = e.clone();
        let q = queries.clone();
        handles.push(std::thread::spawn(move || {
            reader_body(&e, &q, iters_per_thread, k)
        }));
    }
    handles
        .into_iter()
        .map(|h| h.join().expect("reader thread"))
        .collect()
}

/// Wall-clock queries-per-second of `iters` sequential searches (single thread).
pub fn qps_single(e: &ProxicordEngine, queries: &[Vec<f32>], iters: usize, k: usize) -> f64 {
    let t0 = std::time::Instant::now();
    let mut done = 0usize;
    for i in 0..iters {
        let _ = e.search(&queries[i % queries.len()], k);
        done += 1;
    }
    let dt = t0.elapsed().as_secs_f64();
    if dt <= 0.0 {
        0.0
    } else {
        done as f64 / dt
    }
}

/// Aggregate QPS of a completed multi-threaded reader run.
pub fn qps_of(reports: &[ReaderReport]) -> f64 {
    let total: usize = reports.iter().map(|r| r.total()).count();
    let max_wall = reports
        .iter()
        .map(|r| r.lat_ms.iter().sum::<f64>())
        .fold(0.0f64, f64::max);
    if max_wall <= 0.0 {
        0.0
    } else {
        total as f64 / max_wall
    }
}

/// Per-query latency (ms) measured with the engine's own wall clock — used
/// by the tail-latency rows so the reported numbers come from the engine's
/// SearchStats, not just the test harness.
pub fn timed_search(
    e: &ProxicordEngine,
    q: &[f32],
    k: usize,
) -> (Result<SearchStats, String>, f64) {
    let t0 = std::time::Instant::now();
    let r = e.search(q, k).map(|s| s.stats);
    (r, t0.elapsed().as_secs_f64() * 1000.0)
}

// ---------------------------------------------------------------------------
// Process / memory helpers
// ---------------------------------------------------------------------------

/// Instantaneous process RSS in MB (the engine's own gate probe).
pub fn rss_mb() -> f64 {
    proxicord::utils::simd::resident_memory_mb()
}

/// Process peak RSS high-water mark in MB.
pub fn peak_rss_mb() -> f64 {
    proxicord::utils::simd::peak_resident_memory_mb()
}

// ---------------------------------------------------------------------------
// Child-process legs (the process-global env-cache rows: 231, 222)
// ---------------------------------------------------------------------------

/// Re-exec THIS test binary with `--exact <test_name>` under the given env
/// overrides, waiting at most `secs`. Returns true when the child exits with
/// success. Used by the rows that must observe a process-global read-once
/// env cache (`L2_CONSUME_SIMD`, the counting-allocator window) in a FRESH
/// single-test process: in-process toggling is impossible (first read wins,
/// cached forever) and a parallel suite would pollute any in-process
/// measurement, so the legs run as dedicated child processes.
pub fn run_child_leg(
    test_name: &str,
    env_set: &[(&str, &str)],
    env_remove: &[&str],
    secs: u64,
) -> bool {
    let exe = std::env::current_exe().expect("current test binary");
    let mut cmd = std::process::Command::new(&exe);
    // The filter is a unique test-fn name (substring match over full test
    // paths) — `--exact` would require the full module::fn path.
    cmd.arg(test_name)
        .arg("--test-threads=1")
        .env_remove("RUST_LOG");
    for (k, v) in env_set {
        cmd.env(k, v);
    }
    for k in env_remove {
        cmd.env_remove(k);
    }
    // The child must know it is a leg, not a suite run (its #[test] body
    // no-ops without the marker so the ordinary suite pass does nothing).
    cmd.env("PX_CHECKLIST_CHILD", "1");
    let Ok(mut child) = cmd.spawn() else {
        return false;
    };
    // Bounded wait: poll, then kill — a wedged child must never wedge the
    // suite (the house rule the bounded detectors honor).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(secs);
    loop {
        match child.try_wait() {
            Ok(Some(st)) => return st.success(),
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
            Err(_) => return false,
        }
    }
}

/// True when this process is a child leg spawned by [`run_child_leg`].
pub fn is_child_leg() -> bool {
    std::env::var("PX_CHECKLIST_CHILD").is_ok()
}

// ---------------------------------------------------------------------------
// Adversarial-data helpers (category 9)
// ---------------------------------------------------------------------------

/// Gaussian-ish cluster corpus around given centers (deterministic LCG):
/// row i sits at `centers[i % centers.len()]` + U[-spread, spread) noise.
pub fn clustered_around(centers: &[Vec<f32>], n: usize, spread: f32, seed: u64) -> Vec<f32> {
    let d = centers[0].len();
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(n * d);
    for i in 0..n {
        let c = &centers[i % centers.len()];
        for j in 0..d {
            out.push(c[j] + lcg(&mut s) * 2.0 * spread);
        }
    }
    out
}

/// Zipfian-ish index sampler: with probability `hot_frac` draw from the hot
/// pool (`hot_len` rows at the FRONT of the corpus), else uniformly. The
/// drawn VALUES are query-vector indices.
pub fn zipf_index(hot_frac: f64, hot_len: usize, n: usize, s: &mut u64) -> usize {
    let r = lcg(s) as f64 + 0.5; // [-0.5, 0.5) -> [-0.5, 0.5); rescale below
    let u = (r + 0.5).clamp(0.0, 0.999_999);
    if u < hot_frac {
        (u * 1_000_000.0) as usize % hot_len.max(1)
    } else {
        ((u * 1_000_000.0) as usize) % n
    }
}

/// The engine's public IVF list sizes (rows per list), from the public
/// `list_offsets` — the list-size-bound invariant rows (item 274).
pub fn list_sizes(index: &IvfIndex) -> Vec<usize> {
    let off = index.list_offsets();
    off.windows(2).map(|w| (w[1] - w[0]) as usize).collect()
}

/// Nearest-centroid list for every row, recomputed EXTERNALLY from the
/// public centroid matrix — the nearest-list assignment invariant (273).
/// Returns (row, argmin_centroid, engine_assigned_list) triples; the engine's
/// assignment is read from the public `list_ids` position table.
pub fn assignment_audit(index: &IvfIndex, vectors: &[f32]) -> Vec<(usize, usize, usize)> {
    let d = index.dim;
    let nlist = index.nlist;
    let cents = index.centroids();
    let n = vectors.len() / d;
    // Engine assignment: list c owns list_ids[offset[c]..offset[c+1]].
    let off = index.list_offsets();
    let ids = index.list_ids();
    let mut engine_list = vec![usize::MAX; n];
    for c in 0..nlist {
        for &row_id in &ids[off[c] as usize..off[c + 1] as usize] {
            let r = row_id as usize;
            if r < n && engine_list[r] == usize::MAX {
                engine_list[r] = c;
            }
        }
    }
    let mut audit = Vec::with_capacity(n);
    for r in 0..n {
        let v = &vectors[r * d..(r + 1) * d];
        let mut best = 0usize;
        let mut bd = f32::MAX;
        for c in 0..nlist {
            let cd = l2sq_f64(&cents[c * d..(c + 1) * d], v) as f32;
            if cd < bd {
                bd = cd;
                best = c;
            }
        }
        audit.push((r, best, engine_list[r]));
    }
    audit
}
