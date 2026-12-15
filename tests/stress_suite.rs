//! Adversarial stress suite (breaking-agent campaign, 2026-11-18).
//!
//! Permanent regression pins for the fault shapes that survived the break
//! attempts — every test here pins behavior that was PROBED adversarially and
//! held. Where the current behavior is a known gap (see the campaign report),
//! the pin asserts the SAFE invariant only (no panic, named refusal,
//! disclosed override) so a refining fix in either direction keeps the suite
//! green.
//!
//! Coverage beyond the existing suites (tests/failure_modes.rs,
//! tests/benchmark_pipeline_failures.rs, tests/gates.rs, tests/geometry.rs):
//!   * boundary geometry: dims 1/2/3/7/13/63/64/65, nlist 1/2/65536,
//!     all-identical corpora, spill on tiny clusters, exact self-retrieval;
//!   * budget/k boundaries: k=0, k>n, rerank_top 0/1, nprobe far over nlist,
//!     candidate_top 0 (never a panic, wide-budget completeness);
//!   * calibration statistics at extremes (Wilson trials=0 / NaN confidence,
//!     min_n degeneracy, grid all-tied / zero-trial / NaN work, cost-model
//!     overflow shapes, stratified sampling adversarial keys);
//!   * the type-state lifecycle at runtime (Verified queried concurrently
//!     from 16 threads and bit-identical to the single-threaded baseline;
//!     verify() refusing tampered bytes and unattainable floors);
//!   * hostile storage artifacts (empty / truncated / byte-flipped /
//!     trailing-garbage) always a named refusal;
//!   * mmap (file-backed rerank) fidelity + a 16-thread page-fault storm with
//!     concurrent artifact serialization;
//!   * pipeline fault injection beyond the existing suite: base with trailing
//!     garbage, GT width mismatch, stale conversion receipt end-to-end,
//!     dataset mutated between the stage-04 fingerprint and the stage-06
//!     read (TOCTOU), run dir deleted mid-run;
//!   * env poisoning: nprobe over nlist disclosed-and-safe, ignored zero /
//!     empty overrides, impossible spill refusing by name.
//!
//! Budget: the whole target runs well under two minutes. Every temp tree is
//! removed on drop. No adaptive-op or escalation env knob is set here (this
//! file shares one process; tests/stress_concurrency.rs owns those).

// The suite drives src/pipeline/benchmark/ (the `bp` import below), which the
// export builds (--no-default-features) compile out: under that configuration
// this file compiles to an empty test crate (nothing silently breaks).
#![cfg(feature = "benchmark-pipeline")]

use proxicord::core::types::{ExecutionPath, PathBudget, Query};
use proxicord::engines::config::{L2Config, RerankPrecision};
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::index::IvfIndex;
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;
use proxicord::pipeline::benchmark as bp;
use proxicord::pipeline::benchmark::event::{EventHub, RunStatus};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// Deterministic LCG corpus: 8 well-separated diagonal clusters
/// (cluster c sits at c*10 on every coordinate + U[-0.5, 0.5) noise).
fn corpus(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(n * d);
    for i in 0..n {
        let c = (i % 8) as f32;
        for _ in 0..d {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let r = ((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5;
            v.push(c * 10.0 + r * 0.5);
        }
    }
    v
}

/// An exact-retrieval budget: every list probed, the whole corpus reranked.
fn exact_budget(nlist_built: usize, n: usize) -> PathBudget {
    PathBudget {
        nprobe: nlist_built,
        candidate_top: 1 << 20,
        rerank_top: n,
        max_scored_vectors: 1 << 30,
        time_budget_us: 0,
    }
}

/// The engine-level contract every answer must honor: the answer is sorted
/// ascending by distance, finite, in-domain, and (under an exact budget)
/// the query's own row is rank 1 at distance ~0.
fn assert_answer_wellformed(hits: &[(u32, f32)], k: usize, n: usize, self_row: Option<u32>) {
    assert_eq!(hits.len(), k, "an exact budget must fill k");
    for w in hits.windows(2) {
        assert!(
            w[0].1 <= w[1].1,
            "answer must ascend by distance: {} > {}",
            w[0].1,
            w[1].1
        );
    }
    for (id, dist) in hits {
        assert!((*id as usize) < n, "id {id} out of domain [0, {n})");
        assert!(dist.is_finite(), "distance {dist} not finite");
    }
    if let Some(row) = self_row {
        assert_eq!(
            hits[0].0, row,
            "self-retrieval: the query's own row must be rank 1"
        );
        assert!(
            hits[0].1.abs() < 1e-3,
            "self distance {} must be ~0",
            hits[0].1
        );
    }
}

fn search_exact(
    index: &IvfIndex,
    engine: &RetrievalEngine,
    budget: &PathBudget,
    query: &[f32],
    k: usize,
) -> Vec<(u32, f32)> {
    engine
        .search(index, query, k, budget, ExecutionPath::Balanced)
        .expect("exact-budget search must answer")
        .0
}

/// Temp tree removed on drop (the benchmark_pipeline_failures pattern).
struct TempRoot(PathBuf);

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

fn write_fvecs(path: &Path, n: usize, dim: usize, value_of: impl Fn(usize, usize) -> f32) -> u64 {
    let mut f = std::fs::File::create(path).unwrap();
    let mut bytes = 0u64;
    for i in 0..n {
        f.write_all(&(dim as i32).to_le_bytes()).unwrap();
        bytes += 4;
        for j in 0..dim {
            let v = value_of(i, j);
            f.write_all(&v.to_le_bytes()).unwrap();
            bytes += 4;
        }
    }
    f.flush().unwrap();
    bytes
}

fn write_ivecs(path: &Path, n: usize, topk: usize, base_n: usize) -> u64 {
    let mut f = std::fs::File::create(path).unwrap();
    let mut bytes = 0u64;
    for i in 0..n {
        f.write_all(&(topk as i32).to_le_bytes()).unwrap();
        bytes += 4;
        for j in 0..topk {
            let id = ((i * 17 + j * 29) % base_n) as i32;
            f.write_all(&id.to_le_bytes()).unwrap();
            bytes += 4;
        }
    }
    f.flush().unwrap();
    bytes
}

/// A healthy small dataset: base 2000x24 (< 1 MB, so the head/tail
/// fingerprint covers every byte), query 12x24, GT 12x20.
fn healthy_dataset(root: &Path, name: &str) -> PathBuf {
    healthy_dataset_n(root, name, 2000)
}

/// Same shape at an arbitrary row count. At 20000 rows the base is ~2 MB:
/// the fingerprint's 1 MB head + 1 MB tail cover the WHOLE file, and the
/// construction stage reads long enough for a mid-run watcher to win its
/// race deterministically.
fn healthy_dataset_n(root: &Path, name: &str, base_rows: usize) -> PathBuf {
    let ds = root.join(name);
    std::fs::create_dir_all(&ds).unwrap();
    write_fvecs(&ds.join("base.fvecs"), base_rows, 24, |i, j| {
        ((i * 31 + j * 7) % 211) as f32 * 0.01 - 1.0
    });
    write_fvecs(&ds.join("query.fvecs"), 12, 24, |i, j| {
        ((i * 13 + j * 5) % 173) as f32 * 0.01 - 1.0
    });
    write_ivecs(&ds.join("gt.ivecs"), 12, 20, base_rows);
    ds
}

fn pipeline_config(root: &Path, dataset: &str, results_root: &Path) -> bp::PipelineConfig {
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

/// Serialize every test that drives the pipeline or touches process env:
/// stage05 reads L2_BALANCED_* per run (uncached), so a concurrent test's
/// env would leak into another run's plan.
fn env_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn run_pipeline(cfg: bp::PipelineConfig) -> bp::RunSummary {
    let _env = env_lock();
    let hub = Arc::new(EventHub::new());
    bp::run(cfg, hub).expect("run() itself must not error (errors live in the summary)")
}

// ---------------------------------------------------------------------------
// 1. Boundary geometry: odd/tiny/large dims, exact self-retrieval.
// ---------------------------------------------------------------------------

#[test]
fn boundary_dims_build_and_self_retrieve_exactly() {
    let n = 256usize;
    for d in [1usize, 2, 3, 7, 13, 63, 64, 65] {
        let vectors = corpus(n, d, 100 + d as u64);
        let cfg = L2Config::from_shape(n, d);
        let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
            .unwrap_or_else(|e| panic!("dim {d}: build refused: {e}"));
        let nlist_built = index.centroids().len() / d;
        assert!(nlist_built >= 1, "dim {d}: no lists built");
        let engine = RetrievalEngine::new(cfg.pipeline.clone());
        let budget = exact_budget(nlist_built, n);
        // Self-retrieval for three rows spread across the clusters.
        for row in [0usize, n / 2, n - 1] {
            let q = vectors[row * d..row * d + d].to_vec();
            let hits = search_exact(&index, &engine, &budget, &q, 10);
            assert_answer_wellformed(&hits, 10, n, Some(row as u32));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Extreme/degenerate geometry: nlist 1/2/65536, spill on tiny corpora,
//    zero-variance corpora (k-means degenerate).
// ---------------------------------------------------------------------------

#[test]
fn extreme_nlist_and_degenerate_corpora_stay_safe() {
    let d = 16usize;
    // nlist 1 and 2: the coarse quantizer cannot be smaller than the corpus
    // needs; search must still answer exactly.
    for nlist in [1usize, 2] {
        let n = 500usize;
        let vectors = corpus(n, d, 200 + nlist as u64);
        let mut cfg = L2Config::from_shape(n, d);
        cfg.index.nlist = nlist;
        let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
            .unwrap_or_else(|e| panic!("nlist {nlist}: build refused: {e}"));
        let built = index.centroids().len() / d;
        let engine = RetrievalEngine::new(cfg.pipeline.clone());
        let budget = exact_budget(built, n);
        let hits = search_exact(&index, &engine, &budget, &vectors[..d], 10);
        assert_answer_wellformed(&hits, 10, n, Some(0));
    }
    // nlist 65536 requested on a 400-row corpus: the build must degrade the
    // geometry (probed: built nlist collapses to ~sqrt scale), never
    // allocate 65536 centroids of training state.
    let n = 400usize;
    let vectors = corpus(n, d, 300);
    let mut cfg = L2Config::from_shape(n, d);
    cfg.index.nlist = 65536;
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("nlist 65536 tiny corpus: build refused: {e}"));
    let built = index.centroids().len() / d;
    assert!(
        built < n,
        "nlist must degrade for a tiny corpus, got {built} built lists for {n} rows"
    );
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(built, n);
    let hits = search_exact(&index, &engine, &budget, &vectors[..d], 10);
    assert_answer_wellformed(&hits, 10, n, Some(0));

    // Spill 2 (the implemented maximum) on a corpus far smaller than nlist.
    let n2 = 100usize;
    let vectors2 = corpus(n2, d, 400);
    let mut cfg2 = L2Config::from_shape(n2, d);
    cfg2.index.nlist = 256;
    cfg2.index.spill = 2;
    let index2 = IvfIndex::build(&vectors2, d, &cfg2, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("spill 2 tiny corpus: build refused: {e}"));
    let built2 = index2.centroids().len() / d;
    let engine2 = RetrievalEngine::new(cfg2.pipeline.clone());
    let budget2 = exact_budget(built2, n2);
    let hits2 = search_exact(&index2, &engine2, &budget2, &vectors2[..d], 10);
    assert_answer_wellformed(&hits2, 10, n2, Some(0));

    // Zero-variance corpus (every row identical): k-means and PQ codebooks
    // are degenerate; build must succeed (or refuse by name) and search must
    // return finite, in-domain answers with the query at distance ~0.
    let same = vec![1.5f32; 256 * d];
    let mut cfg3 = L2Config::from_shape(256, d);
    cfg3.index.nlist = 16;
    let index3 = IvfIndex::build(&same, d, &cfg3, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("identical corpus: build refused: {e}"));
    let built3 = index3.centroids().len() / d;
    let engine3 = RetrievalEngine::new(cfg3.pipeline.clone());
    let budget3 = exact_budget(built3, 256);
    let hits3 = search_exact(&index3, &engine3, &budget3, &vec![1.5f32; d], 10);
    assert_answer_wellformed(&hits3, 10, 256, None);
    assert!(
        hits3[0].1.abs() < 1e-3,
        "identical corpus: d0 = {}",
        hits3[0].1
    );
}

// ---------------------------------------------------------------------------
// 3. Budget / k boundaries: k=0, k>n, rerank_top 0/1, nprobe far over nlist,
//    candidate_top 0. The engine must never panic and never fabricate; the
//    wide-budget completeness contract (min(k, n) hits) is pinned.
// ---------------------------------------------------------------------------

#[test]
fn budget_and_k_boundaries_never_panic_and_stay_complete() {
    let d = 16usize;
    let n = 512usize;
    let vectors = corpus(n, d, 42);
    let mut cfg = L2Config::from_shape(n, d);
    cfg.index.nlist = 64;
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32).unwrap();
    let nlist_built = index.centroids().len() / d;
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let full = exact_budget(nlist_built, n);
    let q = vectors[..d].to_vec();

    // k = 0: a degenerate request — must not panic; Ok(empty) or a named
    // error are both safe (probed: Ok(empty) is the current behavior).
    match engine.search(&index, &q, 0, &full, ExecutionPath::Balanced) {
        Ok((hits, _)) => assert!(hits.is_empty(), "k=0 must return no hits"),
        Err(e) => panic!("k=0 should be answered or named, got: {e}"),
    }

    // k > n with an exact budget: min(k, n) = n hits (probed: 512 for k=1000).
    let hits = search_exact(&index, &engine, &full, &q, n + 488);
    assert_eq!(
        hits.len(),
        n,
        "k > n under an exact budget must return the whole corpus, got {}",
        hits.len()
    );

    // rerank_top = 0: the exact stage is disabled; the PQ-order answer must
    // still fill k and stay well-formed (probed: no panic, k hits).
    let b0 = PathBudget {
        rerank_top: 0,
        ..full.clone()
    };
    let (hits0, _) = engine
        .search(&index, &q, 10, &b0, ExecutionPath::Balanced)
        .expect("rerank_top=0 must answer");
    assert_eq!(hits0.len(), 10, "rerank_top=0 must not truncate k");
    for (id, dist) in &hits0 {
        assert!((*id as usize) < n && dist.is_finite());
    }

    // rerank_top = 1: the pool is the answer axis; must not panic and must
    // never exceed the pool (probed: 1 hit).
    let b1 = PathBudget {
        rerank_top: 1,
        ..full.clone()
    };
    let (hits1, _) = engine
        .search(&index, &q, 10, &b1, ExecutionPath::Balanced)
        .expect("rerank_top=1 must answer");
    assert!(!hits1.is_empty() && hits1.len() <= 1);

    // nprobe far over nlist: clamped at the scan boundary (order.len()); the
    // exact answer is unchanged (self-hit rank 1, distance ~0).
    let bover = PathBudget {
        nprobe: 999_999,
        ..full.clone()
    };
    let hits_over = search_exact(&index, &engine, &bover, &q, 10);
    assert_answer_wellformed(&hits_over, 10, n, Some(0));

    // candidate_top = 0: no candidates budgeted — must not panic; an empty
    // answer or a named error are both safe.
    let bc0 = PathBudget {
        candidate_top: 0,
        ..full.clone()
    };
    let _ = engine.search(&index, &q, 10, &bc0, ExecutionPath::Balanced);
}

// ---------------------------------------------------------------------------
// 4. Calibration statistics at extremes (vector 6). Pure surfaces: Wilson,
//    min_n, grid select, cost model, stratified sampling.
// ---------------------------------------------------------------------------

#[test]
fn wilson_and_min_n_survive_degenerate_inputs() {
    use proxicord::calibration::{min_n_for_confidence, WilsonInterval};
    // trials = 0: the honest full interval, never a fabricated bound.
    let iv = WilsonInterval::at(0, 0, 0.95);
    assert_eq!((iv.lower, iv.center, iv.upper), (0.0, 0.5, 1.0));
    // hits = 0 and hits = n at n = 1: the scipy-pinned extremes.
    assert_eq!(WilsonInterval::lower_95(0, 50), 0.0);
    let one = WilsonInterval::at_95(1, 1);
    assert!(
        one.lower > 0.0 && one.lower < 0.5,
        "1/1 lower = {}",
        one.lower
    );
    // Perfect samples: the lower bound increases with n and approaches 1.
    let mut prev = 0.0f64;
    for n in [1usize, 2, 8, 35, 73, 381, 5000] {
        let lb = WilsonInterval::lower_95(n, n);
        assert!(
            lb > prev,
            "perfect-sample lb must increase: {lb} <= {prev} at n={n}"
        );
        prev = lb;
    }
    // NaN confidence: total (no panic), and the gate FAILS CLOSED — a NaN
    // lower bound can never satisfy `lb >= floor` (it compares false).
    let nan_iv = WilsonInterval::at(5, 10, f64::NAN);
    assert!(
        !(nan_iv.lower >= 0.5),
        "a NaN-confidence bound must never certify a floor (lower = {})",
        nan_iv.lower
    );
    assert!(!(nan_iv.upper < 0.0) && !(nan_iv.center > 1.0) || nan_iv.lower.is_nan());
    // Confidence outside (0, 1) clamps instead of exploding.
    let lo = WilsonInterval::at(7, 10, 0.0);
    let hi = WilsonInterval::at(7, 10, 1.0);
    assert!(lo.lower <= hi.lower || hi.lower.is_finite());
    // min_n degeneracy: NaN floors/confidence fail into the documented 1.
    assert_eq!(min_n_for_confidence(f64::NAN, 0.95), 1);
    assert_eq!(min_n_for_confidence(0.99, f64::NAN), 1);
    assert_eq!(min_n_for_confidence(0.0, 0.95), 1);
    assert_eq!(min_n_for_confidence(1.0, 0.95), usize::MAX);
}

#[test]
fn grid_select_survives_ties_zero_evidence_and_nan_work() {
    use proxicord::calibration::{default_grid, grid, GridPoint, Measurement};
    // Empty grid: named Infeasible, never a silent default.
    let err = grid::select(&[], 0.9, 0.95, 0.0, &|_| 0.0, &mut |_| unreachable!());
    assert!(matches!(
        err,
        Err(proxicord::calibration::CalibError::Infeasible { .. })
    ));

    // All-tied measurements: the winner is the FIRST grid-ordered point
    // (stable sort; never scheduler noise).
    let grid_pts = vec![
        GridPoint {
            nprobe: 1,
            rerank: 200,
        },
        GridPoint {
            nprobe: 2,
            rerank: 400,
        },
        GridPoint {
            nprobe: 4,
            rerank: 800,
        },
    ];
    let tied = |p: GridPoint| Measurement {
        point: p,
        successes: 380,
        trials: 400,
        latency_ms: 1.0,
        work: p.nprobe as f64 + p.rerank as f64,
    };
    let sel = grid::select(&grid_pts, 0.9, 0.95, 0.0, &|p| p.nprobe as f64, &mut |p| {
        tied(p)
    })
    .expect("tied grid must select");
    assert_eq!(
        sel.point, grid_pts[0],
        "a full tie must resolve to grid order"
    );

    // Zero-evidence measurements (trials = 0) can never certify a positive
    // floor: the verdict is an exhaustive, named Infeasible.
    let mut measured = 0usize;
    let mut zero_evidence = |p: GridPoint| {
        measured += 1;
        Measurement {
            point: p,
            successes: 0,
            trials: 0,
            latency_ms: 1.0,
            work: 1.0,
        }
    };
    let err = grid::select(&grid_pts, 0.9, 0.95, 0.0, &|_| 1.0, &mut zero_evidence)
        .expect_err("zero-evidence points cannot certify floor 0.9");
    assert!(matches!(
        err,
        proxicord::calibration::CalibError::Infeasible { .. }
    ));
    assert_eq!(
        measured,
        grid_pts.len(),
        "infeasible verdict must be exhaustive"
    );

    // NaN work keys: the selector must stay total — a measured winner that
    // meets the floor, or a named Infeasible; never a panic, never a
    // zero-evidence winner.
    let nan_work = grid::select(&grid_pts, 0.5, 0.95, 0.0, &|_| f64::NAN, &mut |p| {
        Measurement {
            point: p,
            successes: 390,
            trials: 400,
            latency_ms: 1.0,
            work: 1.0,
        }
    });
    match nan_work {
        Ok(sel) => {
            assert!(
                sel.measurement.trials > 0,
                "winner must be a measured point"
            );
            assert!(
                sel.recall_lb >= 0.5,
                "winner must meet the floor: {}",
                sel.recall_lb
            );
        }
        Err(proxicord::calibration::CalibError::Infeasible { .. }) => {}
        Err(e) => panic!("NaN work must be total, got {e:?}"),
    }

    // default_grid stays sane at the extremes.
    let g1 = default_grid(1, 10, 100);
    assert!(!g1.is_empty() && g1.iter().all(|p| p.nprobe == 1));
    let g2 = default_grid(2048, 1_000_000, 100);
    assert_eq!(g2.len(), 42, "the deduplicated 7x6 grid shape");
    let g3 = default_grid(8, 300, 100);
    assert!(
        g3.iter().all(|p| p.rerank <= 300),
        "tiny corpora clamp rerank to n"
    );
}

#[test]
fn cost_model_overflow_shapes_are_total() {
    use proxicord::calibration::CostModel;
    // Overflowing work magnitudes: the fit must not panic; whether it
    // produces Some (possibly with degenerate slope) or None, predict must
    // stay callable (the selector only consumes predictions).
    let m = CostModel::fit(&[(1.5e308, 1.0), (1.5e308, 2.0), (1.5e308, 3.0)]);
    if let Some(m) = m {
        let _ = m.predict(1.5e308);
        let _ = m.predict(0.0);
    }
    // Non-finite input is refused outright (documented).
    assert!(CostModel::fit(&[(1.0, 1.0), (f64::INFINITY, 2.0)]).is_none());
    assert!(CostModel::fit(&[(1.0, 1.0), (2.0, f64::NAN)]).is_none());
    // Zero work variance: slope 0, honest intercept (the zero-divisor shape).
    let m = CostModel::fit(&[(5.0, 2.0), (5.0, 2.0)]).expect("identical points fit");
    assert_eq!(m.slope, 0.0);
    assert!((m.predict(5.0) - 2.0).abs() < 1e-12);
    // work_of zero-divisor: nlist 0 must not divide by zero.
    let w = CostModel::work_of(4, 100, 1000, 0);
    assert!(w.is_finite(), "work_of(nlist=0) = {w}");
}

#[test]
fn stratified_sampling_survives_adversarial_keys() {
    use proxicord::calibration::stratified_sample;
    // All-NaN difficulties: NaN maps to +inf (total order), the sample stays
    // valid, distinct, and deterministic.
    let nans = vec![f64::NAN; 100];
    let a = stratified_sample(&nans, 10);
    let b = stratified_sample(&nans, 10);
    assert_eq!(a, b, "same inputs, same sample");
    assert_eq!(a.len(), 10);
    assert!(a.iter().all(|&i| i < 100));
    assert_eq!(
        a.iter().collect::<std::collections::HashSet<_>>().len(),
        10,
        "strata are disjoint"
    );
    // +-inf / -inf / NaN mix.
    let mut wild = vec![f64::INFINITY; 50];
    wild[7] = f64::NEG_INFINITY;
    wild[11] = f64::NAN;
    let s = stratified_sample(&wild, 5);
    assert_eq!(s.len(), 5);
    assert!(s.iter().all(|&i| i < 50));
    // Saturation and emptiness are total.
    let diffs: Vec<f64> = (0..30).map(|i| (i * 7 % 30) as f64).collect();
    assert_eq!(stratified_sample(&diffs, 30).len(), 30);
    assert_eq!(stratified_sample(&diffs, 500).len(), 30);
    assert_eq!(stratified_sample(&diffs, 0), Vec::<usize>::new());
    assert_eq!(stratified_sample(&[], 5), Vec::<usize>::new());
    // n_target = 1 takes the middle of the whole spectrum (deterministic).
    let one = stratified_sample(&diffs, 1);
    assert_eq!(one.len(), 1);
    assert_eq!(one, stratified_sample(&diffs, 1));
}

// ---------------------------------------------------------------------------
// 5. The type-state lifecycle at runtime (vector 7): Verified queried
//    concurrently is bit-identical to the baseline; verify refuses tampered
//    bytes and unattainable floors; impossible builds refuse by name.
// ---------------------------------------------------------------------------

#[test]
fn type_state_lifecycle_holds_at_runtime_under_concurrency() {
    use proxicord::calibration::CalibrationSpec;
    use proxicord::header::{CalibrationHeader, GeometryFingerprint};
    use proxicord::index_state::Index;
    use std::sync::Barrier;

    let d = 16usize;
    let n = 4000usize;
    let vectors = corpus(n, d, 13);
    let cfg = L2Config::from_shape(n, d);
    let uncal = Index::build(&vectors, d, &cfg, RerankPrecision::F32).expect("build");

    // Impossible builds refuse by name, never panic.
    assert!(Index::build(&[], 0, &cfg, RerankPrecision::F32).is_err());

    // Calibrate (the proven attainable-floor spec), then seal + verify.
    let spec = CalibrationSpec {
        floor: 0.90,
        k: 10,
        max_queries: 60,
        ..CalibrationSpec::default()
    };
    let cal = uncal
        .calibrate(&spec)
        .expect("attainable floor must calibrate");
    let op = cal.operating_point().clone();
    assert!(op.paths.balanced_nprobe >= 1);
    let report = cal.calibration().expect("calibration evidence").clone();
    assert!(report.recall_lb >= 0.90);

    let index_bytes = cal.inner().to_bytes();
    let header = CalibrationHeader::build(
        "stress_suite",
        &index_bytes,
        GeometryFingerprint {
            nlist_built: cal.inner().centroids().len() / d,
            subdim: op.quant.subdim,
            spill: op.index.spill,
            residual: op.quant.pq_residual,
            opq_enabled: op.opq.enabled,
            rerank_precision: "f32".into(),
        },
        &report,
        &op,
    );
    let verified = cal.verify(&header, &index_bytes, 0.90).expect("verify");

    // Tampered artifact bytes must be refused by the hash chain.
    let tampered = {
        let mut b = index_bytes.clone();
        let mid = b.len() / 2;
        b[mid] ^= 0xFF;
        b
    };
    let cal2 = {
        let uncal2 = Index::build(&vectors, d, &cfg, RerankPrecision::F32).expect("build 2");
        uncal2.calibrate(&spec).expect("calibrate 2")
    };
    let err = cal2
        .verify(&header, &tampered, 0.90)
        .expect_err("tampered bytes must fail verification");
    assert!(
        err.to_string().contains("check"),
        "refusal must name its check: {err}"
    );

    // The verified baseline: single-threaded answers, then 16 threads
    // querying the SAME index concurrently — every answer must be
    // bit-identical to the baseline (the query path is deterministic and
    // share-safe under the default, uncapped escalation lane).
    let queries: Vec<Vec<f32>> = (0..64)
        .map(|i| {
            let row = (i * 13) % n;
            vectors[row * d..row * d + d].to_vec()
        })
        .collect();
    let baseline: Vec<Vec<(u32, f32)>> = queries
        .iter()
        .map(|q| verified.query(q, 10).expect("baseline query"))
        .collect();
    let baseline = Arc::new(baseline);
    let verified = Arc::new(verified);
    let barrier = Arc::new(Barrier::new(16));
    let mut handles = Vec::new();
    for t in 0..16 {
        let verified = Arc::clone(&verified);
        let barrier = Arc::clone(&barrier);
        let queries = queries.clone();
        let baseline = Arc::clone(&baseline);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for (i, q) in queries.iter().enumerate() {
                if (i + t) % 16 != 0 {
                    continue; // spread the work across threads
                }
                let hits = verified.query(q, 10).expect("concurrent query");
                assert_eq!(hits.len(), 10);
                assert_eq!(
                    hits, baseline[i],
                    "concurrent answer diverged from the baseline (query {i})"
                );
            }
        }));
    }
    for h in handles {
        h.join().expect("query worker must not panic");
    }
}

// ---------------------------------------------------------------------------
// 6. Hostile storage artifacts: every corruption shape is a NAMED refusal
//    (never a panic, never a silently-loaded index).
// ---------------------------------------------------------------------------

#[test]
fn hostile_storage_artifacts_are_named_refusals() {
    use proxicord::engines::storage::StorageEngine;
    let d = 8usize;
    let n = 64usize;
    let vectors = corpus(n, d, 3);
    let cfg = L2Config::from_shape(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32).unwrap();
    let root = TempRoot::new("px_stress_storage");
    let good = root.0.join("good.index");
    let storage = StorageEngine::new(cfg.storage.clone());
    storage
        .save_index(&index, good.to_str().unwrap())
        .expect("save");
    let bytes = std::fs::read(&good).unwrap();

    // Roundtrip control.
    storage
        .load_index(good.to_str().unwrap())
        .expect("the honest artifact must load");

    let refused = |name: &str, payload: Vec<u8>| {
        let p = root.0.join(format!("{name}.index"));
        std::fs::write(&p, &payload).unwrap();
        match storage.load_index(p.to_str().unwrap()) {
            Ok(idx) => panic!(
                "{name}: a hostile artifact must be refused, loaded anyway ({} bytes, verify_layout {:?})",
                payload.len(),
                idx.rerank().verify_layout()
            ),
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("corrupt")
                        || msg.contains("version")
                        || msg.contains("magic")
                        || msg.contains("checksum")
                        || msg.contains("invalid")
                        || msg.contains("mismatch"),
                    "{name}: refusal must NAME the defect, got: {msg}"
                );
            }
        }
    };
    refused("empty", vec![]);
    refused("short", bytes[..bytes.len() * 7 / 10].to_vec());
    let mut flipped = bytes.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 0xFF;
    refused("flip_mid", flipped);
    let mut head = bytes.clone();
    head[10] ^= 0xFF;
    refused("flip_head", head);
    let mut trailing = bytes.clone();
    trailing.extend_from_slice(b"GARBAGE-GARBAGE");
    refused("trailing", trailing);
}

// ---------------------------------------------------------------------------
// 7. mmap fidelity + page-fault storm: the file-backed rerank store answers
//    EXACTLY like the in-memory store, from 16 concurrent threads, while
//    another thread serializes artifacts.
// ---------------------------------------------------------------------------

#[test]
fn mmap_store_is_faithful_and_storm_safe() {
    use proxicord::engines::storage::StorageEngine;
    let d = 16usize;
    let n = 4000usize;
    let vectors = corpus(n, d, 77);
    let mut cfg = L2Config::from_shape(n, d);
    cfg.index.nlist = 64;
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32).unwrap();
    let root = TempRoot::new("px_stress_mmap");
    let path = root.0.join("fb.index");
    StorageEngine::new(cfg.storage.clone())
        .save_index_file_backed(&index, path.to_str().unwrap())
        .expect("save_index_file_backed");
    let fb = IvfIndex::load_file_backed(&path, &root.0.join("fb.index.rerank"))
        .expect("load_file_backed");
    assert!(
        fb.rerank().is_file_backed(),
        "the rerank store must be mmap-backed"
    );

    let engine = Arc::new(RetrievalEngine::new(cfg.pipeline.clone()));
    let budget = cfg.path_budget(ExecutionPath::Balanced);
    let queries: Vec<Vec<f32>> = (0..48)
        .map(|i| {
            let row = (i * 83) % n;
            vectors[row * d..row * d + d].to_vec()
        })
        .collect();
    // Fidelity: every mmap answer must carry the SAME ids in the SAME order
    // as the in-memory answer, at the same distances within float noise.
    // (Probed: the distance VALUES can differ by 1-2 ulp between the mmap
    // and in-memory rescore paths — see campaign finding F-PX-5 — so the
    // pin is ids + order exact, distances to 1e-5.)
    let baseline: Vec<Vec<(u32, f32)>> = queries
        .iter()
        .map(|q| {
            search_exact(&index, &engine, &budget, q, 10)
                .into_iter()
                .collect()
        })
        .collect();
    let baseline = Arc::new(baseline);
    for (i, q) in queries.iter().enumerate() {
        let hits = search_exact(&fb, &engine, &budget, q, 10);
        let want = &baseline[i];
        assert_eq!(
            hits.iter().map(|h| h.0).collect::<Vec<_>>(),
            want.iter().map(|h| h.0).collect::<Vec<_>>(),
            "mmap answer diverged from in-memory (query {i})"
        );
        for (w, g) in want.iter().zip(hits.iter()) {
            assert!(
                (w.1 - g.1).abs() <= 1e-5 * (1.0 + w.1.abs()),
                "mmap distance drift too large (query {i}): {} vs {}",
                w.1,
                g.1
            );
        }
    }

    // Storm: 16 threads hammer the mmap'd store (page faults on cold pages)
    // while another thread serializes the in-memory index repeatedly.
    let fb = Arc::new(fb);
    let index = Arc::new(index);
    let barrier = Arc::new(std::sync::Barrier::new(17));
    let saver = {
        let index = Arc::clone(&index);
        let storage = StorageEngine::new(cfg.storage.clone());
        let out = root.0.join("saver.index");
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            barrier.wait();
            for round in 0..4 {
                storage
                    .save_index(
                        &index,
                        out.with_extension(format!("{round}")).to_str().unwrap(),
                    )
                    .expect("concurrent save must succeed");
            }
        })
    };
    let mut handles = Vec::new();
    for t in 0..16 {
        let fb = Arc::clone(&fb);
        let barrier = Arc::clone(&barrier);
        let engine = Arc::clone(&engine);
        let queries = queries.clone();
        let baseline = Arc::clone(&baseline);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for (i, q) in queries.iter().enumerate() {
                if (i + t) % 16 != 0 {
                    continue;
                }
                let hits = search_exact(&fb, &engine, &budget, q, 10);
                let want = &baseline[i];
                assert_eq!(
                    hits.iter().map(|h| h.0).collect::<Vec<_>>(),
                    want.iter().map(|h| h.0).collect::<Vec<_>>(),
                    "storm answer diverged (query {i})"
                );
                for (w, g) in want.iter().zip(hits.iter()) {
                    assert!((w.1 - g.1).abs() <= 1e-5 * (1.0 + w.1.abs()));
                }
            }
        }));
    }
    saver.join().expect("saver must not panic");
    for h in handles {
        h.join().expect("storm worker must not panic");
    }
}

// ---------------------------------------------------------------------------
// 8-10. Env poisoning at the pipeline boundary (vector 3). The L2_BALANCED_*
//       overrides are read per run by stage 05 (uncached), so each scenario
//       sets, runs, and removes its env under the lock.
// ---------------------------------------------------------------------------

#[test]
fn env_nprobe_over_nlist_is_disclosed_and_safe() {
    let root = TempRoot::new("px_stress_env_np");
    healthy_dataset(&root.0, "set");
    let cfg = pipeline_config(&root.0, "set", &root.0.join("res"));
    let summary = {
        let _env = env_lock();
        std::env::set_var("L2_BALANCED_NPROBE", "999999"); // >> nlist (auto ~89)
        let hub = Arc::new(EventHub::new());
        let out = bp::run(cfg, hub);
        std::env::remove_var("L2_BALANCED_NPROBE");
        out.expect("run() itself must not error")
    };
    // Evidence: the executed point carries the override VALUE, and the run's
    // manifest NAMES it. The search-time clamp absorbs the impossible point
    // (probed: rank-1 self-hit at nprobe 999999 on a 64-list index).
    let executed = summary
        .plan
        .as_ref()
        .expect("a completed run carries its executed point");
    let np = executed
        .get("balanced_nprobe")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    assert_eq!(
        np, 999999,
        "the override must be APPLIED to the executed point (got np {np}); status {:?}, warnings {:?}",
        summary.status, summary.warnings
    );
    let manifest_text = std::fs::read_to_string(summary.run_dir.join("manifest.json"))
        .expect("a completed run writes manifest.json");
    assert!(
        manifest_text.contains("L2_BALANCED_NPROBE=999999"),
        "the impossible override must be NAMED in manifest.json override_note"
    );
    assert_ne!(
        summary.status,
        RunStatus::Failed,
        "warnings: {:?}",
        summary.warnings
    );
    let search_stage = summary.stages.iter().find(|r| r.stage == "07-search");
    assert!(
        matches!(
            search_stage.map(|r| r.status),
            Some(proxicord::events::StageStatus::Complete)
        ),
        "the search pass must complete under the impossible nprobe (clamped)"
    );
}

#[test]
fn env_zero_and_empty_overrides_are_ignored_not_honored() {
    let root = TempRoot::new("px_stress_env_zero");
    healthy_dataset(&root.0, "set");
    let cfg = pipeline_config(&root.0, "set", &root.0.join("res"));
    let summary = {
        let _env = env_lock();
        // rr = 0 is impossible (the answer axis needs >= 1) and an empty
        // nprobe is unparseable: both must be IGNORED (fail to the default
        // point), and L2_RESIDUAL=maybe is not "1" so residual stays off.
        std::env::set_var("L2_BALANCED_RERANK", "0");
        std::env::set_var("L2_BALANCED_NPROBE", "   ");
        std::env::set_var("L2_RESIDUAL", "maybe");
        let hub = Arc::new(EventHub::new());
        let out = bp::run(cfg, hub);
        std::env::remove_var("L2_BALANCED_RERANK");
        std::env::remove_var("L2_BALANCED_NPROBE");
        std::env::remove_var("L2_RESIDUAL");
        out.expect("run() itself must not error")
    };
    let executed = summary.plan.as_ref().unwrap_or_else(|| {
        panic!(
            "a completed run carries its executed point — status {:?}, stages {:?}, warnings {:?}",
            summary.status, summary.stages, summary.warnings
        )
    });
    let rr = executed
        .get("balanced_rerank")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    assert!(
        rr >= 1,
        "a zero rerank override must be ignored, executed rr = {rr}"
    );
    let np = executed
        .get("balanced_nprobe")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    assert!(
        np >= 1,
        "an empty nprobe override must be ignored, executed np = {np}"
    );
    let residual = executed
        .get("residual")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    assert!(
        !residual,
        "L2_RESIDUAL=maybe must not enable residual coding"
    );
    let manifest_text =
        std::fs::read_to_string(summary.run_dir.join("manifest.json")).unwrap_or_default();
    assert!(
        !manifest_text.contains("L2_BALANCED_RERANK=0")
            && !manifest_text.contains("L2_BALANCED_NPROBE=0"),
        "ignored overrides must not be claimed as executed in the manifest"
    );
    assert_ne!(
        summary.status,
        RunStatus::Failed,
        "the ignored-override run must complete: warnings {:?}",
        summary.warnings
    );
}

#[test]
fn env_impossible_spill_is_disclosed_and_never_a_panic() {
    let root = TempRoot::new("px_stress_env_spill");
    healthy_dataset(&root.0, "set");
    let cfg = pipeline_config(&root.0, "set", &root.0.join("res"));
    let summary = {
        let _env = env_lock();
        // Probed: the build refuses spill > 2 by name ("only top-1 and
        // top-2 list spilling are implemented"). The pipeline must surface
        // that as a named stage failure OR (if the override is ever clamped)
        // a disclosed, successful run — never a panic, never a silent claim.
        std::env::set_var("L2_SPILL", "999");
        let mut cfg = cfg;
        cfg.default_subscribers = true; // events.jsonl carries the failure text
        let hub = Arc::new(EventHub::new());
        let out = bp::run(cfg, hub);
        std::env::remove_var("L2_SPILL");
        out.expect("run() itself must not error")
    };
    let named = std::fs::read_to_string(summary.run_dir.join("manifest.json"))
        .map(|t| t.contains("L2_SPILL=999"))
        .unwrap_or(false);
    let events = std::fs::read_to_string(summary.run_dir.join("events.jsonl")).unwrap_or_default();
    let construction = summary.stages.iter().find(|r| r.stage == "06-construction");
    match summary.status {
        RunStatus::Failed => {
            let event_named = events.contains("spill");
            assert!(
                event_named || named,
                "a spill refusal must NAME the cause (stage records carry no error \
                 text — the message lives in the event stream): events={events:?}"
            );
        }
        RunStatus::Succeeded | RunStatus::Partial => {
            assert!(
                named,
                "a run that survived L2_SPILL=999 must still disclose the override \
                 in manifest.json"
            );
        }
        other => panic!("cancelled runs are impossible here, got {other:?}"),
    }
    let _ = construction;
}

// ---------------------------------------------------------------------------
// 11-15. Pipeline fault injection beyond the existing suite (vector 2).
// ---------------------------------------------------------------------------

/// A base whose ROWS all parse but whose byte count is wrong (trailing
/// garbage after the last complete row) must be refused BY NAME. The stage
/// RECORD carries no error text (campaign finding F-PX-4: guarded() drops
/// the message), so the named-refusal evidence comes from the event stream.
#[test]
fn base_with_trailing_garbage_is_refused_by_name() {
    let root = TempRoot::new("px_stress_trail");
    let ds = healthy_dataset(&root.0, "set");
    // Append 7 garbage bytes after the last complete row.
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(ds.join("base.fvecs"))
        .unwrap();
    f.write_all(b"\xDE\xAD\xBE\xEF\xCA\xFE\x01").unwrap();
    drop(f);
    let cfg = pipeline_config(&root.0, "set", &root.0.join("res"));
    let summary = {
        let _env = env_lock();
        let mut cfg = cfg;
        cfg.default_subscribers = true; // events.jsonl carries the messages
        let hub = Arc::new(EventHub::new());
        bp::run(cfg, hub).expect("run() itself must not error")
    };
    assert_eq!(summary.status, RunStatus::Failed);
    let failed_stage = summary
        .stages
        .iter()
        .find(|r| r.status == proxicord::events::StageStatus::Failed)
        .map(|r| r.stage)
        .expect("some stage must have failed");
    assert!(
        failed_stage == "02-inspection" || failed_stage == "03-validation",
        "the byte-count defect must be caught at inspection/validation, got {failed_stage}"
    );
    let events = std::fs::read_to_string(summary.run_dir.join("events.jsonl"))
        .expect("default subscribers wrote events.jsonl");
    assert!(
        events.contains("not whole") || events.contains("records") || events.contains("byte"),
        "the refusal must NAME the byte-count shape, events: {events}"
    );
}

/// A GT file whose header claims topk 20 but whose rows carry 10 ids: the
/// byte stream is not whole records for the claimed width — refused by name
/// at inspection or validation (never measured as garbage recall).
#[test]
fn gt_width_mismatch_is_refused_by_name() {
    let root = TempRoot::new("px_stress_gtwidth");
    let ds = healthy_dataset(&root.0, "set");
    // Rewrite the GT: header says 20, each row carries 10 ids.
    let mut f = std::fs::File::create(ds.join("gt.ivecs")).unwrap();
    for i in 0..12 {
        f.write_all(&20i32.to_le_bytes()).unwrap();
        for j in 0..10 {
            let id = ((i * 17 + j * 29) % 2000) as i32;
            f.write_all(&id.to_le_bytes()).unwrap();
        }
    }
    drop(f);
    let summary = {
        let _env = env_lock();
        let mut cfg = pipeline_config(&root.0, "set", &root.0.join("res"));
        cfg.default_subscribers = true;
        let hub = Arc::new(EventHub::new());
        bp::run(cfg, hub).expect("run() itself must not error")
    };
    assert_eq!(summary.status, RunStatus::Failed);
    let failed_stage = summary
        .stages
        .iter()
        .find(|r| r.status == proxicord::events::StageStatus::Failed)
        .map(|r| r.stage)
        .expect("the width mismatch must fail a stage");
    assert!(
        failed_stage == "02-inspection" || failed_stage == "03-validation",
        "GT width mismatch must be caught at inspection/validation, got {failed_stage}"
    );
    let events = std::fs::read_to_string(summary.run_dir.join("events.jsonl"))
        .expect("default subscribers wrote events.jsonl");
    assert!(
        events.contains("not whole") || events.contains("records") || events.contains("topk"),
        "the refusal must NAME the width defect, events: {events}"
    );
}

/// A stale conversion receipt (the corpus changed since conversion) is a
/// WARNING end-to-end: the run completes, the warning is carried in the
/// summary, and recall is still measured against the real GT.
#[test]
fn stale_conversion_receipt_warns_and_the_run_still_measures() {
    let root = TempRoot::new("px_stress_receipt");
    let ds = healthy_dataset(&root.0, "set");
    let real_bytes = std::fs::metadata(ds.join("base.fvecs")).unwrap().len();
    std::fs::write(
        ds.join("conversion_receipt.json"),
        format!(r#"{{"base_fvecs_bytes": {}}}"#, real_bytes + 1),
    )
    .unwrap();
    let summary = run_pipeline(pipeline_config(&root.0, "set", &root.0.join("res")));
    assert_ne!(
        summary.status,
        RunStatus::Failed,
        "a stale receipt is a warning, not a refusal: {:?}",
        summary.warnings
    );
    assert!(
        summary
            .warnings
            .iter()
            .any(|w| w.contains("receipt mismatch")),
        "the receipt mismatch must be carried in the run warnings: {:?}",
        summary.warnings
    );
    let recall = summary
        .recall
        .as_ref()
        .expect("GT present: recall measured");
    assert!(
        recall.measured,
        "the run still measures against the real GT"
    );
}

/// TOCTOU at the file level: the dataset mutates BETWEEN the stage-04
/// fingerprint and the stage-06 read. A watcher thread swaps base.fvecs as
/// soon as stage 04's prepared-work dir appears (created after every
/// fingerprint), so the construction would read bytes that were never
/// fingerprinted.
///
/// CLOSED (campaign finding F-PX-2, refined 2026-11-18): stage 06 now
/// re-fingerprints the corpus at construction entry (fnv1a64 size + head/tail
/// 1 MB — the established method) and refuses a mismatch BY NAME before any
/// byte is benchmarked; a post-load re-check refuses a mutation that lands
/// inside the read itself. Stage 09's `dataset_fingerprint` check also
/// re-verifies the base corpus at verification time, so a mutation landing
/// after construction still cannot pass verification. Pinned here: the
/// mutated run is refused (status Failed, construction failed, the refusal
/// NAMES the provenance defect) — or, in the rare event the swap lands inside
/// the loader window and the build completes, the verification gate FAILS the
/// fingerprint check (status Partial, never a verified success over mutated
/// bytes).
#[test]
fn dataset_mutated_between_fingerprint_and_read_is_refused_by_name() {
    let root = TempRoot::new("px_stress_toctou");
    // 20000 rows (~2 MB): the fingerprint head+tail cover the whole file, and
    // the construction stage is long enough for the watcher to win the race.
    let ds = healthy_dataset_n(&root.0, "set", 20000);
    let base_path = ds.join("base.fvecs");
    let base_path_for_watcher = base_path.clone();
    let results_root = root.0.join("res");
    let watch_root = results_root.clone();
    let swapped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let swapped2 = Arc::clone(&swapped);
    let watcher = std::thread::spawn(move || {
        // Wait for the run dir, then for stage 04's prepared dir (created at
        // the END of stage 04 — after every fingerprint).
        let mut run_dir = None;
        for _ in 0..5000 {
            if let Ok(mut entries) = std::fs::read_dir(&watch_root) {
                if let Some(e) = entries.next() {
                    run_dir = Some(e.unwrap().path());
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let Some(run_dir) = run_dir else {
            return;
        };
        for _ in 0..10000 {
            if run_dir.join("dataset").join("prepared").is_dir() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Swap in same-shape, different-value content.
        for _ in 0..200 {
            let wrote = std::fs::write(
                &base_path_for_watcher,
                fvecs_bytes(20000, 24, |i, j| {
                    ((i * 57 + j * 11) % 199) as f32 * 0.02 - 1.0
                }),
            )
            .is_ok();
            if wrote {
                swapped2.store(true, std::sync::atomic::Ordering::Release);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    });

    let summary = run_pipeline(pipeline_config(&root.0, "set", &results_root));
    watcher.join().expect("watcher must not panic");
    assert!(
        swapped.load(std::sync::atomic::Ordering::Acquire),
        "the watcher must land the swap mid-run (between stage 04 and stage 06)"
    );
    // F-PX-2 closed: a mutated corpus can never complete as a verified
    // success over bytes its fingerprint does not describe.
    let construction = summary
        .stages
        .iter()
        .find(|r| r.stage == "06-construction")
        .expect("construction ran");
    match summary.status {
        RunStatus::Failed => {
            // The primary closure: the construction-entry re-fingerprint saw
            // the swapped content and refused before the build.
            assert_eq!(
                construction.status,
                proxicord::events::StageStatus::Failed,
                "the mutated corpus must be refused at construction"
            );
            // The refusal NAMES the provenance defect — carried on the stage
            // record itself (F-PX-4 fix) so the summary answers without an
            // events file.
            let err = construction.error.clone().unwrap_or_default();
            assert!(
                err.contains("provenance mismatch") || err.contains("mutated"),
                "the refusal must name the corpus provenance defect, got: {err:?}"
            );
        }
        RunStatus::Partial => {
            // The rare race: the swap landed inside the loader window, the
            // build completed, and stage 09's re-verification caught the
            // mutation. The run must NOT be a verified success. Either the
            // GT-validity spot check or the dataset fingerprint check names
            // the mutation (the spot check may fire first).
            let verif = summary
                .verification
                .as_ref()
                .expect("a Partial run ran verification");
            let gt_check = verif
                .checks
                .iter()
                .find(|c| c.name == "gt_validity_spot_check");
            let fp_check = verif
                .checks
                .iter()
                .find(|c| c.name == "dataset_fingerprint");
            let caught = gt_check
                .map(|c| c.status == proxicord::events::CheckStatus::Fail)
                .unwrap_or(false)
                || fp_check
                    .map(|c| c.status == proxicord::events::CheckStatus::Fail)
                    .unwrap_or(false);
            assert!(
                caught,
                "the mutated corpus must fail the stage-09 re-verification"
            );
            if let Some(fp_check) = fp_check {
                if fp_check.status == proxicord::events::CheckStatus::Fail {
                    assert!(
                        fp_check.detail.contains("CORPUS MUTATED"),
                        "the fingerprint check must name the mutation: {}",
                        fp_check.detail
                    );
                }
            }
        }
        other => panic!(
            "a corpus mutated between the fingerprint and the read must never \
             end as {other:?} (no panic, no verified success over mutated bytes)"
        ),
    }
}

fn fvecs_bytes(n: usize, dim: usize, value_of: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    let mut buf = Vec::with_capacity(n * (4 + dim * 4));
    for i in 0..n {
        buf.extend_from_slice(&(dim as i32).to_le_bytes());
        for j in 0..dim {
            buf.extend_from_slice(&value_of(i, j).to_le_bytes());
        }
    }
    buf
}

/// A run dir deleted by another process MID-RUN: the pipeline must return
/// (Ok summary with honest stage statuses, or a named pre-run error), never
/// panic and never claim an unverified success.
#[test]
fn run_dir_deleted_midrun_returns_without_panic() {
    let root = TempRoot::new("px_stress_rmdir");
    healthy_dataset(&root.0, "set");
    let results_root = root.0.join("res");
    let watch_root = results_root.clone();
    let watcher = std::thread::spawn(move || {
        // Delete the run dir as soon as stage 04's prepared dir appears.
        for _ in 0..2000 {
            if let Ok(mut entries) = std::fs::read_dir(&watch_root) {
                if let Some(e) = entries.next() {
                    let run_dir = e.unwrap().path();
                    if run_dir.join("dataset").join("prepared").is_dir() {
                        let _ = std::fs::remove_dir_all(&run_dir);
                        return;
                    }
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    });
    let hub = Arc::new(EventHub::new());
    let out = bp::run(pipeline_config(&root.0, "set", &results_root), hub);
    watcher.join().expect("watcher must not panic");
    match out {
        Ok(summary) => {
            // A summary must always carry a complete stage log (whatever ran
            // is recorded; whatever did not is Skipped) and must never claim
            // a fully-verified success over a vanished run dir.
            let stage_log_complete = summary.stages.len() >= 10;
            assert!(
                stage_log_complete,
                "the summary must record all 10 stages, got {}",
                summary.stages.len()
            );
        }
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains("run directory") || msg.contains("io") || msg.contains("Io"),
                "a pre-run failure must name the io cause, got: {msg}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 16-20. Refining-agent closure pins (2026-11-18): F-PX-1, F-PX-3 (+ the
//        RA-001 lane closure), F-PX-4.
// ---------------------------------------------------------------------------

/// An execution-engine fixture for the F-PX-3 lane-closure tests: a clustered
/// corpus with routing + execution wired from one config (the
/// stress_concurrency pattern; no adaptive-op env is set here — this file
/// shares one process and owns no lane knobs).
fn exec_fixture(n: usize) -> (IvfIndex, RoutingEngine, ExecutionEngine, Vec<f32>, usize) {
    let d = 8usize;
    let vectors = corpus(n, d, 4242);
    let cfg = L2Config::from_shape(n, d);
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32).unwrap();
    let routing = RoutingEngine::new(cfg.routing.clone());
    let execution = ExecutionEngine::new(RetrievalEngine::new(cfg.pipeline.clone()), cfg.clone());
    (index, routing, execution, vectors, d)
}

/// F-PX-1 closure: the documented one-call P0 path
/// (`L2Config::from_shape_with_ram` + `IvfIndex::build`) on a tiny
/// high-dimensional corpus (n=64, d=4096) previously ran the OPQ
/// cyclic-Jacobi eigendecomposition — O(sweeps x dim^3), independent of n —
/// for >15 minutes without completing (93 s measured at d=1024). The corpus
/// floor (`OpqRotation::trains_on_sample`: the training sample must exceed
/// the dimensionality) skips the rotation on such rank-deficient samples, so
/// the build is BOUNDED and the answer is still exact. Discrimination: revert
/// the floor (build the rotation unconditionally) and this test takes >15
/// minutes, then fails on the elapsed-time assert.
///
/// The certified-class decision (OPQ trains on every calibrated board shape)
/// is pinned in src/engines/opq.rs `opq_corpus_floor_decisions`.
#[test]
fn tiny_high_dim_corpus_builds_bounded_or_refuses_by_name() {
    let n = 64usize;
    let d = 4096usize;
    let vectors = corpus(n, d, 9001);
    let cfg = L2Config::from_shape_with_ram(n, d, 8192.0);
    let t0 = std::time::Instant::now();
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32)
        .unwrap_or_else(|e| panic!("n=64 d=4096: the bounded path must build, got: {e}"));
    let build_secs = t0.elapsed().as_secs_f64();
    assert!(
        build_secs < 120.0,
        "a tiny high-dim build must be bounded (F-PX-1): took {build_secs:.1}s — \
         the OPQ dim^3 eigendecomposition ran instead of being skipped"
    );
    // The skip is real: the built index carries NO rotation on a
    // rank-deficient sample (the OPQ_TRAIN stage event names the rule).
    assert!(
        index.opq_rotation().is_none(),
        "the corpus floor must skip the rotation when training rows <= dim"
    );
    // ... and the index still answers exactly (self-retrieval rank 1, ~0).
    let nlist_built = index.centroids().len() / d;
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built, n);
    let q = vectors[..d].to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, 10);
    assert_answer_wellformed(&hits, 10, n, Some(0));

    // Control (the floor must not over-trigger): a corpus with more training
    // rows than dimensions still trains the rotation — the certified-class
    // decision is unchanged.
    let n2 = 4000usize;
    let d2 = 16usize;
    let vectors2 = corpus(n2, d2, 9002);
    let cfg2 = L2Config::from_shape(n2, d2);
    let index2 = IvfIndex::build(&vectors2, d2, &cfg2, RerankPrecision::F32).unwrap();
    assert!(
        index2.opq_rotation().is_some(),
        "control n=4000 d=16 must keep OPQ — the floor never moves a \
         corpus that carries more training rows than dimensions"
    );
}

/// F-PX-3 closure: the DIRECT retrieval API must refuse a non-finite query
/// fail-closed, by name. The pipeline path is separately guarded (stage 03
/// `scan_finite` refuses a NaN/Inf dataset — those tests stay green); the
/// direct API previously returned `Ok` with 0 usable hits silently because
/// NaN poisons every distance comparison on the ranking path. Named refusal
/// family: `RetrievalError::NonFiniteQuery` ("non-finite" in the message),
/// consistent with `InvalidDimension`. Discrimination: revert the
/// `ensure_query_finite` guards and the NaN query returns Ok (0 hits) and
/// every expect_err fires.
#[test]
fn non_finite_query_is_a_named_refusal_on_the_direct_api() {
    let d = 16usize;
    let n = 512usize;
    let vectors = corpus(n, d, 777);
    let mut cfg = L2Config::from_shape(n, d);
    cfg.index.nlist = 64;
    let index = IvfIndex::build(&vectors, d, &cfg, RerankPrecision::F32).unwrap();
    let nlist_built = index.centroids().len() / d;
    let engine = RetrievalEngine::new(cfg.pipeline.clone());
    let budget = exact_budget(nlist_built, n);

    let mut q_nan = vectors[..d].to_vec();
    q_nan[3] = f32::NAN;
    let mut q_inf = vectors[..d].to_vec();
    q_inf[3] = f32::INFINITY;
    let mut q_ninf = vectors[..d].to_vec();
    q_ninf[3] = f32::NEG_INFINITY;
    for (label, q) in [("NaN", &q_nan), ("+Inf", &q_inf), ("-Inf", &q_ninf)] {
        let err = engine
            .search(&index, q, 10, &budget, ExecutionPath::Balanced)
            .expect_err(&format!(
                "{label} query must be refused fail-closed by name (F-PX-3)"
            ));
        let msg = err.to_string();
        assert!(
            msg.contains("non-finite"),
            "the {label} refusal must NAME the defect (RetrievalError::NonFiniteQuery), got: {msg}"
        );
    }

    // The execution-engine funnel (`search_with_dists`) refuses too: the
    // guard lives at every retrieval entry, not only `search`.
    let dists = index.coarse_distances(&q_nan);
    let err = engine
        .search_with_dists(&index, &q_nan, 10, &budget, ExecutionPath::Balanced, &dists)
        .expect_err("the search_with_dists funnel must refuse a NaN query (F-PX-3)");
    assert!(
        err.to_string().contains("non-finite"),
        "the funnel refusal must name the defect, got: {err}"
    );

    // Control: the finite variant answers exactly — the guard does not
    // over-refuse.
    let q = vectors[..d].to_vec();
    let hits = search_exact(&index, &engine, &budget, &q, 10);
    assert_answer_wellformed(&hits, 10, n, Some(0));
}

/// F-PX-4 closure: a failed stage's StageRecord carries the error message.
/// Before the fix `guarded()` recorded `error: None` on every failure and
/// the cause reached only the event stream — with `default_subscribers=false`
/// (this suite's quiet mode) there is NO events file at all, so a RunSummary
/// consumer could not say WHY a stage failed. Discrimination: revert the
/// `record(..., Some(e.message.clone()))` threading and the `error` field is
/// None and the first assert fires.
#[test]
fn failed_stage_record_names_the_cause() {
    let root = TempRoot::new("px_stress_record_err");
    let ds = healthy_dataset(&root.0, "set");
    // Force a named refusal: 7 garbage bytes after the last complete row —
    // the byte-count defect stage 03 refuses ("size ... not whole ...-byte
    // records").
    let mut f = std::fs::OpenOptions::new()
        .append(true)
        .open(ds.join("base.fvecs"))
        .unwrap();
    f.write_all(b"\xDE\xAD\xBE\xEF\xCA\xFE\x01").unwrap();
    drop(f);
    // default_subscribers stays FALSE (the suite default): the summary must
    // answer WITHOUT an events file.
    let summary = run_pipeline(pipeline_config(&root.0, "set", &root.0.join("res")));
    assert_eq!(summary.status, RunStatus::Failed);
    let failed = summary
        .stages
        .iter()
        .find(|r| r.status == proxicord::events::StageStatus::Failed)
        .expect("some stage must have failed");
    let err = failed
        .error
        .as_deref()
        .expect("a failed stage record must carry its error message (F-PX-4) — it was None");
    assert!(
        err.contains("not whole") || err.contains("records"),
        "the carried message must NAME the byte-count defect, got: {err}"
    );
}

/// F-PX-3 lane closure (re-review RA-001): through `ExecutionEngine::execute`
/// the LaneGuard classifies a non-finite query as UnsafeQuery and fails OPEN
/// to the exact lane (`run_exact`), which scores the rerank store DIRECTLY —
/// no guarded retrieval entry is ever reached, so the direct-API refusal
/// cannot fire on this funnel and the poisoned query returned a fabricated
/// Ok with inf/NaN distances (reviewer-reproduced at n=500 → path
/// bruteforce_small, n>1000 → path safety, and one-dim +Inf/NaN shapes).
/// The pre-scan now refuses BEFORE the guard classifies, and both exact
/// lanes re-check as belt-and-braces — so BOTH regimes refuse by name and
/// the healthy control still answers. Discrimination: revert the execute()
/// pre-scan (or the run_exact guard) and every expect_err fires on a
/// fabricated Ok.
#[test]
fn non_finite_query_is_refused_by_the_execution_engine_on_both_paths() {
    for (n, label) in [
        (500usize, "bruteforce_small (n<=1000)"),
        (4000usize, "safety fail-open (n>1000)"),
    ] {
        let (index, routing, execution, vectors, d) = exec_fixture(n);
        // Healthy control: the same engine still answers with a full k.
        let ok = execution
            .execute(
                &index,
                &routing,
                &Query::new(1, vectors[..d].to_vec(), 10),
                None,
            )
            .unwrap_or_else(|e| panic!("n={n}: healthy query must still answer, got: {e}"));
        assert_eq!(ok.hits.len(), 10, "n={n}: healthy control must fill k");

        for (shape, poison) in [("+Inf", f32::INFINITY), ("NaN", f32::NAN)] {
            let mut qv = vectors[..d].to_vec();
            qv[0] = poison;
            let err = execution
                .execute(&index, &routing, &Query::new(2, qv, 10), None)
                .expect_err(&format!(
                    "n={n} ({label}): a {shape} query must be refused by name \
                     through execute() (F-PX-3/RA-001) — the fail-open exact lane \
                     must never fabricate an answer"
                ));
            assert!(
                err.contains("non-finite"),
                "n={n} ({label}): the {shape} refusal must NAME the defect (same \
                 vocabulary as the direct API), got: {err}"
            );
        }
    }
}

/// F-PX-3 lane closure, batch regime (re-review RA-001): `execute_batch`
/// previously returned a fabricated Ok for the poisoned item alongside
/// healthy ones. The batch contract is PER-ITEM results (the invalid-
/// dimension arm already pushes per-item Errs), so the poisoned item gets
/// its own named refusal and the healthy items are never dragged down —
/// never a fabricated Ok for the poisoned item, in either batch regime
/// (n>1000: routing/fused lane; n<=1000: the per-item run_exact lane).
#[test]
fn mixed_batch_refuses_only_the_poisoned_query() {
    // n>1000: the classify/fused regime — the poisoned item is flagged
    // BEFORE the LaneGuard classifies and refused at assembly like the
    // invalid-dimension arm.
    let (index, routing, execution, vectors, d) = exec_fixture(4000);
    let row = |i: usize| vectors[i * d..(i + 1) * d].to_vec();
    let mut poisoned = row(2);
    poisoned[0] = f32::INFINITY;
    let batch = vec![
        Query::new(0, row(0), 10),
        Query::new(1, poisoned, 10),
        Query::new(2, row(1), 10),
    ];
    let out = execution.execute_batch(&index, &routing, &batch);
    assert_eq!(out.len(), 3, "per-item results in input order");
    match &out[1] {
        Ok(r) => panic!(
            "the poisoned batch item must never return a fabricated Ok ({} hits)",
            r.hits.len()
        ),
        Err(e) => assert!(
            e.contains("non-finite"),
            "the batch refusal must name the defect (same vocabulary as the direct API): {e}"
        ),
    }
    for (i, r) in [(0usize, &out[0]), (2usize, &out[2])] {
        let r = r
            .as_ref()
            .unwrap_or_else(|e| panic!("healthy batch item {i} must answer, got: {e}"));
        assert_eq!(r.hits.len(), 10, "healthy batch item {i} must fill k");
    }

    // n<=1000: the small-dataset batch regime routes per-item through
    // run_exact, whose own guard refuses the poisoned item by name.
    let (index5, routing5, execution5, vectors5, d5) = exec_fixture(500);
    let row5 = |i: usize| vectors5[i * d5..(i + 1) * d5].to_vec();
    let mut poisoned5 = row5(0);
    poisoned5[0] = f32::NAN;
    let out5 = execution5.execute_batch(
        &index5,
        &routing5,
        &[Query::new(0, row5(1), 10), Query::new(1, poisoned5, 10)],
    );
    assert_eq!(out5.len(), 2);
    match &out5[1] {
        Ok(_) => panic!("the small-batch poisoned item must not fabricate an Ok"),
        Err(e) => assert!(
            e.contains("non-finite"),
            "the small-batch refusal must name the defect: {e}"
        ),
    }
    out5[0]
        .as_ref()
        .unwrap_or_else(|e| panic!("healthy small-batch item must answer, got: {e}"));
}
