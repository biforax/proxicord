//! Shared fixtures for the 310-item adversarial checklist suites
// The helpers serve DIFFERENT cat modules; a given compilation unit uses a
// subset, so unused-in-this-cat is expected, not a defect.
#![allow(dead_code)]
//! (author-agent range: items 126-150, 186-215, 281-310).
//!
//! House rules honored here:
//! - deterministic: every corpus, query and fuzz stream is ChaCha8/LCG seeded;
//! - bounded: standard builds are small (n <= 4000, dim <= 16) and fuzz loops
//!   are capped inside the test;
//! - poison-safe: process-global-state tests hold [`global_lock`] (the
//!   `tests/failure_modes.rs` `hmac_env_guard` pattern);
//! - temp cleanup: every test uses `tempfile::tempdir` or a `target/`-relative
//!   scratch dir it removes at the end.

use proxicord::api::ProxicordEngine;
use proxicord::core::types::Candidate;
use proxicord::engines::config::{L2Config, RerankPrecision};
use proxicord::engines::index::IvfIndex;
use rand::Rng;
use rand::SeedableRng;
use std::path::Path;

// ---------------------------------------------------------------------------
// Corpora
// ---------------------------------------------------------------------------

/// Deterministic clustered corpus (the same shape the engine's own tests use).
pub fn synthetic(n: usize, dim: usize, clusters: usize, seed: u64) -> Vec<f32> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let c = (i % clusters) as f32;
        for d in 0..dim {
            out[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.5;
        }
    }
    out
}

/// The LCG corpus the calibration fixtures (src/load.rs, tests/failure_modes.rs)
/// use — byte-identical fixture behavior for the calibration-dependent pins.
pub fn corpus_lcg(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    let mut v = Vec::with_capacity(n * d);
    for _ in 0..n * d {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        v.push(((s >> 33) as f32) / (1u32 << 31) as f32 - 0.5);
    }
    v
}

// ---------------------------------------------------------------------------
// Configs + builds
// ---------------------------------------------------------------------------

/// The largest divisor of `dim` in [1..=8] — a build-safe subdim for the
/// checklist's standard dimensionalities (16, 32).
pub fn subdim_for(dim: usize) -> usize {
    [8usize, 4, 2, 1]
        .into_iter()
        .find(|s| dim.is_multiple_of(*s))
        .unwrap_or(1)
}

/// The checklist's standard build config: small nlist + short k-means (fast,
/// deterministic debug-profile builds) and an F32 exact rerank store so
/// distance pins can be bit-exact.
pub fn small_config(n: usize, dim: usize) -> L2Config {
    let mut cfg = L2Config::default();
    cfg.index.nlist = 16;
    cfg.index.train_sample = n.min(512);
    cfg.index.kmeans_iters = 3;
    cfg.index.pq_iters = 3;
    cfg.quant.subdim = subdim_for(dim);
    cfg.quant.rerank_precision = RerankPrecision::F32;
    cfg.quant.pq_residual = false;
    cfg.index.spill = 1;
    let _ = n;
    cfg
}

/// F16 rerank variant (the prewarm/mmap lane pins).
pub fn f16_config(n: usize, dim: usize) -> L2Config {
    let mut cfg = small_config(n, dim);
    cfg.quant.rerank_precision = RerankPrecision::F16;
    cfg
}

/// Build an `IvfIndex` directly (no engine: no hardware auto-tune, no mode
/// claim — the byte-identity pins need exactly this). Acquired under the
/// build window (F-BK-2) so a parallel cancellation window cannot refuse it.
pub fn build_index(n: usize, dim: usize, seed: u64) -> IvfIndex {
    let data = synthetic(n, dim, (n / 8).max(2), seed);
    ix_build_locked(&data, dim, &small_config(n, dim))
}

/// Build an engine-backed index (the API-level pins).
pub fn build_engine(n: usize, dim: usize, seed: u64) -> ProxicordEngine {
    let mut e = ProxicordEngine::new(small_config(n, dim));
    e.build(synthetic(n, dim, (n / 8).max(2), seed), dim)
        .expect("checklist engine build");
    e
}

/// Engine-backed index on the FORCED-CPU backend — the lane-contract pins
/// (bruteforce_small / pipeline path names) are CPU ExecutionEngine contracts;
/// on a GPU-equipped host the auto plan dispatches to the GPU lane whose
/// stats.path differs, so those pins force the CPU golden path explicitly.
pub fn build_engine_cpu(n: usize, dim: usize, seed: u64) -> ProxicordEngine {
    let mut e =
        ProxicordEngine::with_backend(small_config(n, dim), proxicord::runtime::BackendKind::Cpu);
    e.build(synthetic(n, dim, (n / 8).max(2), seed), dim)
        .expect("checklist CPU engine build");
    e
}

/// Bounded engine-defect detector: run `body` on a spawned thread and wait at
/// most `secs`. Returns true when the body COMPLETED. Used to pin the
/// `add_vectors_with_ids` self-deadlock finding (F-CL-3) without wedging the
/// suite: the leaked thread stays blocked on the dedicated engine's lock —
/// which is exactly why the detector uses a throwaway engine.
pub fn completes_within<F: FnOnce() + Send + 'static>(body: F, secs: u64) -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        body();
        let _ = tx.send(());
    });
    rx.recv_timeout(std::time::Duration::from_secs(secs)).is_ok()
}

/// Build + calibrate + persist the load.rs calibration fixture (the known-good
/// parameters the verified-load tests use). Returns the index path.
pub fn calibrated_fixture(dir: &Path, name: &str) -> std::path::PathBuf {
    use proxicord::calibration::CalibrationSpec;
    use proxicord::index_state::Index;
    use proxicord::load::write_header_sidecar_for;

    let n = 4000;
    let d = 16;
    let index_path = dir.join(format!("{name}.index"));
    let cfg = L2Config::from_shape(n, d);
    let data = corpus_lcg(n, d, 21);
    let built = IvfIndex::build(&data, d, &cfg, RerankPrecision::F32).expect("fixture build");
    std::fs::write(&index_path, built.to_bytes()).expect("write index");
    let spec = CalibrationSpec {
        floor: 0.90,
        k: 10,
        max_queries: 60,
        ..CalibrationSpec::default()
    };
    let cal = Index::build(&data, d, &cfg, RerankPrecision::F32)
        .expect("fixture build")
        .calibrate(&spec)
        .expect("feasible calibration");
    let report = cal.calibration().expect("report").clone();
    write_header_sidecar_for(&index_path, name, &built, &report).expect("sidecar");
    index_path
}

// ---------------------------------------------------------------------------
// Test-side brute force (the differential reference)
// ---------------------------------------------------------------------------

/// Scalar exact L2 top-k over a row-major corpus — the reference implementation
/// the differential pins compare against.
pub fn exact_topk(corpus: &[f32], dim: usize, q: &[f32], k: usize) -> Vec<(u32, f32)> {
    let n = corpus.len() / dim;
    let mut hits: Vec<(u32, f32)> = (0..n)
        .map(|i| {
            let row = &corpus[i * dim..(i + 1) * dim];
            let mut d = 0.0f32;
            for j in 0..dim {
                let diff = row[j] - q[j];
                d += diff * diff;
            }
            (i as u32, d)
        })
        .collect();
    hits.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    hits.truncate(k);
    hits
}

// ---------------------------------------------------------------------------
// Assertions
// ---------------------------------------------------------------------------

/// Results must be distance-sorted and free of duplicate ids (checklist 108/109).
pub fn assert_hits_sorted_unique(hits: &[Candidate]) {
    for w in hits.windows(2) {
        assert!(
            w[0].distance <= w[1].distance,
            "hits not sorted: {} > {}",
            w[0].distance,
            w[1].distance
        );
    }
    let mut ids: Vec<u32> = hits.iter().map(|h| h.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(
        ids.len(),
        hits.len(),
        "duplicate ids inside one result list: {:?}",
        hits
    );
}

/// Read one named counter from a metrics snapshot.
pub fn read_counter(snap: &proxicord::core::interfaces::MetricsSnapshot, name: &str) -> u64 {
    snap.counters
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| *v)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Process-global discipline
// ---------------------------------------------------------------------------

/// Poison-safe lock for tests that touch process-global state (env vars, the
/// retrieval-mode claim, the cancellation token) — the
/// `tests/failure_modes.rs` `hmac_env_guard` pattern: a panicked holder must
/// not wedge the suite, so poison is recovered instead of propagated.
pub fn global_lock() -> std::sync::MutexGuard<'static, ()> {
    static GLOBAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GLOBAL.lock().unwrap_or_else(|p| p.into_inner())
}

/// Serializes build-sensitive windows (the cooperative-cancellation test holds
/// this across its token-set -> build -> restore window so no parallel test's
/// build observes the process-global cancellation flag).
pub fn build_lock() -> std::sync::MutexGuard<'static, ()> {
    static BUILD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    BUILD.lock().unwrap_or_else(|p| p.into_inner())
}

// ---------------------------------------------------------------------------
// Build acquisition under the shared build window (F-BK-2, 2026-11-19)
// ---------------------------------------------------------------------------
// The cooperative CancellationToken is a PROCESS-GLOBAL surface: it is armed
// only inside item 308's `build_lock()` window (see also items 177/245), but
// ANY build racing such a window is legitimately refused with the named
// "cancelled at a safe point" error — the engine is correct, the harness
// shares one token. cat10's build tests (283/294/305...) used to acquire
// their builds bare, so a parallel test_308 window turned them red
// spuriously (breaker evidence: 3/12 anomalous cat10 runs at 32 threads).
// The *_locked wrappers below are the cat10 acquisition path:
//   (a) hold `build_lock()` for the WHOLE build, so a wrapper build can
//       never overlap a token window, and
//   (b) retry exactly the named cancel error a bounded number of times
//       (builds are deterministic, so a retry is the same build) — belt and
//       braces for any other arming context.
// Any other refusal surfaces immediately. No assertion changes — only the
// build acquisition path differs from `build_engine` / `build_engine_cpu` /
// bare `IvfIndex::build`.

const CANCEL_ERR: &str = "cancel";

fn retry_cancel_sleep(attempt: u32) {
    std::thread::sleep(std::time::Duration::from_millis(
        250 * (attempt as u64 + 1),
    ));
}

/// `build_engine` acquired under the build window (auto-id engine, auto
/// backend plan).
pub fn build_engine_locked(n: usize, dim: usize, seed: u64) -> ProxicordEngine {
    let _window = build_lock();
    let data = synthetic(n, dim, (n / 8).max(2), seed);
    let cfg = small_config(n, dim);
    for attempt in 0..10u32 {
        let mut e = ProxicordEngine::new(cfg.clone());
        match e.build(data.clone(), dim) {
            Ok(_) => return e,
            Err(err) if err.contains(CANCEL_ERR) => retry_cancel_sleep(attempt),
            Err(err) => panic!("checklist engine build must succeed: {err}"),
        }
    }
    panic!("build_engine_locked: build kept hitting the cancel window (token stuck?)");
}

/// `build_engine_cpu` (FORCED-CPU backend) acquired under the build window.
pub fn build_engine_cpu_locked(n: usize, dim: usize, seed: u64) -> ProxicordEngine {
    let _window = build_lock();
    let data = synthetic(n, dim, (n / 8).max(2), seed);
    let cfg = small_config(n, dim);
    for attempt in 0..10u32 {
        let mut e = ProxicordEngine::with_backend(
            cfg.clone(),
            proxicord::runtime::BackendKind::Cpu,
        );
        match e.build(data.clone(), dim) {
            Ok(_) => return e,
            Err(err) if err.contains(CANCEL_ERR) => retry_cancel_sleep(attempt),
            Err(err) => panic!("checklist CPU engine build must succeed: {err}"),
        }
    }
    panic!("build_engine_cpu_locked: build kept hitting the cancel window (token stuck?)");
}

/// `IvfIndex::build` (F32 rerank store) acquired under the build window —
/// the direct-index build sites with caller-configured geometry.
pub fn ix_build_locked(vectors: &[f32], dim: usize, cfg: &L2Config) -> IvfIndex {
    let _window = build_lock();
    for attempt in 0..10u32 {
        match IvfIndex::build(vectors, dim, cfg, RerankPrecision::F32) {
            Ok(ix) => return ix,
            Err(e) if e.to_string().contains(CANCEL_ERR) => retry_cancel_sleep(attempt),
            Err(e) => panic!("checklist IvfIndex build must succeed: {e}"),
        }
    }
    panic!("ix_build_locked: build kept hitting the cancel window (token stuck?)");
}

/// `ProxicordEngine::build` on an already-constructed engine, under the
/// build window (the checklist's manual-construction engine sites).
pub fn engine_build_locked(e: &mut ProxicordEngine, data: Vec<f32>, dim: usize) {
    let _window = build_lock();
    for attempt in 0..10u32 {
        match e.build(data.clone(), dim) {
            Ok(_) => return,
            Err(err) if err.contains(CANCEL_ERR) => retry_cancel_sleep(attempt),
            Err(err) => panic!("checklist engine build must succeed: {err}"),
        }
    }
    panic!("engine_build_locked: build kept hitting the cancel window (token stuck?)");
}

// ---------------------------------------------------------------------------
// The N/A structural pin: proxicord has NO metadata-filter surface
// ---------------------------------------------------------------------------

fn collect_keys(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::Object(m) => {
            for (k, sub) in m {
                out.push(k.clone());
                collect_keys(sub, out);
            }
        }
        serde_json::Value::Array(a) => {
            for x in a {
                collect_keys(x, out);
            }
        }
        _ => {}
    }
}

/// The honest N/A pin for the metadata-filtering / hybrid-search rows: the
/// engine GENUINELY lacks the surface this checklist row targets. Asserted
/// structurally so the N/A is executable, not a stub:
/// 1. the BMP op surface carries only the 8 retrieval ops (no filter op);
/// 2. capabilities name no metadata/hybrid/attribute/payload feature;
/// 3. the serialized L2Config carries no metadata/payload/attribute section.
pub fn assert_no_metadata_surface(item: u32) {
    assert_config_free_of(item, &["metadata", "hybrid", "attribute", "payload"]);
    let ops = retrieval_ops(item);
    assert_eq!(
        ops.len(),
        8,
        "item {item}: unexpected op surface {ops:?}"
    );
}

/// The honest N/A pin for persistence rows targeting surfaces proxicord does
/// not have (WAL, fsync toggle, compaction): the capabilities list and the
/// serialized L2Config (including the StorageConfig section) must name none
/// of the given surface terms.
pub fn assert_config_free_of(item: u32, terms: &[&str]) {
    use proxicord::engine_interface::BmpEngine;
    let e = ProxicordEngine::new(small_config(64, 16));
    for cap in e.capabilities() {
        let l = cap.to_lowercase();
        for bad in terms {
            assert!(
                !l.contains(bad),
                "item {item}: capability '{cap}' names the '{bad}' surface — \
                 this N/A row must be revisited"
            );
        }
    }
    let value = serde_json::to_value(&e.config).expect("config serializes");
    let mut keys = Vec::new();
    collect_keys(&value, &mut keys);
    for k in &keys {
        let l = k.to_lowercase();
        for bad in terms {
            assert!(
                !l.contains(bad),
                "item {item}: config key '{k}' names the '{bad}' surface — \
                 this N/A row must be revisited"
            );
        }
    }
}

/// The engine's complete BMP op surface (the 8 retrieval ops, nothing else).
pub fn retrieval_ops(item: u32) -> Vec<u16> {
    use proxicord::engine_interface::BmpEngine;
    let e = ProxicordEngine::new(small_config(64, 16));
    let known = [
        proxicord::engine_interface::OP_SEARCH,
        proxicord::engine_interface::OP_EXACT_SEARCH,
        proxicord::engine_interface::OP_INFO,
        proxicord::engine_interface::OP_METRICS,
        proxicord::engine_interface::OP_BUILD_REPORT,
        proxicord::engine_interface::OP_ADD,
        proxicord::engine_interface::OP_MERGE,
        proxicord::engine_interface::OP_DELETE,
    ];
    let ops = e.supported_operations();
    for op in &ops {
        assert!(
            known.contains(op),
            "item {item}: op {op:#06x} is outside the retrieval op set — \
             if this surface changed, the N/A rows must be revisited"
        );
    }
    ops
}
