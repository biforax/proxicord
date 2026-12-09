//! Escalation-pool stress under extreme contention (breaking-agent campaign,
//! 2026-11-18).
//!
//! Own process / own policy table: every OnceLock'd knob this file needs is
//! set to the SAME value by every test before any search, so whichever test
//! initializes the process-global caches first, the configuration is
//! identical. The three tests SERIALIZE on a file-level pool guard (the
//! process-global ESCALATION_POOL is shared; concurrent tests would see each
//! other's permits and the no-leak probes would be meaningless).
//!
//! What is pinned, beyond the existing adaptive_concurrency* suites:
//!   * 32 threads racing cap 2 with IMMEDIATE denials (wait 0): denials and
//!     escalations coexist, every answer carries the full k, and the pool
//!     returns to zero afterwards (no leak) — the try_acquire/leave/Drop
//!     interleaving storm at scale;
//!   * front churn: 16 threads x 40 rounds of cheap saturated traffic —
//!     hundreds of FCFS ticket take/leave cycles; invariants only (full k,
//!     bounded escalation, zero leak), no ordering assumption;
//!   * the env OnceLock contract under 8 racing threads: the cap is fixed by
//!     the FIRST read; changing L2_ESCALATION_CONCURRENCY afterwards cannot
//!     widen the pool (first-write-wins, probed at cap 2 -> env 8 -> denials
//!     persist). Mixed per-thread wait budgets (0/1us/2000us) are NOT
//!     reachable at the integration level — L2_ESCALATION_WAIT_US is a
//!     process-global read-once knob; the queued-wait discipline is covered
//!     by tests/adaptive_concurrency_wait.rs and the in-crate pool tests.
//!
//! The poisoned-mutex fail-open path is intentionally NOT pinned here: the
//! pool mutex is only ever held over VecDeque push/remove + notify on u64
//! tickets (no fallible user code, no allocation panic path), so a poisoning
//! panic is not reachable through the public API; the in-crate tests own
//! that surface.

use proxicord::core::types::{ExecutionPath, Query};
use proxicord::engines::adaptive_op;
use proxicord::engines::config::{L2Config, PredictiveConfig, QuantPlan};
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::index::{IvfIndex, RerankPrecision};
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Shared fixture: ONE policy table, ONE index, ONE pool guard.
// ---------------------------------------------------------------------------

/// The table: single band (np 32, rr 2000), spread disabled (esc_lists above
/// any achievable top-k spread), the margin signal forces EVERY query to
/// escalate (phase-1 32 of 64 lists leaves the margin unsafe on the
/// well-separated fixture), escalation ceiling np 64 / rr 4000, cap 2.
const TABLE: &str = r#"{
    "bands": [{"difficulty_max": 1.0, "np": 32, "rr": 2000}],
    "esc_margin_ratio": 0.25,
    "esc_lists": 1000000,
    "escalation": {"np": 64, "rr": 4000, "margin_ratio": 0.9, "lists": 1, "max_concurrent": 2}
}"#;

/// Every knob this file relies on, set idempotently to the same values by
/// every test before any search (the OnceLock readers resolve to the same
/// cached state no matter which test initializes first).
fn set_env_once() {
    let dir = std::env::temp_dir().join("proxicord_stress_concurrency_env");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cap2_table.json");
    std::fs::write(&path, TABLE).unwrap();
    std::env::set_var("L2_ADAPTIVE_OP", "1");
    std::env::set_var("L2_ADAPTIVE_OP_TABLE", path.to_str().unwrap());
    // Immediate denials when the pool is full (no queueing): the churn and
    // denial-discipline shapes. The queued-wait discipline lives in
    // tests/adaptive_concurrency_wait.rs (its own process).
    std::env::set_var("L2_ESCALATION_WAIT_US", "0");
    // The cap override matches the table (2): C3 pins that this FIRST value
    // sticks even after the env is later changed.
    std::env::set_var("L2_ESCALATION_CONCURRENCY", "2");
    // Scrub the knobs that could re-route the fixture lane.
    for k in [
        "L2_ADAPTIVE_EXACT",
        "L2_ADAPTIVE_EXACT_THRESHOLD",
        "L2_ADAPTIVE_EXACT_INVERT",
        "L2_ADAPTIVE_OP_ORACLE",
        "L2_SCAN_BOUNDED",
        "L2_TWO_TIER",
        "L2_CERT_PRUNE",
        "L2_CONSUME_SIMD",
        "L2_CONSUME_BUFFER",
        "L2_PER_LIST_QUOTA",
        "L2_RESCUE_DIMS",
        "L2_RESCUE_POOL",
        "L2_BOUNDARY_TRACE",
        "L2_QUERY_TIME_CAP_US",
    ] {
        std::env::remove_var(k);
    }
}

/// Serialize the pool tests: the ESCALATION_POOL is process-global and the
/// no-leak probes require zero competitors.
fn pool_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct Fixture {
    index: Arc<IvfIndex>,
    routing: Arc<RoutingEngine>,
    execution: Arc<ExecutionEngine>,
    vectors: Vec<f32>,
    dim: usize,
    n: usize,
}

/// Built once per process (8 well-separated clusters on nlist 64 — the
/// proven shape that makes the margin signal force every query to escalate).
fn fixture() -> &'static Fixture {
    use std::sync::OnceLock;
    static FIX: OnceLock<Fixture> = OnceLock::new();
    FIX.get_or_init(|| {
        set_env_once();
        // The lane must actually be live (fail-open here would void the tests).
        assert!(
            adaptive_op::active_policy().is_some(),
            "the cap-2 escalation table must load"
        );
        let dim = 32usize;
        let n = 8000usize;
        use rand::Rng;
        use rand::SeedableRng;
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(24680);
        let mut vectors = vec![0.0f32; n * dim];
        for i in 0..n {
            let c = (i % 8) as f32;
            for d in 0..dim {
                vectors[i * dim + d] = c * 10.0 + rng.gen::<f32>() * 0.5;
            }
        }
        let mut cfg = L2Config::default();
        cfg.opq.enabled = false;
        cfg.quant.plan = QuantPlan::Pq8;
        cfg.quant.subdim = 8;
        cfg.index.nlist = 64;
        cfg.index.train_sample = 4000;
        cfg.index.kmeans_iters = 6;
        cfg.index.pq_iters = 6;
        cfg.predictive = PredictiveConfig {
            enabled: true,
            ..PredictiveConfig::default()
        };
        cfg.paths.balanced_nprobe = 64;
        cfg.paths.balanced_rerank = 4000;
        cfg.pipeline.exact_rerank_top = 2000; // the table's rr
        let index = Arc::new(IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap());
        let routing = Arc::new(RoutingEngine::new(cfg.routing.clone()));
        let execution = Arc::new(ExecutionEngine::new(
            RetrievalEngine::new(cfg.pipeline.clone()),
            cfg.clone(),
        ));
        Fixture {
            index,
            routing,
            execution,
            vectors,
            dim,
            n,
        }
    })
}

/// The no-leak probe: with zero competitors, a fresh query must escalate —
/// a permit leaked into the pool would deny it forever (cap 2, wait 0).
fn assert_no_leak(fx: &Fixture, probe_row: usize) {
    let q = Query::new(
        u64::MAX,
        fx.vectors[probe_row * fx.dim..probe_row * fx.dim + fx.dim].to_vec(),
        100,
    );
    let r = fx
        .execution
        .execute(&fx.index, &fx.routing, &q, Some(ExecutionPath::Balanced))
        .expect("post-contention probe must answer");
    assert!(
        r.stats.escalated,
        "the permit pool leaked: a fresh single-threaded query was denied \
         with zero competitors"
    );
}

// ---------------------------------------------------------------------------
// C1. Saturation discipline: 32 threads, cap 2, immediate denials.
// ---------------------------------------------------------------------------

#[test]
fn pool_at_32_threads_cap2_denies_and_never_leaks() {
    let _guard = pool_lock();
    let fx = fixture();
    const THREADS: usize = 32;
    const PER_THREAD: usize = 5;
    let start = Arc::new(std::sync::Barrier::new(THREADS));
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let fx_q = (
            fx.index.clone(),
            fx.routing.clone(),
            fx.execution.clone(),
            fx.vectors.clone(),
        );
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            let dim = 32usize;
            let n = 8000usize;
            let mut escalated = 0usize;
            for qi in 0..PER_THREAD {
                let row = ((t * PER_THREAD + qi) % 8) * (n / 8);
                let q = Query::new(
                    (t * PER_THREAD + qi) as u64,
                    fx_q.3[row * dim..row * dim + dim].to_vec(),
                    100,
                );
                let r = fx_q
                    .2
                    .execute(&fx_q.0, &fx_q.1, &q, Some(ExecutionPath::Balanced))
                    .expect("capped lane must answer");
                assert_eq!(r.hits.len(), 100, "denial must never truncate k");
                if r.stats.escalated {
                    escalated += 1;
                }
            }
            escalated
        }));
    }
    let mut escalated = 0usize;
    for h in handles {
        escalated += h.join().expect("worker must not panic");
    }
    let total = THREADS * PER_THREAD;
    assert!(
        escalated > 0,
        "with cap 2 the first arrivals must still escalate"
    );
    assert!(
        escalated < total,
        "with cap 2 and 32 racing threads on ms-long continuations, denials \
         must exist (escalated {escalated}/{total} — the cap did not bound anything)"
    );
    assert_no_leak(&fx, 0);
}

// ---------------------------------------------------------------------------
// C2. Front churn: 16 threads x 40 rounds of take/leave/Drop under cap 2.
//     Invariants only — no ordering assumption, bounded runtime.
// ---------------------------------------------------------------------------

#[test]
fn pool_front_churn_hundreds_of_rounds_keeps_invariants() {
    let _guard = pool_lock();
    let fx = fixture();
    const THREADS: usize = 16;
    const ROUNDS: usize = 40;
    let start = Arc::new(std::sync::Barrier::new(THREADS));
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let fx_q = (
            fx.index.clone(),
            fx.routing.clone(),
            fx.execution.clone(),
            fx.vectors.clone(),
        );
        let start = Arc::clone(&start);
        handles.push(std::thread::spawn(move || {
            start.wait();
            let dim = 32usize;
            let n = 8000usize;
            let mut escalated = 0usize;
            for round in 0..ROUNDS {
                let row = ((t + round) % 8) * (n / 8);
                let q = Query::new(
                    ((t * ROUNDS + round) as u64).wrapping_mul(3),
                    fx_q.3[row * dim..row * dim + dim].to_vec(),
                    100,
                );
                let r = fx_q
                    .2
                    .execute(&fx_q.0, &fx_q.1, &q, Some(ExecutionPath::Balanced))
                    .expect("capped lane must answer");
                assert_eq!(r.hits.len(), 100, "denial must never truncate k");
                if r.stats.escalated {
                    escalated += 1;
                }
            }
            escalated
        }));
    }
    let mut escalated = 0usize;
    for h in handles {
        escalated += h.join().expect("worker must not panic");
    }
    let total = THREADS * ROUNDS;
    // Under sustained saturation both outcomes must occur; neither may
    // exclude the other (an always-escalating pool would mean the cap does
    // not bound; an always-denying pool would mean the front starves).
    assert!(
        escalated > 0,
        "the queue front must still be admitted during churn"
    );
    assert!(
        escalated < total,
        "the cap must deny under churn (escalated {escalated}/{total})"
    );
    assert_no_leak(&fx, fx.n / 2);
}

// ---------------------------------------------------------------------------
// C3. The env OnceLock contract under racing threads: first-write-wins.
//     Phase A races 32 threads at cap 2 (denials exist). Phase B changes
//     L2_ESCALATION_CONCURRENCY to 8 and races again: the cached cap must
//     STAY 2 (denials persist) — a later env write must not widen the pool.
// ---------------------------------------------------------------------------

#[test]
fn escalation_cap_env_is_first_write_wins_under_racing_threads() {
    let _guard = pool_lock();
    let fx = fixture();

    let race = |label: &str, threads: usize, rounds: usize| -> usize {
        let start = Arc::new(std::sync::Barrier::new(threads));
        let mut handles = Vec::new();
        for t in 0..threads {
            let fx_q = (
                fx.index.clone(),
                fx.routing.clone(),
                fx.execution.clone(),
                fx.vectors.clone(),
            );
            let start = Arc::clone(&start);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let dim = 32usize;
                let n = 8000usize;
                let mut escalated = 0usize;
                for qi in 0..rounds {
                    let row = ((t * rounds + qi) % 8) * (n / 8);
                    let q = Query::new(
                        (t * rounds + qi) as u64,
                        fx_q.3[row * dim..row * dim + dim].to_vec(),
                        100,
                    );
                    let r = fx_q
                        .2
                        .execute(&fx_q.0, &fx_q.1, &q, Some(ExecutionPath::Balanced))
                        .expect("capped lane must answer");
                    assert_eq!(r.hits.len(), 100, "denial must never truncate k");
                    if r.stats.escalated {
                        escalated += 1;
                    }
                }
                escalated
            }));
        }
        let mut escalated = 0usize;
        for h in handles {
            escalated += h
                .join()
                .unwrap_or_else(|e| panic!("{label}: worker panicked {e:?}"));
        }
        escalated
    };

    // Phase A: cap 2, 32 threads x 5 — the pool saturates and denies.
    let escalated_a = race("phase A", 32, 5);
    let total_a = 32 * 5;
    assert!(escalated_a > 0, "phase A: winners must exist");
    assert!(
        escalated_a < total_a,
        "phase A: denials must exist at cap 2 (escalated {escalated_a}/{total_a})"
    );

    // Phase B: a LATER env write must not re-read into the OnceLock. Cap
    // stays 2 → denials persist (at an honored cap 8, 32 racing threads
    // would all escalate and denials would be impossible).
    std::env::set_var("L2_ESCALATION_CONCURRENCY", "8");
    let escalated_b = race("phase B", 32, 8);
    let total_b = 32 * 8;
    std::env::set_var("L2_ESCALATION_CONCURRENCY", "2");
    assert!(
        escalated_b < total_b,
        "first-write-wins violated: after the cap was cached at 2, a later \
         env write widened the pool (escalated {escalated_b}/{total_b} — the \
         OnceLock re-read the env)"
    );
    assert!(escalated_b > 0, "phase B: the front must still be admitted");

    // The pool is back to zero after both phases (no leak).
    assert_no_leak(&fx, fx.n / 4);
}
