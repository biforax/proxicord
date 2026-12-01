//! Escalation concurrency cap behavior test (measured defect 1, 2026-11-13).
//!
//! Own process: the policy lane's OnceLock is process-global, so this target
//! resolves its own table (spread-forced escalation + `max_concurrent: 1`).
//!
//! What is asserted, and why it is deterministic enough to gate:
//!   * 8 barrier-started threads race ONE permit while every escalation
//!     costs a 64-list extension + rr4000 rerank (~ms). A thread that finds
//!     the pool full completes at its phase-1 band — denials are therefore
//!     guaranteed under contention, and the total escalated count must sit
//!     strictly below the query count while staying >= 1.
//!   * Every answer must still carry the full k hits (a denial changes the
//!     operating point, never the answer's completeness).
//!   * The permit pool must return to zero (no leak): after the concurrent
//!     phase, a single-threaded query must escalate again (with cap 1 a
//!     leaked permit would deny it forever).

use proxicord::core::types::{ExecutionPath, Query};
use proxicord::engines::adaptive_op;
use proxicord::engines::config::{L2Config, PredictiveConfig, QuantPlan};
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::index::{IvfIndex, RerankPrecision};
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;
use std::sync::Arc;

#[test]
fn escalation_concurrency_cap_bounds_the_cohort_and_leaks_no_permits() {
    // Scrub the experiment knobs that could re-route the fixture lane.
    for k in [
        "L2_ADAPTIVE_EXACT",
        "L2_ADAPTIVE_EXACT_THRESHOLD",
        "L2_ADAPTIVE_EXACT_INVERT",
        "L2_ADAPTIVE_OP_ORACLE",
        "L2_ESCALATION_CONCURRENCY",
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
    // Table: single band (np 32, rr 2000), fitted escalation block with the
    // spread threshold 1 (every query escalates) and the concurrency cap 1.
    let dir = std::env::temp_dir().join("proxicord_adaptive_concurrency_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cap1_table.json");
    std::fs::write(
        &path,
        r#"{
            "bands": [{"difficulty_max": 1.0, "np": 32, "rr": 2000}],
            "esc_margin_ratio": 0.25,
            "esc_lists": 1000000,
            "escalation": {"np": 64, "rr": 4000, "margin_ratio": 0.9, "lists": 1, "max_concurrent": 1}
        }"#,
    )
    .unwrap();
    std::env::set_var("L2_ADAPTIVE_OP", "1");
    std::env::set_var("L2_ADAPTIVE_OP_TABLE", path.to_str().unwrap());
    // The lane must actually be live (fail-open here would void the test).
    assert!(
        adaptive_op::active_policy().is_some(),
        "the concurrency-cap table must load"
    );

    // Fixture: 8 well-separated clusters, nlist 64 — the phase-1 (32 lists)
    // leaves the margin signal comfortably safe, so the spread threshold 1
    // is what forces escalation on every query.
    let dim = 32usize;
    let n = 12000usize;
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
    cfg.pipeline.exact_rerank_top = 2000; // the fix raises it to the table's rr

    let index = Arc::new(IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap());
    let routing = Arc::new(RoutingEngine::new(cfg.routing.clone()));
    let execution = Arc::new(ExecutionEngine::new(
        RetrievalEngine::new(cfg.pipeline.clone()),
        cfg.clone(),
    ));

    const THREADS: usize = 8;
    const QUERIES_PER_THREAD: usize = 25;
    let start = Arc::new(std::sync::Barrier::new(THREADS));
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let index = Arc::clone(&index);
        let routing = Arc::clone(&routing);
        let execution = Arc::clone(&execution);
        let start = Arc::clone(&start);
        let probes: Vec<Vec<f32>> = (0..QUERIES_PER_THREAD)
            .map(|qi| {
                let row = ((t * QUERIES_PER_THREAD + qi) % 8) * (n / 8);
                vectors[row * dim..row * dim + dim].to_vec()
            })
            .collect();
        handles.push(std::thread::spawn(move || {
            start.wait();
            let mut escalated = 0usize;
            for (qi, p) in probes.iter().enumerate() {
                let q = Query::new((t * QUERIES_PER_THREAD + qi) as u64, p.clone(), 100);
                let r = execution
                    .execute(&index, &routing, &q, Some(ExecutionPath::Balanced))
                    .expect("capped lane must answer");
                assert_eq!(r.hits.len(), 100, "a denial must never truncate k");
                if r.stats.escalated {
                    escalated += 1;
                }
            }
            escalated
        }));
    }
    let mut total = 0usize;
    let mut any_escalated = false;
    for h in handles {
        let e = h.join().expect("worker must not panic");
        total += e;
        any_escalated |= e > 0;
    }
    assert!(
        any_escalated,
        "with cap 1 and 8 racing threads, winners must exist"
    );
    assert!(
        total < THREADS * QUERIES_PER_THREAD,
        "with cap 1 and 8 racing threads on ms-long continuations, denials must exist \
         (escalated {total}/{} — the cap did not bound anything)",
        THREADS * QUERIES_PER_THREAD
    );

    // No permit leak: after the concurrent phase the pool must be empty, so
    // a single-threaded query escalates again despite cap 1.
    let q = Query::new(u64::MAX, vectors[..dim].to_vec(), 100);
    let r = execution
        .execute(&index, &routing, &q, Some(ExecutionPath::Balanced))
        .expect("post-contention probe must answer");
    assert!(
        r.stats.escalated,
        "the permit pool leaked: a fresh single-threaded query was denied with zero competitors"
    );
}
