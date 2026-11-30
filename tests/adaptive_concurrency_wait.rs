//! Bounded-wait discipline of the escalation concurrency cap (measured
//! defect 1). Own process / own table.
//!
//! Cap 1 + a generous `L2_ESCALATION_WAIT_US`: 8 barrier-started threads
//! race one permit on ms-long continuations, but every waiter QUEUES for
//! the escalation instead of being denied. Assertions:
//!   * every query escalates (recall preserved exactly under the wait
//!     discipline — the property deny-semantics cannot give);
//!   * every answer carries the full k hits;
//!   * no permit leak (the final single-threaded query escalates instantly).

use proxicord::core::types::{ExecutionPath, Query};
use proxicord::engines::config::{L2Config, PredictiveConfig, QuantPlan};
use proxicord::engines::execution::ExecutionEngine;
use proxicord::engines::index::{IvfIndex, RerankPrecision};
use proxicord::engines::retrieval::RetrievalEngine;
use proxicord::engines::routing::RoutingEngine;
use std::sync::Arc;

#[test]
fn escalation_bounded_wait_preserves_recall_and_leaks_no_permits() {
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
    let dir = std::env::temp_dir().join("proxicord_adaptive_concurrency_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("cap1_wait_table.json");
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
    // Queue for the escalation: 2 seconds dwarfs any realistic wait here.
    std::env::set_var("L2_ESCALATION_WAIT_US", "2000000");

    let dim = 32usize;
    let n = 12000usize;
    use rand::Rng;
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(13579);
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
    cfg.pipeline.exact_rerank_top = 2000;

    let index = Arc::new(IvfIndex::build(&vectors, dim, &cfg, RerankPrecision::F32).unwrap());
    let routing = Arc::new(RoutingEngine::new(cfg.routing.clone()));
    let execution = Arc::new(ExecutionEngine::new(
        RetrievalEngine::new(cfg.pipeline.clone()),
        cfg.clone(),
    ));

    const THREADS: usize = 8;
    const QUERIES_PER_THREAD: usize = 6;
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
                    .expect("wait-discipline lane must answer");
                assert_eq!(r.hits.len(), 100, "the wait must never truncate k");
                if r.stats.escalated {
                    escalated += 1;
                }
            }
            escalated
        }));
    }
    let mut total = 0usize;
    for h in handles {
        total += h.join().expect("worker must not panic");
    }
    assert_eq!(
        total,
        THREADS * QUERIES_PER_THREAD,
        "bounded-wait discipline: every queued query must eventually escalate \
         (recall preserved exactly); {total}/{} escalated",
        THREADS * QUERIES_PER_THREAD
    );

    // No permit leak: a fresh query escalates without waiting.
    let q = Query::new(u64::MAX, vectors[..dim].to_vec(), 100);
    let r = execution
        .execute(&index, &routing, &q, Some(ExecutionPath::Balanced))
        .expect("post-contention probe must answer");
    assert!(
        r.stats.escalated,
        "the permit pool leaked: a fresh single-threaded query was denied with zero competitors"
    );

    std::env::remove_var("L2_ESCALATION_WAIT_US");
}
